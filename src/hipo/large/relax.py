"""Pure-PyTorch Krylov Newton-Marquardt (KNM) and KNM-Preconditioned L-BFGS for large systems."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Callable

import torch

from .sparse import SparseBlockHessian, project_out, rigid_basis_large


@dataclass
class LargeRelaxResult:
    """Outcome of a large-system sparse-Hessian geometry optimization."""

    positions: torch.Tensor   # (N, 3) float64
    energy_eV: float
    forces: torch.Tensor      # (N, 3) float64
    fmax: float
    converged: bool
    steps: int
    n_ef: int
    n_hess: int
    method: str


@torch.no_grad()
def _apply_bj(M_inv_sqrt: torch.Tensor | None, v: torch.Tensor) -> torch.Tensor:
    if M_inv_sqrt is None:
        return v
    n = M_inv_sqrt.shape[0]
    return torch.bmm(M_inv_sqrt, v.reshape(n, 3, 1)).reshape(-1)


@torch.no_grad()
def krylov_lanczos_basis(
    sp_H: SparseBlockHessian,
    rhs: torch.Tensor,
    Q_tr: torch.Tensor,
    M_inv_sqrt: torch.Tensor | None = None,
    *,
    m_steps: int = 80,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Build m-step full-reorthogonalization Lanczos Ritz basis of `M^{-1/2} P H P M^{-1/2}`."""
    dim = sp_H.dim
    dev = sp_H.device
    r0 = project_out(rhs.to(device=dev, dtype=torch.float64).reshape(dim), Q_tr)
    b_hat = project_out(_apply_bj(M_inv_sqrt, r0), Q_tr)
    rhs_norm = float(b_hat.norm().item())
    if rhs_norm < 1e-14:
        return (
            torch.zeros((dim, 1), device=dev, dtype=torch.float64),
            torch.ones(1, device=dev, dtype=torch.float64),
            torch.zeros(1, device=dev, dtype=torch.float64),
            0.0,
        )

    def apply_op(v: torch.Tensor) -> torch.Tensor:
        y = project_out(_apply_bj(M_inv_sqrt, v), Q_tr)
        hy = project_out(sp_H.matvec(y), Q_tr)
        return project_out(_apply_bj(M_inv_sqrt, hy), Q_tr)

    m = min(int(m_steps), max(1, dim - Q_tr.shape[1]))
    V = torch.empty((dim, m), device=dev, dtype=torch.float64)
    alphas = torch.zeros(m, device=dev, dtype=torch.float64)
    betas = torch.zeros(m, device=dev, dtype=torch.float64)

    v_cur = b_hat / rhs_norm
    v_prev = torch.zeros_like(v_cur)
    beta_prev = 0.0
    actual_m = 0

    for j in range(m):
        V[:, j] = v_cur
        actual_m = j + 1
        w = apply_op(v_cur)
        if j > 0:
            w = w - beta_prev * v_prev
        alpha = float(torch.dot(v_cur, w).item())
        w = w - alpha * v_cur
        Vj = V[:, :actual_m]
        for _ in range(2):
            w = w - Vj @ (Vj.T @ w)
        w = project_out(w, Q_tr)

        beta = float(w.norm().item())
        alphas[j] = alpha
        betas[j] = beta
        if beta < 1e-12:
            break
        v_prev = v_cur
        v_cur = w / beta
        beta_prev = beta

    V = V[:, :actual_m]
    T = torch.zeros((actual_m, actual_m), device=dev, dtype=torch.float64)
    idx = torch.arange(actual_m, device=dev)
    T[idx, idx] = alphas[:actual_m]
    if actual_m > 1:
        io = torch.arange(actual_m - 1, device=dev)
        T[io, io + 1] = betas[: actual_m - 1]
        T[io + 1, io] = betas[: actual_m - 1]
    theta, U = torch.linalg.eigh(T)
    return V @ U, theta, U[0, :], rhs_norm


@torch.no_grad()
def krylov_spectral_step(
    V_ritz: torch.Tensor,
    theta: torch.Tensor,
    u0: torch.Tensor,
    rhs_norm: float,
    Q_tr: torch.Tensor,
    M_inv_sqrt: torch.Tensor | None = None,
    *,
    mu_min: float = 0.02,
    max_step: float = 0.20,
    filter_mode: str = "marquardt",
) -> tuple[torch.Tensor, float, float]:
    """Compute trust-region spectral-filtered Newton-Marquardt step `(N, 3)` with zero extra matvecs."""
    n = V_ritz.shape[0] // 3
    if rhs_norm < 1e-14:
        return torch.zeros((n, 3), device=V_ritz.device, dtype=torch.float64), mu_min, 0.0

    def eval_p(mu: float) -> tuple[torch.Tensor, float]:
        if filter_mode == "marquardt":
            filt = torch.rsqrt(theta * theta + mu * mu)
        else:
            filt = 1.0 / theta.abs().clamp_min(mu)
        p_hat = V_ritz @ (rhs_norm * u0 * filt)
        p = project_out(_apply_bj(M_inv_sqrt, p_hat), Q_tr)
        md = float(p.reshape(n, 3).norm(dim=1).max().item())
        return p, md

    p, md = eval_p(mu_min)
    if md <= max_step * 1.05:
        return p.reshape(n, 3), mu_min, md

    lo = mu_min
    hi = max(mu_min * 2.0, 0.1)
    p_hi, md_hi = p, md
    for _ in range(12):
        p_hi, md_hi = eval_p(hi)
        if md_hi <= max_step:
            break
        lo = hi
        hi = min(hi * 3.0, 200.0)
        if hi >= 200.0:
            break

    best_p, best_mu, best_md = p_hi, hi, md_hi
    if md_hi <= max_step:
        for _ in range(8):
            mid = math.sqrt(lo * hi)
            p_m, md_m = eval_p(mid)
            if md_m <= max_step:
                best_p, best_mu, best_md = p_m, mid, md_m
                hi = mid
            else:
                lo = mid

    dpos = best_p.reshape(n, 3)
    if best_md > max_step and best_md > 0.0:
        dpos = dpos * (max_step / best_md)
        best_md = max_step
    return dpos, best_mu, best_md


@torch.no_grad()
def relax_large(
    eval_ef: Callable[[torch.Tensor], tuple[float, torch.Tensor]],
    eval_sparse_H: Callable[[torch.Tensor], SparseBlockHessian],
    positions: torch.Tensor,
    *,
    method: str = "knm_lbfgs",
    fmax_tol: float = 0.01,
    max_steps: int = 400,
    max_step: float = 0.20,
    refresh_every: int = 25,
    krylov_m: int = 60,
    mu_min: float = 0.02,
    mu_precond: float = 0.05,
    memory: int = 20,
    use_block_jacobi: bool = True,
    bj_floor: float = 0.25,
    filter_mode: str = "marquardt",
) -> LargeRelaxResult:
    """Relax a large molecule/protein using sparse HIP Hessians and Krylov solvers.

    Methods:
      - ``"knm"``: Krylov Newton-Marquardt (spectral filter `(H^2 + mu^2 I)^{-1/2}` with
        zero-extra-matvec trust-region bisection).
      - ``"knm_lbfgs"``: Krylov-NM-preconditioned L-BFGS (uses the strictly SPD spectral
        operator as `H_0^{-1}` inside the two-loop L-BFGS recursion, refining curvature
        between periodic sparse HIP refreshes).
    """
    if method not in {"knm", "knm_lbfgs"}:
        raise ValueError(f"Unsupported method {method!r}; expected 'knm' or 'knm_lbfgs'")

    pos = torch.as_tensor(positions, dtype=torch.float64).reshape(-1, 3).clone()
    dev = pos.device
    e_raw, f_raw = eval_ef(pos)
    e = float(e_raw)
    f = f_raw.to(device=dev, dtype=torch.float64).reshape_as(pos)
    fm = float(f.norm(dim=1).max().item())
    n_ef, n_hess = 1, 0

    if fm <= fmax_tol:
        return LargeRelaxResult(pos, e, f, fm, True, 0, n_ef, n_hess, method)

    sp_H: SparseBlockHessian | None = None
    Q_tr: torch.Tensor | None = None
    M_inv_sqrt: torch.Tensor | None = None
    steps_since_refresh = 0
    backtracks_since_refresh = 0
    mu_cycle = float(mu_precond)

    s_hist: deque[torch.Tensor] = deque(maxlen=memory)
    y_hist: deque[torch.Tensor] = deque(maxlen=memory)
    rho_hist: deque[float] = deque(maxlen=memory)

    def refresh_H() -> None:
        nonlocal sp_H, Q_tr, M_inv_sqrt, n_hess, steps_since_refresh, backtracks_since_refresh, mu_cycle
        sp_H = eval_sparse_H(pos)
        n_hess += 1
        Q_tr = rigid_basis_large(pos.to(sp_H.device), mass_weighted=False)
        M_inv_sqrt = sp_H.block_jacobi_inv_sqrt(mass_weighted=False, floor=bj_floor) if use_block_jacobi else None
        steps_since_refresh = 0
        backtracks_since_refresh = 0
        mu_cycle = min(max(0.02 * fm, mu_precond), 0.5)
        s_hist.clear()
        y_hist.clear()
        rho_hist.clear()

    def apply_H0_inv(q_vec: torch.Tensor, mu: float) -> torch.Tensor:
        assert sp_H is not None and Q_tr is not None
        V_ritz, theta, u0, q_norm = krylov_lanczos_basis(sp_H, q_vec, Q_tr, M_inv_sqrt, m_steps=krylov_m)
        if q_norm < 1e-14:
            return torch.zeros_like(q_vec)
        filt = torch.rsqrt(theta * theta + mu * mu)
        p_hat = V_ritz @ (q_norm * u0 * filt)
        r_t = project_out(_apply_bj(M_inv_sqrt, p_hat), Q_tr)
        return r_t.to(device=dev)

    g = -f.reshape(-1)
    converged = False
    last_step = 0

    for step in range(1, max_steps + 1):
        last_step = step
        if sp_H is None or steps_since_refresh >= refresh_every or backtracks_since_refresh >= 2:
            refresh_H()
        assert sp_H is not None and Q_tr is not None

        if method == "knm" or len(s_hist) == 0:
            V_ritz, theta, u0, rhs_norm = krylov_lanczos_basis(
                sp_H, f.reshape(-1), Q_tr, M_inv_sqrt, m_steps=krylov_m
            )
            dpos, _, _ = krylov_spectral_step(
                V_ritz,
                theta,
                u0,
                rhs_norm,
                Q_tr,
                M_inv_sqrt,
                mu_min=mu_min if method == "knm" else mu_cycle,
                max_step=max_step,
                filter_mode=filter_mode,
            )
            dpos = dpos.to(device=dev)
        else:
            q = g.clone()
            alphas: list[float] = []
            for s_i, y_i, rho_i in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
                a = rho_i * float(torch.dot(s_i, q).item())
                alphas.append(a)
                q = q - a * y_i

            r = apply_H0_inv(q, mu_cycle)
            for s_i, y_i, rho_i, a in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
                b = rho_i * float(torch.dot(y_i, r).item())
                r = r + s_i * (a - b)

            p = -r
            if float(torch.dot(p, g).item()) >= 0.0:
                s_hist.clear()
                y_hist.clear()
                rho_hist.clear()
                p = -apply_H0_inv(g, mu_cycle)

            dpos = p.reshape_as(pos)
            m_disp = float(dpos.norm(dim=1).max().item())
            if m_disp > max_step and m_disp > 0.0:
                dpos = dpos * (max_step / m_disp)

        scale = 1.0
        accepted = False
        e_new, f_new = e, f
        for _ in range(6):
            et_raw, ft_raw = eval_ef(pos + scale * dpos)
            n_ef += 1
            et = float(et_raw)
            ft = ft_raw.to(device=dev, dtype=torch.float64).reshape_as(pos)
            if et <= e + 1e-5:
                e_new, f_new = et, ft
                dpos = scale * dpos
                accepted = True
                break
            scale *= 0.5
        if scale < 1.0:
            backtracks_since_refresh += 1

        if not accepted:
            sd = 0.015 * f
            sd_m = float(sd.norm(dim=1).max().item())
            if sd_m > 0.02:
                sd = sd * (0.02 / sd_m)
            et_raw, ft_raw = eval_ef(pos + sd)
            n_ef += 1
            e_new = float(et_raw)
            f_new = ft_raw.to(device=dev, dtype=torch.float64).reshape_as(pos)
            dpos = sd
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()

        pos = pos + dpos
        g_new = -f_new.reshape(-1)
        if method == "knm_lbfgs":
            s_vec = dpos.reshape(-1)
            y_vec = g_new - g
            sy = float(torch.dot(s_vec, y_vec).item())
            if sy > 1e-12 * float(s_vec.norm().item() * y_vec.norm().item()):
                s_hist.append(s_vec)
                y_hist.append(y_vec)
                rho_hist.append(1.0 / sy)

        e, f, g = e_new, f_new, g_new
        fm = float(f.norm(dim=1).max().item())
        steps_since_refresh += 1
        if fm <= fmax_tol:
            converged = True
            break

    return LargeRelaxResult(pos, e, f, fm, converged, last_step, n_ef, n_hess, method)

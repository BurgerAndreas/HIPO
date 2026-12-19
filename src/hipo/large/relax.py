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
def _diag_outlier_shift(sp_H: SparseBlockHessian) -> torch.Tensor:
    """Per-atom diagonal Tikhonov shift damping negative or anomalously soft 3x3 blocks."""
    eigs = torch.linalg.eigvalsh(sp_H.diag_blocks)  # (N, 3)
    min_eig = eigs[:, 0]
    med = float(torch.median(eigs[:, 1].clamp_min(0.1)).item())
    neg_shift = (-min_eig).clamp_min(0.0) * 1.5
    soft_thresh = max(0.05 * med, 0.05)
    soft_shift = (soft_thresh - min_eig).clamp_min(0.0)
    return torch.maximum(neg_shift, soft_shift).repeat_interleave(3)


@torch.no_grad()
def _spectral_filter(
    theta: torch.Tensor,
    mu: float,
    filter_mode: str,
    *,
    rfo_pos_mult: float = 0.55,
    rfo_pos_floor: float = 0.02,
    rfo_neg_mult: float = 1.80,
    rfo_neg_floor: float = 0.10,
) -> torch.Tensor:
    if filter_mode == "rfo":
        lam_pos = max(rfo_pos_mult * mu, rfo_pos_floor)
        lam_neg = max(rfo_neg_mult * mu, rfo_neg_floor)
        return torch.where(theta >= 0.0, 1.0 / (theta + lam_pos), 1.0 / (theta.abs() + lam_neg))
    if filter_mode == "marquardt":
        return torch.rsqrt(theta * theta + mu * mu)
    return 1.0 / theta.abs().clamp_min(mu)


@torch.no_grad()
def krylov_lanczos_basis(
    sp_H: SparseBlockHessian,
    rhs: torch.Tensor,
    Q_tr: torch.Tensor,
    M_inv_sqrt: torch.Tensor | None = None,
    *,
    m_steps: int = 80,
    local_shift: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Build m-step full-reorthogonalization Lanczos Ritz basis of `M^{-1/2} P (H + D) P M^{-1/2}`."""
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
        hy = sp_H.matvec(y)
        if local_shift is not None:
            hy = hy + local_shift * y
        hy = project_out(hy, Q_tr)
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
        filt = _spectral_filter(theta, mu, filter_mode)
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
    method: str = "rfo_lbfgs",
    fmax_tol: float = 0.01,
    max_steps: int = 400,
    max_step: float = 0.20,
    ceil_max_step: float = 0.80,
    refresh_every: int = 24,
    rms_refresh_tol: float = 0.16,
    krylov_m: int = 110,
    mu_min: float = 0.02,
    mu_precond: float = 0.05,
    memory: int = 22,
    keep_hist_on_refresh: int = 4,
    use_block_jacobi: bool = True,
    bj_floor: float = 0.25,
    filter_mode: str | None = None,
    use_diag_outlier_reg: bool | None = None,
    use_extrap: bool | None = None,
    use_explosion_guard: bool | None = None,
    extrap_d1_ratio: float = 0.52,
    max_extrap_alpha: float = 3.8,
) -> LargeRelaxResult:
    """Relax a large molecule/protein using sparse HIP Hessians and Krylov solvers.

    Methods:
      - ``"rfo_lbfgs"`` (default): Asymmetric RFO spectral filter with per-atom diagonal
        Tikhonov outlier regularization, fresh-memory L-BFGS (22/4), 1-step Strong-Wolfe
        forward expansion, and force-explosion guard.
      - ``"knm_lbfgs"``: Symmetric Krylov-NM-preconditioned L-BFGS without RFO/expansion.
      - ``"knm"``: Pure Krylov Newton-Marquardt with zero-extra-matvec trust-region bisection.
    """
    if method not in {"knm", "knm_lbfgs", "rfo_lbfgs"}:
        raise ValueError(f"Unsupported method {method!r}; expected 'rfo_lbfgs', 'knm_lbfgs', or 'knm'")

    is_rfo = method == "rfo_lbfgs"
    is_lbfgs = method in {"knm_lbfgs", "rfo_lbfgs"}
    eff_filter = filter_mode if filter_mode is not None else ("rfo" if is_rfo else "marquardt")
    eff_outlier = is_rfo if use_diag_outlier_reg is None else bool(use_diag_outlier_reg)
    eff_extrap = is_rfo if use_extrap is None else bool(use_extrap)
    eff_guard = is_rfo if use_explosion_guard is None else bool(use_explosion_guard)
    eff_bj = (not is_rfo) and bool(use_block_jacobi)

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
    local_shift: torch.Tensor | None = None
    pos_at_refresh = pos.clone()
    steps_since_refresh = 0
    backtracks_since_refresh = 0
    mu_cycle = float(mu_precond)

    s_hist: deque[torch.Tensor] = deque(maxlen=memory)
    y_hist: deque[torch.Tensor] = deque(maxlen=memory)
    rho_hist: deque[float] = deque(maxlen=memory)

    def _trim_hist(keep: int) -> None:
        if keep <= 0:
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
        else:
            while len(s_hist) > keep:
                s_hist.popleft()
                y_hist.popleft()
                rho_hist.popleft()

    def refresh_H() -> None:
        nonlocal sp_H, Q_tr, M_inv_sqrt, local_shift, pos_at_refresh
        nonlocal n_hess, steps_since_refresh, backtracks_since_refresh, mu_cycle
        sp_H = eval_sparse_H(pos)
        n_hess += 1
        Q_tr = rigid_basis_large(pos.to(sp_H.device), mass_weighted=False)
        M_inv_sqrt = sp_H.block_jacobi_inv_sqrt(mass_weighted=False, floor=bj_floor) if eff_bj else None
        local_shift = _diag_outlier_shift(sp_H) if eff_outlier else None
        pos_at_refresh = pos.clone()
        steps_since_refresh = 0
        backtracks_since_refresh = 0
        mu_cycle = min(max(0.02 * fm, mu_precond), 0.5)
        _trim_hist(keep_hist_on_refresh if is_rfo else 0)

    def apply_H0_inv(q_vec: torch.Tensor, mu: float) -> torch.Tensor:
        assert sp_H is not None and Q_tr is not None
        V_ritz, theta, u0, q_norm = krylov_lanczos_basis(
            sp_H, q_vec, Q_tr, M_inv_sqrt, m_steps=krylov_m, local_shift=local_shift
        )
        if q_norm < 1e-14:
            return torch.zeros_like(q_vec)
        filt = _spectral_filter(theta, mu, eff_filter)
        p_hat = V_ritz @ (q_norm * u0 * filt)
        r_t = project_out(_apply_bj(M_inv_sqrt, p_hat), Q_tr)
        return r_t.to(device=dev)

    g = -f.reshape(-1)
    converged = False
    last_step = 0

    for step in range(1, max_steps + 1):
        last_step = step
        rms_moved = float(torch.sqrt(torch.mean((pos - pos_at_refresh).square())).item())
        need_refresh = (
            sp_H is None
            or steps_since_refresh >= refresh_every
            or backtracks_since_refresh >= 2
            or (is_rfo and rms_moved >= rms_refresh_tol)
        )
        if need_refresh:
            refresh_H()
        assert sp_H is not None and Q_tr is not None

        if method == "knm" or len(s_hist) == 0:
            V_ritz, theta, u0, rhs_norm = krylov_lanczos_basis(
                sp_H, f.reshape(-1), Q_tr, M_inv_sqrt, m_steps=krylov_m, local_shift=local_shift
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
                filter_mode=eff_filter,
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
                _trim_hist(0)
                p = -apply_H0_inv(g, mu_cycle)

            dpos = p.reshape_as(pos)
            m_disp = float(dpos.norm(dim=1).max().item())
            if m_disp > max_step and m_disp > 0.0:
                dpos = dpos * (max_step / m_disp)

        fmax_guard = max(4.0 * fm, 32.0)
        d0 = float(torch.dot(g, dpos.reshape(-1)).item())
        scale = 1.0
        accepted = False
        e_new, f_new = e, f
        for _ in range(6):
            et_raw, ft_raw = eval_ef(pos + scale * dpos)
            n_ef += 1
            et = float(et_raw)
            ft = ft_raw.to(device=dev, dtype=torch.float64).reshape_as(pos)
            ft_max = float(ft.norm(dim=1).max().item())
            exploded = eff_guard and (not math.isfinite(et) or not math.isfinite(ft_max) or ft_max > fmax_guard)
            if not exploded and et <= e + 1e-5:
                e_new, f_new = et, ft
                dpos = scale * dpos
                accepted = True
                break
            scale *= 0.5
        if scale < 1.0:
            backtracks_since_refresh += 1

        # 1-step Strong-Wolfe forward expansion when full step is strongly aligned
        if accepted and eff_extrap and scale == 1.0 and d0 < 0.0:
            d1 = float(torch.dot(-f_new.reshape(-1), dpos.reshape(-1)).item())
            m_disp = float(dpos.norm(dim=1).max().item())
            if d1 <= extrap_d1_ratio * d0 and m_disp > 1e-12:
                alpha_max = min(max_extrap_alpha, ceil_max_step / m_disp)
                if alpha_max > 1.25:
                    denom = max(d1 - d0, 1e-12)
                    alpha_try = min(alpha_max, max(1.5, -d0 / denom))
                    et2_raw, ft2_raw = eval_ef(pos + alpha_try * dpos)
                    n_ef += 1
                    et2 = float(et2_raw)
                    ft2 = ft2_raw.to(device=dev, dtype=torch.float64).reshape_as(pos)
                    ft2_max = float(ft2.norm(dim=1).max().item())
                    exploded2 = eff_guard and (
                        not math.isfinite(et2) or not math.isfinite(ft2_max) or ft2_max > fmax_guard
                    )
                    if not exploded2 and et2 < e_new:
                        e_new, f_new = et2, ft2
                        dpos = alpha_try * dpos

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
            _trim_hist(0)

        pos = pos + dpos
        g_new = -f_new.reshape(-1)
        if is_lbfgs:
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

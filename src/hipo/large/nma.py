"""Pure-PyTorch large-system Normal Mode Analysis: Sparse Lanczos and HIP-Davidson exact NMA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from ..geom import FREQ_CONV_CM1
from .sparse import SparseBlockHessian, project_out, rigid_basis_large


@dataclass
class NMAResult:
    """Outcome of a large-system normal mode analysis (`lanczos_nma` or `davidson_nma`)."""

    eigenvalues: torch.Tensor      # (k,) float64 in eV / (A^2 * amu)
    frequencies_cm1: torch.Tensor  # (k,) float64 signed cm^-1
    eigenvectors_mw: torch.Tensor  # (3N, k) float64 orthonormal mass-weighted modes
    residuals: torch.Tensor        # (k,) float64 exact residual ||P H_mw v_i - lam_i v_i||_2
    converged: bool
    n_matvecs: int
    n_iters: int


def _evals_to_cm1(evals: torch.Tensor) -> torch.Tensor:
    return evals.sign() * evals.abs().sqrt() * FREQ_CONV_CM1


class SpectralKrylovPreconditioner:
    """Pure-PyTorch GPU spectral Krylov shift-invert preconditioner built from a `SparseBlockHessian`.

    Applies either:
      - ``use_block_jacobi=True``: `M_BJ^{-1/2} ((M_BJ^{-1/2} P H_mw P M_BJ^{-1/2})^2 + mu^2 I)^{-1/2} M_BJ^{-1/2} r`
      - ``use_block_jacobi=False``: `((P H_mw P - theta I)^2 + mu^2 I)^{-1/2} r`
    """

    def __init__(
        self,
        sp_H: SparseBlockHessian,
        Q_mw: torch.Tensor,
        *,
        m_steps: int = 80,
        mu: float = 0.005,
        use_block_jacobi: bool = True,
        bj_floor: float = 0.02,
        filter_mode: str = "abs",
    ):
        self.sp_H = sp_H
        self.dev = sp_H.device
        self.n = sp_H.n_atoms
        self.dim = sp_H.dim
        self.Q = Q_mw.to(device=self.dev, dtype=torch.float64)
        self.m_steps = int(m_steps)
        self.mu = float(mu)
        self.use_block_jacobi = bool(use_block_jacobi)
        self.filter_mode = str(filter_mode)
        self.M_inv_sqrt = (
            sp_H.block_jacobi_inv_sqrt(mass_weighted=True, floor=bj_floor) if self.use_block_jacobi else None
        )
        self.calls = 0
        self.total_spmv = 0

    @torch.no_grad()
    def __call__(self, residual: torch.Tensor, theta: float = 0.0) -> torch.Tensor:
        self.calls += 1
        r0 = project_out(residual.to(device=self.dev, dtype=torch.float64).reshape(self.dim), self.Q)
        if self.M_inv_sqrt is not None:
            b = project_out(torch.bmm(self.M_inv_sqrt, r0.reshape(self.n, 3, 1)).reshape(-1), self.Q)
        else:
            b = r0
        b_norm = float(b.norm().item())
        if b_norm < 1e-15:
            return torch.zeros_like(r0)

        m = min(self.m_steps, max(1, self.dim - self.Q.shape[1]))
        V = torch.empty((self.dim, m), device=self.dev, dtype=torch.float64)
        alphas = torch.zeros(m, device=self.dev, dtype=torch.float64)
        betas = torch.zeros(m, device=self.dev, dtype=torch.float64)

        v_cur = b / b_norm
        v_prev = torch.zeros_like(v_cur)
        beta_prev = 0.0
        actual_m = 0

        for j in range(m):
            V[:, j] = v_cur
            actual_m = j + 1
            if self.M_inv_sqrt is not None:
                y = project_out(torch.bmm(self.M_inv_sqrt, v_cur.reshape(self.n, 3, 1)).reshape(-1), self.Q)
                hy = project_out(self.sp_H.mw_matvec(y), self.Q)
                w = project_out(torch.bmm(self.M_inv_sqrt, hy.reshape(self.n, 3, 1)).reshape(-1), self.Q)
            else:
                w = project_out(self.sp_H.mw_matvec(v_cur), self.Q)
            self.total_spmv += 1

            if j > 0:
                w = w - beta_prev * v_prev
            alpha = float(torch.dot(v_cur, w).item())
            w = w - alpha * v_cur
            Vj = V[:, :actual_m]
            for _ in range(2):
                w = w - Vj @ (Vj.T @ w)
            w = project_out(w, self.Q)

            beta = float(w.norm().item())
            alphas[j] = alpha
            betas[j] = beta
            if beta < 1e-12:
                break
            v_prev = v_cur
            v_cur = w / beta
            beta_prev = beta

        V = V[:, :actual_m]
        T = torch.zeros((actual_m, actual_m), device=self.dev, dtype=torch.float64)
        idx = torch.arange(actual_m, device=self.dev)
        T[idx, idx] = alphas[:actual_m]
        if actual_m > 1:
            io = torch.arange(actual_m - 1, device=self.dev)
            T[io, io + 1] = betas[: actual_m - 1]
            T[io + 1, io] = betas[: actual_m - 1]
        omega, U = torch.linalg.eigh(T)
        shift = 0.0 if self.M_inv_sqrt is not None else float(theta)
        diff = omega - shift
        if self.filter_mode == "pos_clamp":
            filt = 1.0 / diff.clamp_min(self.mu)
        else:
            filt = torch.rsqrt(diff * diff + self.mu * self.mu)
        coeffs = U @ (b_norm * U[0, :] * filt)
        out = V @ coeffs
        if self.M_inv_sqrt is not None:
            out = torch.bmm(self.M_inv_sqrt, out.reshape(self.n, 3, 1)).reshape(-1)
        return project_out(out, self.Q)


@torch.no_grad()
def lanczos_nma(
    sp_H: SparseBlockHessian,
    positions: torch.Tensor,
    *,
    k: int = 20,
    m_steps: int | None = None,
    tol: float = 1e-4,
    seed: int = 42,
) -> NMAResult:
    """Compute the lowest `k` vibrational modes of a `SparseBlockHessian` via full-reorth Lanczos."""
    dev = sp_H.device
    dim = sp_H.dim
    Q_mw = rigid_basis_large(positions.to(dev), masses=sp_H.masses, mass_weighted=True)
    n_vib = dim - Q_mw.shape[1]
    k_eff = min(int(k), n_vib)
    if k_eff <= 0:
        empty = torch.empty(0, device=dev, dtype=torch.float64)
        return NMAResult(empty, empty, torch.empty((dim, 0), device=dev, dtype=torch.float64), empty, True, 0, 0)

    m = min(n_vib, max(160, 12 * k_eff) if m_steps is None else int(m_steps))
    check_every = max(20, 2 * k_eff)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    v0 = project_out(torch.randn(dim, generator=gen, dtype=torch.float64).to(dev), Q_mw)
    v0 = v0 / v0.norm().clamp_min(1e-15)

    V = torch.empty((dim, m), device=dev, dtype=torch.float64)
    alphas = torch.zeros(m, device=dev, dtype=torch.float64)
    betas = torch.zeros(m, device=dev, dtype=torch.float64)

    v_cur = v0
    v_prev = torch.zeros_like(v_cur)
    beta_prev = 0.0
    actual_m = 0

    for j in range(m):
        V[:, j] = v_cur
        actual_m = j + 1
        w = project_out(sp_H.mw_matvec(v_cur), Q_mw)
        if j > 0:
            w = w - beta_prev * v_prev
        alpha = float(torch.dot(v_cur, w).item())
        w = w - alpha * v_cur
        Vj = V[:, :actual_m]
        for _ in range(2):
            w = w - Vj @ (Vj.T @ w)
        w = project_out(w, Q_mw)
        beta = float(w.norm().item())
        alphas[j] = alpha
        betas[j] = beta
        if beta < 1e-12:
            if actual_m >= k_eff:
                break
            v_new = project_out(torch.randn(dim, generator=gen, dtype=torch.float64).to(dev), Q_mw)
            for _ in range(2):
                v_new = v_new - Vj @ (Vj.T @ v_new)
            v_new = project_out(v_new, Q_mw)
            nrm = float(v_new.norm().item())
            if nrm < 1e-12:
                break
            v_prev = torch.zeros_like(v_cur)
            v_cur = v_new / nrm
            beta_prev = 0.0
            continue
        if actual_m >= k_eff + 8 and actual_m % check_every == 0 and actual_m < m:
            T_chk = torch.zeros((actual_m, actual_m), device=dev, dtype=torch.float64)
            idx_c = torch.arange(actual_m, device=dev)
            T_chk[idx_c, idx_c] = alphas[:actual_m]
            io_c = torch.arange(actual_m - 1, device=dev)
            T_chk[io_c, io_c + 1] = betas[: actual_m - 1]
            T_chk[io_c + 1, io_c] = betas[: actual_m - 1]
            _, U_chk = torch.linalg.eigh(T_chk)
            # Exact Lanczos residual bound: ||A v_i - theta_i v_i|| == beta_j * |U[-1, i]|
            if float((beta * U_chk[-1, :k_eff].abs()).max().item()) <= tol:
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
    k_cur = min(k_eff, actual_m)
    evals = theta[:k_cur]
    evecs = V @ U[:, :k_cur]

    AX = project_out(sp_H.mw_matmat(evecs), Q_mw)
    residuals = (AX - evecs * evals[None, :]).norm(dim=0)
    converged = k_cur == k_eff and float(residuals.max().item()) <= tol
    return NMAResult(
        eigenvalues=evals,
        frequencies_cm1=_evals_to_cm1(evals),
        eigenvectors_mw=evecs,
        residuals=residuals,
        converged=converged,
        n_matvecs=actual_m + k_cur,
        n_iters=actual_m,
    )


@torch.no_grad()
def _orthonormalize_append(
    V: torch.Tensor,
    candidates: list[torch.Tensor],
    Q: torch.Tensor,
    gen: torch.Generator,
) -> list[torch.Tensor]:
    dim, dev = V.shape[0], V.device
    basis = V
    added: list[torch.Tensor] = []
    for cand in candidates:
        u = project_out(cand.to(device=dev, dtype=torch.float64).reshape(dim), Q)
        for _ in range(2):
            u = u - basis @ (basis.T @ u)
            u = project_out(u, Q)
        nrm = float(u.norm().item())
        if nrm < 1e-10:
            u = project_out(torch.randn(dim, generator=gen, dtype=torch.float64).to(dev), Q)
            for _ in range(2):
                u = u - basis @ (basis.T @ u)
                u = project_out(u, Q)
            nrm = float(u.norm().item())
            if nrm < 1e-10:
                continue
        u = u / nrm
        added.append(u)
        basis = torch.cat([basis, u[:, None]], dim=1)
    return added


@torch.no_grad()
def davidson_nma(
    apply_H_mw: Callable[[torch.Tensor], torch.Tensor],
    positions: torch.Tensor,
    masses: torch.Tensor,
    *,
    k: int = 10,
    tol: float = 2e-4,
    sp_H_precond: SparseBlockHessian | None = None,
    precond: Callable[[torch.Tensor, float], torch.Tensor] | None = None,
    V_init: torch.Tensor | None = None,
    init_size: int | None = None,
    block_size: int = 4,
    max_subspace: int = 180,
    min_subspace: int | None = None,
    max_hvps: int = 400,
    precond_m: int = 80,
    precond_mu: float = 0.005,
    warmstart_from_precond: bool = True,
    seed: int = 42,
) -> NMAResult:
    """HIP-Davidson: Thick-Restart Block Generalized Davidson for exact lowest-k vibrational modes.

    Solves `P H_mw P v_i = lam_i v_i` to certified residual `<= tol` using any matrix-free
    mass-weighted Hessian-vector product operator (e.g. `FDHVPOperator`). When `sp_H_precond`
    is supplied, automatically warm-starts from sparse HIP Lanczos modes and preconditions
    residuals with `SpectralKrylovPreconditioner`.
    """
    pos = torch.as_tensor(positions, dtype=torch.float64).reshape(-1, 3)
    dev = pos.device
    m_vec = torch.as_tensor(masses, dtype=torch.float64, device=dev).reshape(pos.shape[0])
    dim = 3 * pos.shape[0]
    Q_mw = rigid_basis_large(pos, masses=m_vec, mass_weighted=True)
    n_vib = dim - Q_mw.shape[1]
    k_eff = min(int(k), n_vib)
    if k_eff <= 0:
        empty = torch.empty(0, device=dev, dtype=torch.float64)
        return NMAResult(empty, empty, torch.empty((dim, 0), device=dev, dtype=torch.float64), empty, True, 0, 0)

    eff_max_sub = min(max(int(max_subspace), k_eff + 24), n_vib)
    eff_min_sub = min(
        max(k_eff, eff_max_sub - max(block_size, 4)),
        max(2 * k_eff + 8, 24) if min_subspace is None else int(min_subspace),
    )

    if precond is None and sp_H_precond is not None:
        precond = SpectralKrylovPreconditioner(sp_H_precond, Q_mw, m_steps=precond_m, mu=precond_mu)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    if V_init is not None:
        V0 = project_out(V_init.to(device=dev, dtype=torch.float64), Q_mw)
        V0, _ = torch.linalg.qr(V0, mode="reduced")
    elif sp_H_precond is not None and warmstart_from_precond:
        ws_k = min(n_vib, max(k_eff + 2, 10) if init_size is None else int(init_size))
        ws_res = lanczos_nma(sp_H_precond, pos, k=ws_k, m_steps=min(n_vib, max(4 * ws_k, 40)), seed=seed)
        V0 = project_out(ws_res.eigenvectors_mw.to(dev), Q_mw)
        V0, _ = torch.linalg.qr(V0, mode="reduced")
    else:
        m0 = min(n_vib, max(k_eff + 2, 12) if init_size is None else int(init_size))
        V0 = project_out(torch.randn((dim, m0), generator=gen, dtype=torch.float64).to(dev), Q_mw)
        V0, _ = torch.linalg.qr(V0, mode="reduced")

    V_cols: list[torch.Tensor] = []
    W_cols: list[torch.Tensor] = []
    n_hvps = 0
    for j in range(V0.shape[1]):
        if n_hvps >= max_hvps:
            break
        v = V0[:, j]
        w = project_out(apply_H_mw(v).to(device=dev, dtype=torch.float64).reshape(dim), Q_mw)
        n_hvps += 1
        V_cols.append(v)
        W_cols.append(w)

    V = torch.stack(V_cols, dim=1)
    W = torch.stack(W_cols, dim=1)

    theta = torch.zeros(k_eff, device=dev, dtype=torch.float64)
    X = torch.zeros((dim, k_eff), device=dev, dtype=torch.float64)
    res_norms = torch.full((k_eff,), float("inf"), device=dev, dtype=torch.float64)
    converged = False
    outer_it = 0

    while True:
        outer_it += 1
        m = V.shape[1]
        M_raw = V.T @ W
        G = 0.5 * (M_raw + M_raw.T)
        evals_sub, U = torch.linalg.eigh(G)
        k_cur = min(k_eff, m)
        theta = evals_sub[:k_cur]
        X = V @ U[:, :k_cur]
        AX = W @ U[:, :k_cur]
        R = AX - X * theta[None, :]
        res_norms = R.norm(dim=0)

        if k_cur == k_eff and float(res_norms.max().item()) <= tol:
            converged = True
            break
        if n_hvps >= max_hvps:
            break

        unconv = [i for i in range(k_cur) if float(res_norms[i].item()) > tol]
        pick = unconv[: min(block_size, max_hvps - n_hvps)]

        raw_cands: list[torch.Tensor] = []
        for i in pick:
            if precond is not None:
                raw_cands.append(precond(R[:, i], float(theta[i].item())).to(dev))
            else:
                raw_cands.append(R[:, i])

        if m + len(raw_cands) > eff_max_sub:
            keep = min(eff_min_sub, m)
            V = V @ U[:, :keep]
            W = W @ U[:, :keep]

        new_vecs = _orthonormalize_append(V, raw_cands, Q_mw, gen)
        new_V: list[torch.Tensor] = []
        new_W: list[torch.Tensor] = []
        for v_new in new_vecs:
            if n_hvps >= max_hvps:
                break
            w_new = project_out(apply_H_mw(v_new).to(device=dev, dtype=torch.float64).reshape(dim), Q_mw)
            n_hvps += 1
            new_V.append(v_new)
            new_W.append(w_new)

        if not new_V:
            break
        V = torch.cat([V, torch.stack(new_V, dim=1)], dim=1)
        W = torch.cat([W, torch.stack(new_W, dim=1)], dim=1)

    return NMAResult(
        eigenvalues=theta,
        frequencies_cm1=_evals_to_cm1(theta),
        eigenvectors_mw=X,
        residuals=res_norms,
        converged=converged,
        n_matvecs=n_hvps,
        n_iters=outer_it,
    )

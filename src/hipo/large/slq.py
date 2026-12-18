"""Pure-PyTorch Stochastic Lanczos Quadrature (SLQ) vibrational thermodynamics for large systems."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..geom import FREQ_CONV_CM1, _C_MS, _EV_J, _H_JS, _INVCM_EV, _KB_EV, _KB_J
from .sparse import SparseBlockHessian, rigid_basis_large

_NA = 6.02214076e23
_EV_TO_J_MOL = _EV_J * _NA
_EV_TO_KCAL_MOL = _EV_TO_J_MOL / 4184.0
_B_AV = 1.0e-44  # Grimme (2012) average molecular moment of inertia (kg m^2)


@dataclass
class SLQThermoResult:
    """Stochastic Lanczos Quadrature vibrational thermodynamics (mean +/- SEM across probes)."""

    n_probes: int
    lanczos_steps: int
    subspace_dim: int
    deflated_modes: int
    temperature_K: float
    reference_cm1: float
    total_mass_amu: float
    # Primary SI/eV fields (consistent with hipo.ThermoResult)
    zpe_eV: float
    zpe_eV_sem: float
    u_vib_eV: float
    u_vib_eV_sem: float
    s_qrrho_eV_K: float
    s_qrrho_eV_K_sem: float
    f_qrrho_eV: float
    f_qrrho_eV_sem: float
    cv_eV_K: float
    cv_eV_K_sem: float
    # Specific heat capacity in J / (g * K)
    cv_J_g_K: float
    cv_J_g_K_sem: float

    @property
    def zpe_kcal(self) -> float:
        return self.zpe_eV * _EV_TO_KCAL_MOL

    @property
    def u_vib_kcal(self) -> float:
        return self.u_vib_eV * _EV_TO_KCAL_MOL

    @property
    def f_qrrho_kcal(self) -> float:
        return self.f_qrrho_eV * _EV_TO_KCAL_MOL

    @property
    def s_qrrho_cal_K(self) -> float:
        return self.s_qrrho_eV_K * _EV_TO_KCAL_MOL * 1000.0

    @property
    def cv_cal_K(self) -> float:
        return self.cv_eV_K * _EV_TO_KCAL_MOL * 1000.0


@torch.no_grad()
def spectral_thermo_per_mode(
    evals_mw: torch.Tensor,
    *,
    temperature_K: float = 298.15,
    reference_cm1: float = 100.0,
) -> dict[str, torch.Tensor]:
    """Smooth per-mode harmonic & Grimme (2012) qRRHO functions on mass-weighted eigenvalues (eV/(A^2 amu)).

    Continuous and finite as `lambda -> 0+` (flooring `lambda <= 0` to 0). Returns per-mode
    tensors in eV and eV/K: `zpe_eV`, `u_vib_eV`, `s_qrrho_eV_K`, `f_qrrho_eV`, `cv_eV_K`.
    """
    t = float(temperature_K)
    kbt_ev = _KB_EV * t
    kbt_j = _KB_J * t

    lam = evals_mw.double().clamp_min(0.0)
    w_cm1 = lam.sqrt() * FREQ_CONV_CM1
    eps_ev = w_cm1 * _INVCM_EV
    nu_hz = w_cm1 * (_C_MS * 100.0)
    x = eps_ev / kbt_ev

    zpe = 0.5 * eps_ev

    x_safe = x.clamp_min(1e-12)
    x_cap = x_safe.clamp_max(500.0)
    expm1_x = torch.where(x > 500.0, torch.full_like(x, float("inf")), torch.expm1(x_cap))
    eth = torch.where(
        x < 1e-6,
        kbt_ev * (1.0 - 0.5 * x + (x * x) / 12.0),
        kbt_ev * x_safe / expm1_x,
    )
    u_vib = zpe + eth

    emx = torch.exp(-x_cap)
    omex = (1.0 - emx).clamp_min(1e-300)
    cv_ratio = torch.where(
        x < 1e-5,
        1.0 - (x * x) / 12.0,
        torch.where(x > 500.0, torch.zeros_like(x), (x_safe * x_safe) * emx / (omex * omex)),
    )
    cv = _KB_EV * cv_ratio

    sv = torch.where(
        x < 1e-10,
        torch.zeros_like(x),
        _KB_EV
        * (
            torch.where(x > 500.0, torch.zeros_like(x), x_safe / torch.expm1(x_cap).clamp_min(1e-300))
            - torch.log(omex)
        ),
    )

    mu_finite = nu_hz > 1e-6
    nu_safe = torch.where(mu_finite, nu_hz, torch.ones_like(nu_hz))
    mu = torch.where(mu_finite, _H_JS / (8.0 * math.pi**2 * nu_safe), torch.zeros_like(nu_hz))
    mu_eff = torch.where(mu_finite, (mu * _B_AV) / (mu + _B_AV), torch.full_like(mu, _B_AV))
    arg = (8.0 * math.pi**3 * mu_eff * kbt_j / (_H_JS**2)).clamp_min(1e-300)
    sr = _KB_EV * (0.5 + 0.5 * torch.log(arg))

    w_pos = w_cm1 > 1e-8
    w_safe = torch.where(w_pos, w_cm1, torch.ones_like(w_cm1))
    weight = torch.where(w_pos, 1.0 / (1.0 + (reference_cm1 / w_safe) ** 4), torch.zeros_like(w_cm1))

    s_qrrho = weight * sv + (1.0 - weight) * sr
    f_qrrho = u_vib - t * s_qrrho
    return {
        "zpe_eV": zpe,
        "u_vib_eV": u_vib,
        "s_qrrho_eV_K": s_qrrho,
        "f_qrrho_eV": f_qrrho,
        "cv_eV_K": cv,
    }


@torch.no_grad()
def slq_thermo(
    sp_H: SparseBlockHessian,
    positions: torch.Tensor,
    *,
    temperature_K: float = 298.15,
    reference_cm1: float = 100.0,
    n_probes: int = 64,
    lanczos_steps: int = 160,
    probe_batch: int = 16,
    deflate_vecs: torch.Tensor | None = None,
    deflate_vals: torch.Tensor | None = None,
    seed: int = 42,
) -> SLQThermoResult:
    """Batched full-reorthogonalization Stochastic Lanczos Quadrature (SLQ) vibrational thermodynamics.

    Estimates `Tr[f(P H_mw P)]` in `O(n_probes * lanczos_steps * nnz)` using Rademacher (`+/-1`)
    probes and two-pass CGS reorthogonalization (eliminating ghost Ritz values near 0 cm^-1).
    Optionally deflate exact lowest modes (`deflate_vecs`, `deflate_vals`) for reduced variance.
    """
    dev = sp_H.device
    dim = sp_H.dim
    Q_tr = rigid_basis_large(positions.to(dev), masses=sp_H.masses, mass_weighted=True)

    exact_def: dict[str, float] | None = None
    n_deflated = 0
    if deflate_vecs is not None and deflate_vecs.numel() > 0:
        if deflate_vals is None:
            raise ValueError("deflate_vals must be provided when deflate_vecs is set")
        U_def = deflate_vecs.to(device=dev, dtype=torch.float64)
        U_def = U_def - Q_tr @ (Q_tr.T @ U_def)
        U_def, _ = torch.linalg.qr(U_def, mode="reduced")
        Q_all = torch.cat([Q_tr, U_def], dim=1)
        per_def = spectral_thermo_per_mode(
            deflate_vals.to(device=dev, dtype=torch.float64),
            temperature_K=temperature_K,
            reference_cm1=reference_cm1,
        )
        exact_def = {k: float(v.sum().item()) for k, v in per_def.items()}
        n_deflated = int(deflate_vals.numel())
    else:
        Q_all = Q_tr

    subspace_dim = dim - Q_all.shape[1]
    total_mass = float(sp_H.masses.sum().item())
    if subspace_dim <= 0:
        return SLQThermoResult(
            n_probes=n_probes,
            lanczos_steps=0,
            subspace_dim=0,
            deflated_modes=n_deflated,
            temperature_K=float(temperature_K),
            reference_cm1=float(reference_cm1),
            total_mass_amu=total_mass,
            zpe_eV=0.0 if exact_def is None else exact_def["zpe_eV"],
            zpe_eV_sem=0.0,
            u_vib_eV=0.0 if exact_def is None else exact_def["u_vib_eV"],
            u_vib_eV_sem=0.0,
            s_qrrho_eV_K=0.0 if exact_def is None else exact_def["s_qrrho_eV_K"],
            s_qrrho_eV_K_sem=0.0,
            f_qrrho_eV=0.0 if exact_def is None else exact_def["f_qrrho_eV"],
            f_qrrho_eV_sem=0.0,
            cv_eV_K=0.0 if exact_def is None else exact_def["cv_eV_K"],
            cv_eV_K_sem=0.0,
            cv_J_g_K=(0.0 if exact_def is None else exact_def["cv_eV_K"] * _EV_TO_J_MOL / max(total_mass, 1e-12)),
            cv_J_g_K_sem=0.0,
        )

    m = min(int(lanczos_steps), subspace_dim)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    Z_all = (torch.randint(0, 2, (dim, n_probes), generator=gen, dtype=torch.float64) * 2.0 - 1.0).to(dev)
    Z_all = Z_all - Q_all @ (Q_all.T @ Z_all)
    Z_all = Z_all / Z_all.norm(dim=0, keepdim=True).clamp_min(1e-12)

    theta_chunks: list[torch.Tensor] = []
    weight_chunks: list[torch.Tensor] = []

    for p0 in range(0, n_probes, probe_batch):
        p1 = min(p0 + probe_batch, n_probes)
        B = p1 - p0
        V_hist = torch.empty((m, dim, B), device=dev, dtype=torch.float64)
        V_cur = Z_all[:, p0:p1].clone()
        V_prev = torch.zeros_like(V_cur)

        alphas = torch.zeros((m, B), device=dev, dtype=torch.float64)
        betas = torch.zeros((m, B), device=dev, dtype=torch.float64)
        beta_prev = torch.zeros((1, B), device=dev, dtype=torch.float64)

        for j in range(m):
            V_hist[j] = V_cur
            W = sp_H.mw_matmat(V_cur)
            W = W - Q_all @ (Q_all.T @ W)
            if j > 0:
                W = W - V_prev * beta_prev
            alpha = (V_cur * W).sum(dim=0, keepdim=True)
            W = W - V_cur * alpha

            Vh = V_hist[: j + 1].permute(2, 0, 1)  # (B, j+1, dim)
            Wb = W.T.unsqueeze(-1)                 # (B, dim, 1)
            for _ in range(2):
                coeffs = torch.bmm(Vh, Wb)
                Wb = Wb - torch.bmm(Vh.transpose(1, 2), coeffs)
            W = Wb.squeeze(-1).T
            W = W - Q_all @ (Q_all.T @ W)

            beta = W.norm(dim=0, keepdim=True)
            alphas[j] = alpha.squeeze(0)
            betas[j] = beta.squeeze(0)
            V_prev = V_cur
            V_cur = W / beta.clamp_min(1e-14)
            beta_prev = beta

        T_mat = torch.zeros((B, m, m), device=dev, dtype=torch.float64)
        idx = torch.arange(m, device=dev)
        T_mat[:, idx, idx] = alphas.T
        if m > 1:
            io = torch.arange(m - 1, device=dev)
            T_mat[:, io, io + 1] = betas[:-1].T
            T_mat[:, io + 1, io] = betas[:-1].T

        th_t, ev_t = torch.linalg.eigh(T_mat)
        theta_chunks.append(th_t)
        weight_chunks.append(ev_t[:, 0, :].square())

    theta = torch.cat(theta_chunks, dim=0)    # (K, m)
    weights = torch.cat(weight_chunks, dim=0)  # (K, m)
    per = spectral_thermo_per_mode(theta, temperature_K=temperature_K, reference_cm1=reference_cm1)

    stats: dict[str, tuple[float, float]] = {}
    for key in ("zpe_eV", "u_vib_eV", "s_qrrho_eV_K", "f_qrrho_eV", "cv_eV_K"):
        est_k = float(subspace_dim) * (weights * per[key]).sum(dim=1)
        base = 0.0 if exact_def is None else exact_def[key]
        mean = float(base + est_k.mean().item())
        sem = float(est_k.std(unbiased=True).item() / math.sqrt(n_probes)) if n_probes > 1 else 0.0
        stats[key] = (mean, sem)

    cv_scale = _EV_TO_J_MOL / max(total_mass, 1e-12)
    return SLQThermoResult(
        n_probes=n_probes,
        lanczos_steps=m,
        subspace_dim=subspace_dim,
        deflated_modes=n_deflated,
        temperature_K=float(temperature_K),
        reference_cm1=float(reference_cm1),
        total_mass_amu=total_mass,
        zpe_eV=stats["zpe_eV"][0],
        zpe_eV_sem=stats["zpe_eV"][1],
        u_vib_eV=stats["u_vib_eV"][0],
        u_vib_eV_sem=stats["u_vib_eV"][1],
        s_qrrho_eV_K=stats["s_qrrho_eV_K"][0],
        s_qrrho_eV_K_sem=stats["s_qrrho_eV_K"][1],
        f_qrrho_eV=stats["f_qrrho_eV"][0],
        f_qrrho_eV_sem=stats["f_qrrho_eV"][1],
        cv_eV_K=stats["cv_eV_K"][0],
        cv_eV_K_sem=stats["cv_eV_K"][1],
        cv_J_g_K=stats["cv_eV_K"][0] * cv_scale,
        cv_J_g_K_sem=stats["cv_eV_K"][1] * cv_scale,
    )

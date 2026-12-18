"""Pure-PyTorch batched GPU Hessian-preconditioned climbing string / NEB (double- and single-ended)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch

from .backend import Batch, PESBackend, _unpack_structure
from .geom import (
    bound_step,
    kabsch_align,
    mass_weighted_frequencies,
    min_interatomic_distances,
    project_and_lift,
    rigid_projector,
    trust_damping,
)
from .solvers import SaddleResult, SaddleSolver


@dataclass
class NEBResult:
    """Outcome of a double-ended or single-ended Hessian climbing-string TS search."""

    converged: bool
    numbers: torch.Tensor                  # (N,) int64
    ts_positions: torch.Tensor             # (N, 3) float64
    ts_energy_eV: float
    barrier_eV: float
    string_peak_barrier_eV: float
    lowest_freq_cm1: float
    second_freq_cm1: float
    n_neg_modes: int
    fmax: float
    status: str
    frequencies_cm1: list[float]
    imag_mode: torch.Tensor                # (N, 3) float64 unit vector
    path_positions: torch.Tensor           # (M + 2, N, 3) float64
    path_energies_eV: list[float]          # length M + 2
    string_steps: int = 0
    saddle_steps: int = 0
    ts_hessian: torch.Tensor | None = None
    parent_index: int = 0


def coordinate_direction(
    positions: torch.Tensor | Sequence[Sequence[float]],
    *,
    stretches: Sequence[tuple[int, int]] = (),
    contractions: Sequence[tuple[int, int]] = (),
) -> torch.Tensor:
    """Build a normalized Cartesian driving direction `(N, 3)` from bond stretches and contractions."""
    pos = torch.as_tensor(positions, dtype=torch.float64).reshape(-1, 3)
    vec = torch.zeros_like(pos)
    for i, j in stretches:
        delta = pos[j] - pos[i]
        u = delta / delta.norm().clamp_min(1e-12)
        vec[i] -= u
        vec[j] += u
    for i, j in contractions:
        delta = pos[j] - pos[i]
        u = delta / delta.norm().clamp_min(1e-12)
        vec[i] += u
        vec[j] -= u
    norm = float(vec.norm().item())
    if norm < 1e-12:
        raise ValueError("Driving direction has zero norm")
    return vec / norm


def _idpp_chain_forces(
    x_r: torch.Tensor,
    x_img: torch.Tensor,
    x_p: torch.Tensor,
    force: torch.Tensor,
    mask_k: torch.Tensor,
    k_spring: float,
) -> torch.Tensor:
    x_chain = torch.cat([x_r[:, None], x_img, x_p[:, None]], dim=1) * mask_k[:, :1]
    d_plus = x_chain[:, 2:] - x_chain[:, 1:-1]
    d_minus = x_chain[:, 1:-1] - x_chain[:, :-2]
    tau_raw = d_plus + d_minus
    tau = tau_raw / tau_raw.flatten(2).norm(dim=-1).clamp_min(1e-12)[..., None, None]
    f_perp = force - (force * tau).sum(dim=(-2, -1), keepdim=True) * tau
    len_plus = d_plus.flatten(2).norm(dim=-1)
    len_minus = d_minus.flatten(2).norm(dim=-1)
    return (f_perp + (k_spring * (len_plus - len_minus))[..., None, None] * tau) * mask_k


@torch.no_grad()
def idpp_interpolate(
    x_r: torch.Tensor,
    x_p: torch.Tensor,
    atom_mask: torch.Tensor,
    *,
    n_images: int = 5,
    steps: int = 80,
    max_atom_step: float = 0.12,
    min_target_dist: float = 0.65,
    k_spring: float = 0.1,
) -> torch.Tensor:
    """Pure-GPU batched Image-Dependent Pair Potential (IDPP, Smidstrup et al. 2014).

    Builds clash-free interior path images `(K, n_images, N_max, 3)` with zero PES calls.
    """
    k_paths, n_max, _ = x_r.shape
    device, dtype = x_r.device, x_r.dtype
    fracs = torch.linspace(0.0, 1.0, n_images + 2, dtype=dtype, device=device)[1:-1]
    mask_k = atom_mask[:, None, :, None]
    x = torch.lerp(x_r[:, None], x_p[:, None], fracs[None, :, None, None]) * mask_k

    d_r = torch.cdist(x_r, x_r)
    d_p = torch.cdist(x_p, x_p)
    d_target = torch.lerp(d_r[:, None], d_p[:, None], fracs[None, :, None, None]).clamp_min(min_target_dist)

    eye = torch.eye(n_max, dtype=torch.bool, device=device)
    pair_mask = (atom_mask[:, :, None] & atom_mask[:, None, :] & (~eye)[None])[:, None]
    weights = (1.0 / d_target.clamp_min(0.5).pow(4)) * pair_mask

    b = k_paths * n_images
    mask_f = atom_mask[:, None, :].expand(k_paths, n_images, n_max).reshape(b, n_max, 1)
    gen = torch.Generator(device="cpu").manual_seed(0)
    jitter = torch.randn((b, n_max, 3), generator=gen, dtype=dtype).to(device=device) * 1e-3
    xf = (x.reshape(b, n_max, 3) + jitter) * mask_f
    d_tgt_f = d_target.reshape(b, n_max, n_max)
    w_f = weights.reshape(b, n_max, n_max)

    vel = torch.zeros_like(xf)
    dt = torch.full((b, 1, 1), 0.08, dtype=dtype, device=device)
    alpha = torch.full((b, 1, 1), 0.15, dtype=dtype, device=device)
    n_pos = torch.zeros((b, 1, 1), dtype=torch.long, device=device)

    for _ in range(steps):
        diff = xf[:, :, None, :] - xf[:, None, :, :]
        dist = diff.norm(dim=-1).clamp_min(1e-6)
        coeff = (-2.0 * w_f * (dist - d_tgt_f) / dist)[..., None]
        force = (coeff * diff).sum(dim=2) * mask_f
        if k_spring:
            force = _idpp_chain_forces(
                x_r, xf.reshape_as(x), x_p, force.reshape_as(x), mask_k, k_spring
            ).reshape_as(xf)

        vf = (vel * force).sum(dim=(1, 2), keepdim=True)
        pos = vf > 0.0
        n_pos = torch.where(pos, n_pos + 1, torch.zeros_like(n_pos))
        grow = pos & (n_pos > 3)
        dt = torch.where(grow, (dt * 1.15).clamp_max(0.25), torch.where(pos, dt, (dt * 0.5).clamp_min(0.01)))
        alpha = torch.where(grow, alpha * 0.95, torch.where(pos, alpha, torch.full_like(alpha, 0.15)))
        f_norm = force.reshape(b, -1).norm(dim=-1).clamp_min(1e-12)[:, None, None]
        v_norm = vel.reshape(b, -1).norm(dim=-1)[:, None, None]
        v_mix = (1.0 - alpha) * vel + alpha * (v_norm / f_norm) * force
        vel = torch.where(pos, v_mix + dt * force, 0.5 * dt * force)
        dx = dt * vel
        max_dx = dx.norm(dim=-1).amax(dim=-1).clamp_min(1e-12)
        scale = (max_atom_step / max_dx).clamp_max(1.0)[:, None, None]
        xf = (xf + dx * scale) * mask_f

    return xf.reshape(k_paths, n_images, n_max, 3) * mask_k


def _improved_upwind_tangent(x_chain: torch.Tensor, e_chain: torch.Tensor, mask_k: torch.Tensor) -> torch.Tensor:
    """Henkelman-Jonsson (2000) improved upwind unit tangents `(K, M, N, 3)`."""
    k_paths, m_plus_2, _n_max, _ = x_chain.shape
    m_images = m_plus_2 - 2
    finite_chain = torch.isfinite(e_chain)
    e_safe = torch.where(finite_chain, e_chain, torch.zeros_like(e_chain))

    d_plus = x_chain[:, 2:] - x_chain[:, 1:-1]
    d_minus = x_chain[:, 1:-1] - x_chain[:, :-2]
    e_plus, e_curr, e_minus = e_safe[:, 2:], e_safe[:, 1:-1], e_safe[:, :-2]

    up_plus = (e_plus > e_curr) & (e_curr > e_minus)
    up_minus = (e_plus < e_curr) & (e_curr < e_minus)
    de_max = torch.maximum((e_plus - e_curr).abs(), (e_minus - e_curr).abs())
    de_min = torch.minimum((e_plus - e_curr).abs(), (e_minus - e_curr).abs())
    w_plus = torch.where(e_plus > e_minus, de_max, de_min)[..., None, None]
    w_minus = torch.where(e_plus > e_minus, de_min, de_max)[..., None, None]
    tau_raw = torch.where(
        up_plus[..., None, None],
        d_plus,
        torch.where(up_minus[..., None, None], d_minus, w_plus * d_plus + w_minus * d_minus),
    )

    f_plus, f_img, f_minus = finite_chain[:, 2:], finite_chain[:, 1:-1], finite_chain[:, :-2]
    len_plus = d_plus.reshape(k_paths, m_images, -1).norm(dim=-1)
    len_minus = d_minus.reshape(k_paths, m_images, -1).norm(dim=-1)
    longer = torch.where((len_plus >= len_minus)[..., None, None], d_plus, d_minus)
    geometric = torch.where(
        (f_plus & ~f_minus)[..., None, None],
        d_plus,
        torch.where((f_minus & ~f_plus)[..., None, None], d_minus, d_plus + d_minus),
    )
    geo_norm = geometric.reshape(k_paths, m_images, -1).norm(dim=-1)
    geometric = torch.where((geo_norm > 1e-12)[..., None, None], geometric, longer)

    tau_norm = tau_raw.reshape(k_paths, m_images, -1).norm(dim=-1)
    usable = f_plus & f_minus & f_img & (tau_norm > 1e-12)
    tau_raw = torch.where(usable[..., None, None], tau_raw, geometric) * mask_k
    norm = tau_raw.reshape(k_paths, m_images, -1).norm(dim=-1).clamp_min(1e-12)
    return tau_raw / norm[..., None, None]


def _redistribute_string(
    x_chain: torch.Tensor,
    mask_k: torch.Tensor,
    peak_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Redistribute interior images to equal Cartesian arc length, pinning `peak_idx` if given."""
    k_paths, n_nodes, n_max, _ = x_chain.shape
    m_images = n_nodes - 2
    device, dtype = x_chain.device, x_chain.dtype

    seg_lens = x_chain.diff(dim=1).flatten(2).norm(dim=2)
    arc = torch.nn.functional.pad(seg_lens.cumsum(dim=1), (1, 0))
    total = arc[:, -1:].clamp_min(1e-12)
    img_pos = torch.arange(1, m_images + 1, dtype=dtype, device=device)[None, :].expand(k_paths, m_images)

    if peak_idx is None:
        target = (img_pos / float(m_images + 1)) * total
    else:
        pin = (peak_idx + 1).to(dtype=dtype)[:, None]
        s_pin = arc.gather(1, (peak_idx + 1)[:, None])
        left = (img_pos / pin.clamp_min(1.0)) * s_pin
        right = s_pin + ((img_pos - pin) / (float(m_images + 1) - pin).clamp_min(1.0)) * (total - s_pin)
        target = torch.where(img_pos < pin, left, torch.where(img_pos > pin, right, s_pin))

    seg_idx = (torch.searchsorted(arc.contiguous(), target.contiguous(), right=True) - 1).clamp(0, n_nodes - 2)
    s0, s1 = arc.gather(1, seg_idx), arc.gather(1, seg_idx + 1)
    alpha = ((target - s0) / (s1 - s0).clamp_min(1e-12)).clamp(0.0, 1.0)
    idx_exp = seg_idx[:, :, None, None].expand(k_paths, m_images, n_max, 3)
    x_new = torch.lerp(x_chain.gather(1, idx_exp), x_chain.gather(1, idx_exp + 1), alpha[:, :, None, None])
    if peak_idx is not None:
        rows = torch.arange(k_paths, device=device)
        x_new[rows, peak_idx] = x_chain[rows, peak_idx + 1]
    return x_new * mask_k


def _hessian_perp_and_climb_step(
    x_flat: torch.Tensor,
    f_flat: torch.Tensor,
    h_flat: torch.Tensor,
    tau_flat: torch.Tensor,
    atom_mask: torch.Tensor,
    is_climbing: torch.Tensor,
    *,
    trust_perp: float = 0.20,
    damping_perp: float = 0.05,
    max_climb_step: float = 0.18,
    climb_damping: float = 0.05,
    max_atom_step: float = 0.20,
    min_interatomic_dist: float = 0.45,
) -> torch.Tensor:
    """One batched Hessian-preconditioned perpendicular Newton-Marquardt + 1D-RFO climbing step."""
    b, n_max, _ = x_flat.shape
    d = 3 * n_max
    device, dtype = x_flat.device, x_flat.dtype

    proj, valid_rigid, dof_mask = rigid_projector(x_flat, atom_mask, mass_weighted=False)
    n_rigid = valid_rigid.sum(dim=-1)
    f_vec = f_flat.reshape(b, d)
    t_vec = tau_flat.reshape(b, d)

    t_int = (proj @ t_vec.unsqueeze(-1)).squeeze(-1)
    t_norm = t_int.norm(dim=-1)
    has_tan = (t_norm > 1e-10) & (n_rigid > 1)
    t_unit = torch.where(has_tan[:, None], t_int / t_norm.clamp_min(1e-12)[:, None], 0.0)

    # Perpendicular projector P_perp = P_rigid - t t^T (rank 3N-7)
    p_perp = proj - has_tan.to(dtype=dtype)[:, None, None] * (t_unit[:, :, None] * t_unit[:, None, :])
    p_perp = 0.5 * (p_perp + p_perp.mT)
    n_perp = n_rigid - has_tan.long()
    valid_perp = torch.arange(d, device=device)[None, :] < n_perp[:, None]

    h_sym = 0.5 * (h_flat + h_flat.mT)
    h_sym = torch.where(h_sym.isfinite().all(dim=(1, 2))[:, None, None], h_sym, 0.0)
    curv, vectors = project_and_lift(h_sym, p_perp, mass_weighted=False)

    f_par = (f_vec * t_unit).sum(dim=-1)
    f_perp = f_vec - f_par[:, None] * t_unit
    coeffs = (vectors.mT @ f_perp.unsqueeze(-1)).squeeze(-1) * valid_perp
    lam_min = torch.where(valid_perp[:, 0], curv[:, 0], torch.zeros_like(curv[:, 0]))
    denom = (curv - lam_min.clamp_max(0.0)[:, None]).clamp_min(damping_perp)
    rad = x_flat.new_full((b,), trust_perp)
    d_high = coeffs.norm(dim=1) / rad.clamp_min(1e-12)
    damp = trust_damping(coeffs, denom, rad, torch.zeros_like(rad), d_high, iterations=12)
    dx_vec = (vectors @ (coeffs / (denom + damp[:, None])).unsqueeze(-1)).squeeze(-1) * dof_mask

    if bool(is_climbing.any()):
        g_par = -f_par
        k_par = (t_unit * (h_sym @ t_unit.unsqueeze(-1)).squeeze(-1)).sum(dim=-1)
        disc = torch.hypot(k_par, 2.0 * g_par)
        up_gap = torch.where(
            k_par > 0.0,
            (2.0 * g_par.square()) / (disc + k_par).clamp_min(1e-30),
            0.5 * (disc - k_par),
        )
        s_par = (g_par / (up_gap + climb_damping).clamp_min(1e-12)).clamp(-max_climb_step, max_climb_step)
        dx_vec = dx_vec + ((is_climbing & has_tan).to(dtype=dtype) * s_par)[:, None] * t_unit * dof_mask

    return bound_step(
        dx_vec, x_flat, atom_mask, x_flat.new_full((b,), max_atom_step),
        per_atom=True, min_interatomic_dist=min_interatomic_dist,
    )


def _resample_polyline(nodes: list[torch.Tensor], n_interior: int, atom_mask: torch.Tensor) -> torch.Tensor:
    """Resample polyline `[x_0, ..., x_L]` of `(N_max, 3)` tensors to `n_interior` equal-arc nodes."""
    chain = torch.stack(nodes, dim=0)
    seg_lens = chain.diff(dim=0).flatten(1).norm(dim=1)
    arc = torch.nn.functional.pad(seg_lens.cumsum(dim=0), (1, 0))
    total = float(arc[-1].item())
    fracs = torch.linspace(0.0, 1.0, n_interior + 2, device=chain.device, dtype=chain.dtype)[1:-1]
    if total < 1e-12:
        return torch.lerp(chain[0][None], chain[-1][None], fracs[:, None, None]) * atom_mask[None, :, None]
    targets = fracs * total
    idx = (torch.searchsorted(arc, targets, right=True) - 1).clamp(0, len(nodes) - 2)
    s0, s1 = arc[idx], arc[idx + 1]
    w = ((targets - s0) / (s1 - s0).clamp_min(1e-12)).clamp(0.0, 1.0)
    return torch.lerp(chain[idx], chain[idx + 1], w[:, None, None]) * atom_mask[None, :, None]


@torch.no_grad()
def _run_hessian_string(
    backend: PESBackend,
    batch: Batch,
    x_r: torch.Tensor,
    x_img: torch.Tensor,
    x_p: torch.Tensor,
    e_r: torch.Tensor,
    e_p: torch.Tensor,
    *,
    string_steps: int = 12,
    climb_start: int = 1,
    early_handoff_fmax: float = 0.15,
    trust_perp: float = 0.20,
    damping_perp: float = 0.05,
    max_climb_step: float = 0.18,
    climb_damping: float = 0.05,
    max_atom_step: float = 0.20,
    min_interatomic_dist: float = 0.45,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run batched 2nd-order Hessian-preconditioned climbing string on `(K, M, N_max, 3)`."""
    k_paths, n_images, n_max, _ = x_img.shape
    device, dtype = x_img.device, x_img.dtype
    rows = torch.arange(k_paths, device=device)
    image_batch = batch.select(rows.repeat_interleave(n_images))
    all_images = torch.arange(k_paths * n_images, device=device).reshape(k_paths, n_images)
    mask_k = batch.atom_mask[:, None, :, None]

    active = torch.ones(k_paths, dtype=torch.bool, device=device)
    steps_used = torch.zeros(k_paths, dtype=torch.long, device=device)
    peak_x = x_img[:, n_images // 2].clone()
    peak_tan = (x_p - x_r).clone()
    peak_e = e_r.clone()
    last_e = e_r.new_full((k_paths, n_images), float("nan"))
    last_ci = torch.full((k_paths,), n_images // 2, dtype=torch.long, device=device)

    for step in range(max(0, string_steps) + 1):
        act_paths = rows[active]
        if len(act_paths) == 0:
            break
        n_act = len(act_paths)
        act_rows = torch.arange(n_act, device=device)
        img_indices = all_images[act_paths].flatten()
        local_batch = image_batch if n_act == k_paths else image_batch.select(img_indices)

        xyz_flat = x_img[act_paths].reshape(n_act * n_images, n_max, 3)
        use_fused = bool(getattr(backend, "supports_fused_efh", False)) and step < string_steps
        if use_fused:
            e_flat, f_flat, h_all = backend.evaluate_energy_forces_and_hessians(local_batch, xyz_flat)
        else:
            e_flat, f_flat = backend.evaluate_energy_forces(local_batch, xyz_flat)
            h_all = None
        e_act = e_flat.reshape(n_act, n_images)
        f_act = f_flat.reshape(n_act, n_images, n_max, 3) * mask_k[act_paths]
        finite = e_act.isfinite() & f_act.flatten(2).isfinite().all(dim=2)
        f_act = torch.where(finite[..., None, None], f_act, 0.0)

        x_chain = torch.cat([x_r[act_paths, None], x_img[act_paths], x_p[act_paths, None]], dim=1)
        fracs = torch.arange(1, n_images + 1, device=device, dtype=dtype) / float(n_images + 1)
        e_est = torch.lerp(e_r[act_paths, None], e_p[act_paths, None], fracs[None, :])
        e_chain = torch.cat([e_r[act_paths, None], torch.where(finite, e_act, e_est), e_p[act_paths, None]], dim=1)
        tau_act = _improved_upwind_tangent(x_chain, e_chain, mask_k[act_paths])

        has_peak = finite.any(dim=1)
        ci_idx = torch.where(has_peak, e_act.masked_fill(~finite, -torch.inf).argmax(dim=1), n_images // 2)
        ci_fmax = f_act[act_rows, ci_idx].norm(dim=-1).amax(dim=-1)

        peak_x[act_paths] = x_img[act_paths][act_rows, ci_idx]
        peak_tan[act_paths] = tau_act[act_rows, ci_idx]
        peak_e[act_paths] = e_act[act_rows, ci_idx]
        last_e[act_paths] = e_act
        last_ci[act_paths] = ci_idx
        active[act_paths] &= has_peak

        if step >= string_steps:
            break

        if step >= climb_start + 1:
            ready = has_peak & ci_fmax.isfinite() & (ci_fmax <= early_handoff_fmax)
            if bool(ready.any()):
                active[act_paths[ready]] = False
                keep = ~ready & has_peak
                if not bool(keep.any()):
                    break
                act_paths = act_paths[keep]
                n_act = len(act_paths)
                act_rows = torch.arange(n_act, device=device)
                local_batch = image_batch.select(all_images[act_paths].flatten())
                xyz_flat = x_img[act_paths].reshape(n_act * n_images, n_max, 3)
                f_act, tau_act = f_act[keep], tau_act[keep]
                ci_idx, has_peak = ci_idx[keep], has_peak[keep]
                if h_all is not None:
                    h_all = h_all.reshape(len(keep), n_images, 3 * n_max, 3 * n_max)[keep].reshape(
                        n_act * n_images, 3 * n_max, 3 * n_max
                    )

        is_climbing = torch.zeros((n_act, n_images), dtype=torch.bool, device=device)
        if step >= climb_start:
            is_climbing[act_rows, ci_idx] = has_peak

        h_flat = h_all if h_all is not None else backend.evaluate_hessians(local_batch, xyz_flat)
        dx_3d = _hessian_perp_and_climb_step(
            xyz_flat,
            f_act.reshape(n_act * n_images, n_max, 3),
            h_flat,
            tau_act.reshape(n_act * n_images, n_max, 3),
            local_batch.atom_mask,
            is_climbing.reshape(-1),
            trust_perp=trust_perp,
            damping_perp=damping_perp,
            max_climb_step=max_climb_step,
            climb_damping=climb_damping,
            max_atom_step=max_atom_step,
            min_interatomic_dist=min_interatomic_dist,
        )
        updated = (x_img[act_paths] + dx_3d.reshape(n_act, n_images, n_max, 3)) * mask_k[act_paths]
        extended = torch.cat([x_r[act_paths, None], updated, x_p[act_paths, None]], dim=1)
        redist = _redistribute_string(extended, mask_k[act_paths], ci_idx if step >= climb_start else None)
        safe = min_interatomic_distances(redist.reshape(n_act * n_images, n_max, 3), local_batch.atom_mask) >= min_interatomic_dist
        x_img[act_paths] = torch.where(safe.reshape(n_act, n_images, 1, 1), redist, updated)
        steps_used[act_paths] += 1

    return x_img, peak_x, peak_tan, peak_e, last_e, last_ci, steps_used


@torch.no_grad()
def _polish_and_package(
    backend: PESBackend,
    batch: Batch,
    x_r: torch.Tensor,
    x_img: torch.Tensor,
    x_p: torch.Tensor,
    e_r: torch.Tensor,
    e_p: torch.Tensor,
    peak_x: torch.Tensor,
    peak_tan: torch.Tensor,
    peak_e: torch.Tensor,
    last_e: torch.Tensor,
    last_ci: torch.Tensor,
    string_steps_used: torch.Tensor,
    *,
    polish: bool,
    saddle_fmax: float,
    saddle_steps: int,
    imag_freq_thresh_cm1: float,
    retain_hessians: bool,
    retry_adjacent: bool,
    parent_indices: list[int] | None = None,
) -> list[NEBResult]:
    k_paths, n_images, _n_max, _ = x_img.shape
    device = x_img.device
    rows = torch.arange(k_paths, device=device)
    mask_k = batch.atom_mask[:, None, :, None]

    if polish:
        solver = SaddleSolver(fmax=saddle_fmax, max_steps=saddle_steps, imag_freq_thresh_cm1=imag_freq_thresh_cm1)
        sad = solver.run(backend, batch, peak_x, peak_tan, reference_energies=e_r)
        valid_ts = sad.converged & (sad.lowest_freq_cm1 < imag_freq_thresh_cm1)

        failed = (~valid_ts).nonzero(as_tuple=True)[0]
        if retry_adjacent and n_images >= 3 and len(failed) > 0:
            e_alt, ci_alt = last_e[failed], last_ci[failed]
            cands = e_alt.isfinite() & (torch.arange(n_images, device=device)[None, :] != ci_alt[:, None])
            adj = torch.where(ci_alt > 0, ci_alt - 1, ci_alt + 1)
            alt_idx = torch.where(cands.any(dim=1), e_alt.masked_fill(~cands, -torch.inf).argmax(dim=1), adj)
            x_chain = torch.cat([x_r[failed, None], x_img[failed], x_p[failed, None]], dim=1)
            e_chain = torch.cat([e_r[failed, None], e_alt, e_p[failed, None]], dim=1)
            alt_tan = _improved_upwind_tangent(x_chain, e_chain, mask_k[failed])
            f_rows = torch.arange(len(failed), device=device)
            retry = solver.run(
                backend,
                batch.select(failed),
                x_img[failed, alt_idx],
                alt_tan[f_rows, alt_idx],
                reference_energies=e_r[failed],
            )
            recovered = retry.converged & (retry.lowest_freq_cm1 < imag_freq_thresh_cm1)
            if bool(recovered.any()):
                replace = failed[recovered]
                rec_rows = recovered.nonzero(as_tuple=True)[0]
                valid_ts[replace] = True
                sad.iterations[failed] += retry.iterations
                for name in ("positions", "energies", "forces", "hessians", "fmax", "lowest_freq_cm1", "second_freq_cm1", "n_neg_modes", "converged"):
                    getattr(sad, name)[replace] = getattr(retry, name)[rec_rows]
                for dst, src in zip(replace.tolist(), rec_rows.tolist(), strict=True):
                    sad.statuses[dst] = retry.statuses[src]
                    sad.geometries[dst] = retry.geometries[src]
    else:
        e_out, f_out, h_out = backend.evaluate_energy_forces_and_hessians(batch, peak_x)
        freq_p, _, val_p, _ = mass_weighted_frequencies(peak_x, batch.atom_mask, batch.masses, h_out)
        fm = freq_p.masked_fill(~val_p, float("inf"))
        n_neg_p = ((freq_p < imag_freq_thresh_cm1) & val_p).sum(dim=1)
        fmax_p = f_out.norm(dim=-1).amax(dim=1)
        conv_p = (fmax_p <= saddle_fmax) & (n_neg_p == 1) & e_out.isfinite()
        sad = SaddleResult(
            geometries=batch.unpad(peak_x),
            positions=peak_x,
            energies=e_out,
            forces=f_out,
            hessians=h_out,
            modes=peak_tan.flatten(1),
            fmax=fmax_p,
            lowest_freq_cm1=fm[:, 0],
            second_freq_cm1=fm[:, 1] if fm.shape[1] > 1 else torch.full_like(fm[:, 0], float("inf")),
            n_neg_modes=n_neg_p,
            converged=conv_p,
            statuses=["converged_ts" if c else "string_only" for c in conv_p.tolist()],
            iterations=torch.zeros_like(rows),
        )
        valid_ts = conv_p

    freqs, _, valid_mw, cart_modes = mass_weighted_frequencies(sad.positions, batch.atom_mask, batch.masses, sad.hessians)
    imag_mode = cart_modes[:, :, 0].reshape_as(sad.positions) * batch.atom_mask[..., None]
    imag_mode = imag_mode / imag_mode.flatten(1).norm(dim=-1).clamp_min(1e-12)[:, None, None]

    freqs_list = freqs.detach().cpu().tolist()
    valid_mw_list = valid_mw.detach().cpu().tolist()
    e_r_list = e_r.detach().cpu().tolist()
    e_p_list = e_p.detach().cpu().tolist()
    peak_e_list = peak_e.detach().cpu().tolist()
    last_e_list = last_e.detach().cpu().tolist()
    sad_e_list = sad.energies.detach().cpu().tolist()
    low_f_list = sad.lowest_freq_cm1.detach().cpu().tolist()
    sec_f_list = sad.second_freq_cm1.detach().cpu().tolist()
    n_neg_list = sad.n_neg_modes.detach().cpu().tolist()
    fmax_list = sad.fmax.detach().cpu().tolist()
    str_steps_list = string_steps_used.detach().cpu().tolist()
    sad_steps_list = sad.iterations.detach().cpu().tolist()
    valid_list = valid_ts.tolist()

    results: list[NEBResult] = []
    for k in range(k_paths):
        n = int(batch.sizes[k].item())
        er_k = float(e_r_list[k])
        str_peak = float(peak_e_list[k] - er_k) if math.isfinite(peak_e_list[k]) else float("nan")
        conv = bool(valid_list[k])
        ts_e = float(sad_e_list[k]) if conv and math.isfinite(sad_e_list[k]) else float(peak_e_list[k])
        barrier = float(ts_e - er_k) if math.isfinite(ts_e) else str_peak
        pos_freqs = [
            round(float(w), 1)
            for w, ok in zip(freqs_list[k], valid_mw_list[k], strict=True)
            if ok and math.isfinite(w) and w > 15.0
        ]
        full_path = torch.cat([x_r[k, None, :n], x_img[k, :, :n], x_p[k, None, :n]], dim=0).detach().clone()
        path_es = [er_k, *[float(v) for v in last_e_list[k]], float(e_p_list[k])]
        results.append(
            NEBResult(
                converged=conv,
                numbers=batch.numbers[k, :n].detach().clone(),
                ts_positions=sad.geometries[k],
                ts_energy_eV=ts_e,
                barrier_eV=barrier,
                string_peak_barrier_eV=str_peak,
                lowest_freq_cm1=float(low_f_list[k]),
                second_freq_cm1=float(sec_f_list[k]),
                n_neg_modes=int(n_neg_list[k]),
                fmax=float(fmax_list[k]),
                status=sad.statuses[k],
                frequencies_cm1=pos_freqs,
                imag_mode=imag_mode[k, :n].detach().clone(),
                path_positions=full_path,
                path_energies_eV=path_es,
                string_steps=int(str_steps_list[k]),
                saddle_steps=int(sad_steps_list[k]),
                ts_hessian=sad.hessians[k, : 3 * n, : 3 * n].detach().clone() if retain_hessians else None,
                parent_index=parent_indices[k] if parent_indices is not None else k,
            )
        )
    return results


def neb_search(
    backend: PESBackend,
    pairs: Sequence[tuple[Any, Any]],
    *,
    endpoint_energies: Sequence[tuple[float, float]] | None = None,
    n_images: int = 5,
    string_steps: int = 12,
    init_method: str = "idpp",
    idpp_steps: int = 80,
    climb_start: int = 1,
    early_handoff_fmax: float = 0.15,
    polish: bool = True,
    saddle_fmax: float = 0.05,
    saddle_steps: int = 32,
    imag_freq_thresh_cm1: float = -25.0,
    retain_hessians: bool = False,
    retry_adjacent: bool = True,
    default_charge: int = 0,
    default_spin: int = 1,
) -> list[NEBResult]:
    """Double-ended batched GPU Hessian-preconditioned climbing string + P-RFO polish."""
    if not pairs:
        return []
    if init_method not in {"idpp", "linear"}:
        raise ValueError(f"Unknown init_method: {init_method!r}")

    reactants, aligned_products = [], []
    for r_item, p_item in pairs:
        z_r, pos_r, q, s = _unpack_structure(r_item, default_charge, default_spin)
        z_p, pos_p, _, _ = _unpack_structure(p_item, default_charge, default_spin)
        if not torch.equal(z_r, z_p):
            raise ValueError("Reactant and product must have identical atom-mapped atomic numbers")
        reactants.append((z_r, pos_r, q, s))
        aligned_products.append((z_r, kabsch_align(pos_p, pos_r), q, s))

    batch, x_r = Batch.from_structures(reactants, device=backend.device)
    _, x_p = Batch.from_structures(aligned_products, device=backend.device)

    if endpoint_energies is None:
        both_batch, both_x = Batch.from_structures([*reactants, *aligned_products], device=backend.device)
        both_e, _ = backend.evaluate_energy_forces(both_batch, both_x)
        e_r, e_p = both_e[: len(pairs)], both_e[len(pairs) :]
    else:
        e_r = x_r.new_tensor([float(a) for a, _ in endpoint_energies])
        e_p = x_r.new_tensor([float(b) for _, b in endpoint_energies])

    if init_method == "idpp":
        x_img = idpp_interpolate(x_r, x_p, batch.atom_mask, n_images=n_images, steps=idpp_steps)
    else:
        fracs = torch.linspace(0.0, 1.0, n_images + 2, device=x_r.device, dtype=x_r.dtype)[1:-1]
        x_img = torch.lerp(x_r[:, None], x_p[:, None], fracs[None, :, None, None]) * batch.atom_mask[:, None, :, None]

    x_img, peak_x, peak_tan, peak_e, last_e, last_ci, str_steps = _run_hessian_string(
        backend,
        batch,
        x_r,
        x_img,
        x_p,
        e_r,
        e_p,
        string_steps=string_steps,
        climb_start=climb_start,
        early_handoff_fmax=early_handoff_fmax,
    )
    return _polish_and_package(
        backend,
        batch,
        x_r,
        x_img,
        x_p,
        e_r,
        e_p,
        peak_x,
        peak_tan,
        peak_e,
        last_e,
        last_ci,
        str_steps,
        polish=polish,
        saddle_fmax=saddle_fmax,
        saddle_steps=saddle_steps,
        imag_freq_thresh_cm1=imag_freq_thresh_cm1,
        retain_hessians=retain_hessians,
        retry_adjacent=retry_adjacent,
    )


@torch.no_grad()
def single_ended_neb(
    backend: PESBackend,
    reactants: Sequence[Any],
    *,
    directions: Sequence[torch.Tensor | Sequence[Sequence[float]]] | None = None,
    n_modes: int = 2,
    both_signs: bool = True,
    n_images: int = 5,
    grow_step_A: float = 0.35,
    max_grow_steps: int = 10,
    grow_perp_steps: int = 2,
    string_steps: int = 10,
    climb_start: int = 1,
    early_handoff_fmax: float = 0.15,
    polish: bool = True,
    saddle_fmax: float = 0.05,
    saddle_steps: int = 32,
    imag_freq_thresh_cm1: float = -25.0,
    min_interatomic_dist: float = 0.45,
    retain_hessians: bool = False,
    retry_adjacent: bool = True,
    default_charge: int = 0,
    default_spin: int = 1,
) -> list[NEBResult]:
    """Single-ended batched GPU Hessian growing & climbing elastic band (improvement over bare P-RFO).

    1. Grows a valley-following chain outward from each reactant along `directions` (or
       automatically along `+/-` of the `n_modes` softest internal HIP eigenvectors) using
       Hessian-preconditioned perpendicular relaxation until crossing an energy ridge.
    2. Resamples the grown chain to `n_images` interior images and runs the batched
       Hessian-preconditioned climbing string.
    3. Polishes the climbing image with Restricted P-RFO to an exact index-1 TS.
    """
    if not reactants:
        return []
    parsed = [_unpack_structure(s, default_charge, default_spin) for s in reactants]

    expanded: list[tuple[torch.Tensor, torch.Tensor, int, int]] = []
    expanded_dirs: list[torch.Tensor] = []
    parent_indices: list[int] = []

    if directions is not None:
        if len(directions) != len(parsed):
            raise ValueError("directions must match the number of reactants")
        for i, ((z, pos, q, s), d_raw) in enumerate(zip(parsed, directions, strict=True)):
            d_t = torch.as_tensor(d_raw, dtype=torch.float64).reshape(len(z), 3)
            norm = float(d_t.norm().item())
            if norm < 1e-12:
                raise ValueError(f"Direction {i} has zero norm")
            expanded.append((z, pos, q, s))
            expanded_dirs.append(d_t / norm)
            parent_indices.append(i)
    else:
        base_batch, base_x = Batch.from_structures(parsed, device=backend.device)
        base_h = backend.evaluate_hessians(base_batch, base_x)
        proj, valid, _ = rigid_projector(base_x, base_batch.atom_mask, mass_weighted=False)
        _, evecs = project_and_lift(base_h, proj, mass_weighted=False)
        signs = (1.0, -1.0) if both_signs else (1.0,)
        for i, (z, pos, q, s) in enumerate(parsed):
            n = len(z)
            n_int = int(valid[i].sum().item())
            for m in range(min(n_modes, n_int)):
                vec = evecs[i, : 3 * n, m].reshape(n, 3).cpu()
                norm = float(vec.norm().item())
                if norm < 1e-12:
                    continue
                unit = vec / norm
                for sgn in signs:
                    expanded.append((z, pos, q, s))
                    expanded_dirs.append(sgn * unit)
                    parent_indices.append(i)

    if not expanded:
        return []

    batch, x_r = Batch.from_structures(expanded, device=backend.device)
    k_paths = batch.batch_size
    device = x_r.device
    rows = torch.arange(k_paths, device=device)

    tan = torch.zeros_like(x_r)
    for i, d_t in enumerate(expanded_dirs):
        tan[i, : len(d_t)] = d_t.to(device=device, dtype=x_r.dtype)
    proj0, _, _ = rigid_projector(x_r, batch.atom_mask, mass_weighted=False)
    tan_flat = (proj0 @ tan.flatten(1)[..., None]).squeeze(-1)
    tan = (tan_flat / tan_flat.norm(dim=1, keepdim=True).clamp_min(1e-12)).reshape_as(x_r) * batch.atom_mask[..., None]

    e_r, _ = backend.evaluate_energy_forces(batch, x_r)
    cur_x, cur_e, peak_grow_e = x_r.clone(), e_r.clone(), e_r.clone()
    path_history: list[list[torch.Tensor]] = [[x_r[k].clone()] for k in range(k_paths)]
    growing = e_r.isfinite().clone()
    no_climb = torch.zeros(k_paths, dtype=torch.bool, device=device)

    for gstep in range(max_grow_steps):
        act = rows[growing]
        if len(act) == 0:
            break
        local_batch = batch if len(act) == k_paths else batch.select(act)
        prev_x, prev_tan = cur_x[act], tan[act]

        step_vec = bound_step(
            prev_tan * grow_step_A,
            prev_x,
            local_batch.atom_mask,
            x_r.new_full((len(act),), grow_step_A),
            per_atom=False,
            min_interatomic_dist=min_interatomic_dist,
        )
        front = prev_x + step_vec

        for _ in range(max(0, grow_perp_steps)):
            _, f_front, h_front = backend.evaluate_energy_forces_and_hessians(local_batch, front)
            f_front = f_front * local_batch.atom_mask[..., None]
            dx_perp = _hessian_perp_and_climb_step(
                front,
                f_front,
                h_front,
                prev_tan,
                local_batch.atom_mask,
                no_climb[: len(act)],
                trust_perp=0.18,
                damping_perp=0.05,
                max_atom_step=0.18,
                min_interatomic_dist=min_interatomic_dist,
            )
            front = (front + dx_perp) * local_batch.atom_mask[..., None]

        e_front, f_front = backend.evaluate_energy_forces(local_batch, front)
        f_front = f_front * local_batch.atom_mask[..., None]
        finite = e_front.isfinite() & f_front.flatten(1).isfinite().all(dim=1)

        chord = (front - prev_x).flatten(1)
        p_cur, _, _ = rigid_projector(front, local_batch.atom_mask, mass_weighted=False)
        chord_int = (p_cur @ chord[..., None]).squeeze(-1)
        chord_norm = chord_int.norm(dim=1, keepdim=True)
        chord_unit = chord_int / chord_norm.clamp_min(1e-12)
        prev_flat = prev_tan.flatten(1)
        aligned = (chord_unit * prev_flat).sum(dim=1) > 0.25
        new_tan = torch.where(
            (aligned & (chord_norm[:, 0] > 1e-4) & finite)[:, None], chord_unit, prev_flat
        ).reshape_as(front)

        cur_x[act] = torch.where(finite[:, None, None], front, prev_x)
        cur_e[act] = torch.where(finite, e_front, cur_e[act])
        tan[act] = new_tan
        for j, k in enumerate(act.tolist()):
            if bool(finite[j]):
                path_history[k].append(cur_x[k].clone())

        climbed = (peak_grow_e[act] > e_r[act] + 0.02) | (e_front > e_r[act] + 0.02)
        peak_grow_e[act] = torch.maximum(peak_grow_e[act], torch.where(finite, e_front, peak_grow_e[act]))
        f_along = (f_front.flatten(1) * new_tan.flatten(1)).sum(dim=1)
        dropped = climbed & finite & ((e_front < peak_grow_e[act] - 0.01) | ((gstep >= 1) & (f_along > 0.05)))
        growing[act] &= finite & ~dropped

    x_p, e_p = cur_x.clone(), cur_e.clone()
    x_img = x_r.new_zeros((k_paths, n_images, batch.max_atoms, 3))
    for k in range(k_paths):
        nodes = path_history[k]
        if len(nodes) < 2:
            x_p[k] = x_r[k] + grow_step_A * tan[k]
            nodes = [x_r[k], x_p[k]]
        x_img[k] = _resample_polyline(nodes, n_images, batch.atom_mask[k])

    x_img, peak_x, peak_tan, peak_e, last_e, last_ci, str_steps = _run_hessian_string(
        backend,
        batch,
        x_r,
        x_img,
        x_p,
        e_r,
        e_p,
        string_steps=string_steps,
        climb_start=climb_start,
        early_handoff_fmax=early_handoff_fmax,
    )
    return _polish_and_package(
        backend,
        batch,
        x_r,
        x_img,
        x_p,
        e_r,
        e_p,
        peak_x,
        peak_tan,
        peak_e,
        last_e,
        last_ci,
        str_steps,
        polish=polish,
        saddle_fmax=saddle_fmax,
        saddle_steps=saddle_steps,
        imag_freq_thresh_cm1=imag_freq_thresh_cm1,
        retain_hessians=retain_hessians,
        retry_adjacent=retry_adjacent,
        parent_indices=parent_indices,
    )

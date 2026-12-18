"""Batched GPU Hessian geometry optimization (Newton-Marquardt) and Restricted P-RFO saddle search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

from .backend import Batch, PESBackend
from .geom import (
    bound_step,
    mass_weighted_frequencies,
    project_and_lift,
    rigid_basis,
    trust_damping,
)


def _project_vec(vec: torch.Tensor, basis_u: torch.Tensor, dof_mask: torch.Tensor) -> torch.Tensor:
    """Apply Eckart projector `(D - U U^T) v` in O(6 * d) without materializing a d x d matrix."""
    vm = vec * dof_mask
    return vm - (basis_u @ (basis_u.mT @ vm.unsqueeze(-1))).squeeze(-1)


@dataclass
class MinimizeResult:
    """Outcome of a batched GPU Hessian geometry minimization."""

    geometries: list[torch.Tensor]  # list of (N_i, 3) tensors
    positions: torch.Tensor         # (B, N_max, 3) padded
    energies: torch.Tensor          # (B,)
    forces: torch.Tensor            # (B, N_max, 3)
    fmax: torch.Tensor              # (B,)
    converged: torch.Tensor         # (B,) bool
    steps: torch.Tensor             # (B,) int64


@dataclass
class SaddleResult:
    """Outcome of a batched GPU Restricted P-RFO transition-state search."""

    geometries: list[torch.Tensor]  # list of (N_i, 3) tensors
    positions: torch.Tensor         # (B, N_max, 3) padded
    energies: torch.Tensor          # (B,)
    forces: torch.Tensor            # (B, N_max, 3)
    hessians: torch.Tensor          # (B, 3N_max, 3N_max)
    modes: torch.Tensor             # (B, 3N_max) tracked Cartesian mode
    fmax: torch.Tensor              # (B,)
    lowest_freq_cm1: torch.Tensor   # (B,)
    second_freq_cm1: torch.Tensor   # (B,)
    n_neg_modes: torch.Tensor       # (B,) int64
    converged: torch.Tensor         # (B,) bool (stationary + index-1)
    statuses: list[str]
    iterations: torch.Tensor        # (B,) int64


def _compact_active(
    batch: Batch,
    active: torch.Tensor,
    indices: torch.Tensor,
    local: Batch | None,
) -> tuple[torch.Tensor, Batch | None]:
    host_idx = active.cpu().nonzero(as_tuple=True)[0]
    if len(host_idx) == len(indices):
        return indices, local
    new_idx = host_idx.to(batch.device)
    if len(new_idx) == 0:
        return new_idx, None
    return new_idx, batch.select(new_idx, host_indices=host_idx.tolist())


def _eval_ef(
    backend: PESBackend,
    batch: Batch,
    xyz: torch.Tensor,
    indices: torch.Tensor,
    external_force_fn: Callable | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    e, f = backend.evaluate_energy_forces(batch, xyz)
    if external_force_fn is not None:
        be, bf = external_force_fn(xyz, indices)
        e, f = e + be, f + bf
    return e, f * batch.atom_mask[..., None]


def _eval_efh(
    backend: PESBackend,
    batch: Batch,
    xyz: torch.Tensor,
    indices: torch.Tensor,
    external_force_fn: Callable | None = None,
    external_hessian_fn: Callable | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    e, f, h = backend.evaluate_energy_forces_and_hessians(batch, xyz)
    if external_force_fn is not None:
        be, bf = external_force_fn(xyz, indices)
        e, f = e + be, f + bf
    if external_hessian_fn is not None:
        h = h + external_hessian_fn(xyz, indices)
    return e, f * batch.atom_mask[..., None], h


@torch.no_grad()
def batched_minimize(
    backend: PESBackend,
    batch: Batch,
    positions: torch.Tensor,
    *,
    fmax: float | torch.Tensor = 0.035,
    max_steps: int = 80,
    max_step: float = 0.20,
    monotonic: bool = False,
    check_stride: int = 3,
    min_interatomic_dist: float = 0.45,
    external_force_fn: Callable | None = None,
    external_hessian_fn: Callable | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Minimize independent molecules on GPU using Eckart-projected shifted Newton-Marquardt.

    Evaluates exact HIP Hessians on accepted steps (using single-backbone fused E/F+H when
    supported by the backend), adapts per-molecule trust radii, and optionally enforces
    monotonic energy decrease with negative-curvature escape.
    Returns (positions, energies, forces, converged, steps).
    """
    if check_stride < 1:
        raise ValueError("check_stride must be at least 1")
    x = positions.detach().to(device=backend.device, dtype=torch.float64).clone()
    rows = torch.arange(len(x), device=x.device)
    use_fused = bool(getattr(backend, "supports_fused_efh", False))
    if use_fused:
        e, force, hessian = _eval_efh(backend, batch, x, rows, external_force_fn, external_hessian_fn)
        need_hess = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    else:
        e, force = _eval_ef(backend, batch, x, rows, external_force_fn)
        hessian = x.new_zeros((len(x), 3 * batch.max_atoms, 3 * batch.max_atoms))
        need_hess = torch.ones(len(x), dtype=torch.bool, device=x.device)
    fmax_t = fmax.to(x) if torch.is_tensor(fmax) else x.new_full((len(x),), float(fmax))
    radius = x.new_full((len(x),), float(max_step))
    steps = torch.zeros_like(rows)

    done = (
        (force.norm(dim=-1).amax(dim=-1) <= fmax_t) & e.isfinite()
        if not monotonic
        else torch.zeros_like(rows, dtype=torch.bool)
    )
    active = ~done & e.isfinite() & force.isfinite().all(dim=(1, 2))
    indices, local = rows, batch

    for step in range(max_steps + 1):
        if step == max_steps and not monotonic:
            break
        if step % check_stride == 0 or step >= max_steps - 1:
            indices, local = _compact_active(batch, active, indices, local)
            if not len(indices):
                break
        assert local is not None
        xyz, f = x[indices], force[indices]

        want_h = active[indices] & need_hess[indices]
        if bool(want_h.any()):
            h_rows = want_h.nonzero(as_tuple=True)[0]
            h_batch = local if len(h_rows) == len(indices) else local.select(h_rows)
            h_new = backend.evaluate_hessians(h_batch, xyz[h_rows])
            if external_hessian_fn is not None:
                h_new = h_new + external_hessian_fn(xyz[h_rows], indices[h_rows])
            hessian[indices[h_rows]] = h_new
            need_hess[indices[h_rows]] = False

        h = hessian[indices]
        finite_h = h.isfinite().all(dim=(1, 2))
        h = torch.where(finite_h[:, None, None], h, 0.0)
        basis_u, valid, dof_mask = rigid_basis(xyz, local.atom_mask)
        values, vectors = project_and_lift(h, basis_u=basis_u, dof_mask=dof_mask)
        gradient = -(vectors.mT @ f.flatten(1)[..., None]).squeeze(-1) * valid
        move = active[indices] & finite_h

        converged = f.norm(dim=-1).amax(dim=1) <= fmax_t[indices]
        local_radius = radius[indices]
        escape = None
        if monotonic:
            converged = converged & (values[:, 0] >= -5e-3)
            curv = (values - values[:, :1].clamp_max(0.0)).clamp_min(0.05)
            hard_case = (values[:, 0] < -5e-3) & (gradient[:, 0].abs() < 1e-4)
            escape = torch.where(hard_case, (0.5 * local_radius).clamp_max(0.05), 0.0)
            local_radius = (local_radius.square() - escape.square()).clamp_min(1e-16).sqrt()
        else:
            curv = values.abs().clamp_min(0.05)

        newly_done = move & converged
        done[indices] |= newly_done
        move = move & ~newly_done & (radius[indices] > 1e-5)
        active[indices] = move
        if step == max_steps:
            break

        high = (gradient.norm(dim=1) / local_radius.clamp_min(1e-8)).clamp_min(1.0)
        damp = trust_damping(gradient, curv, local_radius, torch.zeros_like(local_radius), high, iterations=12)
        coeffs = -gradient / (curv + damp[:, None])
        if escape is not None:
            coeffs[:, 0] = coeffs[:, 0] + torch.where(gradient[:, 0] > 0.0, -escape, escape)

        dx = (vectors @ coeffs[..., None]).squeeze(-1)
        dx = bound_step(dx, xyz, local.atom_mask, radius[indices], per_atom=True, min_interatomic_dist=min_interatomic_dist)
        trial = xyz + torch.where(move[:, None, None], dx, 0.0)
        if use_fused:
            et, ft, ht = _eval_efh(backend, local, trial, indices, external_force_fn, external_hessian_fn)
        else:
            et, ft = _eval_ef(backend, local, trial, indices, external_force_fn)
            ht = None
        finite_t = et.isfinite() & ft.isfinite().all(dim=(1, 2))
        f_down = ft.flatten(1).norm(dim=1) < 0.85 * f.flatten(1).norm(dim=1)
        accept = et <= e[indices] + (1e-4 if monotonic else 2e-3)
        if not monotonic:
            accept = accept | f_down
        accept = accept & move & finite_t

        x[indices] = torch.where(accept[:, None, None], trial, xyz)
        force[indices] = torch.where(accept[:, None, None], ft, f)
        e[indices] = torch.where(accept, et, e[indices])
        if ht is not None:
            hessian[indices] = torch.where(accept[:, None, None], ht, hessian[indices])
        else:
            need_hess[indices] |= accept
        steps[indices] += move.long()
        scale = torch.where(accept, 1.3, torch.where(move, 0.5, 1.0))
        radius[indices] = (radius[indices] * scale).clamp_max(max_step)
        active[indices] &= radius[indices] > 1e-5
        if not monotonic:
            done[indices] |= accept & (ft.norm(dim=-1).amax(dim=-1) <= fmax_t[indices])
            active[indices] &= ~done[indices]

    return x, e, force, done, steps


def minimize(
    backend: PESBackend,
    structures: Sequence[Any],
    *,
    fmax: float = 0.035,
    max_steps: int = 80,
    max_step: float = 0.20,
    monotonic: bool = False,
    default_charge: int = 0,
    default_spin: int = 1,
) -> MinimizeResult:
    """Batched GPU Hessian geometry optimization for a sequence of structures."""
    batch, x0 = Batch.from_structures(
        structures, device=backend.device, default_charge=default_charge, default_spin=default_spin
    )
    x, e, f, ok, steps = batched_minimize(
        backend, batch, x0, fmax=fmax, max_steps=max_steps, max_step=max_step, monotonic=monotonic
    )
    return MinimizeResult(
        geometries=batch.unpad(x),
        positions=x,
        energies=e,
        forces=f,
        fmax=f.norm(dim=-1).amax(dim=-1),
        converged=ok,
        steps=steps,
    )


def partitioned_rfo_step(
    eigenvalues: torch.Tensor,
    gradients: torch.Tensor,
    valid_modes: torch.Tensor,
    ascent_idx: torch.Tensor,
    trust: torch.Tensor,
    ascent_orientation: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched secular Partitioned-RFO step with trust-region damping and negative-pole escape."""
    ascent = ascent_idx[:, None]
    lam = eigenvalues.gather(1, ascent).squeeze(1)
    grad = gradients.gather(1, ascent).squeeze(1)
    disc = torch.hypot(lam, 2.0 * grad)
    kick = (lam > 0.0) & (grad.abs() < 1e-4)
    up_gap = torch.where(
        lam > 0.0,
        (2.0 * grad.square()) / (disc + lam).clamp_min(1e-30),
        0.5 * (disc - lam),
    )
    uphill_sign = torch.where(grad.abs() > 1e-12, grad.sign(), ascent_orientation)
    up_grad = torch.where(kick, uphill_sign * trust.clamp_max(0.08), grad)
    up_gap = torch.where(kick, 1.0, up_gap)

    descent = valid_modes.clone()
    descent.scatter_(1, ascent, False)
    lam_down = eigenvalues.masked_fill(~descent, torch.inf)
    grad_down = gradients.masked_fill(~descent, 0.0)
    pole = lam_down.amin(dim=1).clamp_max(0.0)
    gap = lam_down - pole[:, None]
    grad_sq = grad_down.square()
    at_pole = descent & (gap == 0.0)
    pole_grad = grad_down.masked_fill(~at_pole, 0.0).norm(dim=1)
    regular_denom = gap.masked_fill(at_pole, torch.inf)
    residual_at_pole = pole + (grad_sq / regular_denom).sum(dim=1)

    disc_down = torch.hypot(residual_at_pole, 2.0 * pole_grad)
    pole_bound = 2.0 * pole_grad.square() / (disc_down - residual_at_pole).clamp_min(1e-30)
    low = torch.zeros_like(pole)
    high = grad_down.norm(dim=1)
    high = torch.where(residual_at_pole <= 0.0, torch.minimum(high, pole_bound), high)
    for _ in range(20):
        offset = 0.5 * (low + high)
        secular = pole - offset + (grad_sq / (gap + offset[:, None]).clamp_min(1e-30)).sum(dim=1)
        low = torch.where(secular > 0.0, offset, low)
        high = torch.where(secular > 0.0, high, offset)

    hard_case = (pole < 0.0) & (pole_grad <= 1e-12) & (residual_at_pole <= 0.0)
    offset = (0.5 * (low + high)).masked_fill(hard_case, 0.0)
    denoms = (gap + offset[:, None]).scatter(1, ascent, up_gap[:, None]).clamp_min(1e-30)
    numer = (-grad_down).masked_fill(hard_case[:, None] & at_pole, 0.0).scatter(1, ascent, up_grad[:, None])
    step = numer / denoms

    outside = step.norm(dim=1) > trust
    if bool(outside.any()):
        d_high = numer.norm(dim=1) / trust.clamp_min(1e-12)
        d_shift = trust_damping(numer, denoms, trust, torch.zeros_like(trust), d_high, iterations=18)
        step = torch.where(outside[:, None], numer / (denoms + d_shift[:, None]), step)

    norm = step.norm(dim=1)
    escape = (trust.square() - norm.square()).clamp_min(0.0).sqrt()
    pole_idx = lam_down.argmin(dim=1, keepdim=True)
    pole_sign = torch.where(grad_down.gather(1, pole_idx).squeeze(1) > 0.0, -1.0, 1.0)
    step.scatter_add_(1, pole_idx, (pole_sign * escape * hard_case)[:, None])
    scale = (trust / step.norm(dim=1).clamp_min(1e-12)).clamp_max(1.0)
    return step * scale[:, None], offset - pole


class SaddleSolver:
    """Batched GPU Cartesian Restricted Partitioned-RFO transition-state solver.

    Supports low-rank O(6*d^2) Eckart projection, single-backbone fused (E, F, H),
    HIP-tolerant image-work acceptance, undamped Newton basin switching, opt-in
    physics-guided pruning, and continuous-batch refill queuing via `run_queue`.
    """

    def __init__(
        self,
        *,
        fmax: float = 0.035,
        max_steps: int = 40,
        trust_init: float = 0.15,
        max_trust: float = 0.25,
        min_trust: float = 1e-5,
        imag_freq_thresh_cm1: float = -25.0,
        min_interatomic_dist: float = 0.45,
        max_delta_e_eV: float = 15.0,
        prefer_unstable: bool = True,
        escape_higher_order: bool = True,
        newton_switch: bool = True,
        physics_prune: bool = False,
        prune_energy_eV: float = 5.0,
        prune_energy_streak: int = 3,
        prune_energy_min_step: int = 8,
        prune_pos_eig_streak: int = 10,
        check_stride: int = 2,
    ):
        if min(fmax, max_steps, trust_init, max_trust, min_trust) <= 0:
            raise ValueError("Solver tolerances and trust radii must be positive")
        self.fmax = float(fmax)
        self.max_steps = int(max_steps)
        self.trust_init = float(trust_init)
        self.max_trust = float(max_trust)
        self.min_trust = float(min_trust)
        self.imag_freq_thresh_cm1 = float(imag_freq_thresh_cm1)
        self.min_interatomic_dist = float(min_interatomic_dist)
        self.max_delta_e_eV = float(max_delta_e_eV)
        self.prefer_unstable = bool(prefer_unstable)
        self.escape_higher_order = bool(escape_higher_order)
        self.newton_switch = bool(newton_switch)
        self.physics_prune = bool(physics_prune)
        self.prune_energy_eV = float(prune_energy_eV)
        self.prune_energy_streak = max(1, int(prune_energy_streak))
        self.prune_energy_min_step = max(0, int(prune_energy_min_step))
        self.prune_pos_eig_streak = max(1, int(prune_pos_eig_streak))
        self.check_stride = max(1, int(check_stride))

    def _select_ascent(
        self,
        values: torch.Tensor,
        vectors: torch.Tensor,
        valid: torch.Tensor,
        modes: torch.Tensor,
        has_ref: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        overlaps = (vectors.mT @ modes[:, :, None]).squeeze(-1)
        overlap = overlaps.abs()
        unstable = valid & (values < -1e-4)
        if self.prefer_unstable:
            best = overlap.masked_fill(~valid, -1.0).amax(dim=1)
            unstable_ov = overlap.masked_fill(~unstable, -1.0).amax(dim=1)
            prefer = (
                (unstable & (values < -0.02) & (overlap >= 0.25)).any(dim=1)
                | (unstable_ov >= (0.7 * best).clamp_min(0.45))
            )
            allowed = valid & (~prefer[:, None] | unstable)
        else:
            allowed = valid
        by_overlap = overlap.masked_fill(~allowed, -1.0).argmax(dim=1)
        ascent = torch.where(has_ref, by_overlap, torch.zeros_like(by_overlap))
        oriented = overlaps.gather(1, ascent[:, None])[:, 0]
        mode_overlap = torch.where(has_ref, oriented.abs(), torch.ones_like(oriented))
        direction = torch.where(has_ref & (oriented < 0.0), -1.0, 1.0)
        ascent_vec = vectors[torch.arange(len(values), device=values.device), :, ascent] * direction[:, None]
        return ascent, direction, ascent_vec, mode_overlap

    def _propose_step(
        self,
        xyz: torch.Tensor,
        f: torch.Tensor,
        h: torch.Tensor,
        atom_mask: torch.Tensor,
        modes: torch.Tensor,
        has_ref: torch.Tensor,
        radius: torch.Tensor,
        escaped: torch.Tensor,
        newton_ready: torch.Tensor,
        active: torch.Tensor,
    ):
        finite_h = h.isfinite().all(dim=(1, 2))
        h_clean = torch.where(finite_h[:, None, None], h, 0.0)
        basis_u, valid, dof_mask = rigid_basis(xyz, atom_mask)
        values, vectors = project_and_lift(h_clean, basis_u=basis_u, dof_mask=dof_mask)
        gradient = -(vectors.mT @ f.flatten(1)[..., None]).squeeze(-1) * valid
        move = active & finite_h

        ascent, direction, ascent_vec, mode_overlap = self._select_ascent(values, vectors, valid, modes, has_ref)
        up_eig = values.gather(1, ascent[:, None]).squeeze(1)
        fmax_cur = f.norm(dim=-1).amax(dim=1)
        n_neg_cart = ((values < -5e-3) & valid).sum(dim=1)
        stationary_f = fmax_cur <= self.fmax
        newly_done = move & stationary_f & (n_neg_cart == 1)

        coeffs, _ = partitioned_rfo_step(values, gradient, valid, ascent, radius, direction)
        if self.newton_switch:
            down_modes = valid.clone()
            down_modes.scatter_(1, ascent[:, None], False)
            index_one = (up_eig < -1e-3) & (~down_modes | (values > 1e-4)).all(dim=1)
            newton_curv = torch.where(index_one[:, None] & valid, values, 1.0)
            newton_coeffs = (-gradient / newton_curv).masked_fill(~valid, 0.0)
            use_newton = newton_ready & index_one & (newton_coeffs.norm(dim=1) <= radius)
            coeffs = torch.where(use_newton[:, None], newton_coeffs, coeffs)

        dx = (vectors @ coeffs[..., None]).squeeze(-1)
        newly_escaped = torch.zeros_like(escaped)
        if self.escape_higher_order:
            ho_mask = move & stationary_f & (n_neg_cart > 1) & ~escaped
            if bool(ho_mask.any()):
                local_rows = torch.arange(len(xyz), device=xyz.device)
                extra_neg = valid & (values < -5e-3)
                extra_neg[local_rows, ascent] = False
                extra_idx = values.masked_fill(~extra_neg, torch.inf).argmin(dim=1)
                dx = torch.where(ho_mask[:, None], 0.06 * vectors[local_rows, :, extra_idx], dx)
                newly_escaped = ho_mask

        dx_3d = bound_step(dx, xyz, atom_mask, radius, per_atom=True, min_interatomic_dist=self.min_interatomic_dist)
        return (
            dx_3d,
            h_clean,
            basis_u,
            dof_mask,
            ascent_vec,
            mode_overlap,
            up_eig,
            fmax_cur,
            newly_done,
            newly_escaped,
            move,
        )

    def _accept_and_update(
        self,
        f: torch.Tensor,
        ft: torch.Tensor,
        et: torch.Tensor,
        ref_e: torch.Tensor,
        h_clean: torch.Tensor,
        basis_u: torch.Tensor,
        dof_mask: torch.Tensor,
        dx_3d: torch.Tensor,
        ascent_vec: torch.Tensor,
        mode_overlap: torch.Tensor,
        fmax_cur: torch.Tensor,
        radius: torch.Tensor,
        move: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        finite_t = et.isfinite() & ft.isfinite().all(dim=(1, 2))
        step_cart = dx_3d.flatten(1)
        old_f = _project_vec(f.flatten(1), basis_u, dof_mask)
        new_f = _project_vec(ft.flatten(1), basis_u, dof_mask)
        pred = _project_vec((h_clean @ step_cart.unsqueeze(-1)).squeeze(-1), basis_u, dof_mask)
        change = old_f - new_f
        rel_err = (change - pred).norm(dim=1) / torch.maximum(change.norm(dim=1), pred.norm(dim=1)).clamp_min(1e-6)

        reflected = step_cart - 2.0 * (step_cart * ascent_vec).sum(1, keepdim=True) * ascent_vec
        init_slope = (old_f * reflected).sum(dim=1)
        pred_work = init_slope - 0.5 * (pred * reflected).sum(dim=1)
        avg_slope = 0.5 * ((old_f + new_f) * reflected).sum(dim=1)
        rho = torch.where(pred_work > 1e-12, avg_slope / pred_work.clamp_min(1e-12), torch.zeros_like(pred_work))
        progress = (init_slope > 0.0) & (((old_f + new_f) * reflected).sum(dim=1) >= 0.2 * init_slope)
        f_down = new_f.norm(dim=1) < 0.85 * old_f.norm(dim=1)
        good_rho = (pred_work > 0.0) & (rho >= 0.05)

        accept = move & finite_t & (et <= ref_e + self.max_delta_e_eV) & (good_rho | (rel_err <= 0.5) | progress | f_down)
        step_norm = step_cart.norm(dim=1)
        near_boundary = step_norm >= 0.85 * radius
        grow = accept & near_boundary & (((pred_work > 0.0) & (rho >= 0.25)) | f_down | progress)
        scale = torch.where(grow, 1.5, torch.where(accept, 1.0, torch.where(move, 0.5, 1.0)))
        new_radius = (radius * scale).clamp_max(self.max_trust)
        ft_fmax = ft.norm(dim=-1).amax(dim=1)
        next_newton = accept & (mode_overlap >= 0.85) & (ft_fmax <= 0.85 * fmax_cur) & (rel_err < 0.30)
        return accept, new_radius, next_newton

    def _package_result(
        self,
        batch: Batch,
        x: torch.Tensor,
        e: torch.Tensor,
        force: torch.Tensor,
        hessian: torch.Tensor,
        modes: torch.Tensor,
        steps: torch.Tensor,
        radius: torch.Tensor,
        prune_reason: torch.Tensor,
    ) -> SaddleResult:
        b = batch.batch_size
        freq, _, valid_mw, _ = mass_weighted_frequencies(x, batch.atom_mask, batch.masses, hessian)
        freq_m = freq.masked_fill(~valid_mw, float("inf"))
        lowest = freq_m[:, 0]
        second = (
            torch.where(valid_mw[:, 1], freq_m[:, 1], torch.full_like(lowest, float("inf")))
            if valid_mw.shape[1] > 1
            else torch.full_like(lowest, float("inf"))
        )
        n_neg = ((freq < self.imag_freq_thresh_cm1) & valid_mw).sum(dim=1)
        fmax_final = force.norm(dim=-1).amax(dim=1)
        converged = (fmax_final <= self.fmax) & (n_neg == 1) & e.isfinite()
        reasons = prune_reason.tolist()
        statuses = []
        for i in range(b):
            if converged[i]:
                statuses.append("converged_ts")
            elif reasons[i] == 1:
                statuses.append("pruned_energy")
            elif reasons[i] == 2:
                statuses.append("pruned_positive_eig")
            elif fmax_final[i] <= self.fmax and n_neg[i] == 0:
                statuses.append("converged_minimum")
            elif fmax_final[i] <= self.fmax and n_neg[i] > 1:
                statuses.append("higher_order_saddle")
            elif radius[i] < self.min_trust:
                statuses.append("trust_exhausted")
            else:
                statuses.append("max_steps")

        return SaddleResult(
            geometries=batch.unpad(x),
            positions=x,
            energies=e,
            forces=force,
            hessians=hessian,
            modes=modes,
            fmax=fmax_final,
            lowest_freq_cm1=lowest,
            second_freq_cm1=second,
            n_neg_modes=n_neg,
            converged=converged,
            statuses=statuses,
            iterations=steps,
        )

    @torch.no_grad()
    def run(
        self,
        backend: PESBackend,
        batch: Batch,
        positions: torch.Tensor,
        tangents: torch.Tensor | None = None,
        *,
        reference_energies: torch.Tensor | None = None,
    ) -> SaddleResult:
        """Run batched Restricted P-RFO on padded `positions` `(B, N_max, 3)`."""
        x = positions.detach().to(device=backend.device, dtype=torch.float64).clone()
        b, d = len(x), 3 * batch.max_atoms
        rows = torch.arange(b, device=x.device)
        use_fused = bool(getattr(backend, "supports_fused_efh", False))

        if use_fused:
            e, force, hessian = backend.evaluate_energy_forces_and_hessians(batch, x)
            need_hess = torch.zeros(b, dtype=torch.bool, device=x.device)
        else:
            e, force = backend.evaluate_energy_forces(batch, x)
            hessian = x.new_zeros((b, d, d))
            need_hess = torch.ones(b, dtype=torch.bool, device=x.device)
        force = force * batch.atom_mask[..., None]
        ref_e = (
            e.clone()
            if reference_energies is None
            else torch.as_tensor(reference_energies, device=x.device, dtype=x.dtype).expand(b).clone()
        )

        modes = x.new_zeros((b, d))
        has_ref = torch.zeros(b, dtype=torch.bool, device=x.device)
        if tangents is not None:
            t_flat = tangents.to(device=x.device, dtype=x.dtype).flatten(1)
            t_norm = t_flat.norm(dim=1)
            has_ref = t_norm > 1e-12
            modes = torch.where(has_ref[:, None], t_flat / t_norm.clamp_min(1e-12)[:, None], modes)

        radius = x.new_full((b,), min(self.trust_init, self.max_trust))
        steps = torch.zeros(b, dtype=torch.long, device=x.device)
        escaped = torch.zeros(b, dtype=torch.bool, device=x.device)
        newton_ready = torch.zeros(b, dtype=torch.bool, device=x.device)
        high_e_streak = torch.zeros(b, dtype=torch.long, device=x.device)
        pos_eig_streak = torch.zeros(b, dtype=torch.long, device=x.device)
        prune_reason = torch.zeros(b, dtype=torch.long, device=x.device)
        done = torch.zeros(b, dtype=torch.bool, device=x.device)
        active = e.isfinite() & force.isfinite().all(dim=(1, 2))
        indices, local = rows, batch

        for step in range(self.max_steps + 1):
            if step % self.check_stride == 0 or step >= self.max_steps - 1:
                indices, local = _compact_active(batch, active, indices, local)
                if not len(indices):
                    break
            assert local is not None
            xyz, f = x[indices], force[indices]

            want_h = active[indices] & need_hess[indices]
            if bool(want_h.any()):
                h_rows = want_h.nonzero(as_tuple=True)[0]
                h_batch = local if len(h_rows) == len(indices) else local.select(h_rows)
                hessian[indices[h_rows]] = backend.evaluate_hessians(h_batch, xyz[h_rows])
                need_hess[indices[h_rows]] = False

            (
                dx_3d,
                h_clean,
                basis_u,
                dof_mask,
                ascent_vec,
                mode_overlap,
                up_eig,
                fmax_cur,
                newly_done,
                newly_escaped,
                move,
            ) = self._propose_step(
                xyz,
                f,
                hessian[indices],
                local.atom_mask,
                modes[indices],
                has_ref[indices],
                radius[indices],
                escaped[indices],
                newton_ready[indices],
                active[indices],
            )
            done[indices] |= newly_done
            modes[indices] = torch.where(newly_done[:, None], ascent_vec, modes[indices])
            has_ref[indices] |= newly_done
            escaped[indices] |= newly_escaped
            move = move & ~newly_done & (radius[indices] >= self.min_trust)

            if self.physics_prune:
                high_e = (steps[indices] >= self.prune_energy_min_step) & ((e[indices] - ref_e[indices]) > self.prune_energy_eV)
                high_e_streak[indices] = torch.where(high_e, high_e_streak[indices] + 1, 0)
                pos_eig_streak[indices] = torch.where(up_eig > 0.0, pos_eig_streak[indices] + 1, 0)
                kill_e = move & (high_e_streak[indices] >= self.prune_energy_streak)
                kill_eig = move & ~kill_e & (pos_eig_streak[indices] >= self.prune_pos_eig_streak)
                prune_reason[indices] = torch.where(kill_e, 1, torch.where(kill_eig, 2, prune_reason[indices]))
                move = move & ~(kill_e | kill_eig)

            active[indices] = move
            if step == self.max_steps:
                break

            trial = xyz + torch.where(move[:, None, None], dx_3d, 0.0)
            if use_fused:
                et, ft, ht = backend.evaluate_energy_forces_and_hessians(local, trial)
            else:
                et, ft = backend.evaluate_energy_forces(local, trial)
                ht = None
            ft = ft * local.atom_mask[..., None]

            accept, new_radius, next_newton = self._accept_and_update(
                f, ft, et, ref_e[indices], h_clean, basis_u, dof_mask,
                dx_3d, ascent_vec, mode_overlap, fmax_cur, radius[indices], move,
            )
            modes[indices] = torch.where(accept[:, None], ascent_vec, modes[indices])
            has_ref[indices] |= accept
            x[indices] = torch.where(accept[:, None, None], trial, xyz)
            force[indices] = torch.where(accept[:, None, None], ft, f)
            e[indices] = torch.where(accept, et, e[indices])
            if ht is not None:
                hessian[indices] = torch.where(accept[:, None, None], ht, hessian[indices])
            else:
                need_hess[indices] |= accept
            newton_ready[indices] = next_newton
            steps[indices] += move.long()
            radius[indices] = new_radius
            active[indices] &= radius[indices] >= self.min_trust

        if bool(need_hess.any()):
            s_idx = need_hess.nonzero(as_tuple=True)[0]
            s_batch = batch if len(s_idx) == b else batch.select(s_idx)
            hessian[s_idx] = backend.evaluate_hessians(s_batch, x[s_idx])

        return self._package_result(batch, x, e, force, hessian, modes, steps, radius, prune_reason)

    @torch.no_grad()
    def run_queue(
        self,
        backend: PESBackend,
        structures: Sequence[Any],
        tangents: Sequence[torch.Tensor | None] | None = None,
        *,
        max_batch: int = 64,
        reference_energies: torch.Tensor | Sequence[float] | None = None,
        default_charge: int = 0,
        default_spin: int = 1,
    ) -> SaddleResult:
        """Continuous-batch refill queue: keeps up to `max_batch` P-RFO lanes full simultaneously.

        Whenever a seed converges, exhausts its trust radius, hits `max_steps`, or is pruned,
        its lane is immediately refilled from the queue and initialized inside the same batched
        backend pass as the remaining active lanes.
        """
        if max_batch <= 0:
            raise ValueError("max_batch must be positive")
        full_batch, x_all = Batch.from_structures(
            structures, device=backend.device, default_charge=default_charge, default_spin=default_spin
        )
        total = full_batch.batch_size
        n_max, d = full_batch.max_atoms, 3 * full_batch.max_atoms
        tan_all = None
        if tangents is not None:
            if len(tangents) != total:
                raise ValueError("tangents must match the number of structures")
            tan_all = torch.zeros_like(x_all)
            for i, (n, t) in enumerate(zip(full_batch.sizes.tolist(), tangents, strict=True)):
                if t is not None:
                    tan_all[i, :n] = torch.as_tensor(t, dtype=x_all.dtype, device=x_all.device)

        ref_all = (
            None
            if reference_energies is None
            else torch.as_tensor(reference_energies, device=x_all.device, dtype=x_all.dtype).expand(total).clone()
        )
        if total <= max_batch:
            return self.run(backend, full_batch, x_all, tan_all, reference_energies=ref_all)

        dev, dt = x_all.device, x_all.dtype
        pool = min(int(max_batch), total)
        use_fused = bool(getattr(backend, "supports_fused_efh", False))

        # Final output buffers in original input order (0..total-1)
        out_x = x_all.clone()
        out_e = torch.full((total,), float("nan"), device=dev, dtype=dt)
        out_f = torch.zeros_like(x_all)
        out_h = torch.zeros((total, d, d), device=dev, dtype=dt)
        out_modes = torch.zeros((total, d), device=dev, dtype=dt)
        out_steps = torch.zeros(total, dtype=torch.long, device=dev)
        out_radius = torch.full((total,), min(self.trust_init, self.max_trust), device=dev, dtype=dt)
        out_prune = torch.zeros(total, dtype=torch.long, device=dev)

        # Active pool state (length <= pool)
        owners = list(range(pool))
        next_seed = pool
        slot_idx = torch.tensor(owners, device=dev, dtype=torch.long)
        slot_batch = full_batch.select(slot_idx, host_indices=owners)
        x = x_all[slot_idx].clone()
        e, force, hessian = backend.evaluate_energy_forces_and_hessians(slot_batch, x)
        force = force * slot_batch.atom_mask[..., None]
        ref_e = e.clone() if ref_all is None else ref_all[slot_idx].clone()

        def _init_modes(seed_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            m = torch.zeros((len(seed_indices), d), device=dev, dtype=dt)
            hr = torch.zeros(len(seed_indices), dtype=torch.bool, device=dev)
            if tan_all is not None:
                tf = tan_all[seed_indices].flatten(1)
                tn = tf.norm(dim=1)
                hr = tn > 1e-12
                m = torch.where(hr[:, None], tf / tn.clamp_min(1e-12)[:, None], m)
            return m, hr

        modes, has_ref = _init_modes(slot_idx)
        radius = torch.full((pool,), min(self.trust_init, self.max_trust), device=dev, dtype=dt)
        steps = torch.zeros(pool, dtype=torch.long, device=dev)
        escaped = torch.zeros(pool, dtype=torch.bool, device=dev)
        newton_ready = torch.zeros(pool, dtype=torch.bool, device=dev)
        high_e_streak = torch.zeros(pool, dtype=torch.long, device=dev)
        pos_eig_streak = torch.zeros(pool, dtype=torch.long, device=dev)
        prune_reason = torch.zeros(pool, dtype=torch.long, device=dev)
        need_hess = torch.zeros(pool, dtype=torch.bool, device=dev)
        active = e.isfinite() & force.isfinite().all(dim=(1, 2))

        def _flush_slot(slot_i: int, owner_i: int) -> None:
            out_x[owner_i] = x[slot_i]
            out_e[owner_i] = e[slot_i]
            out_f[owner_i] = force[slot_i]
            out_h[owner_i] = hessian[slot_i]
            out_modes[owner_i] = modes[slot_i]
            out_steps[owner_i] = steps[slot_i]
            out_radius[owner_i] = radius[slot_i]
            out_prune[owner_i] = prune_reason[slot_i]

        while len(owners) > 0:
            # Flush finished slots and refill from queue (or shrink pool if queue empty)
            finished = (~active).nonzero(as_tuple=True)[0].tolist()
            if finished:
                if bool(need_hess[~active].any()):
                    fh_rows = (~active & need_hess).nonzero(as_tuple=True)[0]
                    fh_batch = slot_batch.select(fh_rows)
                    hessian[fh_rows] = backend.evaluate_hessians(fh_batch, x[fh_rows])
                    need_hess[fh_rows] = False
                for s_i in finished:
                    _flush_slot(s_i, owners[s_i])

                keep_slots: list[int] = []
                refill_seeds: list[int] = []
                for s_i in range(len(owners)):
                    if active[s_i]:
                        keep_slots.append(s_i)
                    elif next_seed < total:
                        refill_seeds.append(next_seed)
                        next_seed += 1

                if not keep_slots and not refill_seeds:
                    break

                if keep_slots:
                    ks = torch.tensor(keep_slots, device=dev, dtype=torch.long)
                    owners_keep = [owners[s_i] for s_i in keep_slots]
                    x_k, e_k, f_k, h_k = x[ks], e[ks], force[ks], hessian[ks]
                    m_k, hr_k, r_k, st_k = modes[ks], has_ref[ks], radius[ks], steps[ks]
                    esc_k, nr_k, ref_k = escaped[ks], newton_ready[ks], ref_e[ks]
                    he_k, pe_k, pr_k, nh_k = high_e_streak[ks], pos_eig_streak[ks], prune_reason[ks], need_hess[ks]
                else:
                    owners_keep = []

                if refill_seeds:
                    rs_t = torch.tensor(refill_seeds, device=dev, dtype=torch.long)
                    r_batch = full_batch.select(rs_t, host_indices=refill_seeds)
                    x_r = x_all[rs_t].clone()
                    e_r, f_r, h_r = backend.evaluate_energy_forces_and_hessians(r_batch, x_r)
                    f_r = f_r * r_batch.atom_mask[..., None]
                    ref_r = e_r.clone() if ref_all is None else ref_all[rs_t].clone()
                    m_r, hr_r = _init_modes(rs_t)
                    nr_cnt = len(refill_seeds)
                    r_r = torch.full((nr_cnt,), min(self.trust_init, self.max_trust), device=dev, dtype=dt)
                    z_long = torch.zeros(nr_cnt, dtype=torch.long, device=dev)
                    z_bool = torch.zeros(nr_cnt, dtype=torch.bool, device=dev)
                    act_r = e_r.isfinite() & f_r.isfinite().all(dim=(1, 2))
                else:
                    act_r = None

                owners = owners_keep + refill_seeds
                owner_t = torch.tensor(owners, device=dev, dtype=torch.long)
                slot_batch = full_batch.select(owner_t, host_indices=owners)
                if keep_slots and refill_seeds:
                    x = torch.cat([x_k, x_r], dim=0)
                    e = torch.cat([e_k, e_r], dim=0)
                    force = torch.cat([f_k, f_r], dim=0)
                    hessian = torch.cat([h_k, h_r], dim=0)
                    ref_e = torch.cat([ref_k, ref_r], dim=0)
                    modes = torch.cat([m_k, m_r], dim=0)
                    has_ref = torch.cat([hr_k, hr_r], dim=0)
                    radius = torch.cat([r_k, r_r], dim=0)
                    steps = torch.cat([st_k, z_long], dim=0)
                    escaped = torch.cat([esc_k, z_bool], dim=0)
                    newton_ready = torch.cat([nr_k, z_bool], dim=0)
                    high_e_streak = torch.cat([he_k, z_long], dim=0)
                    pos_eig_streak = torch.cat([pe_k, z_long], dim=0)
                    prune_reason = torch.cat([pr_k, z_long], dim=0)
                    need_hess = torch.cat([nh_k, z_bool], dim=0)
                    active = torch.cat([torch.ones(len(keep_slots), dtype=torch.bool, device=dev), act_r], dim=0)
                elif keep_slots:
                    x, e, force, hessian, ref_e = x_k, e_k, f_k, h_k, ref_k
                    modes, has_ref, radius, steps = m_k, hr_k, r_k, st_k
                    escaped, newton_ready = esc_k, nr_k
                    high_e_streak, pos_eig_streak, prune_reason, need_hess = he_k, pe_k, pr_k, nh_k
                    active = torch.ones(len(keep_slots), dtype=torch.bool, device=dev)
                else:
                    x, e, force, hessian, ref_e = x_r, e_r, f_r, h_r, ref_r
                    modes, has_ref, radius, steps = m_r, hr_r, r_r, z_long
                    escaped, newton_ready = z_bool.clone(), z_bool.clone()
                    high_e_streak, pos_eig_streak, prune_reason, need_hess = z_long.clone(), z_long.clone(), z_long.clone(), z_bool.clone()
                    active = act_r
                continue

            # All slots currently active: evaluate any missing Hessians then take one P-RFO step
            if bool(need_hess.any()):
                h_rows = need_hess.nonzero(as_tuple=True)[0]
                h_batch = slot_batch if len(h_rows) == len(owners) else slot_batch.select(h_rows)
                hessian[h_rows] = backend.evaluate_hessians(h_batch, x[h_rows])
                need_hess[h_rows] = False

            (
                dx_3d,
                h_clean,
                basis_u,
                dof_mask,
                ascent_vec,
                mode_overlap,
                up_eig,
                fmax_cur,
                newly_done,
                newly_escaped,
                move,
            ) = self._propose_step(
                x, force, hessian, slot_batch.atom_mask, modes, has_ref, radius, escaped, newton_ready, active
            )
            modes = torch.where(newly_done[:, None], ascent_vec, modes)
            has_ref |= newly_done
            escaped |= newly_escaped
            move = move & ~newly_done & (radius >= self.min_trust) & (steps < self.max_steps)

            if self.physics_prune:
                high_e = (steps >= self.prune_energy_min_step) & ((e - ref_e) > self.prune_energy_eV)
                high_e_streak = torch.where(high_e, high_e_streak + 1, 0)
                pos_eig_streak = torch.where(up_eig > 0.0, pos_eig_streak + 1, 0)
                kill_e = move & (high_e_streak >= self.prune_energy_streak)
                kill_eig = move & ~kill_e & (pos_eig_streak >= self.prune_pos_eig_streak)
                prune_reason = torch.where(kill_e, 1, torch.where(kill_eig, 2, prune_reason))
                move = move & ~(kill_e | kill_eig)

            active = move
            if not bool(active.any()):
                continue

            trial = x + torch.where(move[:, None, None], dx_3d, 0.0)
            if use_fused:
                et, ft, ht = backend.evaluate_energy_forces_and_hessians(slot_batch, trial)
            else:
                et, ft = backend.evaluate_energy_forces(slot_batch, trial)
                ht = None
            ft = ft * slot_batch.atom_mask[..., None]

            accept, new_radius, next_newton = self._accept_and_update(
                force, ft, et, ref_e, h_clean, basis_u, dof_mask,
                dx_3d, ascent_vec, mode_overlap, fmax_cur, radius, move,
            )
            modes = torch.where(accept[:, None], ascent_vec, modes)
            has_ref |= accept
            x = torch.where(accept[:, None, None], trial, x)
            force = torch.where(accept[:, None, None], ft, force)
            e = torch.where(accept, et, e)
            if ht is not None:
                hessian = torch.where(accept[:, None, None], ht, hessian)
            else:
                need_hess |= accept
            newton_ready = next_newton
            steps += move.long()
            radius = new_radius
            active &= (radius >= self.min_trust) & (steps < self.max_steps)

        return self._package_result(
            full_batch, out_x, out_e, out_f, out_h, out_modes, out_steps, out_radius, out_prune
        )


def prfo_search(
    backend: PESBackend,
    structures: Sequence[Any],
    *,
    tangents: Sequence[torch.Tensor | None] | None = None,
    fmax: float = 0.035,
    max_steps: int = 40,
    trust_init: float = 0.15,
    max_trust: float = 0.25,
    prefer_unstable: bool = True,
    escape_higher_order: bool = True,
    newton_switch: bool = True,
    physics_prune: bool = False,
    max_batch: int | None = None,
    default_charge: int = 0,
    default_spin: int = 1,
) -> SaddleResult:
    """High-level batched GPU Restricted P-RFO transition-state search.

    Pass `max_batch` to enable continuous-batch refill queuing for large seed sets.
    """
    solver = SaddleSolver(
        fmax=fmax,
        max_steps=max_steps,
        trust_init=trust_init,
        max_trust=max_trust,
        prefer_unstable=prefer_unstable,
        escape_higher_order=escape_higher_order,
        newton_switch=newton_switch,
        physics_prune=physics_prune,
    )
    if max_batch is not None:
        return solver.run_queue(
            backend,
            structures,
            tangents=tangents,
            max_batch=max_batch,
            default_charge=default_charge,
            default_spin=default_spin,
        )
    batch, x0 = Batch.from_structures(
        structures, device=backend.device, default_charge=default_charge, default_spin=default_spin
    )
    tan_tensor = None
    if tangents is not None:
        if len(tangents) != batch.batch_size:
            raise ValueError("tangents must match the number of structures")
        tan_tensor = torch.zeros_like(x0)
        for i, (n, t) in enumerate(zip(batch.sizes.tolist(), tangents, strict=True)):
            if t is not None:
                tan_tensor[i, :n] = torch.as_tensor(t, dtype=x0.dtype, device=x0.device)
    return solver.run(backend, batch, x0, tan_tensor)


@torch.no_grad()
def seed_soft_modes(
    backend: PESBackend,
    structures: Sequence[Any],
    *,
    n_modes: int = 2,
    kick_A: float = 0.20,
    both_signs: bool = True,
    default_charge: int = 0,
    default_spin: int = 1,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor, int, int]], list[torch.Tensor], list[int]]:
    """Displace structures along their `n_modes` softest internal Hessian eigenvectors.

    Returns (seeded_structures, initial_tangents, parent_indices).
    """
    batch, x0 = Batch.from_structures(
        structures, device=backend.device, default_charge=default_charge, default_spin=default_spin
    )
    hess = backend.evaluate_hessians(batch, x0)
    basis_u, valid, dof_mask = rigid_basis(x0, batch.atom_mask, mass_weighted=False)
    _, evecs = project_and_lift(hess, basis_u=basis_u, dof_mask=dof_mask, mass_weighted=False)

    seeded: list[tuple[torch.Tensor, torch.Tensor, int, int]] = []
    tangents: list[torch.Tensor] = []
    owners: list[int] = []
    signs = (1.0, -1.0) if both_signs else (1.0,)

    for i, (numbers, q, s) in enumerate(batch.element_keys()):
        n = len(numbers)
        z = batch.numbers[i, :n].detach().clone()
        pos0 = x0[i, :n]
        n_int = int(valid[i].sum().item())
        for m in range(min(n_modes, n_int)):
            vec = evecs[i, : 3 * n, m].reshape(n, 3)
            norm = float(vec.norm().item())
            if norm < 1e-12:
                continue
            unit = vec / norm
            for sgn in signs:
                seeded.append((z, (pos0 + sgn * kick_A * unit).detach().clone(), q, s))
                tangents.append((sgn * unit).detach().clone())
                owners.append(i)
    return seeded, tangents, owners

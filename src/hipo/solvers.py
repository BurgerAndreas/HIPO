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
    rigid_projector,
    trust_damping,
)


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

    Evaluates exact HIP Hessians on accepted steps, adapts per-molecule trust radii,
    and optionally enforces monotonic energy decrease with negative-curvature escape.
    Returns (positions, energies, forces, converged, steps).
    """
    if check_stride < 1:
        raise ValueError("check_stride must be at least 1")
    x = positions.detach().to(device=backend.device, dtype=torch.float64).clone()
    rows = torch.arange(len(x), device=x.device)
    e, force = _eval_ef(backend, batch, x, rows, external_force_fn)
    fmax_t = fmax.to(x) if torch.is_tensor(fmax) else x.new_full((len(x),), float(fmax))
    radius = x.new_full((len(x),), float(max_step))
    steps = torch.zeros_like(rows)
    hessian = x.new_zeros((len(x), 3 * batch.max_atoms, 3 * batch.max_atoms))
    need_hess = torch.ones(len(x), dtype=torch.bool, device=x.device)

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
        proj, valid, _ = rigid_projector(xyz, local.atom_mask)
        values, vectors = project_and_lift(h, proj)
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
        et, ft = _eval_ef(backend, local, trial, indices, external_force_fn)
        finite_t = et.isfinite() & ft.isfinite().all(dim=(1, 2))
        f_down = ft.flatten(1).norm(dim=1) < 0.85 * f.flatten(1).norm(dim=1)
        accept = et <= e[indices] + (1e-4 if monotonic else 2e-3)
        if not monotonic:
            accept = accept | f_down
        accept = accept & move & finite_t

        x[indices] = torch.where(accept[:, None, None], trial, xyz)
        force[indices] = torch.where(accept[:, None, None], ft, f)
        e[indices] = torch.where(accept, et, e[indices])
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
    """Batched GPU Cartesian Restricted Partitioned-RFO transition-state solver."""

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
        self.check_stride = max(1, int(check_stride))

    def _select_ascent(
        self,
        values: torch.Tensor,
        vectors: torch.Tensor,
        valid: torch.Tensor,
        modes: torch.Tensor,
        has_ref: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        direction = torch.where(has_ref & (oriented < 0.0), -1.0, 1.0)
        ascent_vec = vectors[torch.arange(len(values), device=values.device), :, ascent] * direction[:, None]
        return ascent, direction, ascent_vec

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

        e, force = backend.evaluate_energy_forces(batch, x)
        force = force * batch.atom_mask[..., None]
        ref_e = (
            e.clone()
            if reference_energies is None
            else torch.as_tensor(reference_energies, device=x.device, dtype=x.dtype).expand(b).clone()
        )

        hessian = x.new_zeros((b, d, d))
        modes = x.new_zeros((b, d))
        has_ref = torch.zeros(b, dtype=torch.bool, device=x.device)
        if tangents is not None:
            t_flat = tangents.to(device=x.device, dtype=x.dtype).flatten(1)
            t_norm = t_flat.norm(dim=1)
            has_ref = t_norm > 1e-12
            modes = torch.where(has_ref[:, None], t_flat / t_norm.clamp_min(1e-12)[:, None], modes)

        radius = x.new_full((b,), min(self.trust_init, self.max_trust))
        steps = torch.zeros(b, dtype=torch.long, device=x.device)
        need_hess = torch.ones(b, dtype=torch.bool, device=x.device)
        escaped = torch.zeros(b, dtype=torch.bool, device=x.device)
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

            h = hessian[indices]
            finite_h = h.isfinite().all(dim=(1, 2))
            h = torch.where(finite_h[:, None, None], h, 0.0)
            proj, valid, _ = rigid_projector(xyz, local.atom_mask)
            values, vectors = project_and_lift(h, proj)
            gradient = -(vectors.mT @ f.flatten(1)[..., None]).squeeze(-1) * valid
            move = active[indices] & finite_h

            ascent, direction, ascent_vec = self._select_ascent(values, vectors, valid, modes[indices], has_ref[indices])
            fmax_cur = f.norm(dim=-1).amax(dim=1)
            n_neg_cart = ((values < -5e-3) & valid).sum(dim=1)
            stationary_f = fmax_cur <= self.fmax

            newly_done = move & stationary_f & (n_neg_cart == 1)
            done[indices] |= newly_done
            modes[indices] = torch.where(newly_done[:, None], ascent_vec, modes[indices])
            has_ref[indices] |= newly_done
            move = move & ~newly_done & (radius[indices] >= self.min_trust)
            active[indices] = move
            if step == self.max_steps:
                break

            coeffs, _ = partitioned_rfo_step(values, gradient, valid, ascent, radius[indices], direction)
            dx = (vectors @ coeffs[..., None]).squeeze(-1)
            if self.escape_higher_order:
                ho_mask = move & stationary_f & (n_neg_cart > 1) & ~escaped[indices]
                if bool(ho_mask.any()):
                    local_rows = torch.arange(len(indices), device=x.device)
                    extra_neg = valid & (values < -5e-3)
                    extra_neg[local_rows, ascent] = False
                    extra_idx = values.masked_fill(~extra_neg, torch.inf).argmin(dim=1)
                    dx = torch.where(ho_mask[:, None], 0.06 * vectors[local_rows, :, extra_idx], dx)
                    escaped[indices] |= ho_mask

            dx_3d = bound_step(dx, xyz, local.atom_mask, radius[indices], per_atom=True, min_interatomic_dist=self.min_interatomic_dist)
            trial = xyz + torch.where(move[:, None, None], dx_3d, 0.0)
            et, ft = backend.evaluate_energy_forces(local, trial)
            ft = ft * local.atom_mask[..., None]
            finite_t = et.isfinite() & ft.isfinite().all(dim=(1, 2))

            step_cart = dx_3d.flatten(1)
            old_f = (proj @ f.flatten(1)[..., None]).squeeze(-1)
            new_f = (proj @ ft.flatten(1)[..., None]).squeeze(-1)
            pred = (proj @ h @ step_cart[..., None]).squeeze(-1)
            change = old_f - new_f
            rel_err = (change - pred).norm(dim=1) / torch.maximum(change.norm(dim=1), pred.norm(dim=1)).clamp_min(1e-6)

            reflected = step_cart - 2.0 * (step_cart * ascent_vec).sum(1, keepdim=True) * ascent_vec
            init_slope = (old_f * reflected).sum(dim=1)
            progress = (init_slope > 0.0) & (((old_f + new_f) * reflected).sum(dim=1) >= 0.2 * init_slope)
            accept = (
                move
                & finite_t
                & (et <= ref_e[indices] + self.max_delta_e_eV)
                & ((rel_err <= 0.5) | progress | (new_f.norm(dim=1) < 0.85 * old_f.norm(dim=1)))
            )

            modes[indices] = torch.where(accept[:, None], ascent_vec, modes[indices])
            has_ref[indices] |= accept
            x[indices] = torch.where(accept[:, None, None], trial, xyz)
            force[indices] = torch.where(accept[:, None, None], ft, f)
            e[indices] = torch.where(accept, et, e[indices])
            need_hess[indices] |= accept
            steps[indices] += move.long()
            scale = torch.where(accept, 1.3, torch.where(move, 0.5, 1.0))
            radius[indices] = (radius[indices] * scale).clamp_max(self.max_trust)
            active[indices] &= radius[indices] >= self.min_trust

        if bool(need_hess.any()):
            s_idx = need_hess.nonzero(as_tuple=True)[0]
            s_batch = batch if len(s_idx) == b else batch.select(s_idx)
            hessian[s_idx] = backend.evaluate_hessians(s_batch, x[s_idx])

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
        statuses = []
        for i in range(b):
            if converged[i]:
                statuses.append("converged_ts")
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
    default_charge: int = 0,
    default_spin: int = 1,
) -> SaddleResult:
    """High-level batched GPU Restricted P-RFO transition-state search."""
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
    solver = SaddleSolver(
        fmax=fmax,
        max_steps=max_steps,
        trust_init=trust_init,
        max_trust=max_trust,
        prefer_unstable=prefer_unstable,
        escape_higher_order=escape_higher_order,
    )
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
    proj, valid, _ = rigid_projector(x0, batch.atom_mask, mass_weighted=False)
    _, evecs = project_and_lift(hess, proj, mass_weighted=False)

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

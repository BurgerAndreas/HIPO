"""Pure-PyTorch batched GPU mass-weighted Hessian IRC and saddle verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from .backend import Batch, PESBackend, _unpack_structure
from .geom import (
    bond_adjacency,
    bound_step,
    mass_weighted_frequencies,
    min_interatomic_distances,
    project_and_lift,
    rigid_basis,
    score_imaginary_mode,
)
from .solvers import batched_minimize


@dataclass
class IRCResult:
    """Outcome of batched two-sided (+/- imaginary mode) Hessian IRC verification."""

    forward_geometries: list[torch.Tensor]  # list of (N_i, 3) tensors
    reverse_geometries: list[torch.Tensor]  # list of (N_i, 3) tensors
    forward_energies: torch.Tensor          # (B,)
    reverse_energies: torch.Tensor          # (B,)
    forward_fmax: torch.Tensor              # (B,)
    reverse_fmax: torch.Tensor              # (B,)
    forward_converged: list[bool]
    reverse_converged: list[bool]
    forward_monotonic: list[bool]
    reverse_monotonic: list[bool]
    distinct_basins: list[bool]             # distinct bond graph (or geometry) and both converged below TS
    connects_expected: list[bool]           # matches expected_endpoints bond graphs if given, else distinct_basins
    torsional_screened: list[bool] | None = None


def _irc_exponential_predictor(
    eigenvalues: torch.Tensor,
    cart_modes: torch.Tensor,
    forces: torch.Tensor,
    arc_target: torch.Tensor,
) -> torch.Tensor:
    """Integrate local quadratic gradient flow exactly to a target Cartesian arc length."""
    mode_grad = -(cart_modes.mT @ forces.flatten(1).unsqueeze(-1)).squeeze(-1)
    velocity = (cart_modes @ mode_grad.unsqueeze(-1)).squeeze(-1)
    low = torch.zeros_like(arc_target)
    high = 64.0 * arc_target / velocity.norm(dim=1).clamp_min(1e-12)
    fractions = eigenvalues.new_tensor([0.25, 0.5, 0.75, 1.0])
    curv = eigenvalues[:, :, None]

    def _flow(time: torch.Tensor) -> torch.Tensor:
        tau = time[:, None, None] * fractions
        exponent = -curv * tau
        small = exponent.abs() < 1e-6
        denom = torch.where(small, 1.0, curv)
        gain = torch.where(small, tau, -torch.expm1(exponent.clamp_max(50.0)) / denom)
        return cart_modes @ (-mode_grad[:, :, None] * gain)

    for _ in range(20):
        t_mid = 0.5 * (low + high)
        path = _flow(t_mid)
        arc = path[:, :, 0].norm(dim=1) + path.diff(dim=2).norm(dim=1).sum(dim=1)
        within = arc <= arc_target
        low = torch.where(within, t_mid, low)
        high = torch.where(within, high, t_mid)
    return _flow(low)[:, :, -1].reshape_as(forces)


@torch.no_grad()
def verify_irc(
    backend: PESBackend,
    saddles: Sequence[Any],
    *,
    saddle_hessians: torch.Tensor | None = None,
    saddle_energies: torch.Tensor | Sequence[float] | None = None,
    expected_endpoints: Sequence[tuple[Any, Any] | None] | None = None,
    eps: float = 0.10,
    irc_steps: int = 6,
    hessian_irc_steps: int = 2,
    arc_step: float = 0.08,
    fmax: float = 0.035,
    max_steps: int = 80,
    bond_scale: float = 1.2,
    energy_drop_tol: float = 1e-4,
    min_interatomic_dist: float = 0.45,
    screen_torsions: bool = False,
    default_charge: int = 0,
    default_spin: int = 1,
) -> IRCResult:
    """Verify transition states via batched GPU two-sided mass-weighted Hessian IRC + descent.

    Displaces each saddle along `+/- eps` of its mass-weighted imaginary mode, takes
    `irc_steps` mass-weighted IRC predictor steps (exact local quadratic exponential flow
    using HIP Hessians for the first `hessian_irc_steps`, then mass-weighted steepest descent),
    and finishes both branches with monotonic Hessian Newton-Marquardt minimization.
    Set `screen_torsions=True` to skip launching IRC on purely conformational torsional modes.
    """
    batch, x_ts = Batch.from_structures(
        saddles, device=backend.device, default_charge=default_charge, default_spin=default_spin
    )
    count = batch.batch_size

    if saddle_energies is None and saddle_hessians is None:
        ts_e, _, ts_h = backend.evaluate_energy_forces_and_hessians(batch, x_ts)
    else:
        if saddle_energies is None:
            ts_e, _ = backend.evaluate_energy_forces(batch, x_ts)
        else:
            ts_e = torch.as_tensor(saddle_energies, device=backend.device, dtype=torch.float64).reshape(count)
        if saddle_hessians is None:
            ts_h = backend.evaluate_hessians(batch, x_ts)
        else:
            ts_h = saddle_hessians.to(device=backend.device, dtype=torch.float64)

    torsional_flags = [False] * count
    if screen_torsions:
        for i in range(count):
            n = int(batch.sizes[i].item())
            score = score_imaginary_mode(
                batch.numbers[i, :n],
                x_ts[i, :n],
                ts_h[i, : 3 * n, : 3 * n],
            )
            torsional_flags[i] = score.likely_torsional
    keep_mask = torch.tensor([not flag for flag in torsional_flags], dtype=torch.bool, device=batch.device)

    parent = torch.arange(count, device=batch.device).repeat(2)
    branch = batch.select(parent)
    freq, _, valid, modes = mass_weighted_frequencies(x_ts, batch.atom_mask, batch.masses, ts_h)
    axis = modes[:, :, 0].reshape_as(x_ts) * batch.atom_mask[..., None]
    axis = axis / axis.flatten(1).norm(dim=1).clamp_min(1e-12)[:, None, None]

    origin = x_ts[parent]
    direction = torch.cat((axis, -axis), dim=0)
    x = origin + eps * direction
    energy, force = backend.evaluate_energy_forces(branch, x)
    force = force * branch.atom_mask[..., None]
    ts_energy = ts_e[parent]

    def _launch_ok(coords, e_val, f_val):
        return (
            (e_val < ts_energy - 1e-8)
            & f_val.isfinite().all(dim=(1, 2))
            & (min_interatomic_distances(coords, branch.atom_mask) >= min_interatomic_dist)
        )

    launched = _launch_ok(x, energy, force)
    if not bool(launched.all()):
        retry = origin + 0.5 * eps * direction
        et, ft = backend.evaluate_energy_forces(branch, retry)
        ft = ft * branch.atom_mask[..., None]
        take = ~launched & _launch_ok(retry, et, ft)
        x = torch.where(take[:, None, None], retry, x)
        energy = torch.where(take, et, energy)
        force = torch.where(take[:, None, None], ft, force)
        launched |= take

    downhill = launched & (freq[parent, 0] < 0.0) & valid[parent, 0] & keep_mask[parent]
    x = torch.where(downhill[:, None, None], x, origin)
    energy = torch.where(downhill, energy, ts_energy)
    force = torch.where(downhill[:, None, None], force, 0.0)

    arc = energy.new_full(energy.shape, float(arc_step))
    inv_sqrt_m = branch.masses.clamp_min(1e-12).rsqrt().repeat_interleave(3, dim=1)

    for step in range(irc_steps):
        if step % 2 == 0 and not bool((downhill & (arc > 1e-4)).any()):
            break
        basis_u, valid_modes, dof_mask = rigid_basis(x, branch.atom_mask, masses=branch.masses, mass_weighted=True)
        if step < hessian_irc_steps:
            h = backend.evaluate_hessians(branch, x)
            eigen, vectors = project_and_lift(
                h, basis_u=basis_u, dof_mask=dof_mask, masses=branch.masses, mass_weighted=True
            )
            cart = vectors * inv_sqrt_m[:, :, None] * valid_modes[:, None, :]
            dx = _irc_exponential_predictor(eigen.masked_fill(~valid_modes, 0.0), cart, force, arc).flatten(1)
        else:
            f_mw = force.flatten(1) * inv_sqrt_m * dof_mask
            f_proj = f_mw - (basis_u @ (basis_u.mT @ f_mw.unsqueeze(-1))).squeeze(-1)
            dx = f_proj * inv_sqrt_m
            dx = dx * (arc / dx.norm(dim=1).clamp_min(1e-12))[:, None]
        trial = x + bound_step(dx, x, branch.atom_mask, arc, per_atom=False, min_interatomic_dist=min_interatomic_dist)
        et, ft = backend.evaluate_energy_forces(branch, trial)
        ft = ft * branch.atom_mask[..., None]
        take = downhill & (et <= energy) & ft.isfinite().all(dim=(1, 2))
        x = torch.where(take[:, None, None], trial, x)
        energy = torch.where(take, et, energy)
        force = torch.where(take[:, None, None], ft, force)
        arc = torch.where(take, float(arc_step), arc * 0.5)

    if bool(downhill.any()):
        x, e, f, ok, _ = batched_minimize(backend, branch, x, fmax=fmax, max_steps=max_steps, monotonic=irc_steps > 2)
    else:
        e, f, ok = energy, force, torch.zeros_like(downhill)
    fmax_vals = f.norm(dim=-1).amax(dim=1)
    lower = e < ts_energy - energy_drop_tol
    ok = ok & lower & downhill

    adj = bond_adjacency(branch.numbers, x, branch.atom_mask, bond_scale=bond_scale)
    adj_fwd, adj_rev = adj[:count], adj[count:]
    conv = ok.tolist()
    fwd_conv, rev_conv = conv[:count], conv[count:]
    mono = (downhill & lower & (e <= energy + 1e-4) & (irc_steps > 2)).tolist()
    fwd_mono, rev_mono = mono[:count], mono[count:]
    diff_graph = (adj_fwd != adj_rev).any(dim=(1, 2)).tolist()
    distinct = [diff_graph[i] and fwd_conv[i] and rev_conv[i] for i in range(count)]

    if expected_endpoints is not None:
        if len(expected_endpoints) != count:
            raise ValueError("expected_endpoints must match the number of saddles")
        connects = []
        for i, pair in enumerate(expected_endpoints):
            if pair is None:
                connects.append(distinct[i])
                continue
            z_r, pos_r, _, _ = _unpack_structure(pair[0], default_charge, default_spin)
            z_p, pos_p, _, _ = _unpack_structure(pair[1], default_charge, default_spin)
            n = int(batch.sizes[i].item())
            m_ep = torch.ones((2, n), dtype=torch.bool, device=batch.device)
            z_ep = torch.stack([z_r, z_p]).to(batch.device)
            x_ep = torch.stack([pos_r, pos_p]).to(batch.device)
            a_ep = bond_adjacency(z_ep, x_ep, m_ep, bond_scale=bond_scale)
            af, ar = adj_fwd[i, :n, :n], adj_rev[i, :n, :n]
            match = (torch.equal(af, a_ep[0]) and torch.equal(ar, a_ep[1])) or (
                torch.equal(af, a_ep[1]) and torch.equal(ar, a_ep[0])
            )
            connects.append(fwd_conv[i] and rev_conv[i] and match)
    else:
        connects = list(distinct)

    geoms = branch.unpad(x)
    return IRCResult(
        forward_geometries=geoms[:count],
        reverse_geometries=geoms[count:],
        forward_energies=e[:count],
        reverse_energies=e[count:],
        forward_fmax=fmax_vals[:count],
        reverse_fmax=fmax_vals[count:],
        forward_converged=fwd_conv,
        reverse_converged=rev_conv,
        forward_monotonic=fwd_mono,
        reverse_monotonic=rev_mono,
        distinct_basins=distinct,
        connects_expected=connects,
        torsional_screened=torsional_flags,
    )

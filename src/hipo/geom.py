"""Pure-PyTorch batched Eckart projection, Hessian spectrum, Kabsch alignment, and bond graphs."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

# Exact SI-2019 physical constants.
_EV_J = 1.602176634e-19
_KB_J = 1.380649e-23
_H_JS = 6.62607015e-34
_C_MS = 299792458.0
_AMU_KG = 1.66053906660e-27
_KB_EV = _KB_J / _EV_J
_INVCM_EV = (_H_JS * _C_MS * 100.0) / _EV_J

# Conversion from eV / (amu * A^2) to cm^-1: sqrt(e / (u * 1e-20)) / (2 * pi * c * 100)
FREQ_CONV_CM1 = math.sqrt(_EV_J / (_AMU_KG * 1e-20)) / (2.0 * math.pi * _C_MS * 100.0)
_RIGID_RANK_TOL = 1e-10

# Standard atomic weights (amu), Z = 0..118 (IUPAC / ASE convention).
ATOMIC_MASSES: tuple[float, ...] = (
    1.0, 1.008, 4.002602, 6.94, 9.0121831, 10.81, 12.011, 14.007, 15.999, 18.998403163,
    20.1797, 22.98976928, 24.305, 26.9815385, 28.085, 30.973761998, 32.06, 35.45, 39.948,
    39.0983, 40.078, 44.955908, 47.867, 50.9415, 51.9961, 54.938044, 55.845, 58.933194,
    58.6934, 63.546, 65.38, 69.723, 72.630, 74.921595, 78.971, 79.904, 83.798, 85.4678,
    87.62, 88.90584, 91.224, 92.90637, 95.95, 97.90721, 101.07, 102.90550, 106.42,
    107.8682, 112.414, 114.818, 118.710, 121.760, 127.60, 126.90447, 131.293, 132.90545196,
    137.327, 138.90547, 140.116, 140.90766, 144.242, 144.91276, 150.36, 151.964, 157.25,
    158.92535, 162.500, 164.93033, 167.259, 168.93422, 173.054, 174.9668, 178.49,
    180.94788, 183.84, 186.207, 190.23, 192.217, 195.084, 196.966569, 200.592, 204.38,
    207.2, 208.98040, 208.98243, 209.98715, 222.01758, 223.01974, 226.02541, 227.02775,
    232.0377, 231.03588, 238.02891, 237.04817, 244.06420, 243.06138, 247.07035, 247.07031,
    251.07959, 252.0830, 257.09511, 258.09843, 259.1010, 266.1198, 267.1218, 268.1257,
    269.1286, 270.1334, 277.1519, 278.1563, 281.1645, 282.1691, 285.1771, 286.1822,
    289.1904, 290.1960, 293.2045, 294.2108, 294.2139,
)

# Covalent radii (Angstrom), Z = 0..118 (Cordero et al. / ASE convention).
COVALENT_RADII: tuple[float, ...] = (
    0.20, 0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, 1.66, 1.41, 1.21,
    1.11, 1.07, 1.05, 1.02, 1.06, 2.03, 1.76, 1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26,
    1.24, 1.32, 1.22, 1.22, 1.20, 1.19, 1.20, 1.20, 1.16, 2.20, 1.95, 1.90, 1.75, 1.64,
    1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44, 1.42, 1.39, 1.39, 1.38, 1.39, 1.40, 2.44,
    2.15, 2.07, 2.04, 2.03, 2.01, 1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92, 1.89, 1.90,
    1.87, 1.87, 1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32, 1.45, 1.46, 1.48,
    1.40, 1.50, 1.50, 2.60, 2.21, 2.15, 2.06, 2.00, 1.96, 1.90, 1.87, 1.80, 1.69, 1.66,
    1.68, 1.65, 1.67, 1.73, 1.76, 1.61, 1.57, 1.49, 1.43, 1.41, 1.34, 1.29, 1.28, 1.21,
    1.22, 1.36, 1.43, 1.62, 1.75, 1.65, 1.57,
)


def atomic_masses_for(numbers: torch.Tensor) -> torch.Tensor:
    """Look up standard atomic masses (float64) on the same device as `numbers`."""
    table = torch.tensor(ATOMIC_MASSES, dtype=torch.float64, device=numbers.device)
    return table[numbers.clamp(0, len(ATOMIC_MASSES) - 1)]


def covalent_radii_for(numbers: torch.Tensor) -> torch.Tensor:
    """Look up covalent radii (float64, Angstrom) on the same device as `numbers`."""
    table = torch.tensor(COVALENT_RADII, dtype=torch.float64, device=numbers.device)
    return table[numbers.clamp(0, len(COVALENT_RADII) - 1)]


def _rigid_basis_cols(rigid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Orthonormal basis columns `(B, 3N, 6)` and ranks for the rigid-body span via pivoted MGS."""
    residual = rigid
    basis: list[torch.Tensor] = []
    norms: list[torch.Tensor] = []
    cutoff = None
    for _ in range(rigid.shape[-1]):
        lengths = residual.norm(dim=1)
        largest, pivot = lengths.max(dim=1)
        if cutoff is None:
            cutoff = _RIGID_RANK_TOL * largest[:, None]
        column = residual.gather(2, pivot[:, None, None].expand(-1, rigid.shape[1], 1))
        if basis:
            prev = torch.cat(basis, dim=2)
            column = column - prev @ (prev.mT @ column)
        length = column.norm(dim=1)
        q = (column / length[:, None].clamp_min(1e-30)).masked_fill(length[:, None] <= cutoff[:, None], 0.0)
        basis.append(q)
        norms.append(length)
        residual = residual - q @ (q.mT @ residual)

    lengths_all = torch.cat(norms, dim=1)
    q_all = torch.cat(basis, dim=2)
    rank = (lengths_all > cutoff).sum(dim=1)

    # Exact SVD fallback only for nearly linear molecules near the rank cutoff.
    near_cutoff = ((lengths_all > cutoff * 1e-4) & (lengths_all < cutoff * 100.0)).any(dim=1)
    rows = near_cutoff.nonzero(as_tuple=True)[0]
    if rows.numel():
        u, s, _ = torch.linalg.svd(rigid.index_select(0, rows), full_matrices=False)
        retained = s > _RIGID_RANK_TOL * s[:, :1]
        u = u * retained[:, None]
        q_all = q_all.index_copy(0, rows, u)
        rank = rank.index_copy(0, rows, retained.sum(dim=1))
    return q_all, rank


def rigid_basis(
    positions: torch.Tensor,
    atom_mask: torch.Tensor,
    *,
    masses: torch.Tensor | None = None,
    mass_weighted: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build batched orthonormal rigid-body basis columns `(B, 3N, 6)` for ragged molecules.

    Returns (basis_u, valid_modes_mask, dof_mask). Use with `project_and_lift(..., basis_u=basis_u, dof_mask=dof_mask)`
    for fast O(6 * d^2) Eckart projection instead of O(d^3) dense projector multiplication.
    """
    xyz = positions.double()
    if mass_weighted:
        if masses is None:
            raise ValueError("masses must be provided when mass_weighted=True")
        weights = masses.double().clamp_min(1e-12).sqrt() * atom_mask
    else:
        weights = atom_mask.double()
    mass_sq = weights.square()[..., None]
    center = (xyz * mass_sq).sum(dim=1, keepdim=True) / mass_sq.sum(dim=1, keepdim=True).clamp_min(1e-12)
    eye3 = torch.eye(3, dtype=xyz.dtype, device=xyz.device)
    translation = weights[..., None, None] * eye3
    rel = (xyz - center)[:, :, None, :]
    rotation = torch.linalg.cross(eye3.expand(*rel.shape[:2], 3, 3), rel).mT * weights[..., None, None]
    blocks = [b.flatten(1, 2) for b in (translation, rotation)]
    rigid = torch.cat([b / b.norm(dim=(1, 2), keepdim=True).clamp_min(1e-30) for b in blocks], dim=-1)
    q_all, rank = _rigid_basis_cols(rigid)
    dof_mask = atom_mask.repeat_interleave(3, dim=1)
    n_internal = dof_mask.sum(dim=1) - rank
    valid = torch.arange(q_all.shape[1], device=q_all.device)[None, :] < n_internal[:, None]
    return q_all, valid, dof_mask


def rigid_projector(
    positions: torch.Tensor,
    atom_mask: torch.Tensor,
    *,
    masses: torch.Tensor | None = None,
    mass_weighted: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build batched Eckart internal-coordinate projectors `(B, 3N, 3N)` for ragged molecules.

    Returns (projector, valid_modes_mask, dof_mask).
    """
    basis_u, valid, dof_mask = rigid_basis(positions, atom_mask, masses=masses, mass_weighted=mass_weighted)
    proj = torch.diag_embed(dof_mask.double()) - basis_u @ basis_u.mT
    return 0.5 * (proj + proj.mT), valid, dof_mask


def project_and_lift(
    hessians: torch.Tensor,
    projector: torch.Tensor | None = None,
    *,
    basis_u: torch.Tensor | None = None,
    dof_mask: torch.Tensor | None = None,
    masses: torch.Tensor | None = None,
    mass_weighted: bool = False,
    eigh_fp32: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project Hessians onto the internal subspace, lift nullspace above the spectrum, and diagonalize.

    Pass either `basis_u` (+ optional `dof_mask`) from `rigid_basis` for fast O(6 * d^2) low-rank
    Eckart projection, or a dense `projector` `(B, 3N, 3N)` (e.g. perpendicular NEB projector).
    """
    if projector is None and basis_u is None:
        raise ValueError("Provide either projector or basis_u")
    h = 0.5 * (hessians.double() + hessians.double().mT)
    if mass_weighted:
        if masses is None:
            raise ValueError("masses must be provided when mass_weighted=True")
        inv_sqrt_m = masses.double().clamp_min(1e-12).rsqrt().repeat_interleave(3, dim=1)
        h = h * inv_sqrt_m[:, :, None] * inv_sqrt_m[:, None, :]
    if basis_u is not None:
        u = basis_u.double()
        if dof_mask is not None:
            dmask = dof_mask.double()
            h = h * dmask[:, :, None] * dmask[:, None, :]
        h_u = h @ u
        corr = (h_u - 0.5 * (u @ (u.mT @ h_u))) @ u.mT
        h = h - (corr + corr.mT)
        complement = u @ u.mT
        if dof_mask is not None:
            complement = complement + torch.diag_embed((~dof_mask).double())
    else:
        assert projector is not None
        p = projector.double()
        h = p @ h @ p
        eye = torch.eye(h.shape[-1], device=h.device, dtype=h.dtype)
        complement = eye - p
    if eigh_fp32 is None:
        eigh_fp32 = h.device.type == "cuda"
    norm = h.norm(dim=(1, 2))
    if eigh_fp32:
        bound = torch.minimum(norm, h.abs().sum(dim=-1).amax(dim=-1))
        shift = 1.1 * bound.clamp_min(1e-6)
    else:
        shift = 2.0 * norm + 100.0
    h = h + shift[:, None, None] * complement
    h = 0.5 * (h + h.mT)
    values, vectors = torch.linalg.eigh(h.float() if eigh_fp32 else h)
    return values.double(), vectors.double()


def mass_weighted_frequencies(
    positions: torch.Tensor,
    atom_mask: torch.Tensor,
    masses: torch.Tensor,
    hessians: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute signed harmonic frequencies (cm^-1, negative = imaginary) and Cartesian modes.

    Returns (freqs_cm1, mw_eigvecs, valid_mask, cart_modes).
    """
    basis_u, valid, dof_mask = rigid_basis(positions, atom_mask, masses=masses, mass_weighted=True)
    eigvals, eigvecs = project_and_lift(
        hessians, basis_u=basis_u, dof_mask=dof_mask, masses=masses, mass_weighted=True
    )
    freqs = eigvals.sign() * eigvals.abs().sqrt() * FREQ_CONV_CM1
    inv_sqrt_m = masses.double().clamp_min(1e-12).rsqrt().repeat_interleave(3, dim=1)
    cart_modes = eigvecs * inv_sqrt_m[:, :, None]
    return freqs.masked_fill(~valid, 0.0), eigvecs, valid, cart_modes


@dataclass
class ModeScore:
    """Bond-stretch vs conformational-torsion score for a saddle's imaginary normal mode."""

    lowest_freq_cm1: float
    bond_stretch_frac: float
    max_bond_rate: float
    max_contact_rate: float
    likely_torsional: bool


@torch.no_grad()
def score_imaginary_mode(
    numbers: torch.Tensor,
    positions: torch.Tensor,
    hessian: torch.Tensor,
    *,
    cov_scale: float = 1.25,
    contact_scale: float = 2.2,
) -> ModeScore:
    """Classify whether the lowest mass-weighted mode is bond-reactive or a conformational torsion.

    Computes the squared projection of the lowest mass-weighted eigenvector onto the covalent
    bond-distance Jacobian (`bond_stretch_frac`) and the maximum relative distance change rates
    across covalent bonds (`<= cov_scale * (r_i + r_j)`) and nonbonded contacts (`<= contact_scale`).
    """
    z = torch.as_tensor(numbers, dtype=torch.long).reshape(-1)
    pos = torch.as_tensor(positions, dtype=torch.float64, device=z.device).reshape(-1, 3)
    n = len(z)
    h = torch.as_tensor(hessian, dtype=torch.float64, device=z.device).reshape(1, 3 * n, 3 * n)
    mask = torch.ones((1, n), dtype=torch.bool, device=z.device)
    masses = atomic_masses_for(z)[None, :]
    freqs, mw_evecs, valid, _ = mass_weighted_frequencies(pos[None], mask, masses, h)
    if not bool(valid[0, 0]):
        return ModeScore(0.0, 0.0, 0.0, 0.0, True)

    lowest_freq = float(freqs[0, 0].item())
    mode_mw = mw_evecs[0, :, 0]
    sqrt_m = masses[0].clamp_min(1e-12).sqrt().repeat_interleave(3)
    disp = (mode_mw / sqrt_m).reshape(n, 3)
    disp = disp / disp.norm().clamp_min(1e-12)

    ia, ib = torch.triu_indices(n, n, offset=1, device=z.device)
    delta = pos[ib] - pos[ia]
    dists = delta.norm(dim=-1)
    if bool((dists == 0.0).any()):
        raise ValueError("Distance derivatives are undefined for coincident atoms")
    unit = delta / dists[:, None]
    radii = covalent_radii_for(z)
    radius_sums = radii[ia] + radii[ib]
    bonds = dists <= cov_scale * radius_sums
    contacts = ~bonds & (dists <= contact_scale * radius_sums)

    rates = (unit * (disp[ib] - disp[ia])).sum(dim=-1).abs() / radius_sums
    max_bond_rate = float(rates[bonds].max().item()) if bool(bonds.any()) else 0.0
    max_contact_rate = float(rates[contacts].max().item()) if bool(contacts.any()) else 0.0

    bond_stretch_frac = 0.0
    if bool(bonds.any()):
        b_i, b_j, b_u = ia[bonds], ib[bonds], unit[bonds]
        n_bonds = int(b_i.numel())
        rows = torch.arange(n_bonds, device=z.device)
        jac = torch.zeros((n_bonds, n, 3), dtype=torch.float64, device=z.device)
        jac[rows, b_i] = -b_u
        jac[rows, b_j] = b_u
        jac_mw = jac.reshape(n_bonds, 3 * n) / sqrt_m[None, :]
        _, singular, vh = torch.linalg.svd(jac_mw, full_matrices=False)
        rank_tol = torch.finfo(jac_mw.dtype).eps * max(jac_mw.shape) * singular[0]
        proj = vh[singular > rank_tol] @ mode_mw
        bond_stretch_frac = float((proj @ proj).clamp(0.0, 1.0).item())

    likely_torsional = bond_stretch_frac < 0.08 and max_bond_rate < 0.08 and max_contact_rate < 0.12
    return ModeScore(
        lowest_freq_cm1=lowest_freq,
        bond_stretch_frac=bond_stretch_frac,
        max_bond_rate=max_bond_rate,
        max_contact_rate=max_contact_rate,
        likely_torsional=likely_torsional,
    )


def is_reactive_mode(
    numbers: torch.Tensor,
    positions: torch.Tensor,
    hessian: torch.Tensor,
    *,
    imag_freq_thresh_cm1: float = -25.0,
    cov_scale: float = 1.25,
    contact_scale: float = 2.2,
) -> bool:
    """Return True if the saddle has an imaginary mode below threshold that is not purely torsional."""
    score = score_imaginary_mode(numbers, positions, hessian, cov_scale=cov_scale, contact_scale=contact_scale)
    return score.lowest_freq_cm1 < imag_freq_thresh_cm1 and not score.likely_torsional


def trust_damping(
    numerator: torch.Tensor,
    curvature: torch.Tensor,
    radius: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
    iterations: int = 20,
) -> torch.Tensor:
    """Bisect per-row Levenberg-Marquardt damping so ||numerator / (curvature + d)|| <= radius."""
    for _ in range(iterations):
        mid = 0.5 * (low + high)
        too_long = (numerator / (curvature + mid[:, None]).clamp_min(1e-30)).norm(dim=1) > radius
        low = torch.where(too_long, mid, low)
        high = torch.where(too_long, high, mid)
    return high


def min_interatomic_distances(positions: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
    """Minimum distinct-atom pairwise distance per molecule in a padded batch."""
    valid = atom_mask[:, :, None] & atom_mask[:, None, :]
    valid = valid & ~torch.eye(positions.shape[1], dtype=torch.bool, device=positions.device)[None]
    return torch.cdist(positions, positions).masked_fill(~valid, torch.inf).amin(dim=(1, 2))


def bound_step(
    dx: torch.Tensor,
    positions: torch.Tensor,
    atom_mask: torch.Tensor,
    radius: torch.Tensor,
    *,
    per_atom: bool = True,
    min_interatomic_dist: float = 0.45,
) -> torch.Tensor:
    """Cap step magnitude and backtrack up to 3x if atoms would clash."""
    dx_3d = dx.reshape_as(positions) * atom_mask[..., None]
    dx_3d = torch.where(dx_3d.isfinite().all(dim=(1, 2))[:, None, None], dx_3d, 0.0)
    norm = dx_3d.norm(dim=-1).amax(dim=-1) if per_atom else dx_3d.flatten(1).norm(dim=-1)
    scale = (radius / norm.clamp_min(1e-12)).clamp_max(1.0)
    dx_3d = dx_3d * scale[:, None, None]
    for _ in range(3):
        safe = min_interatomic_distances(positions + dx_3d, atom_mask) >= min_interatomic_dist
        if bool(safe.all()):
            return dx_3d
        dx_3d = torch.where(safe[:, None, None], dx_3d, 0.5 * dx_3d)
    safe = min_interatomic_distances(positions + dx_3d, atom_mask) >= min_interatomic_dist
    return torch.where(safe[:, None, None], dx_3d, 0.0)


def kabsch_align(mobile: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Align mobile `(N, 3)` onto target `(N, 3)` minimizing RMSD (pure PyTorch)."""
    m = mobile.double()
    t = target.double()
    c_t = t.mean(dim=0, keepdim=True)
    p = m - m.mean(dim=0, keepdim=True)
    q = t - c_t
    u, _, vh = torch.linalg.svd(p.T @ q)
    sign = -1.0 if float(torch.linalg.det(vh.T @ u.T)) < 0.0 else 1.0
    diag = torch.tensor([1.0, 1.0, sign], dtype=m.dtype, device=m.device)
    rot = vh.T @ torch.diag(diag) @ u.T
    return (p @ rot.T + c_t).to(mobile.dtype)


def bond_adjacency(
    numbers: torch.Tensor,
    positions: torch.Tensor,
    atom_mask: torch.Tensor,
    *,
    bond_scale: float = 1.2,
    min_dist: float = 0.4,
) -> torch.Tensor:
    """Batched covalent bond adjacency tensor `(B, N, N)` (bool)."""
    radii = covalent_radii_for(numbers)
    dists = torch.cdist(positions.double(), positions.double())
    valid = atom_mask[:, :, None] & atom_mask[:, None, :]
    valid = valid & ~torch.eye(positions.shape[1], dtype=torch.bool, device=positions.device)[None]
    cutoff = bond_scale * (radii[:, :, None] + radii[:, None, :])
    return valid & (dists > min_dist) & (dists <= cutoff)


def deduplicate(
    numbers_list: list[torch.Tensor],
    positions_list: list[torch.Tensor],
    energies: torch.Tensor | list[float],
    fmax_list: torch.Tensor | list[float] | None = None,
    *,
    energy_tol_eV: float = 0.005,
    dist_max_tol_A: float = 0.05,
    dist_mean_tol_A: float = 0.02,
) -> list[list[int]]:
    """Cluster duplicate structures by composition, energy window, and sorted element-pair distances.

    Returns groups of indices sorted by energy, with each group ordered so the
    lowest-fmax (or lowest-energy) representative is first.
    """
    e_vals = energies.detach().cpu().tolist() if torch.is_tensor(energies) else [float(v) for v in energies]
    f_vals = (
        fmax_list.detach().cpu().tolist()
        if torch.is_tensor(fmax_list)
        else ([float(v) for v in fmax_list] if fmax_list is not None else [0.0] * len(e_vals))
    )

    descriptors: list[torch.Tensor] = []
    comp_keys: list[tuple[int, ...]] = []
    for z, pos in zip(numbers_list, positions_list, strict=True):
        z_cpu = torch.as_tensor(z, dtype=torch.long).cpu()
        p_cpu = torch.as_tensor(pos, dtype=torch.float64).cpu()
        comp_keys.append(tuple(sorted(z_cpu.tolist())))
        n = len(z_cpu)
        if n < 2:
            descriptors.append(torch.empty(0, dtype=torch.float64))
            continue
        ia, ib = torch.triu_indices(n, n, offset=1)
        d = (p_cpu[ia] - p_cpu[ib]).norm(dim=-1)
        lo = torch.minimum(z_cpu[ia], z_cpu[ib])
        hi = torch.maximum(z_cpu[ia], z_cpu[ib])
        # Lexicographic sort by (min_Z, max_Z, distance)
        order = sorted(range(len(d)), key=lambda k: (int(lo[k]), int(hi[k]), float(d[k])))
        descriptors.append(d[order])

    order_e = sorted((i for i, e in enumerate(e_vals) if math.isfinite(e)), key=lambda i: e_vals[i])
    groups: list[list[int]] = []
    for i in order_e:
        for group in reversed(groups):
            j = group[0]
            if e_vals[i] - e_vals[j] > energy_tol_eV:
                groups.append([i])
                break
            if comp_keys[i] == comp_keys[j]:
                diff = (descriptors[i] - descriptors[j]).abs()
                max_d = float(diff.max().item()) if diff.numel() else 0.0
                mean_d = float(diff.mean().item()) if diff.numel() else 0.0
                if max_d <= dist_max_tol_A and mean_d <= dist_mean_tol_A:
                    group.append(i)
                    break
        else:
            groups.append([i])

    for group in groups:
        group.sort(key=lambda idx: (f_vals[idx], e_vals[idx], idx))
    return sorted(groups, key=lambda g: e_vals[g[0]])


@dataclass
class ThermoResult:
    """Batched ideal-gas Grimme quasi-RRHO thermochemistry (energies in eV, entropies in eV/K)."""

    energy_eV: torch.Tensor
    zpe_eV: torch.Tensor
    enthalpy_eV: torch.Tensor
    entropy_rrho_eV_K: torch.Tensor
    entropy_qrrho_eV_K: torch.Tensor
    gibbs_rrho_eV: torch.Tensor
    gibbs_qrrho_eV: torch.Tensor
    n_imag: torch.Tensor


@torch.no_grad()
def quasi_rrho_thermo(
    positions: torch.Tensor,
    atom_mask: torch.Tensor,
    masses: torch.Tensor,
    energies_eV: torch.Tensor,
    freqs_cm1: torch.Tensor,
    valid_modes: torch.Tensor,
    *,
    spins: torch.Tensor | None = None,
    symmetry_numbers: torch.Tensor | int = 1,
    temperature_K: float = 298.15,
    pressure_Pa: float = 100_000.0,
    reference_cm1: float = 100.0,
    noise_cm1: float = 1.0,
) -> ThermoResult:
    """Pure-PyTorch batched ideal-gas Grimme (2012) quasi-RRHO thermochemistry (Bav=1e-44 kg m^2)."""
    xyz = positions.double()
    m = masses.double() * atom_mask
    e_elec = energies_eV.double()
    b, dev, dt = len(xyz), xyz.device, torch.float64
    t = float(temperature_K)
    kbt_j, kbt_ev = _KB_J * t, _KB_EV * t

    total_m = m.sum(dim=1)
    com = (xyz * m[..., None]).sum(dim=1, keepdim=True) / total_m.clamp_min(1e-12)[:, None, None]
    r = (xyz - com) * atom_mask[..., None]
    eye3 = torch.eye(3, device=dev, dtype=dt)
    inertia = (m * r.square().sum(dim=-1)).sum(dim=1)[:, None, None] * eye3 - torch.einsum("bi,bia,bic->bac", m, r, r)
    mom = torch.linalg.eigvalsh(0.5 * (inertia + inertia.mT)).clamp_min(0.0) * (_AMU_KG * 1e-20)
    n_atoms = atom_mask.sum(dim=1)
    is_mono = n_atoms <= 1
    is_lin = (~is_mono) & (mom[:, 0] < torch.maximum(mom[:, 2] * 1e-8, mom.new_full((b,), 1e-10 * _AMU_KG * 1e-20)))

    sigma = torch.as_tensor(symmetry_numbers, device=dev, dtype=dt).expand(b)
    mult = torch.ones(b, device=dev, dtype=dt) if spins is None else spins.double().clamp_min(1.0)
    s_trans = _KB_EV * (2.5 + torch.log(((2.0 * math.pi * (total_m * _AMU_KG) * kbt_j / _H_JS**2) ** 1.5) * (kbt_j / pressure_Pa)))
    rot_pref = 8.0 * math.pi**2 * kbt_j / _H_JS**2
    s_rot_lin = _KB_EV * (1.0 + torch.log((rot_pref * mom[:, 2].clamp_min(1e-80)) / sigma))
    s_rot_nl = _KB_EV * (1.5 + torch.log((math.sqrt(math.pi) * (mom.clamp_min(1e-80).prod(dim=1).sqrt()) / sigma) * (rot_pref**1.5)))
    s_rot = torch.where(is_mono, 0.0, torch.where(is_lin, s_rot_lin, s_rot_nl))
    h_tr = torch.where(is_mono, 2.5, torch.where(is_lin, 3.5, 4.0)) * kbt_ev
    s_elec = _KB_EV * torch.log(mult)

    stable = valid_modes & (freqs_cm1 > noise_cm1)
    n_imag = (valid_modes & (freqs_cm1 < -noise_cm1)).sum(dim=1)
    w_cm = freqs_cm1.double().clamp_min(1e-12)
    eps_ev = w_cm * _INVCM_EV
    x = eps_ev / kbt_ev
    ex = torch.exp(-x)
    omex = (-torch.expm1(-x)).clamp_min(1e-300)
    zpe = (0.5 * eps_ev * stable).sum(dim=1)
    h_vib = (eps_ev * ex / omex * stable).sum(dim=1)
    s_harm = _KB_EV * (x * ex / omex - torch.log(omex))
    nu_hz = w_cm * (_C_MS * 100.0)
    mu = _H_JS / (8.0 * math.pi**2 * nu_hz)
    mu_eff = (mu * 1e-44) / (mu + 1e-44)
    s_rotor = _KB_EV * (0.5 + 0.5 * torch.log(8.0 * math.pi**3 * mu_eff * kbt_j / _H_JS**2))
    weight = 1.0 / (1.0 + (reference_cm1 / w_cm) ** 4)
    s_vib_rrho = (s_harm * stable).sum(dim=1)
    s_vib_qrrho = ((weight * s_harm + (1.0 - weight) * s_rotor) * stable).sum(dim=1)

    enthalpy = e_elec + zpe + h_tr + h_vib
    s_rrho = s_trans + s_rot + s_elec + s_vib_rrho
    s_qrrho = s_trans + s_rot + s_elec + s_vib_qrrho
    return ThermoResult(e_elec, zpe, enthalpy, s_rrho, s_qrrho, enthalpy - t * s_rrho, enthalpy - t * s_qrrho, n_imag)

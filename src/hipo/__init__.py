"""HIPO: Minimal pure-PyTorch GPU-batched Hessian optimization & TS search for HIP."""

from __future__ import annotations

from typing import Any, Sequence

import torch

from .backend import (
    DEFAULT_HIP_ORB_FILENAME,
    DEFAULT_HIP_ORB_REPO,
    DEFAULT_HIP_REPO,
    DEFAULT_HIP_REPO_TYPE,
    DEFAULT_HIP_UMA_FILENAME,
    DEFAULT_HIP_UMA_REPO,
    AnalyticBackend,
    Batch,
    ChunkedBackend,
    EvaluationStats,
    HIPOrbBackend,
    HIPUMABackend,
    PESBackend,
)
from .geom import (
    ATOMIC_MASSES,
    COVALENT_RADII,
    FREQ_CONV_CM1,
    ModeScore,
    ThermoResult,
    bond_adjacency,
    deduplicate,
    is_reactive_mode,
    kabsch_align,
    mass_weighted_frequencies,
    project_and_lift,
    quasi_rrho_thermo,
    rigid_basis,
    rigid_projector,
    score_imaginary_mode,
)
from .irc import IRCResult, verify_irc
from .neb import NEBResult, coordinate_direction, idpp_interpolate, neb_search, single_ended_neb
from .solvers import (
    MinimizeResult,
    SaddleResult,
    SaddleSolver,
    batched_minimize,
    minimize,
    partitioned_rfo_step,
    prfo_search,
    seed_soft_modes,
)


@torch.no_grad()
def vibrational_frequencies(
    backend: PESBackend,
    structures: Sequence[Any],
    *,
    default_charge: int = 0,
    default_spin: int = 1,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Compute signed harmonic vibrational frequencies (cm^-1) and Hessians for a batch."""
    batch, x0 = Batch.from_structures(
        structures, device=backend.device, default_charge=default_charge, default_spin=default_spin
    )
    hessians = backend.evaluate_hessians(batch, x0)
    freqs, _, valid, _ = mass_weighted_frequencies(x0, batch.atom_mask, batch.masses, hessians)
    return [freqs[i, valid[i]].detach().clone() for i in range(batch.batch_size)], hessians


@torch.no_grad()
def thermochemistry(
    backend: PESBackend,
    structures: Sequence[Any],
    *,
    energies_eV: torch.Tensor | Sequence[float] | None = None,
    hessians: torch.Tensor | None = None,
    symmetry_numbers: torch.Tensor | int = 1,
    temperature_K: float = 298.15,
    pressure_Pa: float = 100_000.0,
    reference_cm1: float = 100.0,
    noise_cm1: float = 1.0,
    default_charge: int = 0,
    default_spin: int = 1,
) -> ThermoResult:
    """Compute batched GPU Grimme quasi-RRHO thermochemistry (ZPE, H, S, G) in one pass."""
    batch, x0 = Batch.from_structures(
        structures, device=backend.device, default_charge=default_charge, default_spin=default_spin
    )
    if energies_eV is None and hessians is None:
        e, _, h = backend.evaluate_energy_forces_and_hessians(batch, x0)
    else:
        e = (
            backend.evaluate_energy_forces(batch, x0)[0]
            if energies_eV is None
            else torch.as_tensor(energies_eV, device=backend.device, dtype=torch.float64).reshape(batch.batch_size)
        )
        h = backend.evaluate_hessians(batch, x0) if hessians is None else hessians.to(device=backend.device, dtype=torch.float64)
    freqs, _, valid, _ = mass_weighted_frequencies(x0, batch.atom_mask, batch.masses, h)
    return quasi_rrho_thermo(
        x0,
        batch.atom_mask,
        batch.masses,
        e,
        freqs,
        valid,
        spins=batch.spins,
        symmetry_numbers=symmetry_numbers,
        temperature_K=temperature_K,
        pressure_Pa=pressure_Pa,
        reference_cm1=reference_cm1,
        noise_cm1=noise_cm1,
    )


__all__ = [
    # Backends
    "AnalyticBackend",
    "Batch",
    "ChunkedBackend",
    "DEFAULT_HIP_ORB_FILENAME",
    "DEFAULT_HIP_ORB_REPO",
    "DEFAULT_HIP_REPO",
    "DEFAULT_HIP_REPO_TYPE",
    "DEFAULT_HIP_UMA_FILENAME",
    "DEFAULT_HIP_UMA_REPO",
    "EvaluationStats",
    "HIPOrbBackend",
    "HIPUMABackend",
    "PESBackend",
    # Geometry & vibrational analysis
    "ATOMIC_MASSES",
    "COVALENT_RADII",
    "FREQ_CONV_CM1",
    "ModeScore",
    "ThermoResult",
    "bond_adjacency",
    "deduplicate",
    "is_reactive_mode",
    "kabsch_align",
    "mass_weighted_frequencies",
    "project_and_lift",
    "quasi_rrho_thermo",
    "rigid_basis",
    "rigid_projector",
    "score_imaginary_mode",
    "thermochemistry",
    "vibrational_frequencies",
    # Geometry optimization & P-RFO saddle search
    "MinimizeResult",
    "SaddleResult",
    "SaddleSolver",
    "batched_minimize",
    "minimize",
    "partitioned_rfo_step",
    "prfo_search",
    "seed_soft_modes",
    # Double-ended & single-ended Hessian NEB / climbing string
    "NEBResult",
    "coordinate_direction",
    "idpp_interpolate",
    "neb_search",
    "single_ended_neb",
    # Batched Hessian IRC verification
    "IRCResult",
    "verify_irc",
]

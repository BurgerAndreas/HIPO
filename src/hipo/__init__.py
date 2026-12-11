"""HIPO: Minimal pure-PyTorch GPU-batched Hessian optimization & TS search for HIP."""

from __future__ import annotations

from typing import Any, Sequence

import torch

from .backend import (
    DEFAULT_HIP_UMA_FILENAME,
    DEFAULT_HIP_UMA_REPO,
    DEFAULT_HIP_UMA_SHA256,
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
    bond_adjacency,
    deduplicate,
    kabsch_align,
    mass_weighted_frequencies,
    project_and_lift,
    rigid_projector,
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


__all__ = [
    # Backends
    "AnalyticBackend",
    "Batch",
    "ChunkedBackend",
    "DEFAULT_HIP_UMA_FILENAME",
    "DEFAULT_HIP_UMA_REPO",
    "DEFAULT_HIP_UMA_SHA256",
    "EvaluationStats",
    "HIPOrbBackend",
    "HIPUMABackend",
    "PESBackend",
    # Geometry & vibrational analysis
    "ATOMIC_MASSES",
    "COVALENT_RADII",
    "FREQ_CONV_CM1",
    "bond_adjacency",
    "deduplicate",
    "kabsch_align",
    "mass_weighted_frequencies",
    "project_and_lift",
    "rigid_projector",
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

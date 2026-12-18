"""HIPO Large-System Subpackage: O(N) sparse HIP Hessians, Krylov relaxation, HIP-Davidson NMA, and SLQ thermo."""

from __future__ import annotations

from .nma import NMAResult, SpectralKrylovPreconditioner, davidson_nma, lanczos_nma
from .relax import LargeRelaxResult, krylov_lanczos_basis, krylov_spectral_step, relax_large
from .slq import SLQThermoResult, slq_thermo, spectral_thermo_per_mode
from .sparse import FDHVPOperator, SparseBlockHessian, SparseHIPUMABackend, project_out, rigid_basis_large

__all__ = [
    # Sparse Hessians & large-system operators
    "FDHVPOperator",
    "SparseBlockHessian",
    "SparseHIPUMABackend",
    "project_out",
    "rigid_basis_large",
    # Krylov geometry relaxation (KNM & KNM-LBFGS)
    "LargeRelaxResult",
    "krylov_lanczos_basis",
    "krylov_spectral_step",
    "relax_large",
    # Normal Mode Analysis (Sparse Lanczos & HIP-Davidson)
    "NMAResult",
    "SpectralKrylovPreconditioner",
    "davidson_nma",
    "lanczos_nma",
    # Stochastic Lanczos Quadrature vibrational thermodynamics
    "SLQThermoResult",
    "slq_thermo",
    "spectral_thermo_per_mode",
]

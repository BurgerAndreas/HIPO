"""Large-system sparse Hessian workflows using `hipo.large` (pure PyTorch, zero ASE/NumPy/SciPy).

Demonstrates all four large-system algorithms:
  1. `relax_large(..., method="knm_lbfgs")` — Krylov Newton-Marquardt preconditioned L-BFGS
  2. `lanczos_nma(...)` — sparse HIP lowest-k normal modes
  3. `davidson_nma(...)` — HIP-Davidson exact matrix-free FD-HVP modes to certified residual
  4. `slq_thermo(...)` — Stochastic Lanczos Quadrature vibrational thermodynamics & specific heat

Usage:
  # Self-contained synthetic demo (zero downloads, runs in ~1 s on CPU or GPU):
  python examples/large_system.py

  # Real large molecule / protein on GPU with auto-downloaded HIP-UMA v2:
  python examples/large_system.py --xyz path/to/structure.xyz --charge 0 --spin 1 --readout-cutoff 8.0
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch

from hipo.geom import atomic_masses_for
from hipo.large import (
    FDHVPOperator,
    SparseBlockHessian,
    SparseHIPUMABackend,
    davidson_nma,
    lanczos_nma,
    relax_large,
    slq_thermo,
)

_SYMBOLS = (
    "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe",
)
_SYMBOL_TO_Z = {sym: z for z, sym in enumerate(_SYMBOLS) if sym}


def read_xyz(path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Minimal pure-PyTorch XYZ reader (no ASE)."""
    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    n = int(lines[0])
    numbers, coords = [], []
    for ln in lines[2 : 2 + n]:
        parts = ln.split()
        sym = parts[0]
        numbers.append(int(sym) if sym.isdigit() else _SYMBOL_TO_Z[sym])
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return torch.tensor(numbers, dtype=torch.long), torch.tensor(coords, dtype=torch.float64)


def build_synthetic_helix(n_atoms: int = 24):
    """Build a 3D E(3)-invariant helical spring network for zero-download CPU/GPU testing."""
    numbers = torch.tensor([6 if i % 3 == 0 else (7 if i % 3 == 1 else 8) for i in range(n_atoms)], dtype=torch.long)
    pos_eq = torch.tensor(
        [[1.8 * math.cos(0.7 * i), 1.8 * math.sin(0.7 * i), 1.15 * i] for i in range(n_atoms)],
        dtype=torch.float64,
    )
    idx_i, idx_j, r0_list, k_list = [], [], [], []
    for i in range(n_atoms):
        for off, k in ((1, 18.0), (2, 6.0), (3, 3.0), (4, 1.5)):
            j = i + off
            if j < n_atoms:
                idx_i.append(i)
                idx_j.append(j)
                r0_list.append(float((pos_eq[j] - pos_eq[i]).norm().item()))
                k_list.append(k)
    ti = torch.tensor(idx_i, dtype=torch.long)
    tj = torch.tensor(idx_j, dtype=torch.long)
    tr0 = torch.tensor(r0_list, dtype=torch.float64)
    tk = torch.tensor(k_list, dtype=torch.float64)

    def energy_fn(pos: torch.Tensor) -> torch.Tensor:
        dev = pos.device
        dr = (pos[tj.to(dev)] - pos[ti.to(dev)]).norm(dim=-1) - tr0.to(dev)
        return (0.5 * tk.to(dev) * dr.square() + 2.0 * dr.pow(4)).sum()

    masses = atomic_masses_for(numbers)

    def eval_ef(pos: torch.Tensor) -> tuple[float, torch.Tensor]:
        with torch.enable_grad():
            x = pos.detach().clone().requires_grad_(True)
            e = energy_fn(x)
            f = -torch.autograd.grad(e, x)[0]
        return float(e.item()), f.detach()

    def eval_sparse_h(pos: torch.Tensor) -> SparseBlockHessian:
        with torch.enable_grad():
            h = torch.autograd.functional.hessian(energy_fn, pos.detach().clone(), vectorize=True)
        h = h.reshape(3 * n_atoms, 3 * n_atoms)
        return SparseBlockHessian.from_dense(0.5 * (h + h.T).detach(), masses)

    gen = torch.Generator().manual_seed(0)
    pos_init = pos_eq + 0.12 * torch.randn(pos_eq.shape, generator=gen, dtype=torch.float64)
    return numbers, pos_init, masses, eval_ef, eval_sparse_h


def main() -> None:
    parser = argparse.ArgumentParser(description="hipo.large sparse Hessian relaxation, NMA, and SLQ thermo demo")
    parser.add_argument("--xyz", default=None, help="Optional XYZ file for real GPU HIP-UMA run (omit for synthetic demo)")
    parser.add_argument("--n-atoms", type=int, default=24, help="Atom count for synthetic demo")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--spin", type=int, default=1)
    parser.add_argument("--readout-cutoff", type=float, default=8.0, help="Sparse HIP-UMA readout cutoff (A)")
    parser.add_argument("--uma-checkpoint", default=None)
    parser.add_argument("--hip-checkpoint", default=None)
    parser.add_argument("--fmax", type=float, default=1e-4)
    parser.add_argument("--k-modes", type=int, default=6)
    parser.add_argument("--n-probes", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=298.15)
    args = parser.parse_args()

    if args.xyz is None:
        numbers, pos0, masses, eval_ef, eval_sparse_h = build_synthetic_helix(args.n_atoms)
        dev = torch.device(args.device)
        numbers, pos0, masses = numbers.to(dev), pos0.to(dev), masses.to(dev)
        print(f"Running synthetic hipo.large demo ({len(numbers)} atoms on {dev})")
    else:
        numbers, pos0 = read_xyz(args.xyz)
        backend = SparseHIPUMABackend.from_pretrained(
            device=args.device,
            uma_checkpoint=args.uma_checkpoint,
            hip_checkpoint=args.hip_checkpoint,
        )
        numbers, pos0 = numbers.to(backend.device), pos0.to(backend.device)
        masses = atomic_masses_for(numbers)
        eval_ef = lambda p: backend.evaluate_energy_forces(numbers, p, charge=args.charge, spin=args.spin)
        eval_sparse_h = lambda p: backend.evaluate_sparse_hessian(
            numbers, p, charge=args.charge, spin=args.spin, readout_cutoff=args.readout_cutoff
        )
        print(f"Loaded {args.xyz} ({len(numbers)} atoms) with SparseHIPUMABackend on {backend.device}")

    # 1. Krylov-NM Preconditioned L-BFGS geometry relaxation
    t0 = time.perf_counter()
    rel = relax_large(
        eval_ef,
        eval_sparse_h,
        pos0,
        method="knm_lbfgs",
        fmax_tol=args.fmax,
        max_steps=120,
        refresh_every=25,
        krylov_m=min(60, 3 * len(numbers) - 6),
    )
    print(
        f"\n[1] relax_large (knm_lbfgs, {time.perf_counter() - t0:.2f}s): "
        f"converged={rel.converged} steps={rel.steps} n_ef={rel.n_ef} n_hess={rel.n_hess} "
        f"fmax={rel.fmax:.5f} eV/A E={rel.energy_eV:.6f} eV"
    )

    # 2. Sparse HIP Lanczos lowest-k normal modes
    t1 = time.perf_counter()
    sp_h = eval_sparse_h(rel.positions)
    lan = lanczos_nma(sp_h, rel.positions, k=args.k_modes)
    print(
        f"\n[2] lanczos_nma ({time.perf_counter() - t1:.2f}s, sparse={sp_h.memory_mb:.2f} MB, pairs={sp_h.n_pairs}): "
        f"freqs_cm1={[round(float(w), 1) for w in lan.frequencies_cm1.tolist()]}"
    )

    # 3. HIP-Davidson exact matrix-free FD-HVP modes (preconditioned by sparse HIP)
    t2 = time.perf_counter()
    fd_op = FDHVPOperator(lambda p: eval_ef(p)[1], rel.positions, masses=masses, mass_weighted=True, eps=1e-3)
    dav = davidson_nma(
        fd_op,
        rel.positions,
        masses,
        k=args.k_modes,
        tol=2e-4,
        sp_H_precond=sp_h,
        max_hvps=120,
    )
    print(
        f"\n[3] davidson_nma ({time.perf_counter() - t2:.2f}s): "
        f"converged={dav.converged} hvps={dav.n_matvecs} max_res={float(dav.residuals.max()):.2e} "
        f"freqs_cm1={[round(float(w), 1) for w in dav.frequencies_cm1.tolist()]}"
    )

    # 4. Stochastic Lanczos Quadrature vibrational thermodynamics (deflating exact lowest-k modes)
    t3 = time.perf_counter()
    thermo = slq_thermo(
        sp_h,
        rel.positions,
        temperature_K=args.temperature,
        n_probes=args.n_probes,
        lanczos_steps=min(120, 3 * len(numbers) - 6 - args.k_modes),
        deflate_vecs=dav.eigenvectors_mw,
        deflate_vals=dav.eigenvalues,
    )
    print(
        f"\n[4] slq_thermo @ {args.temperature:.2f} K ({time.perf_counter() - t3:.2f}s, probes={thermo.n_probes}):\n"
        f"    ZPE     = {thermo.zpe_eV:.4f} +/- {thermo.zpe_eV_sem:.4f} eV ({thermo.zpe_kcal:.2f} kcal/mol)\n"
        f"    U_vib   = {thermo.u_vib_eV:.4f} +/- {thermo.u_vib_eV_sem:.4f} eV\n"
        f"    F_qRRHO = {thermo.f_qrrho_eV:.4f} +/- {thermo.f_qrrho_eV_sem:.4f} eV\n"
        f"    c_v     = {thermo.cv_J_g_K:.4f} +/- {thermo.cv_J_g_K_sem:.4f} J/(g*K)"
    )


if __name__ == "__main__":
    main()

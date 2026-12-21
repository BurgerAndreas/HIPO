"""End-to-end GPU transition-state search with HIP-UMA or HIP-Orb (auto-downloaded from HF).

Runs a ragged batch of two classic reactions on GPU:
  1. HCN <-> HNC 1,2-hydrogen shift (3 atoms)
  2. H2CO <-> H2 + CO concerted molecular elimination (4 atoms)

Default DFT-calibrated frozen-backbone checkpoints (0 E/F drift):
  - HIP-UMA: datasets/andreasburger/HIP-UMA-OMol25 :: checkpoints/hip-uma-dft/checkpoint.pt
  - HIP-Orb: datasets/andreasburger/HIP-OrbMol-OMol25 :: checkpoints/hip-orb-dft/head.pt

Usage:
  python examples/hip_uma_ts_search.py
  python examples/hip_uma_ts_search.py --backend orb
  python examples/hip_uma_ts_search.py --uma-checkpoint /path/uma-s-1p2.pt --hip-checkpoint /path/checkpoint.pt
"""

from __future__ import annotations

import argparse
import time

import torch

import hipo


def build_reactions():
    """Return ragged list of (name, (z, r_pos), (z, p_pos), single_ended_direction)."""
    # 1. HCN -> HNC (atom order: H=0, C=1, N=2)
    z_hcn = torch.tensor([1, 6, 7], dtype=torch.long)
    r_hcn = torch.tensor([[-1.07, 0.0, 0.0], [0.0, 0.0, 0.0], [1.16, 0.0, 0.0]], dtype=torch.float64)
    p_hcn = torch.tensor([[2.16, 0.0, 0.0], [0.0, 0.0, 0.0], [1.17, 0.0, 0.0]], dtype=torch.float64)
    # Slightly bent H-transfer direction so initial tangent breaks linearity
    d_hcn = torch.tensor([[0.6, 0.8, 0.0], [0.0, -0.1, 0.0], [-0.2, 0.0, 0.0]], dtype=torch.float64)

    # 2. Formaldehyde H2CO -> H2 + CO (atom order: C=0, O=1, H=2, H=3)
    z_h2co = torch.tensor([6, 8, 1, 1], dtype=torch.long)
    r_h2co = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 1.21, 0.0], [-0.94, -0.58, 0.0], [0.94, -0.58, 0.0]],
        dtype=torch.float64,
    )
    p_h2co = torch.tensor(
        [[0.0, 0.25, 0.0], [0.0, 1.38, 0.0], [-0.37, -2.40, 0.0], [0.37, -2.40, 0.0]],
        dtype=torch.float64,
    )
    d_h2co = hipo.coordinate_direction(r_h2co, stretches=[(0, 2), (0, 3)], contractions=[(2, 3)])

    return [
        ("HCN -> HNC", (z_hcn, r_hcn), (z_hcn, p_hcn), d_hcn),
        ("H2CO -> H2 + CO", (z_h2co, r_h2co), (z_h2co, p_h2co), d_h2co),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="HIP-UMA / HIP-Orb batched GPU TS search demo")
    parser.add_argument("--backend", default="uma", choices=("uma", "orb"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--uma-checkpoint", default=None, help="Optional local path to uma-s-1p2.pt")
    parser.add_argument("--orb-weights", default=None, help="Optional local path to orbmol-v2 checkpoint")
    parser.add_argument("--hip-checkpoint", default=None, help="Optional local path to HIP head checkpoint .pt")
    parser.add_argument("--hip-precision", default="fp16", choices=("fp32", "fp16", "bf16"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.backend == "uma":
        backend = hipo.HIPUMABackend.from_pretrained(
            device=args.device,
            uma_checkpoint=args.uma_checkpoint,
            hip_checkpoint=args.hip_checkpoint,
            hip_precision=args.hip_precision,
        )
    else:
        backend = hipo.HIPOrbBackend.from_pretrained(
            device=args.device,
            orb_weights=args.orb_weights,
            head_checkpoint=args.hip_checkpoint,
        )
    print(f"Loaded HIP-{args.backend.upper()} on {backend.device} in {time.perf_counter() - t0:.2f}s")

    reactions = build_reactions()
    names = [r[0] for r in reactions]
    reactants = [r[1] for r in reactions]
    products = [r[2] for r in reactions]
    directions = [r[3] for r in reactions]

    # 1. Batched Hessian geometry optimization of all endpoints in one call
    t_opt = time.perf_counter()
    min_res = hipo.minimize(backend, [*reactants, *products], fmax=0.02, max_steps=60)
    r_opt = [(z, pos) for (z, _), pos in zip(reactants, min_res.geometries[: len(reactions)], strict=True)]
    p_opt = [(z, pos) for (z, _), pos in zip(products, min_res.geometries[len(reactions) :], strict=True)]
    print(f"\n[1] Endpoint minimization ({time.perf_counter() - t_opt:.2f}s): converged={min_res.converged.tolist()}")

    # 2. Double-ended Hessian NEB / climbing string + P-RFO polish
    t_neb = time.perf_counter()
    neb_results = hipo.neb_search(
        backend,
        list(zip(r_opt, p_opt, strict=True)),
        n_images=5,
        string_steps=12,
        init_method="idpp",
        saddle_fmax=0.03,
        saddle_steps=32,
        retain_hessians=True,
    )
    print(f"\n[2] Double-ended Hessian NEB ({time.perf_counter() - t_neb:.2f}s):")
    for name, res in zip(names, neb_results, strict=True):
        print(
            f"  {name:18s} converged={res.converged} barrier={res.barrier_eV:.3f} eV "
            f"imag={res.lowest_freq_cm1:.1f} cm^-1 fmax={res.fmax:.4f} "
            f"(string={res.string_steps}, prfo={res.saddle_steps})"
        )

    # 3. Single-ended Hessian NEB starting purely from the reactant minima
    t_se = time.perf_counter()
    se_results = hipo.single_ended_neb(
        backend,
        r_opt,
        directions=directions,
        n_images=5,
        grow_step_A=0.35,
        max_grow_steps=10,
        string_steps=10,
        saddle_fmax=0.03,
        saddle_steps=32,
    )
    print(f"\n[3] Single-ended Hessian NEB ({time.perf_counter() - t_se:.2f}s):")
    for name, res in zip(names, se_results, strict=True):
        print(
            f"  {name:18s} converged={res.converged} barrier={res.barrier_eV:.3f} eV "
            f"imag={res.lowest_freq_cm1:.1f} cm^-1 fmax={res.fmax:.4f}"
        )

    # 4. Batched two-sided Hessian IRC verification on converged NEB saddles
    t_irc = time.perf_counter()
    saddles = [(res.numbers, res.ts_positions) for res in neb_results]
    irc_res = hipo.verify_irc(
        backend,
        saddles,
        expected_endpoints=list(zip(r_opt, p_opt, strict=True)),
        fmax=0.04,
    )
    print(f"\n[4] Batched Hessian IRC ({time.perf_counter() - t_irc:.2f}s):")
    for i, name in enumerate(names):
        print(
            f"  {name:18s} distinct_basins={irc_res.distinct_basins[i]} "
            f"connects_expected={irc_res.connects_expected[i]}"
        )

    print(f"\n[Backend stats] {backend.stats.as_dict()}")


if __name__ == "__main__":
    main()

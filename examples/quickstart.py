"""Runnable pure-PyTorch demonstration of hipo on an analytic proton-transfer PES.

Replace `AnalyticBackend(...)` with `HIPUMABackend`, `HIPV1Backend`, or `HIPOrbBackend`
to run on real molecules on GPU.
"""

from __future__ import annotations

import torch

import hipo


def proton_transfer_pes(pos: torch.Tensor, mask: torch.Tensor, batch, rows) -> torch.Tensor:
    """E(3)-invariant 4-atom N-C-O...H curved double-well proton-transfer PES (eV)."""
    d01 = (pos[:, 1] - pos[:, 0]).norm(dim=-1)
    d12 = (pos[:, 2] - pos[:, 1]).norm(dim=-1)
    d02 = (pos[:, 2] - pos[:, 0]).norm(dim=-1)
    frame = 18.0 * ((d01 - 1.45).square() + (d12 - 1.45).square() + (d02 - 2.45).square())

    mid = 0.5 * (pos[:, 0] + pos[:, 2])
    ex = pos[:, 2] - pos[:, 0]
    ex = ex / ex.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    ey = pos[:, 1] - mid
    ey = ey - (ey * ex).sum(dim=-1, keepdim=True) * ex
    ey = ey / ey.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    ez = torch.linalg.cross(ex, ey)

    rel_h = pos[:, 3] - mid
    u = (rel_h * ex).sum(dim=-1)
    v = (rel_h * ey).sum(dim=-1)
    w = (rel_h * ez).sum(dim=-1)

    barrier = 1.6 * (u.square() - 0.65**2).square()
    valley = 8.0 * (v - (-0.85 + 0.35 * u.square())).square() + 10.0 * w.square()
    return frame + barrier + valley


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backend = hipo.AnalyticBackend(proton_transfer_pes, device=device)

    z = torch.tensor([7, 6, 8, 1])  # N, C, O, H
    r_pos = torch.tensor([[-1.225, 0.0, 0.0], [0.0, 0.78, 0.0], [1.225, 0.0, 0.0], [-0.55, -0.85, 0.05]])
    p_pos = torch.tensor([[-1.225, 0.0, 0.0], [0.0, 0.78, 0.0], [1.225, 0.0, 0.0], [0.55, -0.85, -0.05]])

    # 1. Batched Hessian geometry optimization
    min_res = hipo.minimize(backend, [(z, r_pos), (z, p_pos)], fmax=1e-4)
    r_opt, p_opt = min_res.geometries
    print(f"[Minimize] converged={min_res.converged.tolist()} energies={min_res.energies.tolist()}")

    # 2. Double-ended Hessian NEB / climbing string + P-RFO polish
    [neb_res] = hipo.neb_search(
        backend, [((z, r_opt), (z, p_opt))], n_images=5, string_steps=10, saddle_fmax=1e-4, retain_hessians=True
    )
    print(
        f"[Double-ended Hessian NEB] converged={neb_res.converged} barrier={neb_res.barrier_eV:.4f} eV "
        f"imag_freq={neb_res.lowest_freq_cm1:.1f} cm^-1 fmax={neb_res.fmax:.2e}"
    )

    # 3. Single-ended Hessian NEB starting from reactant minimum
    direction = hipo.coordinate_direction(r_opt, stretches=[(0, 3)], contractions=[(2, 3)])
    [se_res] = hipo.single_ended_neb(
        backend, [(z, r_opt)], directions=[direction], n_images=5, grow_step_A=0.30,
        string_steps=10, saddle_fmax=1e-4, retain_hessians=True,
    )
    print(
        f"[Single-ended Hessian NEB] converged={se_res.converged} barrier={se_res.barrier_eV:.4f} eV "
        f"imag_freq={se_res.lowest_freq_cm1:.1f} cm^-1 fmax={se_res.fmax:.2e}"
    )

    # 4. Batched two-sided Hessian IRC verification
    irc_res = hipo.verify_irc(
        backend,
        [(z, se_res.ts_positions)],
        saddle_hessians=se_res.ts_hessian[None],
        expected_endpoints=[((z, r_opt), (z, p_opt))],
        fmax=1e-3,
    )
    print(f"[Hessian IRC] distinct_basins={irc_res.distinct_basins[0]} connects_expected={irc_res.connects_expected[0]}")
    print(f"[Backend stats] {backend.stats.as_dict()}")


if __name__ == "__main__":
    main()

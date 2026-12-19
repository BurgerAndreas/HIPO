"""Pure-PyTorch test suite for hipo.large (Tier 2 large-system solvers, zero ase/numpy/scipy)."""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path

import pytest
import torch

import hipo
from hipo.geom import atomic_masses_for
from hipo.large import (
    FDHVPOperator,
    SparseBlockHessian,
    davidson_nma,
    lanczos_nma,
    relax_large,
    rigid_basis_large,
    slq_thermo,
    spectral_thermo_per_mode,
)


def _make_spring_helix(n_atoms: int = 18) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int, float, float]]]:
    """Build a 3D E(3)-invariant helical spring network (bonds + 1-3 + 1-4 contacts)."""
    numbers = torch.tensor([6 if i % 3 == 0 else (7 if i % 3 == 1 else 8) for i in range(n_atoms)], dtype=torch.long)
    coords = []
    for i in range(n_atoms):
        angle = 0.7 * i
        coords.append([1.8 * math.cos(angle), 1.8 * math.sin(angle), 1.15 * i])
    pos0 = torch.tensor(coords, dtype=torch.float64)

    springs: list[tuple[int, int, float, float]] = []
    for i in range(n_atoms):
        for offset, k in ((1, 18.0), (2, 6.0), (3, 3.0), (4, 1.5)):
            j = i + offset
            if j < n_atoms:
                r0 = float((pos0[j] - pos0[i]).norm().item())
                springs.append((i, j, r0, k))
    return numbers, pos0, springs


def _spring_energy(pos: torch.Tensor, springs: list[tuple[int, int, float, float]], anharmonic: float = 0.0) -> torch.Tensor:
    energy = pos.new_zeros(())
    for i, j, r0, k in springs:
        dr = (pos[j] - pos[i]).norm() - r0
        energy = energy + 0.5 * k * dr.square()
        if anharmonic:
            energy = energy + anharmonic * dr.pow(4)
    return energy


def _spring_ef(pos: torch.Tensor, springs: list[tuple[int, int, float, float]], anharmonic: float = 0.0):
    with torch.enable_grad():
        x = pos.detach().clone().requires_grad_(True)
        e = _spring_energy(x, springs, anharmonic=anharmonic)
        f = -torch.autograd.grad(e, x)[0]
    return float(e.item()), f.detach()


def _spring_dense_hessian(pos: torch.Tensor, springs: list[tuple[int, int, float, float]], anharmonic: float = 0.0) -> torch.Tensor:
    with torch.enable_grad():
        x = pos.detach().clone()
        h = torch.autograd.functional.hessian(lambda p: _spring_energy(p, springs, anharmonic=anharmonic), x, vectorize=True)
    n = pos.shape[0]
    h = h.reshape(3 * n, 3 * n)
    return 0.5 * (h + h.T).detach()


def test_static_ast_zero_forbidden_imports_across_repo():
    root = Path(__file__).resolve().parent.parent
    forbidden = {"ase", "numpy", "scipy", "networkx"}
    for sub in ("src", "tests", "examples"):
        for py in (root / sub).rglob("*.py"):
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top not in forbidden, f"Forbidden import {top!r} in {py}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    assert top not in forbidden, f"Forbidden import {top!r} in {py}"
    for mod in ("ase", "scipy", "networkx"):
        assert mod not in sys.modules


def test_sparse_block_hessian_matvec_asr_and_fdhvp():
    numbers, pos0, springs = _make_spring_helix(n_atoms=12)
    masses = atomic_masses_for(numbers)
    h_dense = _spring_dense_hessian(pos0, springs)
    sp_h = SparseBlockHessian.from_dense(h_dense, masses)
    assert sp_h.n_atoms == 12 and sp_h.n_pairs > 0 and sp_h.memory_mb > 0.0

    gen = torch.Generator().manual_seed(11)
    v = torch.randn(36, generator=gen, dtype=torch.float64)
    V = torch.randn((36, 5), generator=gen, dtype=torch.float64)
    torch.testing.assert_close(sp_h.matvec(v), h_dense @ v, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(sp_h.matmat(V), h_dense @ V, atol=1e-11, rtol=1e-11)

    inv_sm = masses.rsqrt().repeat_interleave(3)
    h_mw = (inv_sm[:, None] * h_dense) * inv_sm[None, :]
    torch.testing.assert_close(sp_h.mw_matvec(v), h_mw @ v, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(sp_h.mw_matmat(V), h_mw @ V, atol=1e-11, rtol=1e-11)

    # Reconstruct from directed blocks with ASR and verify translational nullspace H @ t == 0
    edge_i = torch.cat([sp_h.pair_i, sp_h.pair_j])
    edge_j = torch.cat([sp_h.pair_j, sp_h.pair_i])
    blocks = torch.cat([sp_h.off_blocks, sp_h.off_blocks.mT], dim=0)
    sp_dir = SparseBlockHessian.from_directed_blocks(
        12, torch.stack([edge_i, edge_j], dim=0), blocks, None, masses, asr=True
    )
    torch.testing.assert_close(sp_dir.matvec(v), h_dense @ v, atol=1e-11, rtol=1e-11)
    Q_cart = rigid_basis_large(pos0, mass_weighted=False)
    assert Q_cart.shape == (36, 6)
    torch.testing.assert_close(sp_dir.matmat(Q_cart), torch.zeros_like(Q_cart), atol=1e-10, rtol=1e-10)

    # Matrix-free FD-HVP matches exact mass-weighted matvec
    fd_op = FDHVPOperator(lambda p: _spring_ef(p, springs)[1], pos0, masses=masses, mass_weighted=True, eps=1e-4)
    torch.testing.assert_close(fd_op(v), h_mw @ v, atol=1e-6, rtol=1e-6)
    assert fd_op.n_hvps == 1 and fd_op.n_force_evals == 2


@pytest.mark.parametrize("method", ["rfo_lbfgs", "knm_lbfgs", "knm"])
def test_relax_large_knm_and_knm_lbfgs(method):
    numbers, pos0, springs = _make_spring_helix(n_atoms=16)
    masses = atomic_masses_for(numbers)
    gen = torch.Generator().manual_seed(3)
    pos_init = pos0 + 0.12 * torch.randn(pos0.shape, generator=gen, dtype=torch.float64)

    def eval_ef(p):
        return _spring_ef(p, springs, anharmonic=2.0)

    def eval_sp_h(p):
        # Slightly perturb the Hessian (simulating approximate HIP curvature) for knm_lbfgs realism
        h = _spring_dense_hessian(p, springs, anharmonic=2.0)
        if method in {"knm_lbfgs", "rfo_lbfgs"}:
            h = 0.92 * h
        return SparseBlockHessian.from_dense(h, masses)

    res = relax_large(
        eval_ef,
        eval_sp_h,
        pos_init,
        method=method,
        fmax_tol=1e-4,
        max_steps=80,
        refresh_every=10,
        krylov_m=48,
    )
    assert res.converged, res
    assert res.fmax <= 1e-4
    assert res.energy_eV < 1e-4


def test_lanczos_nma_and_hip_davidson_exact_modes():
    numbers, pos0, springs = _make_spring_helix(n_atoms=14)
    masses = atomic_masses_for(numbers)
    h_dense = _spring_dense_hessian(pos0, springs)
    sp_h = SparseBlockHessian.from_dense(h_dense, masses)

    # Exact dense reference eigenvalues of P H_mw P
    Q_mw = rigid_basis_large(pos0, masses=masses, mass_weighted=True)
    inv_sm = masses.rsqrt().repeat_interleave(3)
    h_mw = (inv_sm[:, None] * h_dense) * inv_sm[None, :]
    P = torch.eye(3 * 14, dtype=torch.float64) - Q_mw @ Q_mw.T
    h_proj = 0.5 * (P @ h_mw @ P + (P @ h_mw @ P).T) + 1e4 * (Q_mw @ Q_mw.T)
    exact_evals = torch.linalg.eigvalsh(h_proj)[: 3 * 14 - 6]

    k = 6
    lan = lanczos_nma(sp_h, pos0, k=k, m_steps=36, tol=1e-5)
    assert lan.converged
    assert float(lan.residuals.max().item()) <= 1e-5
    torch.testing.assert_close(lan.eigenvalues, exact_evals[:k], atol=1e-7, rtol=1e-7)

    # Perturbed approximate HIP preconditioner accelerating exact FD-HVP Davidson
    h_approx = _spring_dense_hessian(pos0 + 0.015 * torch.sin(pos0), springs)
    sp_approx = SparseBlockHessian.from_dense(h_approx, masses)
    fd_op = FDHVPOperator(lambda p: _spring_ef(p, springs)[1], pos0, masses=masses, mass_weighted=True, eps=1e-4)

    dav = davidson_nma(
        fd_op,
        pos0,
        masses,
        k=k,
        tol=1e-4,
        sp_H_precond=sp_approx,
        block_size=4,
        max_hvps=120,
        precond_m=36,
    )
    assert dav.converged, f"Davidson residuals={dav.residuals.tolist()}"
    assert float(dav.residuals.max().item()) <= 1e-4
    torch.testing.assert_close(dav.eigenvalues, exact_evals[:k], atol=1e-4, rtol=1e-4)


def test_slq_thermo_matches_exact_dense_spectrum():
    numbers, pos0, springs = _make_spring_helix(n_atoms=16)
    masses = atomic_masses_for(numbers)
    h_dense = _spring_dense_hessian(pos0, springs)
    sp_h = SparseBlockHessian.from_dense(h_dense, masses)

    # Exact dense vibrational eigenvalues
    Q_mw = rigid_basis_large(pos0, masses=masses, mass_weighted=True)
    inv_sm = masses.rsqrt().repeat_interleave(3)
    h_mw = (inv_sm[:, None] * h_dense) * inv_sm[None, :]
    P = torch.eye(3 * 16, dtype=torch.float64) - Q_mw @ Q_mw.T
    h_proj = 0.5 * (P @ h_mw @ P + (P @ h_mw @ P).T) + 1e4 * (Q_mw @ Q_mw.T)
    exact_evals = torch.linalg.eigvalsh(h_proj)[: 3 * 16 - 6]
    exact_per = spectral_thermo_per_mode(exact_evals, temperature_K=298.15, reference_cm1=100.0)
    exact_zpe = float(exact_per["zpe_eV"].sum().item())
    exact_u = float(exact_per["u_vib_eV"].sum().item())
    exact_s = float(exact_per["s_qrrho_eV_K"].sum().item())
    exact_cv = float(exact_per["cv_eV_K"].sum().item())

    # Cross-check exact ZPE against core hipo.quasi_rrho_thermo
    freqs = exact_evals.clamp_min(0.0).sqrt() * hipo.FREQ_CONV_CM1
    th_core = hipo.quasi_rrho_thermo(
        pos0[None],
        torch.ones((1, 16), dtype=torch.bool),
        masses[None],
        torch.zeros(1, dtype=torch.float64),
        freqs[None],
        torch.ones((1, len(freqs)), dtype=torch.bool),
    )
    assert exact_zpe == pytest.approx(float(th_core.zpe_eV[0]), rel=1e-10)

    # SLQ estimate with Rademacher probes + low-mode deflation
    lan = lanczos_nma(sp_h, pos0, k=6, m_steps=40)
    slq = slq_thermo(
        sp_h,
        pos0,
        temperature_K=298.15,
        reference_cm1=100.0,
        n_probes=256,
        lanczos_steps=42,
        probe_batch=32,
        deflate_vecs=lan.eigenvectors_mw,
        deflate_vals=lan.eigenvalues,
        seed=42,
    )
    assert slq.deflated_modes == 6
    assert abs(slq.zpe_eV - exact_zpe) <= max(3.5 * slq.zpe_eV_sem, 0.02 * exact_zpe)
    assert abs(slq.u_vib_eV - exact_u) <= max(3.5 * slq.u_vib_eV_sem, 0.02 * exact_u)
    assert abs(slq.s_qrrho_eV_K - exact_s) <= max(3.5 * slq.s_qrrho_eV_K_sem, 0.03 * exact_s)
    assert abs(slq.cv_eV_K - exact_cv) <= max(3.5 * slq.cv_eV_K_sem, 0.02 * exact_cv)
    assert slq.zpe_eV == pytest.approx(exact_zpe, rel=0.025)
    assert slq.cv_J_g_K > 0.0 and slq.zpe_kcal > 0.0

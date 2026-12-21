"""Pure-PyTorch test suite for hipo (zero ase/numpy/scipy imports)."""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace

import pytest
import torch

import hipo
from hipo.backend import AnalyticBackend, Batch, HIPOrbBackend, HIPUMABackend
from hipo.geom import bond_adjacency, deduplicate, kabsch_align, project_and_lift, rigid_projector


# ---------------------------------------------------------------------------
# Analytic E(3)-invariant test PESs
# ---------------------------------------------------------------------------


def _proton_transfer_pes(pos: torch.Tensor, mask: torch.Tensor, batch, rows) -> torch.Tensor:
    """E(3)-invariant 4-atom N-C-O...H curved double-well proton transfer (eV)."""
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
    energy = frame + barrier + valley

    if pos.shape[1] > 4:
        has_extra = mask[:, 4]
        rel_x = pos[:, 4] - pos[:, 1]
        ux = (rel_x * ex).sum(dim=-1)
        vx = (rel_x * ey).sum(dim=-1) - 1.10
        wx = (rel_x * ez).sum(dim=-1)
        energy = energy + torch.where(has_extra, 12.0 * (ux.square() + vx.square() + wx.square()), 0.0)
    return energy


def _make_pt_pair(with_spectator: bool = False) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    yc = math.sqrt(1.45**2 - 1.225**2)
    v_min = -0.85 + 0.35 * 0.65**2
    z_list = [7, 6, 8, 1]
    r_list = [[-1.225, 0.0, 0.0], [0.0, yc, 0.0], [1.225, 0.0, 0.0], [-0.65, v_min, 0.0]]
    p_list = [[-1.225, 0.0, 0.0], [0.0, yc, 0.0], [1.225, 0.0, 0.0], [0.65, v_min, 0.0]]
    if with_spectator:
        z_list.append(1)
        r_list.append([0.0, yc + 1.10, 0.0])
        p_list.append([0.0, yc + 1.10, 0.0])
    z = torch.tensor(z_list, dtype=torch.long)
    return (z, torch.tensor(r_list, dtype=torch.float64)), (z, torch.tensor(p_list, dtype=torch.float64))


def _dissociation_double_well(pos: torch.Tensor, mask: torch.Tensor, batch, rows) -> torch.Tensor:
    dist = (pos[:, 1] - pos[:, 0]).norm(dim=1)
    return ((dist - 1.2) * (dist - 3.0)).square()


def _curved_canyon_pes(pos: torch.Tensor, mask: torch.Tensor, batch, rows) -> torch.Tensor:
    """Strongly curved 4-atom canyon where the valley bends sharply between minimum and TS."""
    d01 = (pos[:, 1] - pos[:, 0]).norm(dim=-1)
    d12 = (pos[:, 2] - pos[:, 1]).norm(dim=-1)
    d02 = (pos[:, 2] - pos[:, 0]).norm(dim=-1)
    frame = 20.0 * ((d01 - 1.45).square() + (d12 - 1.45).square() + (d02 - 2.45).square())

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

    v_eq = -1.10 + 0.65 * torch.cos(math.pi * u / 1.5)
    barrier = 1.4 * (u.square() - 0.75**2).square()
    canyon = 12.0 * (v - v_eq).square() + 12.0 * w.square()
    return frame + barrier + canyon


def _local_uvw(pos: torch.Tensor) -> tuple[float, float, float]:
    mid = 0.5 * (pos[0] + pos[2])
    ex = pos[2] - pos[0]
    ex = ex / ex.norm()
    ey = (pos[1] - mid) - torch.dot(pos[1] - mid, ex) * ex
    ey = ey / ey.norm()
    ez = torch.linalg.cross(ex, ey)
    rel = pos[3] - mid
    return float(torch.dot(rel, ex)), float(torch.dot(rel, ey)), float(torch.dot(rel, ez))


# ---------------------------------------------------------------------------
# 1. Pure-PyTorch Purity & Geometry
# ---------------------------------------------------------------------------


def test_pure_pytorch_no_ase_numpy_scipy_imported():
    for forbidden in ("ase", "scipy", "networkx"):
        assert forbidden not in sys.modules, f"{forbidden} should not be imported by hipo"


@pytest.mark.parametrize("mass_weighted", [False, True])
def test_rigid_projector_nonlinear_linear_nearlinear_monatomic_padded(mass_weighted):
    structures = [
        ([8, 1, 1], [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),       # H2O: 3 internal
        ([6, 8, 8], [[0.0, 0.0, -1.16], [0.0, 0.0, 0.0], [0.0, 0.0, 1.16]]),        # CO2 linear: 4 internal
        ([6, 8, 8], [[-1.0, 0.0, 0.0], [0.0, 1e-11, 0.0], [1.0, 0.0, 0.0]]),        # nearly linear: 4 internal
        ([6, 8, 8], [[-1.0, 0.0, 0.0], [0.0, 1e-9, 0.0], [1.0, 0.0, 0.0]]),         # slightly bent: 3 internal
        ([8, 1], [[0.3, 0.1, 0.2], [-0.6, 0.4, 0.7]]),                              # OH diatomic: 1 internal
        ([1], [[0.5, -0.2, 0.3]]),                                                  # H monatomic: 0 internal
    ]
    batch, pos = Batch.from_structures(structures, device="cpu")
    proj, valid, _ = rigid_projector(pos, batch.atom_mask, masses=batch.masses, mass_weighted=mass_weighted)
    assert valid.sum(dim=-1).tolist() == [3, 4, 4, 3, 1, 0]
    torch.testing.assert_close(proj @ proj, proj, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(proj, proj.mT, atol=1e-12, rtol=1e-12)
    assert not torch.any(proj[5, 3:, :]) and not torch.any(proj[5, :, 3:])

    vals, vecs = project_and_lift(torch.eye(9, dtype=pos.dtype).expand(len(structures), -1, -1), proj, eigh_fp32=False)
    for row, count in enumerate([3, 4, 4, 3, 1, 0]):
        assert torch.all(vals[row, count:] > 50.0)
        torch.testing.assert_close(proj[row] @ vecs[row, :, :count], vecs[row, :, :count], atol=1e-11, rtol=1e-11)


def test_project_and_lift_fp32_matches_fp64():
    r_mol, _ = _make_pt_pair()
    backend = AnalyticBackend(_proton_transfer_pes, device="cpu")
    batch, x = Batch.from_structures([r_mol], device="cpu")
    h = backend.evaluate_hessians(batch, x)
    proj, valid, _ = rigid_projector(x, batch.atom_mask)
    v64, _ = project_and_lift(h, proj, eigh_fp32=False)
    v32, _ = project_and_lift(h, proj, eigh_fp32=True)
    torch.testing.assert_close(v32[valid], v64[valid], atol=1e-4, rtol=1e-4)


def test_kabsch_bond_adjacency_and_deduplicate():
    (z, r_pos), (_, p_pos) = _make_pt_pair()
    theta = 0.8
    rot = torch.tensor(
        [[math.cos(theta), -math.sin(theta), 0.0], [math.sin(theta), math.cos(theta), 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
    )
    moved = r_pos @ rot.T + torch.tensor([1.5, -2.0, 0.3], dtype=torch.float64)
    aligned = kabsch_align(moved, r_pos)
    torch.testing.assert_close(aligned, r_pos, atol=1e-10, rtol=1e-10)

    batch, x = Batch.from_structures([(z, r_pos), (z, moved), (z, p_pos)], device="cpu")
    adj = bond_adjacency(batch.numbers, x, batch.atom_mask)
    assert torch.equal(adj[0], adj[1])
    assert not torch.equal(adj[0], adj[2])

    groups = deduplicate([z, z, z], [r_pos, moved, p_pos], energies=[1.000, 1.002, 1.050], fmax_list=[0.02, 0.01, 0.03])
    assert groups == [[1, 0], [2]]


def test_duck_typed_structure_input():
    (z, r_pos), _ = _make_pt_pair()
    obj = SimpleNamespace(numbers=z.tolist(), positions=r_pos.tolist(), info={"charge": -1, "spin": 2})
    batch, pos = Batch.from_structures([obj], device="cpu")
    assert batch.charges.tolist() == [-1] and batch.spins.tolist() == [2]
    torch.testing.assert_close(pos[0], r_pos)


# ---------------------------------------------------------------------------
# 2. Batched Hessian Geometry Optimization
# ---------------------------------------------------------------------------


def test_minimize_ragged_batch():
    backend = AnalyticBackend(_proton_transfer_pes, device="cpu")
    (z4, r4), _ = _make_pt_pair(with_spectator=False)
    (z5, r5), _ = _make_pt_pair(with_spectator=True)
    r4 = r4.clone()
    r5 = r5.clone()
    r4[3] += torch.tensor([0.12, -0.10, 0.08], dtype=torch.float64)
    r5[3] += torch.tensor([-0.10, 0.12, -0.06], dtype=torch.float64)
    r5[4] += torch.tensor([0.08, -0.05, 0.04], dtype=torch.float64)

    res = hipo.minimize(backend, [(z4, r4), (z5, r5)], fmax=1e-4, max_steps=60)
    assert res.converged.all()
    assert (res.fmax <= 1e-4).all()
    assert (res.energies < 1e-6).all()
    assert [len(g) for g in res.geometries] == [4, 5]


def test_minimize_monotonic_escapes_saddle_hard_case():
    backend = AnalyticBackend(_proton_transfer_pes, device="cpu")
    (z, r_pos), _ = _make_pt_pair()
    ts_exact = r_pos.clone()
    ts_exact[3] = torch.tensor([0.0, -0.85, 0.0], dtype=torch.float64)

    res = hipo.minimize(backend, [(z, ts_exact)], fmax=1e-4, max_steps=50, monotonic=True)
    assert res.converged[0]
    assert res.energies[0] < 1e-6


# ---------------------------------------------------------------------------
# 3. Batched Restricted P-RFO Saddle Search
# ---------------------------------------------------------------------------


def test_prfo_converges_ragged_batch():
    backend = AnalyticBackend(_proton_transfer_pes, device="cpu")
    (z4, r4), _ = _make_pt_pair(with_spectator=False)
    (z5, r5), _ = _make_pt_pair(with_spectator=True)
    g4, g5 = r4.clone(), r5.clone()
    g4[3] = torch.tensor([-0.15, -0.82, 0.05], dtype=torch.float64)
    g5[3] = torch.tensor([0.18, -0.80, -0.04], dtype=torch.float64)
    t4 = torch.zeros((4, 3), dtype=torch.float64)
    t4[3, 0] = 1.0
    t5 = torch.zeros((5, 3), dtype=torch.float64)
    t5[3, 0] = 1.0

    res = hipo.prfo_search(backend, [(z4, g4), (z5, g5)], tangents=[t4, t5], fmax=1e-4, max_steps=30)
    assert res.converged.all(), res.statuses
    assert (res.n_neg_modes == 1).all()
    assert (res.lowest_freq_cm1 < -100.0).all()
    assert (res.fmax <= 1e-4).all()
    expected = 1.6 * (0.65**4)
    torch.testing.assert_close(res.energies, torch.full_like(res.energies, expected), atol=1e-4, rtol=1e-4)


def test_prfo_escapes_higher_order_saddle():
    def index2_pes(pos, mask, batch, rows):
        e = _proton_transfer_pes(pos, mask, batch, rows)
        mid = 0.5 * (pos[:, 0] + pos[:, 2])
        ex = pos[:, 2] - pos[:, 0]
        ex = ex / ex.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        ey = pos[:, 1] - mid
        ey = ey - (ey * ex).sum(dim=-1, keepdim=True) * ex
        ey = ey / ey.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        ez = torch.linalg.cross(ex, ey)
        w = ((pos[:, 3] - mid) * ez).sum(dim=-1)
        return e - 10.0 * w.square() + 18.0 * (w.square() - 0.35**2).square()

    backend = AnalyticBackend(index2_pes, device="cpu")
    (z, r_pos), _ = _make_pt_pair()
    ho = r_pos.clone()
    ho[3] = torch.tensor([0.0, -0.85, 0.0], dtype=torch.float64)
    tan = torch.zeros((4, 3), dtype=torch.float64)
    tan[3, 0] = 1.0

    res = hipo.prfo_search(backend, [(z, ho)], tangents=[tan], fmax=1e-4, max_steps=35, escape_higher_order=True)
    assert res.converged[0], res.statuses
    assert int(res.n_neg_modes[0]) == 1
    _, _, w_val = _local_uvw(res.geometries[0])
    assert abs(w_val) == pytest.approx(0.35, abs=1e-3)


def test_seed_soft_modes_generates_oriented_seeds():
    backend = AnalyticBackend(_proton_transfer_pes, device="cpu")
    r_mol, _ = _make_pt_pair()
    seeds, tangents, owners = hipo.seed_soft_modes(backend, [r_mol], n_modes=2, kick_A=0.15, both_signs=True)
    assert len(seeds) == 4 and owners == [0, 0, 0, 0]
    torch.testing.assert_close(tangents[0], -tangents[1], atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# 4. Double-Ended & Single-Ended Hessian NEB / Climbing String
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("init_method", ["idpp", "linear"])
def test_neb_search_ragged_batch(init_method):
    backend = AnalyticBackend(_proton_transfer_pes, device="cpu")
    r4, p4 = _make_pt_pair(with_spectator=False)
    r5, p5 = _make_pt_pair(with_spectator=True)

    results = hipo.neb_search(
        backend,
        [(r4, p4), (r5, p5)],
        n_images=5,
        string_steps=10,
        init_method=init_method,
        saddle_fmax=1e-4,
        saddle_steps=25,
        retain_hessians=True,
    )
    assert len(results) == 2
    expected = 1.6 * (0.65**4)
    for res, n_at in zip(results, (4, 5), strict=True):
        assert res.converged, res
        assert res.n_neg_modes == 1
        assert res.lowest_freq_cm1 < -100.0
        assert res.fmax <= 1e-4
        assert res.barrier_eV == pytest.approx(expected, abs=2e-4)
        assert res.ts_positions.shape == (n_at, 3)
        assert res.path_positions.shape == (7, n_at, 3)
        assert res.ts_hessian is not None and res.ts_hessian.shape == (3 * n_at, 3 * n_at)


def test_single_ended_neb_from_minimum_with_coordinate_direction():
    backend = AnalyticBackend(_proton_transfer_pes, device="cpu")
    r4, _ = _make_pt_pair(with_spectator=False)
    r5, _ = _make_pt_pair(with_spectator=True)
    d4 = hipo.coordinate_direction(r4[1], stretches=[(0, 3)], contractions=[(2, 3)])
    d5 = hipo.coordinate_direction(r5[1], stretches=[(0, 3)], contractions=[(2, 3)])

    results = hipo.single_ended_neb(
        backend,
        [r4, r5],
        directions=[d4, d5],
        n_images=5,
        grow_step_A=0.30,
        max_grow_steps=8,
        string_steps=10,
        saddle_fmax=1e-4,
        retain_hessians=True,
    )
    expected = 1.6 * (0.65**4)
    assert len(results) == 2
    for res in results:
        assert res.converged, res
        assert res.n_neg_modes == 1
        assert res.barrier_eV == pytest.approx(expected, abs=2e-4)
        assert res.fmax <= 1e-4


def test_single_ended_neb_auto_soft_modes_and_curved_canyon():
    # Auto soft modes (no user direction)
    pt_backend = AnalyticBackend(_proton_transfer_pes, device="cpu")
    r_pt, _ = _make_pt_pair()
    auto_res = hipo.single_ended_neb(
        pt_backend, [r_pt], directions=None, n_modes=2, both_signs=True,
        n_images=5, grow_step_A=0.30, max_grow_steps=8, string_steps=10, saddle_fmax=1e-4,
    )
    assert len(auto_res) == 4
    assert any(r.converged and abs(r.barrier_eV - 1.6 * 0.65**4) < 5e-4 for r in auto_res)

    # Strongly curved canyon starting from minimum
    canyon_backend = AnalyticBackend(_curved_canyon_pes, device="cpu")
    yc = math.sqrt(1.45**2 - 1.225**2)
    v_min = -1.10 + 0.65 * math.cos(math.pi * (-0.75) / 1.5)
    z = torch.tensor([7, 6, 8, 1], dtype=torch.long)
    r_pos = torch.tensor([[-1.225, 0.0, 0.0], [0.0, yc, 0.0], [1.225, 0.0, 0.0], [-0.75, v_min, 0.0]], dtype=torch.float64)
    direction = hipo.coordinate_direction(r_pos, stretches=[(0, 3)], contractions=[(2, 3)])

    [res] = hipo.single_ended_neb(
        canyon_backend, [(z, r_pos)], directions=[direction],
        n_images=5, grow_step_A=0.32, max_grow_steps=10, grow_perp_steps=2, string_steps=10, saddle_fmax=1e-4,
    )
    assert res.converged, res
    assert res.n_neg_modes == 1
    assert res.barrier_eV == pytest.approx(1.4 * (0.75**4), abs=5e-4)
    u_ts, v_ts, _ = _local_uvw(res.ts_positions)
    assert u_ts == pytest.approx(0.0, abs=1e-3)
    assert v_ts == pytest.approx(-0.45, abs=1e-3)


# ---------------------------------------------------------------------------
# 5. Batched Hessian IRC Verification & Vibrational Frequencies
# ---------------------------------------------------------------------------


def test_verify_irc_and_vibrational_frequencies():
    pt_backend = AnalyticBackend(_proton_transfer_pes, device="cpu")
    r_pt, p_pt = _make_pt_pair()
    [neb_pt] = hipo.neb_search(pt_backend, [(r_pt, p_pt)], n_images=5, string_steps=8, saddle_fmax=1e-4, retain_hessians=True)
    assert neb_pt.converged

    irc_pt = hipo.verify_irc(
        pt_backend,
        [(r_pt[0], neb_pt.ts_positions)],
        saddle_hessians=neb_pt.ts_hessian[None],
        expected_endpoints=[(r_pt, p_pt)],
        fmax=1e-3,
    )
    assert irc_pt.distinct_basins == [True]
    assert irc_pt.connects_expected == [True]
    assert irc_pt.forward_monotonic == [True] and irc_pt.reverse_monotonic == [True]

    # Dissociation double well (CO)
    d_backend = AnalyticBackend(_dissociation_double_well, device="cpu")
    z_co = torch.tensor([6, 8], dtype=torch.long)
    r_co = (z_co, torch.tensor([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]], dtype=torch.float64))
    p_co = (z_co, torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=torch.float64))
    ts_co = (z_co, torch.tensor([[0.0, 0.0, 0.0], [2.1, 0.0, 0.0]], dtype=torch.float64))
    irc_co = hipo.verify_irc(d_backend, [ts_co], expected_endpoints=[(r_co, p_co)], fmax=1e-3)
    assert irc_co.distinct_basins == [True] and irc_co.connects_expected == [True]

    # Vibrational frequencies & batched Grimme quasi-RRHO thermochemistry
    freqs_list, hess = hipo.vibrational_frequencies(pt_backend, [r_pt, (r_pt[0], neb_pt.ts_positions)])
    assert hess.shape == (2, 12, 12)
    assert (freqs_list[0] > 0.0).all()
    assert freqs_list[1][0] < -100.0 and (freqs_list[1][1:] > 0.0).all()

    th = hipo.thermochemistry(pt_backend, [r_pt, (r_pt[0], neb_pt.ts_positions)], hessians=hess)
    assert th.n_imag.tolist() == [0, 1]
    assert (th.zpe_eV > 0.0).all()
    assert (th.enthalpy_eV > th.energy_eV + th.zpe_eV).all()
    assert (th.gibbs_qrrho_eV < th.enthalpy_eV).all()
    assert (th.entropy_qrrho_eV_K > 0.0).all()

    # Check monatomic, linear, and nonlinear geometry handling + spin entropy R*ln(2S+1)
    geom_batch, geom_x = Batch.from_structures(
        [
            ([1], [[0.0, 0.0, 0.0]], 0, 2),                                                # H radical (monatomic, doublet)
            ([6, 8, 8], [[0.0, 0.0, -1.16], [0.0, 0.0, 0.0], [0.0, 0.0, 1.16]], 0, 1),    # CO2 (linear, singlet)
            ([8, 1, 1], [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], 0, 1),   # H2O (nonlinear, singlet)
        ],
        device="cpu",
    )
    freqs_mock = torch.zeros((3, 9), dtype=torch.float64)
    valid_mock = torch.zeros((3, 9), dtype=torch.bool)
    freqs_mock[1, :4] = torch.tensor([667.0, 667.0, 1333.0, 2349.0], dtype=torch.float64)
    valid_mock[1, :4] = True
    freqs_mock[2, :3] = torch.tensor([1595.0, 3657.0, 3756.0], dtype=torch.float64)
    valid_mock[2, :3] = True
    th_geom = hipo.quasi_rrho_thermo(
        geom_x, geom_batch.atom_mask, geom_batch.masses, torch.zeros(3, dtype=torch.float64),
        freqs_mock, valid_mock, spins=geom_batch.spins, symmetry_numbers=torch.tensor([1, 2, 2]),
    )
    assert th_geom.zpe_eV[0].item() == pytest.approx(0.0, abs=1e-12)
    assert th_geom.enthalpy_eV[0].item() == pytest.approx(2.5 * 8.617333262e-5 * 298.15, abs=1e-6)
    assert th_geom.gibbs_qrrho_eV.isfinite().all()


# ---------------------------------------------------------------------------
# 6. Chunking & Mock HIP Backends
# ---------------------------------------------------------------------------


def test_chunked_backend_limits_and_hip_adapters(monkeypatch):
    backend = AnalyticBackend(_proton_transfer_pes, device="cpu", max_structures=2, max_atoms=10)
    r4, p4 = _make_pt_pair(with_spectator=False)
    r5, p5 = _make_pt_pair(with_spectator=True)
    batch, x = Batch.from_structures([r4, r5, p4, p5], device="cpu")
    e, f = backend.evaluate_energy_forces(batch, x)
    assert e.shape == (4,) and f.shape == (4, 5, 3)
    assert backend.stats.energy_force_batches == 2 and backend.stats.energy_force_geometries == 4

    # Mock HIP-UMA backend without fairchem or ase
    class _FakeTemplate:
        def __init__(self, n):
            self.pos = torch.zeros((n, 3), dtype=torch.float32)
            self._n = n
            self.hip_sizes = []
            self.hip_fused_loss = False

        def keys(self):
            return {"pos"}

        def to(self, device):
            return self

    class _FakePredictor:
        def predict(self, packed):
            return {"energy": torch.tensor([float(n) for n in packed._sizes]), "forces": -packed.pos.clone()}

    class _FakeHIP:
        backbone = SimpleNamespace(radius_pbc_version=2)

        def features(self, packed, precision="fp32"):
            return packed.pos

        def head(self, packed, features):
            return {"hessian": torch.cat([torch.eye(3 * n).reshape(-1) * float(n) for n in packed.hip_sizes])}

    model = SimpleNamespace(predictor=_FakePredictor(), hip=_FakeHIP(), device="cpu", backbone_precision="fp32")
    uma_backend = HIPUMABackend(model, device="cpu")
    monkeypatch.setattr(uma_backend, "_atomic_template_for", lambda key: _FakeTemplate(len(key[0])))

    def _fake_pack(positions, rows, keys):
        sizes = [len(k[0]) for k in keys]
        t = _FakeTemplate(sum(sizes))
        t._sizes = sizes
        width = max(sizes)
        flat = torch.tensor([i * width + j for i, n in enumerate(sizes) for j in range(n)], dtype=torch.long)
        pos_c = positions[rows, :width].reshape(-1, 3)
        t.pos = (pos_c if len(pos_c) == len(flat) else pos_c.index_select(0, flat)).float()
        return t, sizes, flat

    monkeypatch.setattr(uma_backend, "_pack_atomic_batch", _fake_pack)
    b2, x2 = Batch.from_structures(
        [([1, 1], [[0.0, 0.0, 0.0], [0.7, 0.0, 0.0]]), ([8, 1, 1], [[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [0.0, 0.9, 0.0]])],
        device="cpu",
    )
    e2, f2 = uma_backend.evaluate_energy_forces(b2, x2)
    h2 = uma_backend.evaluate_hessians(b2, x2)
    assert e2.tolist() == [2.0, 3.0]
    torch.testing.assert_close(f2[0, :2], -x2[0, :2], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(h2[0, :6, :6], 2.0 * torch.eye(6, dtype=torch.float64))
    torch.testing.assert_close(h2[1, :9, :9], 3.0 * torch.eye(9, dtype=torch.float64))
    assert not torch.any(h2[0, 6:, :])

    # Native zero-ASE HIPOrbBackend graph building & batched E/F + Hessian test
    class _FakeAtomGraphs:
        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)

    def _fake_radius_graph(positions, cells, pbcs, radius, max_number_neighbors, n_node, node_batch_index, device):
        # Connect each atom i to i+1 within the same molecule
        senders, receivers, n_edges = [], [], []
        offset = 0
        for n in n_node.tolist():
            s = [offset + i for i in range(n - 1)]
            r = [offset + i + 1 for i in range(n - 1)]
            senders.extend(s + r)
            receivers.extend(r + s)
            n_edges.append(2 * max(0, n - 1))
            offset += n
        ei = torch.tensor([senders, receivers], dtype=torch.long, device=device)
        vecs = positions[ei[1]] - positions[ei[0]]
        shifts = torch.zeros_like(vecs)
        return ei, vecs, shifts, torch.tensor(n_edges, dtype=torch.long, device=device)

    fake_orb_feat = SimpleNamespace(batch_compute_pbc_radius_graph=_fake_radius_graph)
    fake_orb_batch = SimpleNamespace(AtomGraphs=_FakeAtomGraphs)
    fake_hip_orb_graphs = SimpleNamespace(
        canonical_message_graph=lambda g: g,
        refresh_message_vectors=lambda g: g,
    )
    monkeypatch.setitem(sys.modules, "orb_models", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "orb_models.common", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "orb_models.common.atoms", SimpleNamespace(graph_featurization=fake_orb_feat))
    monkeypatch.setitem(sys.modules, "orb_models.common.atoms.graph_featurization", fake_orb_feat)
    monkeypatch.setitem(sys.modules, "orb_models.common.atoms.batch", SimpleNamespace(graph_batch=fake_orb_batch))
    monkeypatch.setitem(sys.modules, "orb_models.common.atoms.batch.graph_batch", fake_orb_batch)
    monkeypatch.setitem(sys.modules, "hip_orb", SimpleNamespace(graphs=fake_hip_orb_graphs))
    monkeypatch.setitem(sys.modules, "hip_orb.graphs", fake_hip_orb_graphs)

    class _FakeOrbBase:
        energy_name = "energy"
        grad_forces_name = "forces"

        def predict(self, graph, split=False):
            e = graph.n_node.to(torch.float32)
            f = -graph.node_features["positions"].clone()
            return {"energy": e, "forces": f}

    class _FakeOrbHIP:
        adapter = SimpleNamespace(radius=6.0, max_num_neighbors=20)
        base = _FakeOrbBase()

        def __call__(self, graph):
            assert getattr(graph, "_hip_known_molecular", False)
            assert graph.node_features["atomic_numbers_embedding"].shape == (int(graph.n_node.sum()), 118)
            assert graph.system_features["total_charge"].tolist() == [0.0, 0.0]
            assert graph.system_features["spin_multiplicity"].tolist() == [1.0, 1.0]
            return [torch.eye(3 * int(n)) * float(n) for n in graph.n_node.tolist()]

    orb_backend = HIPOrbBackend(_FakeOrbHIP(), device="cpu")
    e_orb, f_orb = orb_backend.evaluate_energy_forces(b2, x2)
    h_orb = orb_backend.evaluate_hessians(b2, x2)
    assert e_orb.tolist() == [2.0, 3.0]
    torch.testing.assert_close(f_orb[0, :2], -x2[0, :2], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(f_orb[1, :3], -x2[1, :3], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(h_orb[0, :6, :6], 2.0 * torch.eye(6, dtype=torch.float64))
    torch.testing.assert_close(h_orb[1, :9, :9], 3.0 * torch.eye(9, dtype=torch.float64))
    assert not torch.any(h_orb[0, 6:, :])
    assert "ase" not in sys.modules

    # Verify default HF checkpoint constants & HIPOrb head_config translation
    assert hipo.DEFAULT_HIP_UMA_REPO == "andreasburger/HIP-UMA-OMol25"
    assert hipo.DEFAULT_HIP_ORB_REPO == "andreasburger/HIP-OrbMol-OMol25"
    assert hipo.DEFAULT_HIP_REPO_TYPE == "dataset"
    assert hipo.DEFAULT_HIP_REPO == "andreasburger/HIP-UMA-OMol25"
    assert hipo.DEFAULT_HIP_UMA_FILENAME == "checkpoints/hip-uma-dft/checkpoint.pt"
    assert hipo.DEFAULT_HIP_ORB_FILENAME == "checkpoints/hip-orb-dft/head.pt"
    mapped = HIPOrbBackend._head_kwargs_from_config(
        {
            "latent_dim": 256,
            "hidden": 512,
            "cutoff": 12.0,
            "extra_orb_round": True,
            "extra_orb_initialization": "copy_final_processor",
            "structural_asr": True,
        }
    )
    assert "latent_dim" not in mapped and "extra_orb_initialization" not in mapped
    assert mapped["orb_initialization"] == "pretrained"
    assert mapped["hidden"] == 512 and mapped["cutoff"] == 12.0 and mapped["structural_asr"] is True


# ---------------------------------------------------------------------------
# 7. Tier 1 Upgrades: Low-Rank Eckart, Fused (E,F,H), Queue, Prune, Torsion Screen
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mass_weighted", [False, True])
def test_low_rank_rigid_basis_matches_dense_projector(mass_weighted):
    structures = [
        ([8, 1, 1], [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
        ([6, 8, 8], [[0.0, 0.0, -1.16], [0.0, 0.0, 0.0], [0.0, 0.0, 1.16]]),
        ([8, 1], [[0.3, 0.1, 0.2], [-0.6, 0.4, 0.7]]),
        ([1], [[0.5, -0.2, 0.3]]),
    ]
    batch, pos = Batch.from_structures(structures, device="cpu")
    gen = torch.Generator().manual_seed(7)
    a = torch.randn((len(structures), 9, 9), generator=gen, dtype=torch.float64)
    hess = a @ a.mT

    proj, valid_p, _ = rigid_projector(pos, batch.atom_mask, masses=batch.masses, mass_weighted=mass_weighted)
    basis_u, valid_b, dof_mask = hipo.rigid_basis(pos, batch.atom_mask, masses=batch.masses, mass_weighted=mass_weighted)
    assert torch.equal(valid_p, valid_b)

    vals_p, _ = project_and_lift(hess, proj, masses=batch.masses, mass_weighted=mass_weighted, eigh_fp32=False)
    vals_b, _ = project_and_lift(
        hess, basis_u=basis_u, dof_mask=dof_mask, masses=batch.masses, mass_weighted=mass_weighted, eigh_fp32=False
    )
    torch.testing.assert_close(vals_b[valid_b], vals_p[valid_p], atol=1e-10, rtol=1e-10)


def test_fused_efh_single_backbone_uma_and_orb(monkeypatch):
    # 1) HIP-UMA single-backbone hook captures teacher backbone output without calling hip.features()
    backbone_calls = 0
    hip_feature_calls = 0

    class _FakeBackbone(torch.nn.Module):
        radius_pbc_version = 2

        def forward(self, data):
            nonlocal backbone_calls
            backbone_calls += 1
            return {"node_embedding": data.pos.clone()}

    class _FakeTemplate:
        def __init__(self, sizes):
            self.pos = torch.zeros((sum(sizes), 3), dtype=torch.float32)
            self._sizes = sizes
            self.hip_sizes = []
            self.hip_fused_loss = False

        def keys(self):
            return {"pos"}

    fake_bb = _FakeBackbone()

    class _FakePredictor:
        model = SimpleNamespace(backbone=fake_bb)

        def predict(self, packed):
            emb = fake_bb(packed)
            return {"energy": torch.tensor([float(n) for n in packed._sizes]), "forces": -emb["node_embedding"]}

    class _FakeHIP:
        backbone = fake_bb

        def features(self, packed, precision="fp32"):
            nonlocal hip_feature_calls
            hip_feature_calls += 1
            return {"node_embedding": packed.pos}

        def head(self, packed, features):
            assert "node_embedding" in features
            return {"hessian": torch.cat([torch.eye(3 * n).reshape(-1) * float(n) for n in packed.hip_sizes])}

    uma = HIPUMABackend(SimpleNamespace(predictor=_FakePredictor(), hip=_FakeHIP(), device="cpu"), device="cpu")

    def _fake_pack(positions, rows, keys):
        sizes = [len(k[0]) for k in keys]
        t = _FakeTemplate(sizes)
        width = max(sizes)
        flat = torch.tensor([i * width + j for i, n in enumerate(sizes) for j in range(n)], dtype=torch.long)
        pos_c = positions[rows, :width].reshape(-1, 3)
        t.pos = (pos_c if len(pos_c) == len(flat) else pos_c.index_select(0, flat)).float()
        return t, sizes, flat

    monkeypatch.setattr(uma, "_pack_atomic_batch", _fake_pack)
    b2, x2 = Batch.from_structures(
        [([1, 1], [[0.0, 0.0, 0.0], [0.7, 0.0, 0.0]]), ([8, 1, 1], [[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [0.0, 0.9, 0.0]])],
        device="cpu",
    )
    e, f, h = uma.evaluate_energy_forces_and_hessians(b2, x2)
    assert backbone_calls == 1 and hip_feature_calls == 0
    assert uma.stats.fused_batches == 1 and uma.stats.fused_geometries == 2
    assert e.tolist() == [2.0, 3.0]
    torch.testing.assert_close(h[1, :9, :9], 3.0 * torch.eye(9, dtype=torch.float64))

    # 2) HIP-Orb single-backbone reuse via base(graph) -> features(..., base_out=predictions)
    orb_base_calls = 0

    class _FakeAtomGraphs:
        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)

    def _fake_rg(positions, cells, pbcs, radius, max_number_neighbors, n_node, node_batch_index, device, **kw):
        ei = torch.zeros((2, 0), dtype=torch.long, device=device)
        return ei, torch.zeros((0, 3), device=device), torch.zeros((0, 3), device=device), torch.zeros_like(n_node)

    monkeypatch.setitem(sys.modules, "orb_models", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "orb_models.common", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "orb_models.common.atoms", SimpleNamespace(graph_featurization=SimpleNamespace(batch_compute_pbc_radius_graph=_fake_rg))
    )
    monkeypatch.setitem(
        sys.modules, "orb_models.common.atoms.graph_featurization", SimpleNamespace(batch_compute_pbc_radius_graph=_fake_rg)
    )
    monkeypatch.setitem(
        sys.modules, "orb_models.common.atoms.batch", SimpleNamespace(graph_batch=SimpleNamespace(AtomGraphs=_FakeAtomGraphs))
    )
    monkeypatch.setitem(
        sys.modules, "orb_models.common.atoms.batch.graph_batch", SimpleNamespace(AtomGraphs=_FakeAtomGraphs)
    )

    class _FakeOrbBase(torch.nn.Module):
        energy_name = "energy"
        grad_forces_name = "forces"

        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))

        def forward(self, graph):
            nonlocal orb_base_calls
            orb_base_calls += 1
            return {"energy": graph.n_node.to(torch.float32), "forces": -graph.node_features["positions"].clone(), "latents": True}

    class _FakeOrbHIP:
        adapter = SimpleNamespace(radius=6.0, max_num_neighbors=20)
        base = _FakeOrbBase()

        def features(self, graph, sizes=None, base_out=None):
            assert base_out is not None and base_out["latents"] is True
            return sizes

        def head(self, features):
            return [torch.eye(3 * int(n)) * float(n) for n in features.tolist()]

    orb = HIPOrbBackend(_FakeOrbHIP(), device="cpu")
    e_o, f_o, h_o = orb.evaluate_energy_forces_and_hessians(b2, x2)
    assert orb_base_calls == 1 and orb.stats.fused_batches == 1
    assert e_o.tolist() == [2.0, 3.0]
    torch.testing.assert_close(f_o[0, :2], -x2[0, :2], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(h_o[0, :6, :6], 2.0 * torch.eye(6, dtype=torch.float64))

    # CartesianTensorHIPOrb (1M V2) single-pass GNN hook fusion + batched RigidProjection
    eq_base_calls = 0

    class _FakeGNNStack(torch.nn.Module):
        def forward(self, nodes, edges):
            return nodes + 1.0, edges + 0.5

    class _FakeLatentChargesHead(torch.nn.Module):
        def forward(self, nodes, graph):
            return torch.zeros((len(nodes), 1), dtype=nodes.dtype)

    class _FakeEnergyHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.normalizer = SimpleNamespace(inverse=lambda x: x)
            self.mlp = lambda x: torch.zeros((len(x), 1), dtype=x.dtype)

        def absolute_energy(self, raw_e, graph, fp64=True):
            # Offset by -100.0 * n_node so ModuleDict dispatch (non-dict!) is verified against predict()
            out = raw_e - 100.0 * graph.n_node.to(raw_e.dtype)
            return out.to(torch.float64 if fp64 else raw_e.dtype)

    class _FakeEqOrbBase(torch.nn.Module):
        energy_name = "energy"
        grad_forces_name = "forces"

        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
            self.model = SimpleNamespace(gnn_stacks=torch.nn.ModuleList([_FakeGNNStack() for _ in range(4)]))
            self.heads = torch.nn.ModuleDict(
                {"latent_charges": _FakeLatentChargesHead(), "energy": _FakeEnergyHead()}
            )
            self.coulomb_module = SimpleNamespace(coulomb_constant=14.3996, direct_coulomb_erf_damping_sigma=None)
            self.pair_repulsion = False

        def predict(self, graph, split=False):
            preds = self(graph)
            return {
                "energy": self.heads["energy"].absolute_energy(preds["energy"], graph, fp64=True),
                "forces": preds["forces"],
            }

        def forward(self, graph):
            nonlocal eq_base_calls
            eq_base_calls += 1
            n_tot = len(graph.node_features["positions"])
            nodes = torch.zeros((n_tot, 8), dtype=torch.float32)
            edges = torch.zeros((max(1, len(graph.senders)), 8), dtype=torch.float32)
            for stack in self.model.gnn_stacks:
                nodes, edges = stack(nodes, edges)
            return {
                "energy": graph.n_node.to(torch.float32),
                "forces": -graph.node_features["positions"].clone(),
            }

    class _FakeCartesianHead(torch.nn.Module):
        num_orb_layers = 3

        def forward(self, feat):
            assert len(feat.orb_node_layers) == 3
            # Verify last-3 stacks captured outputs 2.0, 3.0, 4.0 and final edges 2.0
            assert float(feat.orb_node_layers[0][0, 0]) == 2.0
            assert float(feat.orb_node_layers[-1][0, 0]) == 4.0
            assert float(feat.edges[0, 0]) == 2.0
            return [torch.eye(3 * int(n), dtype=torch.float32) * float(n) for n in feat.sizes.tolist()]

    proj_calls = []

    class _FakeProjector(torch.nn.Module):
        def forward(self, h_b, pos_b, f_b, z_b):
            proj_calls.append((tuple(h_b.shape), tuple(pos_b.shape), tuple(f_b.shape), tuple(z_b.shape)))
            return h_b + 0.25 * torch.eye(h_b.shape[-1], dtype=h_b.dtype, device=h_b.device)

    eq_hip = SimpleNamespace(
        adapter=SimpleNamespace(radius=6.0, max_num_neighbors=20),
        base=_FakeEqOrbBase(),
        head=_FakeCartesianHead(),
    )
    orb_eq = HIPOrbBackend(eq_hip, projector=_FakeProjector(), device="cpu")
    assert orb_eq._is_eq is True
    e_ef_only, _ = orb_eq.evaluate_energy_forces(b2, x2)
    eq_base_calls = 0
    e_eq, f_eq, h_eq = orb_eq.evaluate_energy_forces_and_hessians(b2, x2)
    assert eq_base_calls == 1 and orb_eq.stats.fused_batches == 1
    torch.testing.assert_close(e_eq, e_ef_only)
    assert e_eq.tolist() == [-198.0, -297.0]
    assert len(proj_calls) == 2
    torch.testing.assert_close(h_eq[0, :6, :6], 2.25 * torch.eye(6, dtype=torch.float64))
    torch.testing.assert_close(h_eq[1, :9, :9], 3.25 * torch.eye(9, dtype=torch.float64))


def test_prfo_refill_queue_and_physics_prune():
    backend = AnalyticBackend(_proton_transfer_pes, device="cpu")
    (z4, r4), _ = _make_pt_pair(with_spectator=False)
    (z5, r5), _ = _make_pt_pair(with_spectator=True)

    structs, tans = [], []
    offsets = [-0.18, 0.16, -0.12, 0.20, -0.14]
    for i, dx in enumerate(offsets):
        z, base = (z4, r4) if i % 2 == 0 else (z5, r5)
        g = base.clone()
        g[3] = torch.tensor([dx, -0.82, 0.03 * ((-1) ** i)], dtype=torch.float64)
        t = torch.zeros_like(g)
        t[3, 0] = 1.0
        structs.append((z, g))
        tans.append(t)

    res = hipo.prfo_search(backend, structs, tangents=tans, fmax=1e-4, max_steps=30, max_batch=2)
    assert res.converged.all(), res.statuses
    assert [len(g) for g in res.geometries] == [4, 5, 4, 5, 4]
    expected = 1.6 * (0.65**4)
    torch.testing.assert_close(res.energies, torch.full_like(res.energies, expected), atol=1e-4, rtol=1e-4)

    # Physics pruning: pure convex quadratic bowl has positive ascent eigenvalue every step -> pruned_positive_eig
    def convex_bowl(pos, mask, batch, rows):
        d01 = (pos[:, 1] - pos[:, 0]).norm(dim=-1)
        return 5.0 * (d01 - 1.2).square()

    bowl_backend = AnalyticBackend(convex_bowl, device="cpu")
    z_co = torch.tensor([6, 8], dtype=torch.long)
    x_co = torch.tensor([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]], dtype=torch.float64)
    solver = hipo.SaddleSolver(
        fmax=1e-4, max_steps=20, physics_prune=True, prune_pos_eig_streak=3, prune_energy_eV=0.5, prune_energy_min_step=1
    )
    b_co, p_co = Batch.from_structures([(z_co, x_co)], device="cpu")
    pruned = solver.run(bowl_backend, b_co, p_co)
    assert not pruned.converged[0]
    assert pruned.statuses[0] in {"pruned_positive_eig", "pruned_energy"}
    assert int(pruned.iterations[0]) < 20


def test_torsional_mode_screening_and_irc_skip():
    # 1) Reactive proton-transfer TS -> NOT torsional
    pt_backend = AnalyticBackend(_proton_transfer_pes, device="cpu")
    r_pt, _ = _make_pt_pair()
    ts_pt = r_pt[1].clone()
    ts_pt[3] = torch.tensor([0.0, -0.85, 0.0], dtype=torch.float64)
    b_pt, x_pt = Batch.from_structures([(r_pt[0], ts_pt)], device="cpu")
    h_pt = pt_backend.evaluate_hessians(b_pt, x_pt)[0]
    score_pt = hipo.score_imaginary_mode(r_pt[0], ts_pt, h_pt)
    assert not score_pt.likely_torsional
    assert hipo.is_reactive_mode(r_pt[0], ts_pt, h_pt)

    # 2) Pure H-C-C-H dihedral torsion barrier (eclipsed phi=0) -> likely_torsional=True
    def torsion_pes(pos, mask, batch, rows):
        b0 = pos[:, 1] - pos[:, 0]
        b1 = pos[:, 2] - pos[:, 1]
        b2 = pos[:, 3] - pos[:, 2]
        d01, d12, d23 = b0.norm(dim=-1), b1.norm(dim=-1), b2.norm(dim=-1)
        bonds = 25.0 * ((d01 - 1.1).square() + (d12 - 1.5).square() + (d23 - 1.1).square())
        u0 = b0 / d01[:, None].clamp_min(1e-12)
        u1 = b1 / d12[:, None].clamp_min(1e-12)
        u2 = b2 / d23[:, None].clamp_min(1e-12)
        cos_a = (-u0 * u1).sum(dim=-1)
        cos_b = (-u1 * u2).sum(dim=-1)
        angles = 15.0 * ((cos_a - (-0.3333)).square() + (cos_b - (-0.3333)).square())
        n1 = torch.linalg.cross(b0, b1)
        n2 = torch.linalg.cross(b1, b2)
        cos_phi = (n1 * n2).sum(dim=-1) / (n1.norm(dim=-1) * n2.norm(dim=-1)).clamp_min(1e-12)
        # Maximum at eclipsed (cos_phi = +1), minimum at trans (cos_phi = -1)
        return bonds + angles + 0.15 * cos_phi

    t_backend = AnalyticBackend(torsion_pes, device="cpu")
    z_t = torch.tensor([1, 6, 6, 1], dtype=torch.long)
    # Eclipsed H-C-C-H geometry (all in xy-plane, H on +y side -> dihedral phi=0)
    dx_h = 1.1 * (1.0 / 3.0)
    dy_h = 1.1 * math.sqrt(8.0 / 9.0)
    x_t = torch.tensor(
        [[-dx_h, dy_h, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5 + dx_h, dy_h, 0.0]],
        dtype=torch.float64,
    )
    bt, xt = Batch.from_structures([(z_t, x_t)], device="cpu")
    ht = t_backend.evaluate_hessians(bt, xt)[0]
    score_t = hipo.score_imaginary_mode(z_t, x_t, ht)
    assert score_t.lowest_freq_cm1 < -25.0
    assert score_t.likely_torsional
    assert not hipo.is_reactive_mode(z_t, x_t, ht)

    irc_t = hipo.verify_irc(t_backend, [(z_t, x_t)], saddle_hessians=ht[None], screen_torsions=True, irc_steps=2, max_steps=10)
    assert irc_t.torsional_screened == [True]
    assert irc_t.distinct_basins == [False]

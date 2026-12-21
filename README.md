# HIPO

Minimal, pure-PyTorch GPU-batched Hessian optimization and transition-state search library for **HIP** foundation models (**HIP-UMA** and **HIP-Orb**, or any custom batched PyTorch model).

**Single dependency: `torch`** (zero `ase`, `numpy`, `scipy`, `networkx`, `sella`, or `jax` anywhere in the library).

## Algorithms

Everything runs vectorized on GPU across ragged batches of molecules with automatic size-sorted chunking and CUDA OOM splitting:

| Algorithm | Entry Point | Description |
|---|---|---|
| **Hessian Geometry Optimization** | `minimize(...)` | Low-rank $O(6d^2)$ Eckart-projected shifted Newton–Marquardt with single-backbone fused $(E, F, H)$ and optional `monotonic=True` negative-curvature escape. |
| **Restricted P-RFO Saddle Search** | `prfo_search(...)` / `SaddleSolver` | Batched mode-following Partitioned-RFO with exact secular descent solve, HIP-tolerant image-work acceptance, undamped Newton basin switch, higher-order saddle escape, opt-in `physics_prune=True`, and continuous-batch refill queuing (`max_batch=...` / `SaddleSolver.run_queue`). |
| **Double-Ended Hessian NEB** | `neb_search(...)` | GPU-batched IDPP initialization, Henkelman–Jónsson improved upwind tangents, 2nd-order Hessian-preconditioned perpendicular relaxation ($P_\perp = P_{\text{rigid}} - \hat{t}\hat{t}^\top$), 1D RFO climbing, arc-length redistribution, and P-RFO polish. |
| **Single-Ended Hessian NEB** | `single_ended_neb(...)` | Single-ended improvement over bare P-RFO: grows a valley-following band outward from a reactant minimum (along a driving direction or $\pm$ softest HIP eigenvectors) with Hessian-preconditioned perpendicular relaxation until crossing a ridge, optimizes the climbing string, and polishes with P-RFO. |
| **Batched Hessian IRC** | `verify_irc(...)` | Mass-weighted $\pm\varepsilon$ imaginary-mode launch, exact quadratic exponential-flow IRC predictor steps with HIP Hessians, optional pre-IRC torsional mode screening (`screen_torsions=True`, `score_imaginary_mode`), monotonic Newton–Marquardt descent, and bond-graph connectivity check. |
| **Frequencies & Thermo** | `vibrational_frequencies(...)`, `thermochemistry(...)`, `deduplicate(...)` | Mass-weighted Eckart-projected harmonic frequencies ($\text{cm}^{-1}$), batched Grimme quasi-RRHO thermochemistry ($ZPE, H, S, G$), and permutation/$E(3)$-invariant clustering. |

### Large Systems (`hipo.large`)

For macromolecules, proteins, and nanostructures ($N \sim 500\text{--}50{,}000+$ atoms) where dense $3N \times 3N$ Hessians are infeasible, import the separate `hipo.large` subpackage (also 100% pure PyTorch, zero `ase`/`numpy`/`scipy`):

| Algorithm | Entry Point (`hipo.large`) | Description |
|---|---|---|
| **Sparse Block Hessian & Chunked HIP-UMA** | `SparseBlockHessian`, `SparseHIPUMABackend`, `FDHVPOperator` | GPU-resident sparse $3\times 3$-block Hessian with exact ASR and lazy CSR SpMV/SpMM, chunked sparse HIP-UMA assembly at configurable `readout_cutoff`, and matrix-free centered FD-HVP. |
| **Krylov Geometry Relaxation** | `relax_large(..., method="rfo_lbfgs" \| "knm_lbfgs" \| "knm")` | Default `rfo_lbfgs` (asymmetric RFO spectral filter, per-atom diagonal outlier regularization, 1-step Strong-Wolfe expansion, and force-explosion guard), plus symmetric `knm_lbfgs` and `knm`. |
| **Normal Mode Analysis** | `lanczos_nma(...)`, `davidson_nma(...)` | Standalone sparse Lanczos lowest-$k$ modes and **HIP-Davidson** (sparse HIP spectral Krylov preconditioner accelerating exact matrix-free FD-HVP modes to certified residual tolerance). |
| **SLQ Vibrational Thermo** | `slq_thermo(...)` | Full-reorthogonalization Rademacher Stochastic Lanczos Quadrature for $O(N)$ ZPE, $U_{\text{vib}}$, $C_V$, specific heat $c_v$ (J/(g·K)), Grimme $S_{\text{qRRHO}}$, and $F_{\text{qRRHO}}$ with per-probe SEM and optional low-mode deflation. |

## Install

```bash
pip install -e .
# or with pytest:
uv pip install -e ".[dev]"
```

## Loading HIP Models

### HIP-UMA (auto-download `hip-uma-dft`)

Install [`hip-uma`](https://github.com/BurgerAndreas/hip-uma) and `huggingface_hub`, and log in with `hf auth login` (or set `HF_TOKEN`) after accepting access to [`facebook/UMA`](https://huggingface.co/facebook/UMA) and [`andreasburger/HIP-UMA-OMol25`](https://huggingface.co/datasets/andreasburger/HIP-UMA-OMol25).

```python
import hipo

# Auto-downloads frozen UMA-S-1.2 + hip-uma-dft (0 E/F drift, DFT-calibrated)
backend = hipo.HIPUMABackend.from_pretrained(device="cuda", hip_precision="fp16")

# Or load explicit local checkpoint files:
backend = hipo.HIPUMABackend.from_checkpoints(
    uma_checkpoint="/path/to/uma-s-1p2.pt",
    hip_checkpoint="/path/to/checkpoint.pt",
    device="cuda",
    hip_precision="fp16",
)
```

### HIP-Orb (native pure-PyTorch, zero ASE, auto-download 1M `hip-orb-dft`)

Install [`hip-orb`](https://github.com/BurgerAndreas/hip-orb) and `huggingface_hub`, and log in with `hf auth login` after accepting access to [`andreasburger/HIP-OrbMol-OMol25`](https://huggingface.co/datasets/andreasburger/HIP-OrbMol-OMol25).

```python
import hipo

# Auto-downloads frozen OrbMol-v2 + 1M hip-orb-dft (`CartesianTensorHIPOrb` + `RigidProjection`, 0 E/F drift)
backend = hipo.HIPOrbBackend.from_pretrained(device="cuda")

# Or load explicit local checkpoint files (or disable RigidProjection):
backend = hipo.HIPOrbBackend.from_pretrained(
    orb_weights="/path/to/orbmol-v2.ckpt",
    head_checkpoint="/path/to/head.pt",
    device="cuda",
    apply_rigid_projection=True,
)

# Or wrap an already-loaded CartesianTensorHIPOrb / HIPOrbPredictor / HIPOrb instance:
backend = hipo.HIPOrbBackend(hip_orb_model, device="cuda")
```

To wrap any other custom batched PyTorch model, subclass `hipo.ChunkedBackend` and implement `_eval_ef_chunk` and `_eval_hess_chunk`.

## Quickstart

Structures are plain `(numbers, positions)` or `(numbers, positions, charge, spin)` tuples of PyTorch tensors/lists (default `charge=0, spin=1`). Duck-typed objects exposing `.numbers` and `.positions` (such as `ase.Atoms`) also work automatically without `hipo` importing `ase`.

```python
import torch
import hipo

backend = hipo.HIPUMABackend.from_pretrained(device="cuda")

z = torch.tensor([1, 6, 7])  # H, C, N
r_pos = torch.tensor([[-1.07, 0.0, 0.0], [0.0, 0.0, 0.0], [1.16, 0.0, 0.0]])
p_pos = torch.tensor([[ 2.16, 0.0, 0.0], [0.0, 0.0, 0.0], [1.17, 0.0, 0.0]])

# 1. Batched Hessian geometry optimization
min_res = hipo.minimize(backend, [(z, r_pos), (z, p_pos)], fmax=0.02)
r_opt, p_opt = min_res.geometries

# 2. Double-ended Hessian NEB / climbing string + P-RFO polish
[neb_res] = hipo.neb_search(backend, [((z, r_opt), (z, p_opt))], n_images=5, string_steps=12, retain_hessians=True)

# 3. Single-ended Hessian NEB (improvement over bare P-RFO from a minimum)
se_results = hipo.single_ended_neb(backend, [(z, r_opt)], n_modes=2)

# 4. Direct Restricted P-RFO from TS guesses
sad_res = hipo.prfo_search(backend, [(z, neb_res.ts_positions)], fmax=0.03)

# 5. Batched two-sided Hessian IRC verification
irc_res = hipo.verify_irc(
    backend,
    [(z, neb_res.ts_positions)],
    saddle_hessians=neb_res.ts_hessian[None],
    expected_endpoints=[((z, r_opt), (z, p_opt))],
)
```

## Examples & Tests

- [`examples/quickstart.py`](examples/quickstart.py) — zero-download analytic PES demo (runs in ~1 s on CPU or GPU).
- [`examples/hip_uma_ts_search.py`](examples/hip_uma_ts_search.py) — full GPU TS-search workflow with auto-downloaded `hip-uma-dft` (or `--backend orb` for `hip-orb-dft`) on HCN ⇌ HNC and H₂CO ⇌ H₂ + CO.
- [`examples/large_system.py`](examples/large_system.py) — `hipo.large` workflow (`relax_large`, `lanczos_nma`, `davidson_nma`, `slq_thermo`) with both a zero-download synthetic mode and `--xyz structure.xyz` for GPU `SparseHIPUMABackend`.

```bash
pytest -v
python examples/quickstart.py
python examples/large_system.py                     # synthetic hipo.large demo
python examples/large_system.py --xyz protein.xyz   # GPU SparseHIPUMABackend
python examples/hip_uma_ts_search.py                # HIP-UMA default
python examples/hip_uma_ts_search.py --backend orb  # HIP-Orb default
```

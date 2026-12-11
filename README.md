# HIPO

Minimal, pure-PyTorch GPU-batched Hessian optimization and transition-state search library for **HIP** (Hessian Interatomic Potentials: **HIP-UMA**, **HIP-Orb**, **HIP v1**, or any custom batched PyTorch model).

**Single dependency: `torch`** (no `ase`, `numpy`, `scipy`, `networkx`, `sella`, or `jax`).

## Algorithms

Everything runs vectorized on GPU across ragged batches of molecules with automatic size-sorted chunking and CUDA OOM splitting:

| Algorithm | Entry Point | Description |
|---|---|---|
| **Hessian Geometry Optimization** | `minimize(...)` | Eckart-projected trust-region shifted Newton–Marquardt with exact HIP Hessians and optional `monotonic=True` negative-curvature escape. |
| **Restricted P-RFO Saddle Search** | `prfo_search(...)` / `SaddleSolver` | Batched mode-following Partitioned-RFO with exact secular descent solve, unstable-mode preference, image-work + Hessian-agreement acceptance, and higher-order saddle escape. |
| **Double-Ended Hessian NEB** | `neb_search(...)` | GPU-batched IDPP initialization, Henkelman–Jónsson improved upwind tangents, 2nd-order Hessian-preconditioned perpendicular relaxation ($P_\perp = P_{\text{rigid}} - \hat{t}\hat{t}^\top$), 1D RFO climbing, arc-length redistribution, and P-RFO polish. |
| **Single-Ended Hessian NEB** | `single_ended_neb(...)` | Single-ended improvement over bare P-RFO: grows a valley-following band outward from a reactant minimum (along a driving direction or $\pm$ softest HIP eigenvectors) with Hessian-preconditioned perpendicular relaxation until crossing a ridge, optimizes the climbing string, and polishes with P-RFO. |
| **Batched Hessian IRC** | `verify_irc(...)` | Mass-weighted $\pm\varepsilon$ imaginary-mode launch, exact quadratic exponential-flow IRC predictor steps with HIP Hessians, monotonic Newton–Marquardt descent to both minima, and bond-graph connectivity check. |
| **Frequencies & Deduplication** | `vibrational_frequencies(...)`, `deduplicate(...)` | Mass-weighted Eckart-projected harmonic frequencies ($\text{cm}^{-1}$) and permutation/$E(3)$-invariant clustering. |

## Install

```bash
pip install -e .
# or with pytest:
uv pip install -e ".[dev]"
```

## Quickstart

Structures are plain `(numbers, positions)` or `(numbers, positions, charge, spin)` tuples of PyTorch tensors/lists (default `charge=0, spin=1`). Duck-typed objects exposing `.numbers` and `.positions` (such as `ase.Atoms`) also work automatically without `hipo` importing `ase`.

```python
import torch
import hipo

# 1. Pick a HIP backend
backend = hipo.HIPUMABackend.from_checkpoints(
    uma_checkpoint="/path/to/uma-s-1p2.pt",
    hip_checkpoint="/path/to/hip-uma.pt",
    device="cuda",
    hip_precision="fp16",
)
# Also available:
#   hipo.HIPV1Backend(equiformer_torch_calc, device="cuda")
#   hipo.HIPOrbBackend(hip_orb_model, device="cuda")
#   Or subclass hipo.ChunkedBackend for any custom PyTorch model.

z = torch.tensor([7, 6, 8, 1])  # N, C, O, H
r_pos = torch.tensor([[-1.225, 0.0, 0.0], [0.0, 0.78, 0.0], [1.225, 0.0, 0.0], [-0.55, -0.85, 0.0]])
p_pos = torch.tensor([[-1.225, 0.0, 0.0], [0.0, 0.78, 0.0], [1.225, 0.0, 0.0], [ 0.55, -0.85, 0.0]])

# 2. Batched Hessian geometry optimization
min_res = hipo.minimize(backend, [(z, r_pos), (z, p_pos)], fmax=0.03)
r_opt, p_opt = min_res.geometries

# 3. Double-ended Hessian NEB / climbing string + P-RFO polish
[neb_res] = hipo.neb_search(backend, [((z, r_opt), (z, p_opt))], n_images=5, string_steps=12, retain_hessians=True)

# 4. Single-ended Hessian NEB (improvement over bare P-RFO from a minimum)
direction = hipo.coordinate_direction(r_opt, stretches=[(0, 3)], contractions=[(2, 3)])
se_results = hipo.single_ended_neb(backend, [(z, r_opt)], directions=[direction], retain_hessians=True)
# Or omit `directions` to automatically probe +/- softest HIP modes:
# se_results = hipo.single_ended_neb(backend, [(z, r_opt)], n_modes=2)

# 5. Direct Restricted P-RFO from TS guesses
sad_res = hipo.prfo_search(backend, [(z, ts_guess)], fmax=0.035)

# 6. Batched two-sided Hessian IRC verification
irc_res = hipo.verify_irc(
    backend,
    [(z, neb_res.ts_positions)],
    saddle_hessians=neb_res.ts_hessian[None],
    expected_endpoints=[((z, r_opt), (z, p_opt))],
)
```

## Run Tests & Example

```bash
pytest -v
python examples/quickstart.py
```

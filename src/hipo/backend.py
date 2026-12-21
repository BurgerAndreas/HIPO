"""Pure-PyTorch ragged molecular batches, OOM-safe chunking, and HIP-UMA / HIP-Orb backends."""

from __future__ import annotations

import hashlib
import inspect
import os
import time
from collections import OrderedDict
from copy import copy
from dataclasses import asdict, dataclass, field
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Protocol, Sequence

import torch

from .geom import atomic_masses_for

DEFAULT_HIP_UMA_REPO = "andreasburger/HIP-UMA-OMol25"
DEFAULT_HIP_ORB_REPO = "andreasburger/HIP-OrbMol-OMol25"
DEFAULT_HIP_REPO_TYPE = "dataset"
DEFAULT_HIP_REPO = DEFAULT_HIP_UMA_REPO
DEFAULT_HIP_UMA_FILENAME = "checkpoints/hip-uma-dft/checkpoint.pt"
DEFAULT_HIP_ORB_FILENAME = "checkpoints/hip-orb-dft/head.pt"


@dataclass
class EvaluationStats:
    """Cumulative PES evaluation counts and wall-clock timings."""

    energy_force_batches: int = 0
    energy_force_geometries: int = 0
    hessian_batches: int = 0
    hessian_geometries: int = 0
    fused_batches: int = 0
    fused_geometries: int = 0
    oom_splits: int = 0
    energy_force_wall_s: float = 0.0
    hessian_wall_s: float = 0.0
    fused_wall_s: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def reset(self) -> None:
        self.energy_force_batches = 0
        self.energy_force_geometries = 0
        self.hessian_batches = 0
        self.hessian_geometries = 0
        self.fused_batches = 0
        self.fused_geometries = 0
        self.oom_splits = 0
        self.energy_force_wall_s = 0.0
        self.hessian_wall_s = 0.0
        self.fused_wall_s = 0.0


def _unpack_structure(item: Any, default_charge: int, default_spin: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Accept `(numbers, positions)`, `(numbers, positions, charge, spin)`, or duck-typed objects (e.g. ASE Atoms)."""
    if isinstance(item, tuple):
        if len(item) == 2:
            numbers, positions = item
            charge, spin = default_charge, default_spin
        elif len(item) == 4:
            numbers, positions, charge, spin = item
        else:
            raise ValueError("Structure tuple must be (numbers, positions) or (numbers, positions, charge, spin)")
    elif hasattr(item, "numbers") and hasattr(item, "positions"):
        numbers, positions = item.numbers, item.positions
        info = getattr(item, "info", {}) or {}
        charge = int(info.get("charge", default_charge))
        spin = int(info.get("spin", default_spin))
    else:
        raise TypeError("Expected (numbers, positions[, charge, spin]) tuple or object with .numbers and .positions")
    z = torch.as_tensor(numbers, dtype=torch.long).reshape(-1)
    pos = torch.as_tensor(positions, dtype=torch.float64).reshape(-1, 3)
    if len(z) == 0 or len(z) != len(pos):
        raise ValueError(f"Invalid structure shapes: numbers={tuple(z.shape)}, positions={tuple(pos.shape)}")
    return z, pos, int(charge), int(spin)


@dataclass
class Batch:
    """Padded ragged batch metadata for K isolated molecules of varying atom counts."""

    numbers: torch.Tensor     # (B, N_max) int64
    atom_mask: torch.Tensor   # (B, N_max) bool
    masses: torch.Tensor      # (B, N_max) float64
    charges: torch.Tensor     # (B,) int64
    spins: torch.Tensor       # (B,) int64
    sizes: torch.Tensor       # (B,) int64
    _host_keys: tuple[tuple[tuple[int, ...], int, int], ...] = ()
    _plans: dict[Any, Any] = field(default_factory=dict, repr=False)

    @property
    def batch_size(self) -> int:
        return int(self.numbers.shape[0])

    @property
    def max_atoms(self) -> int:
        return int(self.numbers.shape[1])

    @property
    def device(self) -> torch.device:
        return self.numbers.device

    def select(self, indices: torch.Tensor, *, host_indices: list[int] | None = None) -> Batch:
        if host_indices is None:
            host_indices = indices.detach().cpu().tolist()
        parent_keys = self.element_keys()
        keys = tuple(parent_keys[i] for i in host_indices)
        return Batch(
            self.numbers[indices],
            self.atom_mask[indices],
            self.masses[indices],
            self.charges[indices],
            self.spins[indices],
            self.sizes[indices],
            keys,
        )

    def element_keys(self) -> tuple[tuple[tuple[int, ...], int, int], ...]:
        if not self._host_keys:
            rows = zip(*(x.tolist() for x in (self.numbers, self.sizes, self.charges, self.spins)), strict=True)
            self._host_keys = tuple((tuple(z[:n]), int(q), int(s)) for z, n, q, s in rows)
        return self._host_keys

    def unpad(self, positions: torch.Tensor) -> list[torch.Tensor]:
        """Split padded `(B, N_max, 3)` positions into a list of `(N_i, 3)` tensors."""
        return [positions[i, : int(n)].detach().clone() for i, n in enumerate(self.sizes.tolist())]

    def unpad_numbers(self) -> list[torch.Tensor]:
        return [self.numbers[i, : int(n)].detach().clone() for i, n in enumerate(self.sizes.tolist())]

    @classmethod
    def from_structures(
        cls,
        structures: Sequence[Any],
        *,
        device: str | torch.device = "cpu",
        default_charge: int = 0,
        default_spin: int = 1,
    ) -> tuple[Batch, torch.Tensor]:
        """Pack structures into a padded `Batch` and float64 `positions` tensor `(B, N_max, 3)`.

        Each structure may be `(numbers, positions)`, `(numbers, positions, charge, spin)`,
        or any duck-typed object exposing `.numbers` and `.positions` (e.g. `ase.Atoms`).
        """
        if not structures:
            raise ValueError("Expected at least one structure")
        parsed = [_unpack_structure(s, default_charge, default_spin) for s in structures]
        b = len(parsed)
        sizes_list = [len(z) for z, _, _, _ in parsed]
        max_n = max(sizes_list)

        numbers = torch.zeros((b, max_n), dtype=torch.long)
        positions = torch.zeros((b, max_n, 3), dtype=torch.float64)
        charges = torch.empty(b, dtype=torch.long)
        spins = torch.empty(b, dtype=torch.long)
        keys: list[tuple[tuple[int, ...], int, int]] = []
        for i, (z, pos, q, s) in enumerate(parsed):
            n = len(z)
            numbers[i, :n] = z.cpu()
            positions[i, :n] = pos.cpu()
            charges[i] = q
            spins[i] = s
            keys.append((tuple(z.tolist()), q, s))

        sizes = torch.tensor(sizes_list, dtype=torch.long)
        mask = torch.arange(max_n)[None, :] < sizes[:, None]
        masses = atomic_masses_for(numbers).masked_fill(~mask, 1.0)
        dev = torch.device(device)
        batch = cls(
            numbers.to(dev),
            mask.to(dev),
            masses.to(dev),
            charges.to(dev),
            spins.to(dev),
            sizes.to(dev),
            tuple(keys),
        )
        return batch, positions.to(dev)


class PESBackend(Protocol):
    """Minimal protocol required by all optimizers in hipo."""

    device: torch.device
    stats: EvaluationStats

    def evaluate_energy_forces(
        self, batch: Batch, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def evaluate_hessians(
        self, batch: Batch, positions: torch.Tensor
    ) -> torch.Tensor: ...

    def evaluate_energy_forces_and_hessians(
        self, batch: Batch, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


class ChunkedBackend:
    """Size-sorted chunking and automatic CUDA OOM-splitting base for PES backends.

    Subclass this and implement `_eval_ef_chunk` and `_eval_hess_chunk` (and optionally
    `_eval_efh_chunk` with `supports_fused_efh = True` for single-backbone fused E/F+H).
    """

    supports_fused_efh: bool = False

    def __init__(
        self,
        *,
        device: str | torch.device = "cpu",
        max_structures: int = 64,
        max_atoms: int = 2048,
        max_hessian_elements: int = 8_000_000,
        max_ef_structures: int | None = None,
        max_ef_atoms: int | None = None,
    ):
        if min(max_structures, max_atoms, max_hessian_elements) <= 0:
            raise ValueError("Chunk limits must be positive")
        self.device = torch.device(device)
        self.max_structures = int(max_structures)
        self.max_atoms = int(max_atoms)
        self.max_hessian_elements = int(max_hessian_elements)
        self.max_ef_structures = self.max_structures if max_ef_structures is None else int(max_ef_structures)
        self.max_ef_atoms = self.max_atoms if max_ef_atoms is None else int(max_ef_atoms)
        if min(self.max_ef_structures, self.max_ef_atoms) <= 0:
            raise ValueError("Energy/force chunk limits must be positive")
        self.stats = EvaluationStats()

    def _plan(self, batch: Batch, hessian: bool):
        lim_s = self.max_structures if hessian else self.max_ef_structures
        lim_a = self.max_atoms if hessian else self.max_ef_atoms
        plan_key = (hessian, lim_s, lim_a, self.max_hessian_elements)
        if plan_key in batch._plans:
            return batch._plans[plan_key]

        keys = batch.element_keys()
        sizes = [len(key[0]) for key in keys]
        order = sorted(range(batch.batch_size), key=lambda i: sizes[i])
        groups: list[list[int]] = []
        group: list[int] = []
        atoms = 0
        for idx in order:
            n = sizes[idx]
            hess_cost = (3 * n) ** 2 if hessian else 0
            if n > lim_a or hess_cost > self.max_hessian_elements:
                raise ValueError(f"Molecule of {n} atoms exceeds backend chunk limits")
            if group and (
                len(group) >= lim_s
                or atoms + n > lim_a
                or (len(group) + 1) * hess_cost > self.max_hessian_elements
            ):
                groups.append(group)
                group, atoms = [], 0
            group.append(idx)
            atoms += n
        if group:
            groups.append(group)

        plan = [
            (
                torch.tensor(g, device=batch.device, dtype=torch.long),
                [sizes[i] for i in g],
                tuple(keys[i] for i in g),
            )
            for g in groups
        ]
        batch._plans[plan_key] = plan
        return plan

    def _eval_ef_chunk(
        self, batch: Batch, positions: torch.Tensor, rows: torch.Tensor, *, keys
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def _eval_hess_chunk(
        self, batch: Batch, positions: torch.Tensor, rows: torch.Tensor, *, keys
    ) -> torch.Tensor:
        raise NotImplementedError

    def _eval_efh_chunk(
        self, batch: Batch, positions: torch.Tensor, rows: torch.Tensor, *, keys
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e, f = self._eval_ef_chunk(batch, positions, rows, keys=keys)
        h = self._eval_hess_chunk(batch, positions, rows, keys=keys)
        return e, f, h

    def _evaluate(self, batch: Batch, x: torch.Tensor, hessian: bool):
        b, n = batch.batch_size, batch.max_atoms
        data = x.new_zeros((b, 3 * n, 3 * n) if hessian else (b, n, 3))
        energy = x.new_empty(b)
        label = "hessian" if hessian else "energy_force"

        def run_chunk(rows, sizes, keys):
            width = sizes[-1]
            mask = batch.atom_mask[rows, :width]
            t0 = time.perf_counter()
            try:
                if hessian:
                    d = 3 * width
                    h = self._eval_hess_chunk(batch, x, rows, keys=keys)[:, :d, :d].to(data)
                    dof = mask.repeat_interleave(3, dim=1)
                    data[rows, :d, :d] = 0.5 * (h + h.mT) * dof[:, :, None] * dof[:, None, :]
                else:
                    e, f = self._eval_ef_chunk(batch, x, rows, keys=keys)
                    energy[rows] = e.detach().to(energy)
                    data[rows, :width] = f[:, :width].detach().to(data) * mask[..., None]
            except torch.cuda.OutOfMemoryError:
                if len(rows) == 1:
                    raise
            else:
                dt = time.perf_counter() - t0
                setattr(self.stats, f"{label}_batches", getattr(self.stats, f"{label}_batches") + 1)
                setattr(self.stats, f"{label}_geometries", getattr(self.stats, f"{label}_geometries") + len(rows))
                setattr(self.stats, f"{label}_wall_s", getattr(self.stats, f"{label}_wall_s") + dt)
                return
            self.stats.oom_splits += 1
            torch.cuda.empty_cache()
            mid = len(rows) // 2
            run_chunk(rows[:mid], sizes[:mid], keys[:mid])
            run_chunk(rows[mid:], sizes[mid:], keys[mid:])

        for group in self._plan(batch, hessian):
            run_chunk(*group)
        return data if hessian else (energy, data)

    def _evaluate_fused(
        self, batch: Batch, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n = batch.batch_size, batch.max_atoms
        energy = x.new_empty(b)
        forces = x.new_zeros((b, n, 3))
        hessians = x.new_zeros((b, 3 * n, 3 * n))

        def run_chunk(rows, sizes, keys):
            width = sizes[-1]
            d = 3 * width
            mask = batch.atom_mask[rows, :width]
            dof = mask.repeat_interleave(3, dim=1)
            t0 = time.perf_counter()
            try:
                e, f, h = self._eval_efh_chunk(batch, x, rows, keys=keys)
                energy[rows] = e.detach().to(energy)
                forces[rows, :width] = f[:, :width].detach().to(forces) * mask[..., None]
                h_sub = h[:, :d, :d].detach().to(hessians)
                hessians[rows, :d, :d] = 0.5 * (h_sub + h_sub.mT) * dof[:, :, None] * dof[:, None, :]
            except torch.cuda.OutOfMemoryError:
                if len(rows) == 1:
                    raise
            else:
                dt = time.perf_counter() - t0
                self.stats.fused_batches += 1
                self.stats.fused_geometries += len(rows)
                self.stats.fused_wall_s += dt
                self.stats.energy_force_batches += 1
                self.stats.energy_force_geometries += len(rows)
                self.stats.hessian_batches += 1
                self.stats.hessian_geometries += len(rows)
                return
            self.stats.oom_splits += 1
            torch.cuda.empty_cache()
            mid = len(rows) // 2
            run_chunk(rows[:mid], sizes[:mid], keys[:mid])
            run_chunk(rows[mid:], sizes[mid:], keys[mid:])

        for group in self._plan(batch, hessian=True):
            run_chunk(*group)
        return energy, forces, hessians

    def evaluate_energy_forces(self, batch: Batch, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._evaluate(batch, positions, hessian=False)

    def evaluate_hessians(self, batch: Batch, positions: torch.Tensor) -> torch.Tensor:
        return self._evaluate(batch, positions, hessian=True)

    def evaluate_energy_forces_and_hessians(
        self, batch: Batch, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate (energy, forces, hessians), using a single backbone pass when supported."""
        if self.supports_fused_efh:
            return self._evaluate_fused(batch, positions)
        e, f = self.evaluate_energy_forces(batch, positions)
        h = self.evaluate_hessians(batch, positions)
        return e, f, h


class AnalyticBackend(ChunkedBackend):
    """Wrap a PyTorch energy (or ef/hess) callable for tests and prototyping."""

    def __init__(
        self,
        energy_fn: Callable | None = None,
        *,
        ef_fn: Callable | None = None,
        hess_fn: Callable | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if energy_fn is None and ef_fn is None:
            raise ValueError("Provide either energy_fn or ef_fn")
        self.energy_fn = energy_fn
        self.ef_fn = ef_fn
        self.hess_fn = hess_fn

    @torch.enable_grad()
    def _eval_ef_chunk(self, batch: Batch, positions: torch.Tensor, rows: torch.Tensor, *, keys):
        if self.ef_fn is not None:
            return self.ef_fn(batch, positions, rows)
        pos = positions[rows].detach().requires_grad_(True)
        energy = self.energy_fn(pos, batch.atom_mask[rows], batch, rows)
        forces = -torch.autograd.grad(energy.sum(), pos)[0]
        return energy.detach(), forces.detach()

    @torch.enable_grad()
    def _eval_hess_chunk(self, batch: Batch, positions: torch.Tensor, rows: torch.Tensor, *, keys):
        if self.hess_fn is not None:
            return self.hess_fn(batch, positions, rows)
        n = len(keys[-1][0])
        hessians = []
        for row in rows.split(1):
            pos, mask = positions[row].detach(), batch.atom_mask[row]

            def _energy(x):
                return self.energy_fn(x, mask, batch, row).sum()

            h = torch.autograd.functional.hessian(_energy, pos, vectorize=True)
            hessians.append(h.reshape(pos.numel(), pos.numel())[: 3 * n, : 3 * n])
        return torch.stack(hessians)


class HIPUMABackend(ChunkedBackend):
    """Pure-PyTorch GPU backend for HIP-UMA (FrozenHIP Hessian head + UMA-S-1.2 teacher).

    Builds Fairchem `AtomicData` templates directly from PyTorch tensors (zero ASE) and
    supports single-backbone fused `(E, F, H)` evaluation by capturing teacher backbone latents.
    Use `HIPUMABackend.from_pretrained(...)` to auto-download checkpoints from Hugging Face.
    """

    supports_fused_efh: bool = True

    def __init__(
        self,
        hip_uma_model: Any,
        *,
        device: str | torch.device | None = None,
        hip_precision: str | None = None,
        ef_precision: str = "fp32",
        batch_cache_size: int = 512,
        **kwargs,
    ):
        inferred = device if device is not None else getattr(hip_uma_model, "device", "cuda")
        super().__init__(device=inferred, **kwargs)
        self.model = hip_uma_model
        self.hip_precision = hip_precision or getattr(hip_uma_model, "backbone_precision", "fp32")
        if self.hip_precision not in {"fp32", "fp16", "bf16"}:
            raise ValueError(f"Unsupported hip_precision: {self.hip_precision}")
        if ef_precision not in {"fp32", "bf16"}:
            raise ValueError(f"Unsupported ef_precision: {ef_precision}")
        self.ef_precision = ef_precision
        if getattr(hip_uma_model.hip.backbone, "radius_pbc_version", None) != 2:
            raise ValueError("HIP-UMA requires backbone graph builder version 2")
        self._atomic_cache: dict[Any, Any] = {}
        self._batch_cache: OrderedDict[Any, Any] = OrderedDict()
        self._batch_cache_size = max(1, int(batch_cache_size))

    @classmethod
    def from_pretrained(
        cls,
        *,
        device: str = "cuda",
        hip_checkpoint: str | Path | None = None,
        uma_checkpoint: str | Path | None = None,
        hip_repo_id: str = DEFAULT_HIP_UMA_REPO,
        hip_filename: str = DEFAULT_HIP_UMA_FILENAME,
        hip_repo_type: str = DEFAULT_HIP_REPO_TYPE,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        expected_sha256: str | None = None,
        hip_precision: str = "fp16",
        ef_precision: str = "fp32",
        activation_checkpointing: bool = False,
        tf32: bool = True,
        **kwargs,
    ) -> HIPUMABackend:
        """Load frozen UMA-S-1.2 + HIP-UMA head (default: hip-uma-dft, 0 E/F drift).

        Auto-downloads from Hugging Face (`facebook/UMA` and dataset
        `andreasburger/HIP-UMA-OMol25`) unless local `uma_checkpoint` or
        `hip_checkpoint` paths are passed.
        """
        from fairchem.core.calculate import pretrained_mlip
        from fairchem.core.frozen_hip.model import FrozenHIP, parameter_hash
        from fairchem.core.frozen_hip.readout import enable_projected_readout
        from fairchem.core.frozen_hip.so2 import enable_block_so2
        from fairchem.core.units.mlip_unit import InferenceSettings

        if hip_checkpoint is None:
            from huggingface_hub import hf_hub_download

            hip_path = Path(
                hf_hub_download(
                    repo_id=hip_repo_id,
                    filename=hip_filename,
                    repo_type=hip_repo_type,
                    revision=revision,
                    cache_dir=str(cache_dir) if cache_dir is not None else None,
                )
            )
        else:
            hip_path = Path(hip_checkpoint)

        if expected_sha256 is not None:
            with hip_path.open("rb") as fh:
                digest = hashlib.file_digest(fh, "sha256").hexdigest()
            if digest != expected_sha256:
                raise ValueError(f"HIP-UMA checkpoint SHA-256 mismatch: expected {expected_sha256}, got {digest}")

        prev_env = os.environ.get("HIP_UMA_BACKBONE_PATH")
        original = pretrained_mlip.pretrained_checkpoint_path_from_name
        if uma_checkpoint is not None:
            teacher_path = str(Path(uma_checkpoint))
            os.environ["HIP_UMA_BACKBONE_PATH"] = teacher_path
            pretrained_mlip.pretrained_checkpoint_path_from_name = (
                lambda name: teacher_path if name == "uma-s-1p2" else original(name)
            )
        try:
            settings = InferenceSettings(
                predict_untrained_forces={"omol"},
                activation_checkpointing=activation_checkpointing,
                tf32=tf32,
            )
            predictor = pretrained_mlip.get_predict_unit("uma-s-1p2", device=device, inference_settings=settings)
            saved = torch.load(hip_path, map_location="cpu", weights_only=False)
            hip_kwargs: dict[str, Any] = {
                "layers": saved["head_layers"],
                "head_width_multiplier": saved["head_width_multiplier"],
                "backbone_graph_version": 2,
                "head_experts": saved.get("head_experts", 0),
                "head_charge_spin": saved.get("head_charge_spin", False),
            }
            for opt_key in (
                "head_charge_spin_mode",
                "head_charge_spin_gain_scale",
                "head_message_cutoff",
                "head_readout_cutoff",
                "head_readout_radial",
                "head_readout_envelope_scale",
                "head_readout_taper_fraction",
                "head_structural_asr",
            ):
                if opt_key in saved and saved[opt_key] is not None:
                    hip_kwargs[opt_key] = saved[opt_key]
            hip = FrozenHIP(device, **hip_kwargs)
        finally:
            pretrained_mlip.pretrained_checkpoint_path_from_name = original
            if uma_checkpoint is not None:
                if prev_env is None:
                    os.environ.pop("HIP_UMA_BACKBONE_PATH", None)
                else:
                    os.environ["HIP_UMA_BACKBONE_PATH"] = prev_env

        teacher = getattr(predictor.model, "module", predictor.model)
        if "backbone_sha256" in saved:
            for backbone in (teacher.backbone, hip.backbone):
                if parameter_hash(backbone) != saved["backbone_sha256"]:
                    raise ValueError("UMA backbone weights do not match HIP checkpoint")
        if saved.get("block_so2"):
            enable_block_so2(hip.head)
        if saved.get("projected_readout"):
            enable_projected_readout(hip.head)
        if saved.get("fused_rotations"):
            try:
                from fairchem.core.frozen_hip.rotations import enable_fused_rotations

                enable_fused_rotations(hip.head)
            except ImportError:
                pass
        if saved.get("fused_scatter"):
            try:
                from fairchem.core.frozen_hip.scatter import enable_fused_scatter

                enable_fused_scatter(hip.head, segmented=bool(saved.get("segmented_scatter", False)))
            except ImportError:
                pass
        if saved.get("fused_wigner"):
            try:
                from fairchem.core.frozen_hip.wigner import enable_fused_wigner

                enable_fused_wigner(hip.head)
            except ImportError:
                pass
        if saved.get("fused_radial"):
            try:
                from fairchem.core.frozen_hip.radial import configure_radial_tile, enable_fused_radial

                enable_fused_radial(hip.head)
                configure_radial_tile(int(saved.get("radial_tile", 64)))
            except ImportError:
                pass
        hip.head.load_state_dict(saved["head"], strict=True)
        hip.requires_grad_(False).eval()

        bundle = SimpleNamespace(predictor=predictor, hip=hip, device=device, backbone_precision=hip_precision)
        return cls(bundle, device=device, hip_precision=hip_precision, ef_precision=ef_precision, **kwargs)

    @classmethod
    def from_checkpoints(
        cls,
        uma_checkpoint: str | Path,
        hip_checkpoint: str | Path,
        *,
        device: str = "cuda",
        hip_precision: str = "fp16",
        ef_precision: str = "fp32",
        activation_checkpointing: bool = False,
        tf32: bool = True,
        **kwargs,
    ) -> HIPUMABackend:
        """Convenience alias to load UMA + HIP-UMA from explicit local checkpoint files."""
        return cls.from_pretrained(
            device=device,
            uma_checkpoint=uma_checkpoint,
            hip_checkpoint=hip_checkpoint,
            hip_precision=hip_precision,
            ef_precision=ef_precision,
            activation_checkpointing=activation_checkpointing,
            tf32=tf32,
            **kwargs,
        )

    def _atomic_template_for(self, key):
        if key not in self._atomic_cache:
            from fairchem.core.datasets.atomic_data import AtomicData

            numbers, charge, spin = key
            n = len(numbers)
            self._atomic_cache[key] = AtomicData(
                pos=torch.zeros((n, 3), dtype=torch.float32),
                atomic_numbers=torch.tensor(numbers, dtype=torch.long),
                cell=torch.zeros((1, 3, 3), dtype=torch.float32),
                pbc=torch.zeros((1, 3), dtype=torch.bool),
                natoms=torch.tensor([n], dtype=torch.long),
                edge_index=torch.empty((2, 0), dtype=torch.long),
                cell_offsets=torch.empty((0, 3), dtype=torch.float32),
                nedges=torch.tensor([0], dtype=torch.long),
                charge=torch.tensor([charge], dtype=torch.long),
                spin=torch.tensor([spin], dtype=torch.long),
                fixed=torch.zeros(n, dtype=torch.long),
                tags=torch.zeros(n, dtype=torch.long),
                sid=[f"{charge}_{spin}_{n}"],
                dataset="omol",
            )
        return self._atomic_cache[key]

    def _pack_atomic_batch(self, positions: torch.Tensor, rows: torch.Tensor, keys):
        cached = self._batch_cache.get(keys)
        if cached is None:
            from fairchem.core.datasets.atomic_data import atomicdata_list_to_batch

            sizes = [len(k[0]) for k in keys]
            items = [self._atomic_template_for(k) for k in keys]
            template = atomicdata_list_to_batch(items).to(self.device)
            width = max(sizes)
            flat_atoms = torch.tensor(
                [i * width + j for i, n in enumerate(sizes) for j in range(n)],
                device=self.device,
                dtype=torch.long,
            )
            self._batch_cache[keys] = (template, sizes, flat_atoms)
            if len(self._batch_cache) > self._batch_cache_size:
                self._batch_cache.popitem(last=False)
        else:
            self._batch_cache.move_to_end(keys)
        template, sizes, flat_atoms = self._batch_cache[keys]
        packed = copy(template)
        packed.__keys__ = set(template.keys())
        chunk_pos = positions[rows, : max(sizes)].reshape(-1, 3)
        if len(chunk_pos) != len(flat_atoms):
            chunk_pos = chunk_pos.index_select(0, flat_atoms)
        packed.pos = chunk_pos.float()
        return packed, sizes, flat_atoms

    @torch.enable_grad()
    def _eval_ef_chunk(self, batch: Batch, positions: torch.Tensor, rows: torch.Tensor, *, keys):
        packed, sizes, flat_atoms = self._pack_atomic_batch(positions, rows, keys)
        use_bf16 = self.ef_precision == "bf16" and self.device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = self.model.predictor.predict(packed)
        energies = out["energy"].detach().to(device=self.device, dtype=torch.float64).reshape(len(rows))
        width = max(sizes)
        predicted = out["forces"].detach().to(energies)
        if len(flat_atoms) == len(rows) * width:
            return energies, predicted.reshape(len(rows), width, 3)
        forces = energies.new_zeros((len(rows), width, 3))
        forces.view(-1, 3).index_copy_(0, flat_atoms, predicted)
        return energies, forces

    @staticmethod
    def _unpack_flat_hessians(flat: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        dims = [3 * n for n in sizes]
        if flat.numel() != sum(d * d for d in dims):
            raise ValueError("Batched HIP-UMA Hessian layout differs from molecule sizes")
        width = max(dims)
        if flat.numel() == len(sizes) * width * width:
            return flat.reshape(len(sizes), width, width)
        hessians = flat.new_zeros((len(sizes), width, width))
        row, offset = 0, 0
        for dim, group in groupby(dims):
            count = sum(1 for _ in group)
            size = count * dim * dim
            hessians[row : row + count, :dim, :dim] = flat[offset : offset + size].reshape(count, dim, dim)
            row += count
            offset += size
        return hessians

    def _teacher_backbone(self):
        predictor = getattr(self.model, "predictor", None)
        model = getattr(predictor, "model", None)
        if model is None:
            return None
        inner = getattr(model, "module", model)
        return getattr(inner, "backbone", None)

    def _eval_hess_chunk(self, batch: Batch, positions: torch.Tensor, rows: torch.Tensor, *, keys):
        packed, sizes, _ = self._pack_atomic_batch(positions, rows, keys)
        packed.hip_sizes = sizes
        packed.hip_fused_loss = False
        mixed = self.hip_precision != "fp32" and self.device.type == "cuda"
        dtype = torch.bfloat16 if self.hip_precision == "bf16" else torch.float16
        with torch.no_grad(), torch.autocast(self.device.type, dtype=dtype, enabled=mixed):
            native_prec = "fp16" if mixed and self.hip_precision == "fp16" else "fp32"
            features = self.model.hip.features(packed, precision=native_prec)
        bf16_head = self.device.type == "cuda" and self.hip_precision == "bf16"
        with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=bf16_head):
            flat = self.model.hip.head(packed, features)["hessian"].detach().reshape(-1)
        return self._unpack_flat_hessians(flat, sizes)

    @torch.enable_grad()
    def _eval_efh_chunk(self, batch: Batch, positions: torch.Tensor, rows: torch.Tensor, *, keys):
        """Single-backbone fused (E, F, H): capture teacher backbone latents during E/F, then run HIP head."""
        backbone = self._teacher_backbone()
        if backbone is None or not hasattr(backbone, "register_forward_hook"):
            e, f = self._eval_ef_chunk(batch, positions, rows, keys=keys)
            h = self._eval_hess_chunk(batch, positions, rows, keys=keys)
            return e, f, h

        packed, sizes, flat_atoms = self._pack_atomic_batch(positions, rows, keys)
        captured: dict[str, Any] = {}

        def _capture_hook(_mod, args, out):
            if args and isinstance(out, dict):
                captured["data"] = args[0]
                captured["emb"] = {
                    k: (
                        v.detach().float()
                        if k == "node_embedding" and torch.is_tensor(v)
                        else (v.detach() if torch.is_tensor(v) else v)
                    )
                    for k, v in out.items()
                }

        handle = backbone.register_forward_hook(_capture_hook)
        try:
            use_bf16 = self.ef_precision == "bf16" and self.device.type == "cuda"
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = self.model.predictor.predict(packed)
        finally:
            handle.remove()

        energies = out["energy"].detach().to(device=self.device, dtype=torch.float64).reshape(len(rows))
        width = max(sizes)
        predicted = out["forces"].detach().to(energies)
        if len(flat_atoms) == len(rows) * width:
            forces = predicted.reshape(len(rows), width, 3)
        else:
            forces = energies.new_zeros((len(rows), width, 3))
            forces.view(-1, 3).index_copy_(0, flat_atoms, predicted)

        if "emb" not in captured:
            hessians = self._eval_hess_chunk(batch, positions, rows, keys=keys)
            return energies, forces, hessians

        data_dev = captured["data"]
        data_dev.hip_sizes = sizes
        data_dev.hip_fused_loss = False
        bf16_head = self.device.type == "cuda" and self.hip_precision == "bf16"
        with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=bf16_head):
            flat = self.model.hip.head(data_dev, captured["emb"])["hessian"].detach().reshape(-1)
        return energies, forces, self._unpack_flat_hessians(flat, sizes)


@dataclass
class _CapturedOrbEqFeatures:
    """Captured frozen OrbMol-v2 latents from a single conservative forward pass."""

    orb_node_layers: list[torch.Tensor]
    edges: torch.Tensor
    senders: torch.Tensor
    receivers: torch.Tensor
    positions: torch.Tensor
    atomic_numbers: torch.Tensor
    charges: torch.Tensor
    per_atom_energy: torch.Tensor
    sizes: torch.Tensor
    constant: float
    sigma: Any
    total_charge: torch.Tensor | None
    spin_multiplicity: torch.Tensor | None
    zbl_module: Any
    packed_layout: dict[str, Any] | None = None


class HIPOrbBackend(ChunkedBackend):
    """Native pure-PyTorch GPU backend for HIP-Orb (`CartesianTensorHIPOrb`, `EquivariantHIPOrb`, or `HIPOrb`).

    Supports single-backbone fused `(E, F, H)` by capturing last-K OrbMol-v2 GNN latents during the
    conservative energy/force forward pass, and applies batched force-consistent `RigidProjection`
    automatically when a projection variance table is bundled in the checkpoint (as in 1M `hip-orb-dft`).
    """

    supports_fused_efh: bool = True

    def __init__(
        self,
        hip_orb_model: Any,
        *,
        projector: Any | None = None,
        device: str | torch.device = "cuda",
        **kwargs,
    ):
        super().__init__(device=device, **kwargs)
        if projector is None:
            projector = getattr(hip_orb_model, "projector", getattr(hip_orb_model, "_rigid_projector", None))
        if hasattr(hip_orb_model, "model") and not hasattr(hip_orb_model, "base"):
            inner = hip_orb_model.model
        else:
            inner = getattr(hip_orb_model, "hip", hip_orb_model)
        self.hip = inner
        self.projector = projector.to(self.device).eval() if isinstance(projector, torch.nn.Module) else projector
        base_params = list(self.hip.base.parameters()) if hasattr(self.hip.base, "parameters") else []
        self.dtype = base_params[0].dtype if base_params else torch.get_default_dtype()
        feat_fn = getattr(self.hip, "features", None)
        head = getattr(self.hip, "head", None)
        base_model = getattr(getattr(self.hip, "base", None), "model", None)
        self._is_eq = bool(
            head is not None
            and hasattr(head, "num_orb_layers")
            and base_model is not None
            and hasattr(base_model, "gnn_stacks")
            and callable(head)
        )
        self._reuse_backbone = (
            not self._is_eq
            and callable(feat_fn)
            and callable(head)
            and "base_out" in inspect.signature(feat_fn).parameters
            and not hasattr(head, "backbone_mixture")
        )

    @staticmethod
    def _head_kwargs_from_config(head_config: dict[str, Any]) -> dict[str, Any]:
        """Map a legacy `HIPOrb` `head_config` dict back to `HIPOrb.pretrained(...)` constructor kwargs."""
        options = {k: v for k, v in head_config.items() if k not in {"latent_dim", "extra_orb_initialization"}}
        if "extra_orb_initialization" in head_config:
            init_mode = head_config["extra_orb_initialization"]
            options["orb_initialization"] = "pretrained" if init_mode == "copy_final_processor" else "random"
        return options

    @classmethod
    def from_pretrained(
        cls,
        *,
        device: str = "cuda",
        head_checkpoint: str | Path | None = None,
        orb_weights: str | Path | None = None,
        hip_repo_id: str = DEFAULT_HIP_ORB_REPO,
        hip_filename: str = DEFAULT_HIP_ORB_FILENAME,
        hip_repo_type: str = DEFAULT_HIP_REPO_TYPE,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        expected_sha256: str | None = None,
        precision: str = "float32-highest",
        apply_rigid_projection: bool = True,
        rigid_projection_steps: int = 6,
        **kwargs,
    ) -> HIPOrbBackend:
        """Load frozen OrbMol-v2 + HIP-Orb head (default: 1M `hip-orb-dft`, 0 E/F drift).

        Auto-downloads OrbMol-v2 and dataset `andreasburger/HIP-OrbMol-OMol25`
        (`checkpoints/hip-orb-dft/head.pt`) unless local `orb_weights` or
        `head_checkpoint` paths are provided.
        """
        if head_checkpoint is None:
            from huggingface_hub import hf_hub_download

            head_path = Path(
                hf_hub_download(
                    repo_id=hip_repo_id,
                    filename=hip_filename,
                    repo_type=hip_repo_type,
                    revision=revision,
                    cache_dir=str(cache_dir) if cache_dir is not None else None,
                )
            )
        else:
            raw_head = str(head_checkpoint)
            if raw_head.endswith("+proj"):
                apply_rigid_projection = True
                raw_head = raw_head[:-5]
            head_path = Path(raw_head)

        if expected_sha256 is not None:
            with head_path.open("rb") as fh:
                digest = hashlib.file_digest(fh, "sha256").hexdigest()
            if digest != expected_sha256:
                raise ValueError(f"HIP-Orb checkpoint SHA-256 mismatch: expected {expected_sha256}, got {digest}")

        saved = torch.load(head_path, map_location="cpu", weights_only=False)
        hc = dict(saved["head_config"])
        head_type = hc.get("head_type", "legacy")
        weights_arg = str(orb_weights) if orb_weights is not None else None
        projector = None

        if head_type in {"cartesian_tensor_o3", "equivariant_so2_l2", "equivariant_so2"}:
            if precision == "float32-highest" and torch.device(device).type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                torch.set_float32_matmul_precision("highest")

            if head_type == "cartesian_tensor_o3":
                from hip_orb.cartesian_tensor_head import CartesianTensorHIPOrb as ModelCls

                cand_extra = {
                    "readout_version": int(hc.get("readout_version", 1)),
                    "born_huang_basis": bool(hc.get("born_huang_basis", False)),
                    "charge_response_v2": bool(hc.get("charge_response_v2", False)),
                    "num_angular_channels": int(hc.get("num_angular_channels", 8)),
                }
            else:
                from hip_orb.equivariant_head import EquivariantHIPOrb as ModelCls

                cand_extra = {}

            init_params = inspect.signature(ModelCls.__init__).parameters
            extra_hc = {k: v for k, v in cand_extra.items() if k in init_params}
            model = ModelCls.pretrained(
                device=str(device),
                precision=precision,
                weights_path=weights_arg,
                channels=int(hc["channels"]),
                num_layers=int(hc["num_layers"]),
                msg_cutoff=float(hc["msg_cutoff"]),
                readout_cutoff=float(hc["cutoff"]),
                decay_scale=float(hc["decay_scale"]),
                charge_flux_cutoff=float(hc["charge_flux_cutoff"]),
                use_charge_flux=bool(hc["use_charge_flux"]),
                use_zbl=bool(hc["use_zbl"]),
                num_orb_layers=int(hc["num_orb_layers"]),
                readout_hidden=int(hc["readout_hidden"]),
                use_bf16_gemms=False,
                **extra_hc,
            )
            if precision == "float32-highest" and torch.device(device).type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                torch.set_float32_matmul_precision("highest")

            model.head.load_state_dict(saved["head"], strict=True)
            if saved.get("ema") is not None and "shadow" in saved["ema"]:
                shadow = saved["ema"]["shadow"]
                with torch.no_grad():
                    for name, param in model.head.named_parameters():
                        if name in shadow:
                            param.copy_(shadow[name].to(device=device, dtype=param.dtype))
            if saved.get("base") is not None:
                model.base.load_state_dict(saved["base"], strict=True)
                if saved.get("base_ema") is not None and "shadow" in saved["base_ema"]:
                    bshadow = saved["base_ema"]["shadow"]
                    with torch.no_grad():
                        for name, param in model.base.named_parameters():
                            if name in bshadow:
                                param.copy_(bshadow[name].to(device=device, dtype=param.dtype))

            if apply_rigid_projection and saved.get("table") is not None:
                from hip_orb.rigid_projection import RigidProjection

                projector = RigidProjection(saved["table"], steps=int(rigid_projection_steps)).to(device).eval()
        else:
            from hip_orb.model import HIPOrb

            head_kwargs = cls._head_kwargs_from_config(hc)
            model = HIPOrb.pretrained(
                device=str(device),
                precision=precision,
                weights_path=weights_arg,
                **head_kwargs,
            )
            if model.head.config != hc:
                raise ValueError("HIP-Orb head architecture does not match checkpoint head_config")
            model.head.load_state_dict(saved["head"], strict=True)

        model.requires_grad_(False).eval()
        return cls(model, projector=projector, device=device, **kwargs)

    def _to_graph(self, positions: torch.Tensor, rows: torch.Tensor, keys):
        """Construct Orb `AtomGraphs` directly on device from PyTorch tensors without ASE."""
        from orb_models.common.atoms import graph_featurization as graph_feat
        from orb_models.common.atoms.batch.graph_batch import AtomGraphs

        dev = self.device
        dtype = self.dtype
        sizes = [len(k[0]) for k in keys]
        cpu_sizes = torch.tensor(sizes, dtype=torch.long, device="cpu")
        b = len(sizes)
        width = max(sizes)
        flat_idx = torch.tensor(
            [i * width + j for i, n in enumerate(sizes) for j in range(n)],
            device=dev,
            dtype=torch.long,
        )
        chunk_pos = positions[rows, :width].reshape(-1, 3)
        pos_cat = (chunk_pos if len(chunk_pos) == len(flat_idx) else chunk_pos.index_select(0, flat_idx)).to(
            device=dev, dtype=dtype
        ).contiguous()
        z_cat = torch.tensor([z for numbers, _, _ in keys for z in numbers], dtype=torch.long, device=dev)
        n_node = torch.tensor(sizes, dtype=torch.long, device=dev)
        batch_idx = torch.arange(b, dtype=torch.long, device=dev).repeat_interleave(n_node)
        cells = torch.zeros((b, 3, 3), dtype=dtype, device=dev)
        pbcs = torch.zeros((b, 3), dtype=torch.bool, device=dev)

        radius = float(self.hip.adapter.radius)
        max_nb = int(self.hip.adapter.max_num_neighbors)
        max_nb_t = torch.full_like(n_node, fill_value=max_nb)

        rg_fn = graph_feat.batch_compute_pbc_radius_graph
        rg_params = inspect.signature(rg_fn).parameters
        rg_kwargs: dict[str, Any] = dict(
            positions=pos_cat,
            cells=cells,
            pbcs=pbcs,
            radius=radius,
            max_number_neighbors=max_nb_t,
            n_node=n_node,
            node_batch_index=batch_idx,
            device=dev,
        )
        if "edge_method" in rg_params:
            rg_kwargs["edge_method"] = "knn_scipy" if dev.type == "cpu" else None
        if "float_dtype" in rg_params:
            rg_kwargs["float_dtype"] = dtype
        edge_index, edge_vectors, unit_shifts, n_edge = rg_fn(**rg_kwargs)

        node_feats = {
            "positions": pos_cat,
            "atomic_numbers": z_cat,
            "atomic_numbers_embedding": torch.nn.functional.one_hot(z_cat, num_classes=118).to(dtype=dtype),
            "atom_identity": torch.cat([torch.arange(n, dtype=torch.long, device=dev) for n in sizes], dim=0),
        }
        edge_feats = {
            "vectors": edge_vectors.to(dtype=dtype),
            "unit_shifts": unit_shifts.to(dtype=dtype),
        }
        graph_feats = {
            "cell": cells,
            "pbc": pbcs,
            "total_charge": torch.tensor([q for _, q, _ in keys], dtype=dtype, device=dev),
            "spin_multiplicity": torch.tensor([s for _, _, s in keys], dtype=dtype, device=dev),
        }
        graph = AtomGraphs(
            senders=edge_index[0].long(),
            receivers=edge_index[1].long(),
            n_node=cpu_sizes,
            n_edge=n_edge,
            node_features=node_feats,
            edge_features=edge_feats,
            system_features=graph_feats,
            node_targets={},
            edge_targets={},
            system_targets={},
            system_id=None,
            fix_atoms=None,
            tags=torch.zeros(len(z_cat), dtype=torch.long, device=dev),
            radius=radius,
            max_num_neighbors=max_nb_t,
        )
        graph.n_node = n_node
        graph.node_batch_index = batch_idx
        graph._hip_known_molecular = True
        return graph, sizes, cpu_sizes

    def _pack_orb_forces(self, raw_forces: torch.Tensor, sizes: list[int], energies: torch.Tensor) -> torch.Tensor:
        width = max(sizes)
        forces = energies.new_zeros((len(sizes), width, 3))
        for i, (f_i, n) in enumerate(zip(raw_forces.detach().split(sizes), sizes, strict=True)):
            forces[i, :n] = f_i.to(forces)
        return forces

    def _pack_orb_hessians(self, matrices: Any, sizes: list[int]) -> torch.Tensor:
        if isinstance(matrices, dict):
            matrices = matrices["hessian"]
        if isinstance(matrices, torch.Tensor):
            matrices = [matrices]
        width = 3 * max(sizes)
        hessians = torch.zeros((len(sizes), width, width), device=self.device, dtype=torch.float64)
        for i, (h_i, n) in enumerate(zip(matrices, sizes, strict=True)):
            d = 3 * n
            h = h_i.detach().to(hessians).reshape(d, d)
            hessians[i, :d, :d] = 0.5 * (h + h.mT)
        return hessians

    @torch.no_grad()
    def _apply_projector(
        self,
        hessians: torch.Tensor,
        batch: Batch,
        positions: torch.Tensor,
        forces: torch.Tensor,
        rows: torch.Tensor,
        sizes: list[int],
    ) -> torch.Tensor:
        if self.projector is None:
            return hessians
        by_n: dict[int, list[int]] = {}
        for row, n in enumerate(sizes):
            by_n.setdefault(int(n), []).append(row)
        for n, rows_n in by_n.items():
            d = 3 * n
            idx_t = torch.tensor(rows_n, dtype=torch.long, device=self.device)
            chunk_rows = rows.index_select(0, idx_t)
            h_b = hessians.index_select(0, idx_t)[:, :d, :d].to(dtype=torch.float64)
            pos_b = positions.index_select(0, chunk_rows)[:, :n].to(device=self.device, dtype=torch.float64)
            f_b = forces.index_select(0, idx_t)[:, :n].to(device=self.device, dtype=torch.float64)
            z_b = batch.numbers.index_select(0, chunk_rows)[:, :n].to(device=self.device, dtype=torch.long)
            hp_b = self.projector(h_b, pos_b, f_b, z_b).to(dtype=torch.float64)
            hessians[idx_t, :d, :d] = 0.5 * (hp_b + hp_b.mT)
        return hessians

    @staticmethod
    def _extract_orb_energy(base: Any, predictions: dict[str, Any], graph: Any) -> torch.Tensor:
        heads = getattr(base, "heads", None)
        if heads is not None and hasattr(heads, "__contains__") and base.energy_name in heads:
            ehead = heads[base.energy_name]
            if hasattr(ehead, "absolute_energy"):
                return ehead.absolute_energy(predictions[base.energy_name], graph, fp64=True)
        return predictions[base.energy_name]

    @torch.enable_grad()
    def _predict_ef_and_eq_features(self, graph, sizes: list[int], cpu_sizes: torch.Tensor):
        """Single OrbMol-v2 GNN pass computing conservative E/F and capturing last-K node/edge latents."""
        base = self.hip.base
        k_layers = int(self.hip.head.num_orb_layers)
        gns = base.model
        n_stacks = len(gns.gnn_stacks)
        captured_nodes: list[torch.Tensor] = []
        captured_edges: list[torch.Tensor | None] = [None]
        handles = []
        for idx in range(n_stacks - k_layers, n_stacks):
            is_last = idx == (n_stacks - 1)

            def _make_hook(last_flag: bool):
                def _hook(_mod, _inp, out):
                    captured_nodes.append(out[0].detach())
                    if last_flag:
                        captured_edges[0] = out[1].detach()

                return _hook

            handles.append(gns.gnn_stacks[idx].register_forward_hook(_make_hook(is_last)))
        try:
            predictions = base(graph)
            raw_e = self._extract_orb_energy(base, predictions, graph)
            energies = raw_e.detach().to(device=self.device, dtype=torch.float64).reshape(len(sizes))
            forces = self._pack_orb_forces(predictions[base.grad_forces_name], sizes, energies)
        finally:
            for h in handles:
                h.remove()

        if len(captured_nodes) != k_layers or captured_edges[0] is None:
            raise RuntimeError(f"Expected {k_layers} captured Orb GNN layers, got {len(captured_nodes)}")

        with torch.no_grad():
            nodes_final = captured_nodes[-1]
            edges_final = captured_edges[0]
            q_lat = base.heads["latent_charges"](nodes_final, graph)
            ehead = base.heads[base.energy_name]
            e_atom = ehead.normalizer.inverse(
                ehead.mlp(torch.cat((nodes_final, q_lat), dim=-1)).squeeze(-1)
            ).detach()
            charges = q_lat.reshape(-1).detach()
            if getattr(self.hip, "pure_geometry_only", False):
                captured_nodes = [torch.zeros_like(x) for x in captured_nodes]
                edges_final = torch.zeros_like(edges_final)
                charges = torch.zeros_like(charges)
                e_atom = torch.zeros_like(e_atom)
            coulomb = base.coulomb_module
            zbl_mod = (
                getattr(base, "pair_repulsion_fn", None)
                if getattr(base, "pair_repulsion", False)
                else None
            )
            eq_feat = _CapturedOrbEqFeatures(
                orb_node_layers=captured_nodes,
                edges=edges_final,
                senders=graph.senders,
                receivers=graph.receivers,
                positions=graph.node_features["positions"].detach(),
                atomic_numbers=graph.node_features["atomic_numbers"].detach(),
                charges=charges,
                per_atom_energy=e_atom,
                sizes=cpu_sizes,
                constant=float(coulomb.coulomb_constant),
                sigma=coulomb.direct_coulomb_erf_damping_sigma,
                total_charge=graph.system_features.get("total_charge"),
                spin_multiplicity=graph.system_features.get("spin_multiplicity"),
                zbl_module=zbl_mod,
            )
        return energies, forces, eq_feat

    @torch.enable_grad()
    def _eval_ef_chunk(self, batch: Batch, positions: torch.Tensor, rows: torch.Tensor, *, keys):
        graph, sizes, _ = self._to_graph(positions, rows, keys)
        out = self.hip.base.predict(graph, split=False)
        energies = out[self.hip.base.energy_name].detach().to(device=self.device, dtype=torch.float64).reshape(len(sizes))
        return energies, self._pack_orb_forces(out[self.hip.base.grad_forces_name], sizes, energies)

    def _eval_hess_chunk(self, batch: Batch, positions: torch.Tensor, rows: torch.Tensor, *, keys):
        if self.projector is not None and self._is_eq:
            graph, sizes, cpu_sizes = self._to_graph(positions, rows, keys)
            _, forces, eq_feat = self._predict_ef_and_eq_features(graph, sizes, cpu_sizes)
            with torch.no_grad():
                matrices = self.hip.head(eq_feat)
            hessians = self._pack_orb_hessians(matrices, sizes)
            return self._apply_projector(hessians, batch, positions, forces, rows, sizes)

        from hip_orb.graphs import canonical_message_graph, refresh_message_vectors

        graph, sizes, cpu_sizes = self._to_graph(positions, rows, keys)
        with torch.no_grad():
            if callable(getattr(self.hip, "features", None)) and callable(getattr(self.hip, "head", None)):
                feat_params = inspect.signature(self.hip.features).parameters
                feats = (
                    self.hip.features(graph, sizes=cpu_sizes)
                    if "sizes" in feat_params
                    else self.hip.features(graph)
                )
                matrices = self.hip.head(feats)
            else:
                graph = refresh_message_vectors(canonical_message_graph(graph))
                matrices = self.hip(graph)
        hessians = self._pack_orb_hessians(matrices, sizes)
        if self.projector is not None:
            _, forces = self._eval_ef_chunk(batch, positions, rows, keys=keys)
            hessians = self._apply_projector(hessians, batch, positions, forces, rows, sizes)
        return hessians

    @torch.enable_grad()
    def _eval_efh_chunk(self, batch: Batch, positions: torch.Tensor, rows: torch.Tensor, *, keys):
        """Single-backbone fused (E, F, H) reusing conservative OrbMol-v2 latents."""
        graph, sizes, cpu_sizes = self._to_graph(positions, rows, keys)
        if self._is_eq:
            energies, forces, eq_feat = self._predict_ef_and_eq_features(graph, sizes, cpu_sizes)
            with torch.no_grad():
                matrices = self.hip.head(eq_feat)
            hessians = self._pack_orb_hessians(matrices, sizes)
            return energies, forces, self._apply_projector(hessians, batch, positions, forces, rows, sizes)
        if self._reuse_backbone:
            base = self.hip.base
            predictions = base(graph)
            raw_e = self._extract_orb_energy(base, predictions, graph)
            energies = raw_e.detach().to(device=self.device, dtype=torch.float64).reshape(len(sizes))
            forces = self._pack_orb_forces(predictions[base.grad_forces_name], sizes, energies)
            with torch.no_grad():
                features = self.hip.features(graph, sizes=cpu_sizes, base_out=predictions)
                matrices = self.hip.head(features)
            hessians = self._pack_orb_hessians(matrices, sizes)
            return energies, forces, self._apply_projector(hessians, batch, positions, forces, rows, sizes)
        # Fallback: compute Hessian before conservative forward mutates graph
        hessians = self._eval_hess_chunk(batch, positions, rows, keys=keys)
        energies, forces = self._eval_ef_chunk(batch, positions, rows, keys=keys)
        return energies, forces, hessians

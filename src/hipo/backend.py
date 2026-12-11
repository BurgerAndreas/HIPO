"""Pure-PyTorch ragged molecular batches, OOM-safe chunking, and HIP model backends."""

from __future__ import annotations

import os
import time
from collections import OrderedDict
from copy import copy
from dataclasses import asdict, dataclass, field
from itertools import groupby
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import torch

from .geom import atomic_masses_for


@dataclass
class EvaluationStats:
    """Cumulative PES evaluation counts and wall-clock timings."""

    energy_force_batches: int = 0
    energy_force_geometries: int = 0
    hessian_batches: int = 0
    hessian_geometries: int = 0
    oom_splits: int = 0
    energy_force_wall_s: float = 0.0
    hessian_wall_s: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def reset(self) -> None:
        self.energy_force_batches = 0
        self.energy_force_geometries = 0
        self.hessian_batches = 0
        self.hessian_geometries = 0
        self.oom_splits = 0
        self.energy_force_wall_s = 0.0
        self.hessian_wall_s = 0.0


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


class ChunkedBackend:
    """Size-sorted chunking and automatic CUDA OOM-splitting base for PES backends.

    Subclass this and implement `_eval_ef_chunk` and `_eval_hess_chunk` to wrap any
    custom batched PyTorch / HIP model.
    """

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

    def evaluate_energy_forces(self, batch: Batch, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._evaluate(batch, positions, hessian=False)

    def evaluate_hessians(self, batch: Batch, positions: torch.Tensor) -> torch.Tensor:
        return self._evaluate(batch, positions, hessian=True)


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
    """Pure-PyTorch GPU backend for HIP-UMA (FrozenHIP Hessian head + UMA teacher).

    Builds Fairchem `AtomicData` templates directly from PyTorch tensors (no ASE).
    """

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
        """Load UMA teacher + FrozenHIP head directly from local checkpoint files."""
        from types import SimpleNamespace

        from fairchem.core.calculate import pretrained_mlip
        from fairchem.core.frozen_hip.model import FrozenHIP, parameter_hash
        from fairchem.core.frozen_hip.readout import enable_projected_readout
        from fairchem.core.frozen_hip.so2 import enable_block_so2
        from fairchem.core.units.mlip_unit import InferenceSettings

        teacher_path = Path(uma_checkpoint)
        hip_path = Path(hip_checkpoint)
        os.environ["HIP_UMA_BACKBONE_PATH"] = str(teacher_path)
        original = pretrained_mlip.pretrained_checkpoint_path_from_name

        def _local(name):
            return str(teacher_path) if name == "uma-s-1p2" else original(name)

        pretrained_mlip.pretrained_checkpoint_path_from_name = _local
        try:
            settings = InferenceSettings(
                predict_untrained_forces={"omol"},
                activation_checkpointing=activation_checkpointing,
                tf32=tf32,
            )
            predictor = pretrained_mlip.get_predict_unit("uma-s-1p2", device=device, inference_settings=settings)
        finally:
            pretrained_mlip.pretrained_checkpoint_path_from_name = original

        saved = torch.load(hip_path, map_location="cpu", weights_only=False)
        hip = FrozenHIP(
            device,
            layers=saved["head_layers"],
            head_width_multiplier=saved["head_width_multiplier"],
            backbone_graph_version=2,
            head_experts=saved["head_experts"],
            head_charge_spin=saved["head_charge_spin"],
        )
        teacher = getattr(predictor.model, "module", predictor.model)
        if "backbone_sha256" in saved:
            for backbone in (teacher.backbone, hip.backbone):
                if parameter_hash(backbone) != saved["backbone_sha256"]:
                    raise ValueError("UMA backbone weights do not match HIP checkpoint")
        if saved.get("block_so2"):
            enable_block_so2(hip.head)
        if saved.get("projected_readout"):
            enable_projected_readout(hip.head)
        hip.head.load_state_dict(saved["head"], strict=True)
        hip.requires_grad_(False).eval()

        bundle = SimpleNamespace(predictor=predictor, hip=hip, device=device, backbone_precision=hip_precision)
        return cls(bundle, device=device, hip_precision=hip_precision, ef_precision=ef_precision, **kwargs)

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
        dims = [3 * n for n in sizes]
        if flat.numel() != sum(d * d for d in dims):
            raise ValueError("Batched HIP-UMA Hessian layout differs from molecule sizes")
        width = max(dims)
        if flat.numel() == len(rows) * width * width:
            return flat.reshape(len(rows), width, width)
        hessians = flat.new_zeros((len(rows), width, width))
        row, offset = 0, 0
        for dim, group in groupby(dims):
            count = sum(1 for _ in group)
            size = count * dim * dim
            hessians[row : row + count, :dim, :dim] = flat[offset : offset + size].reshape(count, dim, dim)
            row += count
            offset += size
        return hessians


class HIPV1Backend(ChunkedBackend):
    """Pure-PyTorch GPU backend for original HIP (EquiformerTorchCalculator / EquiformerV2)."""

    def __init__(self, calculator_or_model: Any, *, device: str | torch.device | None = None, **kwargs):
        potential = getattr(calculator_or_model, "potential", calculator_or_model)
        inferred = device if device is not None else getattr(calculator_or_model, "device", "cuda")
        super().__init__(device=inferred, **kwargs)
        self.potential = potential.to(self.device).eval()

    def _build_tg_batch(self, positions: torch.Tensor, rows: torch.Tensor, keys):
        from nets.equiformer_v2.equiformer_v2_oc20 import center_batch_positions
        from torch_geometric.data import Batch as TGBatch
        from torch_geometric.data import Data as TGData

        items, sizes = [], []
        for row, (numbers, _q, _s) in zip(rows.tolist(), keys, strict=True):
            n = len(numbers)
            sizes.append(n)
            z = torch.tensor(numbers, dtype=torch.long, device=self.device)
            items.append(
                TGData(
                    pos=positions[row, :n].to(device=self.device, dtype=torch.float32),
                    z=z,
                    charges=z,
                    natoms=torch.tensor([n], dtype=torch.long, device=self.device),
                    cell=None,
                    pbc=torch.tensor(False, dtype=torch.bool, device=self.device),
                )
            )
        return center_batch_positions(TGBatch.from_data_list(items).to(self.device)), sizes

    def _eval_ef_chunk(self, batch: Batch, positions: torch.Tensor, rows: torch.Tensor, *, keys):
        tg_batch, sizes = self._build_tg_batch(positions, rows, keys)
        with torch.no_grad():
            energy, forces_cat, _ = self.potential.forward(tg_batch, otf_graph=True, hessian=False)
        energies = energy.detach().to(device=self.device, dtype=torch.float64).reshape(len(sizes))
        width = max(sizes)
        forces = energies.new_zeros((len(sizes), width, 3))
        for i, (f_i, n) in enumerate(zip(forces_cat.detach().split(sizes), sizes, strict=True)):
            forces[i, :n] = f_i.to(forces)
        return energies, forces

    def _eval_hess_chunk(self, batch: Batch, positions: torch.Tensor, rows: torch.Tensor, *, keys):
        tg_batch, sizes = self._build_tg_batch(positions, rows, keys)
        with torch.no_grad():
            _, _, out = self.potential.forward(tg_batch, otf_graph=True, hessian=True)
        flat = out["hessian"].detach().reshape(-1)
        dims = [3 * n for n in sizes]
        width = max(dims)
        hessians = flat.new_zeros((len(sizes), width, width), dtype=torch.float64)
        offset = 0
        for i, d in enumerate(dims):
            size = d * d
            h = flat[offset : offset + size].reshape(d, d).to(hessians)
            hessians[i, :d, :d] = 0.5 * (h + h.mT)
            offset += size
        return hessians


class HIPOrbBackend(ChunkedBackend):
    """GPU backend for HIP-Orb (HIPOrb head on frozen OrbMol-v2; uses orb_models' adapter)."""

    def __init__(self, hip_orb_model: Any, *, device: str | torch.device = "cuda", **kwargs):
        super().__init__(device=device, **kwargs)
        self.hip = getattr(hip_orb_model, "hip", hip_orb_model)

    def _to_graph(self, positions: torch.Tensor, rows: torch.Tensor, keys):
        # orb_models' ForcefieldAdapter expects ASE Atoms; lazy-import only when HIPOrbBackend is used.
        from ase import Atoms

        pos_cpu = positions[rows].detach().cpu().tolist()
        mols = [
            Atoms(numbers=numbers, positions=pos_cpu[i][: len(numbers)], info={"charge": q, "spin": s})
            for i, (numbers, q, s) in enumerate(keys)
        ]
        return self.hip.adapter.from_ase_atoms_list(mols, device=self.device), [len(k[0]) for k in keys]

    @torch.enable_grad()
    def _eval_ef_chunk(self, batch: Batch, positions: torch.Tensor, rows: torch.Tensor, *, keys):
        graph, sizes = self._to_graph(positions, rows, keys)
        out = self.hip.base.predict(graph, split=False)
        energies = out[self.hip.base.energy_name].detach().to(device=self.device, dtype=torch.float64).reshape(len(sizes))
        width = max(sizes)
        forces = energies.new_zeros((len(sizes), width, 3))
        for i, (f_i, n) in enumerate(zip(out[self.hip.base.grad_forces_name].detach().split(sizes), sizes, strict=True)):
            forces[i, :n] = f_i.to(forces)
        return energies, forces

    def _eval_hess_chunk(self, batch: Batch, positions: torch.Tensor, rows: torch.Tensor, *, keys):
        from hip_orb.graphs import canonical_message_graph, refresh_message_vectors

        graph, sizes = self._to_graph(positions, rows, keys)
        graph = refresh_message_vectors(canonical_message_graph(graph))
        with torch.no_grad():
            matrices = self.hip(graph)
        width = 3 * max(sizes)
        hessians = torch.zeros((len(sizes), width, width), device=self.device, dtype=torch.float64)
        for i, (h_i, n) in enumerate(zip(matrices, sizes, strict=True)):
            d = 3 * n
            h = h_i.detach().to(hessians).reshape(d, d)
            hessians[i, :d, :d] = 0.5 * (h + h.mT)
        return hessians

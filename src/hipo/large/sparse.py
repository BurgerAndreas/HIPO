"""Pure-PyTorch sparse 3x3-block Hessians, matrix-free FD-HVP, and chunked Sparse HIP-UMA backend."""

from __future__ import annotations

import hashlib
import os
import warnings
from pathlib import Path
from typing import Any, Callable

import torch

from ..backend import (
    DEFAULT_HIP_REPO_TYPE,
    DEFAULT_HIP_UMA_FILENAME,
    DEFAULT_HIP_UMA_REPO,
)
from ..geom import atomic_masses_for


def project_out(vec: torch.Tensor, basis: torch.Tensor | None) -> torch.Tensor:
    """Orthogonally project out orthonormal columns `basis` `(D, r)` from `(D,)` or `(D, B)`."""
    if basis is None or basis.numel() == 0:
        return vec
    if vec.ndim == 1:
        return vec - basis @ (basis.T @ vec)
    return vec - basis @ (basis.T @ vec)


@torch.no_grad()
def rigid_basis_large(
    positions: torch.Tensor,
    *,
    masses: torch.Tensor | None = None,
    mass_weighted: bool = False,
    rank_tol: float = 1e-10,
) -> torch.Tensor:
    """Build `(3N, r <= 6)` orthonormal rigid-body basis in O(N) without forming a 3N x 3N matrix."""
    pos = torch.as_tensor(positions, dtype=torch.float64).reshape(-1, 3)
    n = pos.shape[0]
    dev = pos.device
    if mass_weighted:
        if masses is None:
            raise ValueError("masses must be provided when mass_weighted=True")
        m = torch.as_tensor(masses, dtype=torch.float64, device=dev).reshape(n).clamp_min(1e-12)
        w = m.sqrt()
    else:
        w = torch.ones(n, dtype=torch.float64, device=dev)
    w2 = w.square()
    com = (pos * w2[:, None]).sum(dim=0, keepdim=True) / w2.sum().clamp_min(1e-12)
    rel = pos - com

    cols: list[torch.Tensor] = []
    eye3 = torch.eye(3, dtype=torch.float64, device=dev)
    for axis in range(3):
        t = (w[:, None] * eye3[axis][None, :]).reshape(-1)
        cols.append(t)
    for axis in range(3):
        axis_vec = eye3[axis][None, :].expand(n, 3)
        rot = (torch.linalg.cross(axis_vec, rel) * w[:, None]).reshape(-1)
        cols.append(rot)

    raw = torch.stack(cols, dim=1)
    norms = raw.norm(dim=0, keepdim=True)
    raw = raw / norms.clamp_min(1e-30)
    u, s, _ = torch.linalg.svd(raw, full_matrices=False)
    keep = s > rank_tol * s[0].clamp_min(1e-30)
    return u[:, keep].contiguous()


class SparseBlockHessian:
    """GPU/CPU-resident symmetric sparse 3x3-block Hessian with lazy CSR SpMV/SpMM.

    Stores only undirected off-diagonal atom pairs `(i < j)` plus diagonal `3x3` blocks,
    scaling as O(N * deg) in memory and compute for large molecules and proteins.
    """

    def __init__(
        self,
        n_atoms: int,
        pair_i: torch.Tensor,
        pair_j: torch.Tensor,
        off_blocks: torch.Tensor,
        diag_blocks: torch.Tensor,
        masses: torch.Tensor,
    ):
        self.n_atoms = int(n_atoms)
        self.dim = 3 * self.n_atoms
        self.device = diag_blocks.device
        self.pair_i = pair_i.to(device=self.device, dtype=torch.long).contiguous()
        self.pair_j = pair_j.to(device=self.device, dtype=torch.long).contiguous()
        self.off_blocks = off_blocks.to(device=self.device, dtype=torch.float64).contiguous()
        self.diag_blocks = diag_blocks.to(device=self.device, dtype=torch.float64).contiguous()
        self.masses = torch.as_tensor(masses, device=self.device, dtype=torch.float64).reshape(self.n_atoms)
        self.inv_sqrt_m = self.masses.clamp_min(1e-12).rsqrt().repeat_interleave(3)
        self._csr64: torch.Tensor | None = None

    @property
    def n_pairs(self) -> int:
        return int(self.pair_i.numel())

    @property
    def memory_mb(self) -> float:
        total_bytes = (
            self.pair_i.numel() * self.pair_i.element_size()
            + self.pair_j.numel() * self.pair_j.element_size()
            + self.off_blocks.numel() * self.off_blocks.element_size()
            + self.diag_blocks.numel() * self.diag_blocks.element_size()
            + self.masses.numel() * self.masses.element_size()
        )
        return total_bytes / (1024.0 * 1024.0)

    @classmethod
    @torch.no_grad()
    def from_directed_blocks(
        cls,
        n_atoms: int,
        edge_index: torch.Tensor,
        blocks: torch.Tensor,
        node_blocks: torch.Tensor | None,
        masses: torch.Tensor,
        *,
        asr: bool = True,
    ) -> SparseBlockHessian:
        """Pack directed edge `(E, 3, 3)` blocks into symmetric undirected `SparseBlockHessian`."""
        n = int(n_atoms)
        dev = blocks.device
        src = edge_index[0].to(device=dev, dtype=torch.long)
        dst = edge_index[1].to(device=dev, dtype=torch.long)
        blk = blocks.to(device=dev, dtype=torch.float64)

        non_self = src != dst
        src, dst, blk = src[non_self], dst[non_self], blk[non_self]

        swap = src > dst
        u = torch.where(swap, dst, src)
        v = torch.where(swap, src, dst)
        blk_sym = torch.where(swap[:, None, None], blk.mT, blk)

        if u.numel() > 0:
            keys = u * n + v
            uniq_keys, inv = torch.unique(keys, return_inverse=True)
            n_pairs = int(uniq_keys.numel())
            pair_i = torch.div(uniq_keys, n, rounding_mode="floor")
            pair_j = uniq_keys % n
            off_sum = torch.zeros((n_pairs, 3, 3), device=dev, dtype=torch.float64)
            off_sum.index_add_(0, inv, blk_sym)
            counts = torch.zeros(n_pairs, device=dev, dtype=torch.float64)
            counts.index_add_(0, inv, torch.ones_like(inv, dtype=torch.float64))
            off_blocks = off_sum / counts.clamp_min(1.0)[:, None, None]
        else:
            pair_i = torch.empty(0, device=dev, dtype=torch.long)
            pair_j = torch.empty(0, device=dev, dtype=torch.long)
            off_blocks = torch.empty((0, 3, 3), device=dev, dtype=torch.float64)

        if asr or node_blocks is None:
            diag = torch.zeros((n, 3, 3), device=dev, dtype=torch.float64)
            if pair_i.numel() > 0:
                diag.index_add_(0, pair_i, -off_blocks)
                diag.index_add_(0, pair_j, -off_blocks.mT)
            diag = 0.5 * (diag + diag.mT)
        else:
            nb = node_blocks.to(device=dev, dtype=torch.float64)
            diag = 0.5 * (nb + nb.mT)

        return cls(n, pair_i, pair_j, off_blocks, diag, masses)

    @classmethod
    @torch.no_grad()
    def from_dense(
        cls,
        hessian: torch.Tensor,
        masses: torch.Tensor,
        *,
        tol: float = 1e-12,
    ) -> SparseBlockHessian:
        """Convert a dense `(3N, 3N)` Cartesian Hessian into a `SparseBlockHessian`."""
        h = torch.as_tensor(hessian, dtype=torch.float64)
        h = 0.5 * (h + h.T)
        n = h.shape[0] // 3
        blocks = h.reshape(n, 3, n, 3).permute(0, 2, 1, 3)  # (N, N, 3, 3)
        diag = blocks[torch.arange(n, device=h.device), torch.arange(n, device=h.device)].clone()
        diag = 0.5 * (diag + diag.mT)

        ia, ib = torch.triu_indices(n, n, offset=1, device=h.device)
        off_all = blocks[ia, ib]
        keep = off_all.abs().amax(dim=(1, 2)) > tol
        return cls(n, ia[keep], ib[keep], off_all[keep].clone(), diag, masses)

    def _get_csr64(self) -> torch.Tensor:
        if self._csr64 is not None:
            return self._csr64
        n, d = self.n_atoms, self.dim
        dev = self.device
        offs = torch.arange(3, device=dev, dtype=torch.long)
        r3, c3 = torch.meshgrid(offs, offs, indexing="ij")
        r3, c3 = r3.reshape(-1), c3.reshape(-1)  # (9,)

        diag_idx = torch.arange(n, device=dev, dtype=torch.long)
        diag_rows = (3 * diag_idx[:, None] + r3[None, :]).reshape(-1)
        diag_cols = (3 * diag_idx[:, None] + c3[None, :]).reshape(-1)
        diag_vals = self.diag_blocks.reshape(-1)

        if self.n_pairs > 0:
            up_rows = (3 * self.pair_i[:, None] + r3[None, :]).reshape(-1)
            up_cols = (3 * self.pair_j[:, None] + c3[None, :]).reshape(-1)
            up_vals = self.off_blocks.reshape(-1)

            lo_rows = (3 * self.pair_j[:, None] + r3[None, :]).reshape(-1)
            lo_cols = (3 * self.pair_i[:, None] + c3[None, :]).reshape(-1)
            lo_vals = self.off_blocks.mT.reshape(-1)

            rows = torch.cat([diag_rows, up_rows, lo_rows], dim=0)
            cols = torch.cat([diag_cols, up_cols, lo_cols], dim=0)
            vals = torch.cat([diag_vals, up_vals, lo_vals], dim=0)
        else:
            rows, cols, vals = diag_rows, diag_cols, diag_vals

        indices = torch.stack([rows, cols], dim=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            coo = torch.sparse_coo_tensor(indices, vals, size=(d, d), device=dev, dtype=torch.float64).coalesce()
            self._csr64 = coo.to_sparse_csr()
        return self._csr64

    @torch.no_grad()
    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        """Exact float64 Cartesian sparse matrix-vector product `H @ v`."""
        csr = self._get_csr64()
        vec = v.to(device=self.device, dtype=torch.float64).reshape(self.dim, 1)
        return torch.sparse.mm(csr, vec).squeeze(1)

    @torch.no_grad()
    def matmat(self, V: torch.Tensor) -> torch.Tensor:
        """Exact float64 Cartesian sparse matrix-matrix product `H @ V` for `(3N, B)`."""
        csr = self._get_csr64()
        mat = V.to(device=self.device, dtype=torch.float64).reshape(self.dim, -1)
        return torch.sparse.mm(csr, mat)

    @torch.no_grad()
    def mw_matvec(self, v: torch.Tensor) -> torch.Tensor:
        """Mass-weighted sparse matvec `M^{-1/2} H M^{-1/2} v`."""
        vec = v.to(device=self.device, dtype=torch.float64).reshape(self.dim)
        return self.inv_sqrt_m * self.matvec(self.inv_sqrt_m * vec)

    @torch.no_grad()
    def mw_matmat(self, V: torch.Tensor) -> torch.Tensor:
        """Mass-weighted sparse SpMM `M^{-1/2} H M^{-1/2} V` for `(3N, B)`."""
        mat = V.to(device=self.device, dtype=torch.float64).reshape(self.dim, -1)
        return self.inv_sqrt_m[:, None] * self.matmat(self.inv_sqrt_m[:, None] * mat)

    @torch.no_grad()
    def block_jacobi_inv_sqrt(self, *, mass_weighted: bool = False, floor: float = 0.25) -> torch.Tensor:
        """Return SPD 3x3 Block-Jacobi `|D_ii|^{-1/2}` factors of shape `(N, 3, 3)` (float64)."""
        diag = 0.5 * (self.diag_blocks + self.diag_blocks.mT)
        if mass_weighted:
            inv_m = self.masses.clamp_min(1e-12).reciprocal()[:, None, None]
            diag = diag * inv_m
        evals, evecs = torch.linalg.eigh(diag)
        inv_sqrt = evals.abs().clamp_min(float(floor)).rsqrt()
        return (evecs * inv_sqrt[:, None, :]) @ evecs.mT


class FDHVPOperator:
    """Matrix-free centered finite-difference Hessian-vector product operator.

    Evaluates `H v` (Cartesian) or `M^{-1/2} H M^{-1/2} v` (mass-weighted) using
    two force evaluations per matvec: `-(F(x + eps * u) - F(x - eps * u)) / (2 * eps)`.
    """

    def __init__(
        self,
        force_fn: Callable[[torch.Tensor], torch.Tensor],
        positions: torch.Tensor,
        *,
        masses: torch.Tensor | None = None,
        mass_weighted: bool = True,
        eps: float = 1e-3,
    ):
        self.force_fn = force_fn
        self.positions = torch.as_tensor(positions, dtype=torch.float64).reshape(-1, 3).clone()
        self.n_atoms = int(self.positions.shape[0])
        self.dim = 3 * self.n_atoms
        self.device = self.positions.device
        self.mass_weighted = bool(mass_weighted)
        self.eps = float(eps)
        if self.mass_weighted:
            if masses is None:
                raise ValueError("masses must be provided when mass_weighted=True")
            m = torch.as_tensor(masses, dtype=torch.float64, device=self.device).reshape(self.n_atoms)
            self.inv_sqrt_m = m.clamp_min(1e-12).rsqrt().repeat_interleave(3)
        else:
            self.inv_sqrt_m = None
        self.n_hvps = 0
        self.n_force_evals = 0

    @torch.no_grad()
    def __call__(self, v: torch.Tensor) -> torch.Tensor:
        vec = v.to(device=self.device, dtype=torch.float64).reshape(self.dim)
        dx_flat = self.inv_sqrt_m * vec if self.inv_sqrt_m is not None else vec
        dx_norm = float(dx_flat.norm().item())
        if dx_norm < 1e-15:
            return torch.zeros_like(vec)
        step_dir = (dx_flat / dx_norm).reshape(self.n_atoms, 3)
        f_plus = self.force_fn(self.positions + self.eps * step_dir).to(device=self.device, dtype=torch.float64)
        f_minus = self.force_fn(self.positions - self.eps * step_dir).to(device=self.device, dtype=torch.float64)
        self.n_hvps += 1
        self.n_force_evals += 2
        hv_cart = -(f_plus - f_minus).reshape(self.dim) * (dx_norm / (2.0 * self.eps))
        return self.inv_sqrt_m * hv_cart if self.inv_sqrt_m is not None else hv_cart


class SparseHIPUMABackend:
    """Large-system GPU backend for UMA-S-1.2 forces + chunked sparse HIP-UMA Hessians (zero ASE).

    Supports systems of 500 to 50,000+ atoms via `fairchem.core.frozen_hip.chunked` block
    assembly at configurable `readout_cutoff` and optional backbone activation checkpointing.
    """

    def __init__(
        self,
        predictor: Any,
        hip: Any,
        *,
        device: str | torch.device = "cuda",
        backbone_precision: str = "fp16",
        ef_precision: str = "fp32",
    ):
        self.predictor = predictor
        self.hip = hip
        self.device = torch.device(device)
        self.backbone_precision = backbone_precision
        self.ef_precision = ef_precision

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
        backbone_precision: str = "fp16",
        ef_precision: str = "fp32",
        activation_checkpoint_chunk_size: int | None = 32768,
        tf32: bool = True,
    ) -> SparseHIPUMABackend:
        """Load UMA-S-1.2 + FrozenHIP configured for large-system chunked sparse Hessian readout."""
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
                activation_checkpointing=activation_checkpoint_chunk_size is not None,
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
        if activation_checkpoint_chunk_size is not None:
            for backbone in (teacher.backbone, hip.backbone):
                if hasattr(backbone, "activation_checkpoint_chunk_size"):
                    backbone.activation_checkpoint_chunk_size = int(activation_checkpoint_chunk_size)
        if saved.get("block_so2"):
            enable_block_so2(hip.head)
        if saved.get("projected_readout"):
            enable_projected_readout(hip.head)
        hip.head.load_state_dict(saved["head"], strict=True)
        hip.requires_grad_(False).eval()
        return cls(
            predictor,
            hip,
            device=device,
            backbone_precision=backbone_precision,
            ef_precision=ef_precision,
        )

    def _make_atomic_data(
        self,
        numbers: torch.Tensor,
        positions: torch.Tensor,
        charge: int = 0,
        spin: int = 1,
    ):
        from fairchem.core.datasets.atomic_data import AtomicData, atomicdata_list_to_batch

        z = torch.as_tensor(numbers, dtype=torch.long).reshape(-1)
        pos = torch.as_tensor(positions, dtype=torch.float32).reshape(-1, 3)
        n = len(z)
        item = AtomicData(
            pos=pos.cpu(),
            atomic_numbers=z.cpu(),
            cell=torch.zeros((1, 3, 3), dtype=torch.float32),
            pbc=torch.zeros((1, 3), dtype=torch.bool),
            natoms=torch.tensor([n], dtype=torch.long),
            edge_index=torch.empty((2, 0), dtype=torch.long),
            cell_offsets=torch.empty((0, 3), dtype=torch.float32),
            nedges=torch.tensor([0], dtype=torch.long),
            charge=torch.tensor([int(charge)], dtype=torch.long),
            spin=torch.tensor([int(spin)], dtype=torch.long),
            fixed=torch.zeros(n, dtype=torch.long),
            tags=torch.zeros(n, dtype=torch.long),
            sid=[f"large_{n}"],
            dataset="omol",
        )
        return atomicdata_list_to_batch([item]).to(self.device)

    @torch.enable_grad()
    def evaluate_energy_forces(
        self,
        numbers: torch.Tensor,
        positions: torch.Tensor,
        *,
        charge: int = 0,
        spin: int = 1,
    ) -> tuple[float, torch.Tensor]:
        """Evaluate scalar energy (eV) and forces `(N, 3)` (float64, eV/A)."""
        data = self._make_atomic_data(numbers, positions, charge=charge, spin=spin)
        use_bf16 = self.ef_precision == "bf16" and self.device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = self.predictor.predict(data)
        energy = float(out["energy"].detach().reshape(-1)[0].item())
        forces = out["forces"].detach().to(device=self.device, dtype=torch.float64).reshape(-1, 3)
        return energy, forces

    @torch.no_grad()
    def evaluate_sparse_hessian(
        self,
        numbers: torch.Tensor,
        positions: torch.Tensor,
        *,
        charge: int = 0,
        spin: int = 1,
        readout_cutoff: float = 6.0,
        msg_cutoff: float | None = None,
        chunk_edges: int = 65536,
        asr: bool = True,
    ) -> SparseBlockHessian:
        """Assemble GPU-resident `SparseBlockHessian` in one chunked HIP pass."""
        from fairchem.core.frozen_hip import chunked

        z = torch.as_tensor(numbers, dtype=torch.long, device=self.device).reshape(-1)
        data = self._make_atomic_data(z, positions, charge=charge, spin=spin)
        emb = self.hip.features(data, precision=self.backbone_precision)
        eff_msg = msg_cutoff if msg_cutoff is not None else getattr(self.hip.head, "message_cutoff_hessian", None)
        if eff_msg is not None and readout_cutoff is not None and eff_msg > readout_cutoff:
            eff_msg = readout_cutoff
        edge_index, blocks, node_blocks = chunked.predict(
            self.hip.head,
            data,
            emb,
            chunk_edges=chunk_edges,
            cutoff=readout_cutoff,
            msg_cutoff=eff_msg,
            output_format="blocks",
            asr=asr,
            charge_clamp=None,
        )
        masses = atomic_masses_for(z)
        return SparseBlockHessian.from_directed_blocks(
            len(z), edge_index, blocks, node_blocks, masses, asr=asr
        )

    def fd_hvp_operator(
        self,
        numbers: torch.Tensor,
        positions: torch.Tensor,
        *,
        charge: int = 0,
        spin: int = 1,
        mass_weighted: bool = True,
        eps: float = 1e-3,
    ) -> FDHVPOperator:
        """Wrap UMA forces as an exact matrix-free centered FD-HVP operator."""
        z = torch.as_tensor(numbers, dtype=torch.long, device=self.device).reshape(-1)
        pos = torch.as_tensor(positions, dtype=torch.float64, device=self.device).reshape(-1, 3)
        masses = atomic_masses_for(z)
        return FDHVPOperator(
            lambda x: self.evaluate_energy_forces(z, x, charge=charge, spin=spin)[1],
            pos,
            masses=masses,
            mass_weighted=mass_weighted,
            eps=eps,
        )

# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""State-dict conversion for Qwen3.8-Flash-Next / Qwen4-35B-A3B, PLE, and ModelOpt NVFP4 experts.

Dense, grouped-MoE, shared-expert, and GatedDeltaNet parameters reuse the
Qwen3.5-MoE checkpoint layouts.  The PLE table is special: the checkpoint
stores ``split_ngram_parts`` physical shard tensors while the native module
registers one contiguous rank-local (or CPU-offloaded) row range.  ``to_hf``
exposes the local range as narrow views of the native parameter, so the
checkpoint reader writes directly into final model storage and the 20.5B–51.2B
global table is never duplicated.  FP8 PLE exports (``float8_e4m3fn`` shards
plus ``ngram_embedding.weight_scale``) are detected automatically and loaded
in-place into compact 1-byte FP8 storage.

With ``set_expert_storage_format("nvfp4")`` (selected for NVFP4-resident LoRA
or QFuRA experts), per-expert ModelOpt NVFP4 checkpoint tensors
(``experts.{E}.{gate_proj,up_proj,down_proj}.{weight,weight_scale,weight_scale_2}``)
are mapped directly onto the packed parameters of ``NVFP4ExpertStorageMixin``
without ever materializing BF16 experts.  MTP checkpoint keys are ignored in
both directions because the SFT target does not construct MTP.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import torch
from safetensors import SafetensorError, safe_open
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.qwen3_5_moe.state_dict_adapter import Qwen3_5MoeStateDictAdapter
from nemo_automodel.components.models.qwen3_8_flash_next.config import Qwen3_8_FlashNextTextConfig
from nemo_automodel.components.models.qwen3_8_flash_next.engram import Qwen3_8_FlashNextOwnerShardedEmbedding
from nemo_automodel.components.moe import state_dict_utils
from nemo_automodel.components.moe.layers import MoEConfig
from nemo_automodel.components.quantization.nvfp4 import NVFP4_BLOCK_SIZE

_NVFP4_CHECKPOINT_SUFFIX = {"_nvfp4": "weight", "_scales": "weight_scale", "_global": "weight_scale_2"}
_NVFP4_PARAM_SUFFIX = {ckpt: param for param, ckpt in _NVFP4_CHECKPOINT_SUFFIX.items()}
_NVFP4_PROJECTIONS = {"gate_and_up_projs": ("gate_proj", "up_proj"), "down_projs": ("down_proj",)}
_NVFP4_EXPERT_KEY = re.compile(
    r"^(?P<prefix>(?:model\.)?(?:language_model\.)?)layers\.(?P<layer>\d+)\.mlp\.experts\."
    r"(?P<base>gate_and_up_projs|down_projs)(?P<suffix>_nvfp4|_scales|_global)$"
)


def _resolve_checkpoint_dir(model_path: str | None) -> Path | None:
    """Resolve a local directory or locally cached HF Hub snapshot without triggering downloads."""
    if not model_path:
        return None
    local = Path(model_path)
    if local.is_dir():
        return local
    try:
        from huggingface_hub import try_to_load_from_cache

        for filename in ("model.safetensors.index.json", "model.safetensors", "config.json"):
            cached = try_to_load_from_cache(model_path, filename)
            if isinstance(cached, str) and os.path.exists(cached):
                return Path(cached).parent
    except Exception:
        return None
    return None


def _checkpoint_has_fp8_ple(model_path: str | None, table_hf_prefix: str) -> bool:
    """Inspect checkpoint metadata to detect FP8 PLE shards (``weight_scale`` or ``F8_E4M3``)."""
    ckpt_dir = _resolve_checkpoint_dir(model_path)
    if ckpt_dir is None:
        return False
    scale_key = f"{table_hf_prefix}.weight_scale"
    shard0_key = f"{table_hf_prefix}.shard_0.weight"
    for index_path in sorted(ckpt_dir.glob("*.safetensors.index.json")):
        try:
            with index_path.open() as f:
                weight_map = json.load(f).get("weight_map", {})
        except (OSError, json.JSONDecodeError):
            continue
        if scale_key in weight_map:
            return True
        if shard0_key in weight_map:
            shard_path = ckpt_dir / weight_map[shard0_key]
            if shard_path.is_file():
                try:
                    with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
                        return sf.get_slice(shard0_key).get_dtype() == "F8_E4M3"
                except (OSError, SafetensorError, KeyError):
                    return False
    for shard_path in sorted(ckpt_dir.glob("*.safetensors")):
        try:
            with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
                keys = set(sf.keys())
                if scale_key in keys:
                    return True
                if shard0_key in keys:
                    return sf.get_slice(shard0_key).get_dtype() == "F8_E4M3"
        except (OSError, SafetensorError):
            continue
    return False


class Qwen3_8_FlashNextStateDictAdapter(Qwen3_5MoeStateDictAdapter):
    """Convert Qwen3.8-Flash-Next / Qwen4 checkpoints with zero-copy PLE and optional NVFP4 experts."""

    _supports_low_memory_dcp_load = True

    def __init__(
        self,
        config: Qwen3_8_FlashNextTextConfig,
        moe_config: MoEConfig,
        backend: BackendConfig,
        engram_table: Qwen3_8_FlashNextOwnerShardedEmbedding,
        dtype: torch.dtype = torch.bfloat16,
        pretrained_model_name_or_path: str | None = None,
        expert_storage_format: str = "bf16",
    ) -> None:
        super().__init__(
            config=config,
            moe_config=moe_config,
            backend=backend,
            dtype=dtype,
            pretrained_model_name_or_path=pretrained_model_name_or_path,
            mtp_expert_hf_layout="grouped",
            text_only=False,
        )
        self.engram_table = engram_table
        self.split_ngram_parts = int(config.split_ngram_parts)
        ple_layer_idx = int(config.ple_layer_ids[0]) - 1
        self._table_native_key = f"model.language_model.layers.{ple_layer_idx}.ple.ple_embedding.ngram_embedding.weight"
        self._table_hf_prefix = self._table_native_key.removesuffix(".weight")
        self._table_scale_key = f"{self._table_hf_prefix}.weight_scale"
        self._table_hf_key_pattern = re.compile(rf"{re.escape(self._table_hf_prefix)}\.shard_(\d+)\.weight")

        self._rows_per_checkpoint_shard = engram_table.num_embeddings // self.split_ngram_parts
        # An already bound table can fail fast on a misaligned row range; a
        # pending one is checked on first conversion.
        if not engram_table.owner_group_pending:
            self._validate_checkpoint_shard_alignment()
        self._view_loaded_native_keys: set[str] = set()
        self._inplace_loaded_native_keys: set[str] = set()
        self.expert_storage_format = "bf16"
        self.set_expert_storage_format(expert_storage_format)

        # Auto-detect FP8 PLE checkpoints (e.g. RadixArk/Qwen4-35B-A3B-NVFP4) so the PLE table
        # loads directly into 1-byte FP8 storage instead of 2-byte BF16.
        model_path = pretrained_model_name_or_path or getattr(config, "_name_or_path", None)
        if _checkpoint_has_fp8_ple(model_path, self._table_hf_prefix):
            self.engram_table.enable_fp8_storage()

    def set_expert_storage_format(self, storage_format: str) -> None:
        """Select the routed-expert storage format used during checkpoint loading (``'bf16'`` or ``'nvfp4'``)."""
        if storage_format not in ("bf16", "nvfp4"):
            raise ValueError(f"Unsupported expert storage format: {storage_format!r}")
        self.expert_storage_format = storage_format

    @property
    def _nvfp4_expert_dims(self) -> dict[str, tuple[int, int]]:
        """Per-projection checkpoint shape ``[out, in]`` of the routed experts (before packing)."""
        hidden, inter = self.moe_config.expert_dim, self.moe_config.moe_inter_dim
        return {"gate_proj": (inter, hidden), "up_proj": (inter, hidden), "down_proj": (hidden, inter)}

    def _validate_checkpoint_shard_alignment(self) -> None:
        """Raise unless this rank's row range covers complete physical checkpoint shards."""
        if self.engram_table.owner_group_pending:
            raise RuntimeError("The Engram owner group must be bound before converting its checkpoint shards")
        start, end = int(self.engram_table.global_row_start), int(self.engram_table.global_row_end)
        if start % self._rows_per_checkpoint_shard or end % self._rows_per_checkpoint_shard:
            raise ValueError(
                "The owner-sharded Engram row range must align to complete physical checkpoint shards; "
                f"got [{start}, {end}) with {self._rows_per_checkpoint_shard} rows per shard."
            )

    def _local_checkpoint_shard_range(self) -> tuple[int, int]:
        """Return the half-open range of physical checkpoint shards this rank owns.

        The owner group may be bound after construction (pipeline stages bind it
        during parallelization), so the range is read from the table on demand.
        """
        self._validate_checkpoint_shard_alignment()
        start, end = int(self.engram_table.global_row_start), int(self.engram_table.global_row_end)
        return start // self._rows_per_checkpoint_shard, end // self._rows_per_checkpoint_shard

    @property
    def view_loaded_native_keys(self) -> set[str]:
        """Return native parameters already populated through checkpoint views."""
        return set(self._view_loaded_native_keys)

    def get_hf_state_dict_keys(self, state_dict: dict[str, Any]) -> list[str]:
        """Return the rank-independent global HF key set without gathering PLE.

        Consolidated checkpoint planning requires the same global key list on
        every rank, so the one local PLE weight is replaced by all
        ``split_ngram_parts`` physical shard names.  No data is touched.
        """
        keys: list[str] = []
        for fqn, tensor in state_dict.items():
            if fqn.startswith("mtp.") or re.match(r".*_extra_state.*", fqn):
                continue
            if fqn == self._table_native_key:
                keys.extend(
                    f"{self._table_hf_prefix}.shard_{shard_idx}.weight" for shard_idx in range(self.split_ngram_parts)
                )
                continue
            if (match := _NVFP4_EXPERT_KEY.match(fqn)) is not None:
                prefix, layer_num, base, param_suffix = (
                    match.group("prefix"),
                    match.group("layer"),
                    match.group("base"),
                    match.group("suffix"),
                )
                checkpoint_suffix = _NVFP4_CHECKPOINT_SUFFIX[param_suffix]
                projections = _NVFP4_PROJECTIONS[base]
                for expert_id in range(self.moe_config.n_routed_experts):
                    for projection in projections:
                        keys.append(
                            f"{prefix}layers.{layer_num}.mlp.experts.{expert_id}.{projection}.{checkpoint_suffix}"
                        )
                continue
            keys.extend(
                key
                for key, _ in self.convert_single_tensor_to_hf(
                    fqn,
                    tensor,
                    exclude_key_regex=r".*_extra_state.*",
                    quantization=False,
                )
            )
        return keys

    def to_hf(
        self,
        state_dict: dict[str, Any],
        exclude_key_regex: str | None = None,
        quantization: bool = False,
        for_checkpoint_load: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Convert native state dict to HF layout, forwarding ``for_checkpoint_load`` for zero-copy views."""
        if for_checkpoint_load:
            self._inplace_loaded_native_keys.clear()
        mtp_expert_hf_layout = self._get_mtp_expert_hf_layout()
        hf_state_dict: dict[str, Any] = {}
        for fqn, tensor in state_dict.items():
            for key, value in self.convert_single_tensor_to_hf(
                fqn,
                tensor,
                exclude_key_regex=exclude_key_regex,
                mtp_expert_hf_layout=mtp_expert_hf_layout,
                quantization=quantization,
                for_checkpoint_load=for_checkpoint_load,
            ):
                hf_state_dict[key] = value
        return hf_state_dict

    def _split_nvfp4_experts(self, tensor: Any, n_experts: int) -> tuple[list[torch.Tensor], list[int]]:
        """Split a grouped packed expert tensor ``[local_experts, ...]`` into per-expert views and global IDs."""
        if state_dict_utils.is_dtensor(tensor):
            local = tensor.to_local()
            start_expert, end_expert = state_dict_utils.get_expert_range_for_rank_from_mesh(
                tensor.device_mesh, n_experts
            )
            expert_ids = list(range(start_expert, end_expert))
        else:
            local = tensor
            expert_ids = list(range(local.shape[0]))
        return [local[i] for i in range(local.shape[0])], expert_ids

    @staticmethod
    def _nvfp4_tensor_scale(row_scales: torch.Tensor, key: str) -> torch.Tensor:
        """Collapse one projection's per-row scales ``[out]`` to a 0-dim ModelOpt ``weight_scale_2``."""
        if not row_scales.is_meta and not torch.equal(row_scales, row_scales[:1].expand_as(row_scales)):
            raise ValueError(
                f"{key}: per-row tensor scales differ, so this projection has no single ModelOpt weight_scale_2"
            )
        return row_scales[0].clone()

    def _convert_nvfp4_expert_to_hf(
        self, fqn: str, tensor: Any, *, for_checkpoint_load: bool = False
    ) -> list[tuple[str, Any]] | None:
        """Split one grouped packed NVFP4 expert parameter into per-expert ModelOpt checkpoint tensors."""
        match = _NVFP4_EXPERT_KEY.match(fqn)
        if match is None:
            return None
        prefix, layer_num, base, param_suffix = (
            match.group("prefix"),
            match.group("layer"),
            match.group("base"),
            match.group("suffix"),
        )
        n_experts = self.moe_config.n_routed_experts
        inter = self.moe_config.moe_inter_dim
        splits, expert_ids = self._split_nvfp4_experts(tensor, n_experts)
        model_storage = state_dict_utils.is_dtensor(tensor) or (isinstance(tensor, torch.Tensor) and not tensor.is_meta)
        if for_checkpoint_load and param_suffix != "_global" and model_storage:
            self._inplace_loaded_native_keys.add(fqn)

        checkpoint_suffix = _NVFP4_CHECKPOINT_SUFFIX[param_suffix]
        projections = _NVFP4_PROJECTIONS[base]
        result: list[tuple[str, Any]] = []
        for expert_id, expert_tensor in zip(expert_ids, splits):
            pieces = expert_tensor.split(inter, dim=0) if len(projections) == 2 else (expert_tensor,)
            for projection, piece in zip(projections, pieces):
                key = f"{prefix}layers.{layer_num}.mlp.experts.{expert_id}.{projection}.{checkpoint_suffix}"
                if param_suffix == "_global":
                    value = (
                        torch.empty((), dtype=torch.float32, device=piece.device)
                        if for_checkpoint_load
                        else self._nvfp4_tensor_scale(piece, key)
                    )
                else:
                    value = piece if for_checkpoint_load else piece.contiguous()
                result.append((key, value))
        return result

    def convert_single_tensor_to_hf(
        self, fqn: str, tensor: Any, *, for_checkpoint_load: bool = False, **kwargs: Any
    ) -> list[tuple[str, Any]]:
        """Convert one native tensor, specializing PLE, MTP, and packed NVFP4 experts."""
        if fqn.startswith("mtp."):
            return []
        if fqn == self._table_scale_key:
            exclude_key_regex = kwargs.get("exclude_key_regex")
            if exclude_key_regex and re.match(exclude_key_regex, fqn):
                return []
            return [(fqn, tensor)]
        if fqn == self._table_native_key:
            # Split the local table rows into narrow views, one per complete
            # physical checkpoint shard owned by this rank.
            local_tensor = tensor.to_local() if isinstance(tensor, DTensor) else tensor
            exclude_key_regex = kwargs.get("exclude_key_regex")
            views: list[tuple[str, torch.Tensor]] = []
            first_local_shard, end_local_shard = self._local_checkpoint_shard_range()
            for shard_idx in range(first_local_shard, end_local_shard):
                key = f"{self._table_hf_prefix}.shard_{shard_idx}.weight"
                if exclude_key_regex and re.match(exclude_key_regex, key):
                    continue
                local_row_start = shard_idx * self._rows_per_checkpoint_shard - int(self.engram_table.global_row_start)
                views.append((key, local_tensor.narrow(0, local_row_start, self._rows_per_checkpoint_shard)))
            return views

        packed = self._convert_nvfp4_expert_to_hf(fqn, tensor, for_checkpoint_load=for_checkpoint_load)
        if packed is not None:
            exclude_key_regex = kwargs.get("exclude_key_regex")
            if exclude_key_regex:
                packed = [(k, v) for k, v in packed if not re.match(exclude_key_regex, k)]
            return packed

        return super().convert_single_tensor_to_hf(fqn, tensor, **kwargs)

    def _nvfp4_checkpoint_tensor(self, key: str, projection: str, suffix: str, value: torch.Tensor) -> torch.Tensor:
        """Validate one ModelOpt NVFP4 expert checkpoint tensor and return it in native layout."""
        out_dim, in_dim = self._nvfp4_expert_dims[projection]
        tensor = value.to_local() if state_dict_utils.is_dtensor(value) else value
        if suffix == "weight":
            if tensor.dtype not in (torch.uint8, torch.int8):
                raise ValueError(f"{key}: expected uint8 packed fp4 codes, got {tensor.dtype}")
            expected = (out_dim, in_dim // 2)
            if tuple(tensor.shape) != expected:
                raise ValueError(f"{key}: packed shape {tuple(tensor.shape)} does not match expected {expected}")
            return tensor.view(torch.uint8)
        if suffix == "weight_scale":
            if tensor.dtype != torch.float8_e4m3fn:
                raise ValueError(f"{key}: expected float8_e4m3fn block scales, got {tensor.dtype}")
            expected = (out_dim, in_dim // NVFP4_BLOCK_SIZE)
            if tuple(tensor.shape) != expected:
                raise ValueError(f"{key}: block-scale shape {tuple(tensor.shape)} does not match {expected}")
            return tensor
        if tensor.numel() != 1:
            raise ValueError(f"{key}: expected a scalar per-tensor scale, got shape {tuple(tensor.shape)}")
        scale = tensor.reshape(()).to(torch.float32)
        if not torch.isfinite(scale) or scale <= 0:
            raise ValueError(f"{key}: per-tensor scale must be finite and positive, got {scale.item()}")
        return scale.expand(out_dim).contiguous()

    def _aggregate_nvfp4_experts(
        self, hf_state_dict: dict[str, Any], device_mesh: DeviceMesh | None
    ) -> tuple[dict[str, Any], set[str]]:
        """Pop per-expert ModelOpt NVFP4 tensors and assemble grouped packed parameters."""
        n_experts = self.moe_config.n_routed_experts
        pattern = re.compile(
            r"^(?P<prefix>(?:model\.)?(?:language_model\.)?)layers\.(?P<layer>\d+)\.mlp\.experts\."
            r"(?P<expert>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\."
            r"(?P<suffix>weight|weight_scale|weight_scale_2|input_scale)$"
        )
        if device_mesh is not None:
            start_expert, end_expert = state_dict_utils.get_expert_range_for_rank_from_mesh(device_mesh, n_experts)
            rank = (
                state_dict_utils.get_submesh(device_mesh, ("ep",)).get_rank()
                if "ep" in device_mesh.mesh_dim_names
                else device_mesh.get_rank()
            )
        else:
            start_expert, end_expert, rank = 0, n_experts, None
        local_experts = range(start_expert, end_expert)
        inplace_loaded = self._inplace_loaded_native_keys

        groups: dict[str, dict[int, dict[tuple[str, str], torch.Tensor]]] = {}
        view_loaded: set[str] = set()
        for key in list(hf_state_dict.keys()):
            match = pattern.match(key)
            if match is None:
                continue
            value = hf_state_dict.pop(key)
            suffix = match.group("suffix")
            if suffix == "input_scale":
                continue
            base = "down_projs" if match.group("proj") == "down_proj" else "gate_and_up_projs"
            native_key = f"{match.group('prefix')}layers.{match.group('layer')}.mlp.experts.{base}"
            if native_key + _NVFP4_PARAM_SUFFIX[suffix] in inplace_loaded:
                view_loaded.add(native_key + _NVFP4_PARAM_SUFFIX[suffix])
                del value
                continue
            expert_id = int(match.group("expert"))
            if start_expert <= expert_id < end_expert:
                groups.setdefault(native_key, {}).setdefault(expert_id, {})[(match.group("proj"), suffix)] = value

        out: dict[str, Any] = {}
        for native_key, experts in groups.items():
            base = native_key.rsplit(".", 1)[1]
            projections = _NVFP4_PROJECTIONS[base]
            suffixes = [s for s in _NVFP4_PARAM_SUFFIX if native_key + _NVFP4_PARAM_SUFFIX[s] not in view_loaded]
            needed = [
                (expert_id, projection, suffix)
                for expert_id in local_experts
                for projection in projections
                for suffix in suffixes
                if (projection, suffix) not in experts.get(expert_id, {})
            ]
            if needed:
                missing = [
                    f"{native_key[: -len(base)]}{expert_id}.{projection}.{suffix}"
                    for expert_id, projection, suffix in needed
                ]
                raise RuntimeError(
                    f"NVFP4 expert tensors missing from checkpoint: {len(missing)} required tensors not found "
                    f"for {native_key}. First few: {missing[:5]}"
                )
            stacks: dict[str, list[torch.Tensor]] = {suffix: [] for suffix in suffixes}
            for expert_id in local_experts:
                for suffix in suffixes:
                    pieces = [
                        self._nvfp4_checkpoint_tensor(
                            f"{native_key[: -len(base)]}{expert_id}.{projection}.{suffix}",
                            projection,
                            suffix,
                            experts[expert_id][(projection, suffix)],
                        )
                        for projection in projections
                    ]
                    stacks[suffix].append(torch.cat(pieces, dim=0) if len(pieces) > 1 else pieces[0])
                del experts[expert_id]
            for suffix, pieces in stacks.items():
                stacked = torch.stack(pieces, dim=0)
                out[native_key + _NVFP4_PARAM_SUFFIX[suffix]] = (
                    state_dict_utils.create_dtensor_from_local(stacked, device_mesh, rank)
                    if device_mesh is not None
                    else stacked
                )
            del stacks
        return out, view_loaded

    def from_hf(
        self,
        hf_state_dict: dict[str, Any],
        device_mesh: DeviceMesh | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Drop PLE and MTP checkpoint keys and optionally aggregate packed NVFP4 experts."""
        self._view_loaded_native_keys.clear()
        filtered_state_dict: dict[str, Any] = {}
        for key, value in hf_state_dict.items():
            if key.startswith("mtp."):
                continue
            if self._table_hf_key_pattern.fullmatch(key):
                self._view_loaded_native_keys.add(self._table_native_key)
                continue
            filtered_state_dict[key] = value

        packed_experts: dict[str, Any] = {}
        if self.expert_storage_format == "nvfp4":
            packed_experts, expert_view_loaded = self._aggregate_nvfp4_experts(filtered_state_dict, device_mesh)
            if expert_view_loaded:
                self._inplace_loaded_native_keys -= expert_view_loaded
                self._view_loaded_native_keys |= expert_view_loaded

        state_dict = super().from_hf(filtered_state_dict, device_mesh=device_mesh, **kwargs)
        state_dict.update(packed_experts)
        return state_dict

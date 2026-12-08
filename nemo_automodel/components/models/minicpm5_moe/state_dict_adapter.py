# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""State-dict adapter for MiniCPM5-MoE supporting both BF16 and ModelOpt NVFP4 routed experts."""

from __future__ import annotations

import re
from typing import Any

import torch
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.checkpoint.state_dict_adapter import StateDictAdapter
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.moe import state_dict_utils
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.state_dict_mixin import MoESplitExpertsStateDictMixin
from nemo_automodel.components.quantization.nvfp4 import NVFP4_BLOCK_SIZE

_NVFP4_EXPERT_KEY = re.compile(
    r"^(?P<prefix>(?:model\.)?)layers\.(?P<layer>\d+)\.mlp\.experts\."
    r"(?P<base>gate_and_up_projs|down_projs)(?P<suffix>_nvfp4|_scales|_global)$"
)
_NVFP4_CHECKPOINT_SUFFIX = {"_nvfp4": "weight", "_scales": "weight_scale", "_global": "weight_scale_2"}
_NVFP4_PARAM_SUFFIX = {v: k for k, v in _NVFP4_CHECKPOINT_SUFFIX.items()}
_NVFP4_PROJECTIONS = {"gate_and_up_projs": ("gate_proj", "up_proj"), "down_projs": ("down_proj",)}


class MiniCPM5MoEStateDictAdapter(MoESplitExpertsStateDictMixin, StateDictAdapter):
    """Converts MiniCPM5-MoE HF checkpoints (BF16 or ModelOpt NVFP4 experts) to native grouped format."""

    _supports_low_memory_dcp_load = True

    def __init__(
        self,
        config: Any,
        moe_config: MoEConfig,
        backend: BackendConfig,
        dtype: torch.dtype = torch.bfloat16,
        expert_storage_format: str = "bf16",
    ) -> None:
        self.config = config
        self.moe_config = moe_config
        self.backend = backend
        self.dtype = dtype
        self._uses_model_prefix = True
        self._view_loaded_native_keys: set[str] = set()
        self._inplace_loaded_native_keys: set[str] = set()
        self.expert_storage_format = "bf16"
        self.set_expert_storage_format(expert_storage_format)

    def set_expert_storage_format(self, storage_format: str) -> None:
        if storage_format not in ("bf16", "nvfp4"):
            raise ValueError(f"Unsupported expert storage format: {storage_format!r}")
        self.expert_storage_format = storage_format

    @property
    def _nvfp4_expert_dims(self) -> dict[str, tuple[int, int]]:
        hidden, inter = self.moe_config.expert_dim, self.moe_config.moe_inter_dim
        return {"gate_proj": (inter, hidden), "up_proj": (inter, hidden), "down_proj": (hidden, inter)}

    @property
    def view_loaded_native_keys(self) -> set[str]:
        return set(self._view_loaded_native_keys)

    def _split_nvfp4_experts(self, tensor: Any, n_experts: int) -> tuple[list[torch.Tensor], list[int]]:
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
        if not row_scales.is_meta and not torch.equal(row_scales, row_scales[:1].expand_as(row_scales)):
            raise ValueError(f"{key}: per-row tensor scales differ; no single ModelOpt weight_scale_2")
        return row_scales[0].clone()

    def _convert_nvfp4_expert_to_hf(
        self, fqn: str, tensor: Any, *, for_checkpoint_load: bool = False
    ) -> list[tuple[str, Any]] | None:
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

    def to_hf(
        self,
        state_dict: dict[str, Any],
        exclude_key_regex: str | None = None,
        quantization: bool = False,
        for_checkpoint_load: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if for_checkpoint_load:
            self._inplace_loaded_native_keys.clear()
        hf_state_dict: dict[str, Any] = {}
        for fqn, tensor in state_dict.items():
            for key, value in self.convert_single_tensor_to_hf(
                fqn,
                tensor,
                exclude_key_regex=exclude_key_regex,
                quantization=quantization,
                for_checkpoint_load=for_checkpoint_load,
                **kwargs,
            ):
                hf_state_dict[key] = value
        return hf_state_dict

    def convert_single_tensor_to_hf(
        self, fqn: str, tensor: Any, *, for_checkpoint_load: bool = False, **kwargs: Any
    ) -> list[tuple[str, Any]]:
        exclude_key_regex = kwargs.get("exclude_key_regex", None)
        packed = self._convert_nvfp4_expert_to_hf(fqn, tensor, for_checkpoint_load=for_checkpoint_load)
        if packed is not None:
            result = packed
        else:
            expert_result = self._convert_single_merged_expert_to_hf_split_experts(fqn, tensor, **kwargs)
            result = expert_result if expert_result is not None else [(fqn, tensor)]
        if exclude_key_regex:
            result = [(k, v) for k, v in result if not re.match(exclude_key_regex, k)]
        return result

    def _nvfp4_checkpoint_tensor(self, key: str, projection: str, suffix: str, value: torch.Tensor) -> torch.Tensor:
        out_dim, in_dim = self._nvfp4_expert_dims[projection]
        tensor = value.to_local() if state_dict_utils.is_dtensor(value) else value
        if suffix == "weight":
            if tensor.dtype not in (torch.uint8, torch.int8):
                raise ValueError(f"{key}: expected uint8 packed fp4 codes, got {tensor.dtype}")
            expected = (out_dim, in_dim // 2)
            if tuple(tensor.shape) != expected:
                raise ValueError(f"{key}: packed shape {tuple(tensor.shape)} != expected {expected}")
            return tensor.view(torch.uint8)
        if suffix == "weight_scale":
            if tensor.dtype != torch.float8_e4m3fn:
                raise ValueError(f"{key}: expected float8_e4m3fn block scales, got {tensor.dtype}")
            expected = (out_dim, in_dim // NVFP4_BLOCK_SIZE)
            if tuple(tensor.shape) != expected:
                raise ValueError(f"{key}: block-scale shape {tuple(tensor.shape)} != expected {expected}")
            return tensor
        if tensor.numel() != 1:
            raise ValueError(f"{key}: expected scalar weight_scale_2, got shape {tuple(tensor.shape)}")
        scale = tensor.reshape(()).to(torch.float32)
        if not torch.isfinite(scale) or scale <= 0:
            raise ValueError(f"{key}: weight_scale_2 must be finite and positive, got {scale.item()}")
        return scale.expand(out_dim).contiguous()

    def _aggregate_nvfp4_experts(
        self, hf_state_dict: dict[str, Any], device_mesh: DeviceMesh | None
    ) -> tuple[dict[str, Any], set[str]]:
        n_experts = self.moe_config.n_routed_experts
        pattern = re.compile(
            r"^(?P<prefix>(?:model\.)?)layers\.(?P<layer>\d+)\.mlp\.experts\."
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
        self._view_loaded_native_keys.clear()
        for key in hf_state_dict.keys():
            if ".mlp.experts." in key and key.endswith(".weight"):
                self._uses_model_prefix = key.startswith("model.")
                break

        packed_experts: dict[str, Any] = {}
        if self.expert_storage_format == "nvfp4":
            packed_experts, expert_view_loaded = self._aggregate_nvfp4_experts(hf_state_dict, device_mesh)
            if expert_view_loaded:
                self._inplace_loaded_native_keys -= expert_view_loaded
                self._view_loaded_native_keys |= expert_view_loaded

        state_dict = self._from_hf_w_merged_experts(hf_state_dict, device_mesh)
        state_dict.update(packed_experts)
        return state_dict

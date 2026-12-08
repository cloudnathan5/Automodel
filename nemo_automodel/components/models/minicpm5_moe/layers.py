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

"""Attention layer for OpenBMB MiniCPM5-MoE (GQA with interleaved Q/output gate)."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from nemo_automodel.components.attention.utils import (
    initialize_attn_module_and_func,
    postprocess_output_for_attn,
    preprocess_args_and_kwargs_for_attn,
)
from nemo_automodel.components.models.common import BackendConfig, initialize_linear_module
from nemo_automodel.components.models.gpt_oss.rope_utils import apply_rotary_emb_qk
from nemo_automodel.components.models.minicpm5_moe.config import MiniCPM5MoEConfig
from nemo_automodel.shared.utils import dtype_from_str as get_dtype


class MiniCPM5Attention(nn.Module):
    """MiniCPM5 GQA attention with head-interleaved query/output sigmoid gate and RoPE."""

    def __init__(self, config: MiniCPM5MoEConfig, backend: BackendConfig) -> None:
        super().__init__()
        self.backend = backend
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", config.hidden_size // self.num_heads)
        self.use_gated_attention = bool(getattr(config, "use_gated_attention", True))

        attention_bias = bool(getattr(config, "attention_bias", False))
        dtype = get_dtype(getattr(config, "torch_dtype", None), torch.bfloat16)

        q_out_dim = self.num_heads * self.head_dim * (2 if self.use_gated_attention else 1)
        self.q_proj = initialize_linear_module(
            backend.linear, config.hidden_size, q_out_dim, attention_bias, dtype=dtype
        )
        self.k_proj = initialize_linear_module(
            backend.linear, config.hidden_size, self.num_kv_heads * self.head_dim, attention_bias, dtype=dtype
        )
        self.v_proj = initialize_linear_module(
            backend.linear, config.hidden_size, self.num_kv_heads * self.head_dim, attention_bias, dtype=dtype
        )
        self.o_proj = initialize_linear_module(
            backend.linear, self.num_heads * self.head_dim, config.hidden_size, attention_bias, dtype=dtype
        )

        softmax_scale = self.head_dim**-0.5
        self.attn_module, self.attn_func = initialize_attn_module_and_func(
            attn_impl=backend.attn,
            num_attention_heads=self.num_heads,
            num_qk_channels=self.head_dim,
            num_v_channels=self.head_dim,
            softmax_scale=softmax_scale,
            num_gqa_groups=self.num_kv_heads,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        freqs_cis: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **attn_kwargs: Any,
    ) -> torch.Tensor:
        qkv_format = "thd" if x.ndim == 2 else "bshd"

        q_proj_out = self.q_proj(x)
        if self.use_gated_attention:
            # Checkpoint stores [heads, 2 * head_dim] interleaved per head: first half Q, second half output gate.
            q, gate = q_proj_out.view(*x.shape[:-1], self.num_heads, 2 * self.head_dim).chunk(2, dim=-1)
            q = q.contiguous()
        else:
            q = q_proj_out.view(*x.shape[:-1], self.num_heads, self.head_dim)
            gate = None

        k = self.k_proj(x).view(*x.shape[:-1], self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(*x.shape[:-1], self.num_kv_heads, self.head_dim)

        q, k = apply_rotary_emb_qk(
            q,
            k,
            freqs_cis,
            format=qkv_format,
            rope_fusion=self.backend.rope_fusion,
            cu_seqlens=attn_kwargs.get("cu_seqlens"),
            cp_size=attn_kwargs.get("cp_size", 1),
            cp_rank=attn_kwargs.get("cp_rank", 0),
        )

        q, k, v, backend_kwargs = preprocess_args_and_kwargs_for_attn(
            q, k, v, attention_mask, self.backend.attn, **attn_kwargs
        )
        out = self.attn_func(q, k, v, **backend_kwargs)
        out = postprocess_output_for_attn(out, self.backend.attn)
        out = out.flatten(x.ndim - 1)
        if gate is not None:
            out = out * torch.sigmoid(gate.reshape(out.shape))
        return self.o_proj(out)

    @torch.no_grad()
    def init_weights(self, buffer_device: torch.device, init_std: float = 0.02) -> None:
        for proj in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            if hasattr(proj, "weight") and proj.weight is not None:
                nn.init.normal_(proj.weight, mean=0.0, std=init_std)
            if hasattr(proj, "bias") and proj.bias is not None:
                nn.init.zeros_(proj.bias)

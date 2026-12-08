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

"""PEFT configuration without adapter or distributed runtime dependencies."""

from dataclasses import dataclass, field
from typing import Literal

import torch


@dataclass
class PeftConfig:
    """Declarative adapter settings shared by execution and checkpoint boundaries."""

    peft_type: Literal["lora", "qfura"] = "lora"
    target_modules: list[str] | str | None = field(default_factory=list)
    exclude_modules: list[str] | str | None = field(default_factory=list)
    match_all_linear: bool = False
    dim: int = 8
    alpha: int = 32
    # Note: we currently support DoRA for nn.Linear only.
    use_dora: bool = False
    dropout: float = 0.0
    dropout_position: Literal["pre", "post"] = "post"
    lora_A_init: str = "xavier"
    lora_dtype: torch.dtype | str | None = None
    use_memory_efficient_lora: bool = True
    use_triton: bool = False
    moe_rank_scaling: bool = False
    # Storage mode, not a torch dtype: "unquantized" uses the ordinary floating-point
    # experts with the model's configured precision (including FP32). "mxfp4"
    # stores frozen expert bases as fp4-e2m1 + e8m0 scales and requires torch_mm.
    # "nvfp4" keeps them in the ModelOpt NVFP4 checkpoint format (fp4-e2m1 + e4m3 block
    # scales + per-tensor scale), loaded as-is from an experts-only NVFP4 export
    # (group_size 16; dense projections, attention, router, norms and embeddings stay in
    # floating point). Packed formats require backend.experts='torch_mm' (with the torch,
    # DeepEP or HybridEP expert dispatcher) and, on several ranks, expert parallelism over
    # the whole non-pipeline mesh (ep_size == world_size // pp_size): see
    # validate_packed_expert_topology.
    expert_weight_format: Literal["unquantized", "mxfp4", "nvfp4"] = "unquantized"


@dataclass
class QFuRAConfig(PeftConfig):
    """Configuration for FuRA / NVFP4-native QFuRA (Full-Rank Adaptation with Spectral Preconditioning).

    Reparameterizes targeted linear and MoE expert projections via a 2-core lossless Block Tensor-Train
    (block-wise SVD) factorization ``W = L S R`` (Zhao et al., UCSB & Amazon Lab126, arXiv:2605.22869).
    Under the paper default (``decomp_mode="output_one_block"``, ``rank="full"``,
    ``train_position="small"``, ``s_merged_to="keep_trainable"``), the large orthonormal basis ``L``
    is frozen and quantized natively to NVFP4 (fp4-e2m1 + fp8-e4m3 block-16 scales + fp32 tensor scale),
    while the compact core ``R`` and block-wise singular values ``S`` are trained in floating point.
    """

    peft_type: Literal["lora", "qfura"] = "qfura"
    decomp_mode: Literal["output_one_block", "input_one_block", "square"] = "output_one_block"
    rank: int | Literal["full"] = "full"
    train_position: Literal["small", "large", "both"] = "small"
    s_merged_to: Literal["keep_trainable", "keep_frozen", "frozen", "trainable", "output", "input", "split"] = (
        "keep_trainable"
    )
    convert_mode: Literal["svd", "qr"] = "svd"
    quant_format: Literal["nvfp4", "none"] = "nvfp4"
    nvfp4_compute_mode: Literal["auto", "fp4_tc", "dequant"] = "auto"
    nvfp4_backward_mode: Literal["dequantized", "quantized"] = "dequantized"
    nvfp4_stochastic_rounding: bool = True
    max_block_size: int | None = None
    # Caps the input block size b for MoE experts (e.g. 32 keeps 256-expert QFuRA compact while
    # staying a multiple of 16 for NVFP4 and torch._grouped_mm). None uses the closest factor pair.
    expert_block_size: int | None = 32
    fura_dtype: torch.dtype | str | None = None
    train_bias: bool = False
    normalize_after_update: bool = False
    expert_weight_format: Literal["unquantized", "mxfp4", "nvfp4"] = "nvfp4"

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

"""Unit tests for MiniCPM5-MoE native Automodel support and NVFP4-native QFuRA training."""

from __future__ import annotations

import pytest
import torch

from nemo_automodel.components._peft.fura import (
    LinearQFuRA,
    QFuRAConfig,
    apply_qfura_to_model,
    init_qfura_adapters,
)
from nemo_automodel.components._peft.fura_experts_nvfp4 import GroupedExpertsQFuRANVFP4
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.minicpm5_moe.config import MiniCPM5MoEConfig
from nemo_automodel.components.models.minicpm5_moe.model import MiniCPM5MoEForCausalLM
from nemo_automodel.components.quantization.nvfp4 import quantize_nvfp4_modelopt


def _tiny_config() -> MiniCPM5MoEConfig:
    return MiniCPM5MoEConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,  # layer 0 dense, layer 1 MoE
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        first_k_dense_replace=1,
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=3.66,
        norm_topk_prob=True,
        use_gated_attention=True,
        torch_dtype="bfloat16",
    )


def _backend() -> BackendConfig:
    return BackendConfig(
        attn="sdpa",
        linear="torch",
        rms_norm="torch_fp32",
        experts="torch_mm",
        dispatcher="torch",
        rope_fusion=False,
        gate_precision="float32",
        enable_hf_state_dict_adapter=True,
    )


@pytest.mark.parametrize("device_str", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_minicpm5_moe_qfura_nvfp4_forward_backward_and_nvfp4_checkpoint_load(device_str: str):
    """End-to-end test: MiniCPM5-MoE + QFuRA NVFP4 training step + ModelOpt NVFP4 expert state_dict load."""
    device = torch.device(device_str)
    torch.manual_seed(7)
    cfg = _tiny_config()
    model = MiniCPM5MoEForCausalLM(cfg, backend=_backend()).to(device=device, dtype=torch.bfloat16)
    model.initialize_weights(buffer_device=device, dtype=torch.bfloat16)

    # Snapshot HF state dict with ModelOpt NVFP4 experts to verify direct NVFP4 load path.
    bf16_hf = model.state_dict_adapter.to_hf(model.state_dict())
    nvfp4_hf: dict[str, torch.Tensor] = {}
    for k, v in bf16_hf.items():
        if ".mlp.experts." in k and k.endswith(".weight"):
            prefix = k[: -len(".weight")]
            packed, scales, scale2 = quantize_nvfp4_modelopt(v.detach().cpu())
            nvfp4_hf[f"{prefix}.weight"] = packed
            nvfp4_hf[f"{prefix}.weight_scale"] = scales
            nvfp4_hf[f"{prefix}.weight_scale_2"] = scale2
        else:
            nvfp4_hf[k] = v.detach().cpu()

    # Build a fresh model, apply QFuRA (deferred), load ModelOpt NVFP4 experts + BF16 dense, then init block-SVD.
    model2 = MiniCPM5MoEForCausalLM(cfg, backend=_backend()).to(device=device, dtype=torch.bfloat16)
    peft_cfg = QFuRAConfig(
        target_modules=[
            "*.self_attn.q_proj",
            "*.self_attn.k_proj",
            "*.self_attn.v_proj",
            "*.self_attn.o_proj",
            "*.mlp.gate_proj",
            "*.mlp.up_proj",
            "*.mlp.down_proj",
            "*.mlp.shared_experts.gate_proj",
            "*.mlp.shared_experts.up_proj",
            "*.mlp.shared_experts.down_proj",
            "*.mlp.experts",
        ],
        decomp_mode="output_one_block",
        rank="full",
        train_position="small",
        s_merged_to="keep_trainable",
        quant_format="nvfp4",
        nvfp4_compute_mode="auto",
        nvfp4_backward_mode="dequantized",
        expert_weight_format="nvfp4",
        expert_block_size=16,
        fura_dtype="bfloat16",
    )
    matched = apply_qfura_to_model(model2, peft_cfg, defer_init=True)
    assert matched == 15  # 2*4 attn + 3 layer0 mlp + 3 layer1 shared + 1 layer1 experts
    assert isinstance(model2.model.layers["0"].self_attn.q_proj, LinearQFuRA)
    assert isinstance(model2.model.layers["1"].mlp.experts, GroupedExpertsQFuRANVFP4)

    model2.state_dict_adapter.set_expert_storage_format("nvfp4")
    native_sd = model2.state_dict_adapter.from_hf(nvfp4_hf)
    native_sd = {k: v.to(device=device) for k, v in native_sd.items()}
    missing, unexpected = model2.load_state_dict(native_sd, strict=False)
    # Only QFuRA trainable adapter params and cached buffers should be missing before init_qfura_adapters.
    assert not unexpected
    assert all("fura_" in k for k in missing), f"Unexpected missing keys: {missing}"

    init_count = init_qfura_adapters(model2)
    assert init_count == 15

    # Run a forward + backward + AdamW step.
    input_ids = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
    logits = model2(input_ids=input_ids)
    assert logits.shape == (2, 16, cfg.vocab_size)
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), input_ids[:, 1:].reshape(-1))
    loss.backward()

    trainable = [p for p in model2.parameters() if p.requires_grad]
    assert len(trainable) > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)
    # Verify frozen NVFP4 base experts stay frozen.
    experts = model2.model.layers["1"].mlp.experts
    assert not experts.gate_and_up_projs_nvfp4.requires_grad
    assert experts.fura_gate_and_up_r.grad is not None
    assert experts.fura_down_r.grad is not None

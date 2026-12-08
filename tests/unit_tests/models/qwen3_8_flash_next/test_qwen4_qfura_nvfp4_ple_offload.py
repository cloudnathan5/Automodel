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

"""Unit tests for Qwen4-35B-A3B PLE CPU offload, FP8 PLE, ModelOpt NVFP4 experts, and QFuRA integration."""

from __future__ import annotations

import json

import torch
from safetensors.torch import save_file

from nemo_automodel._transformers.infrastructure import apply_model_infrastructure
from nemo_automodel.components._peft.fura import LinearQFuRA, QFuRAConfig
from nemo_automodel.components._peft.fura_experts_nvfp4 import GroupedExpertsQFuRANVFP4
from nemo_automodel.components.checkpoint.stateful_wrappers import validate_peft_trainable_modules
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.qwen3_8_flash_next.config import (
    Qwen3_8_FlashNextTextConfig,
    Qwen4MoeConfig,
)
from nemo_automodel.components.models.qwen3_8_flash_next.engram import (
    Qwen3_8_FlashNextEngramTableConfig,
    Qwen3_8_FlashNextOwnerShardedEmbedding,
)
from nemo_automodel.components.models.qwen3_8_flash_next.model import Qwen3_8_FlashNextForConditionalGeneration
from nemo_automodel.components.models.qwen3_8_flash_next.state_dict_adapter import Qwen3_8_FlashNextStateDictAdapter
from nemo_automodel.components.quantization.nvfp4 import dequantize_nvfp4, quantize_nvfp4_modelopt


def _tiny_qwen4_config(*, ple_cpu_offload: bool = True, ple_freeze: bool = True) -> Qwen4MoeConfig:
    text_cfg = Qwen3_8_FlashNextTextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        full_attention_interval=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_value_head_dim=16,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ple_cpu_offload=ple_cpu_offload,
        ple_freeze=ple_freeze,
        ngram_size=3,
        heads_per_ngram=4,  # 8 total heads -> head_dim = 64 // 8 = 8
        ngram_vocab_size_base=32,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=4,
        indexer_budget=16,
        indexer_compress_ratio=4,
        indexer_head_dim=16,
        indexer_kv_heads=1,
        indexer_n_heads=2,
        partial_rotary_factor=1.0,
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [3, 3, 2],
            "partial_rotary_factor": 1.0,
            "rope_theta": 10000.0,
            "rope_type": "default",
        },
        dtype="bfloat16",
    )
    return Qwen4MoeConfig(text_config=text_cfg, language_model_only=True)


def test_ple_cpu_offload_and_fp8_lookup_parity():
    cfg = Qwen3_8_FlashNextEngramTableConfig(
        num_embeddings=128,
        embedding_dim=16,
        cpu_offload=True,
        freeze=True,
    )
    table_bf16 = Qwen3_8_FlashNextOwnerShardedEmbedding(cfg, process_group=None, dtype=torch.bfloat16)
    assert table_bf16.weight.device.type == "cpu"
    assert not table_bf16.weight.requires_grad

    ids = torch.randint(0, 128, (2, 8, 4))
    out_cpu = table_bf16(ids)
    ref = torch.nn.functional.embedding(ids, table_bf16.weight)
    assert torch.equal(out_cpu, ref)

    # Enable FP8 storage and check exact dequantized lookup parity
    raw_bf16 = table_bf16.weight.detach().clone()
    scale = (raw_bf16.float().abs().amax() / 448.0).clamp_min(1e-6).reshape(1)
    table_bf16.enable_fp8_storage(weight_scale=scale)
    assert table_bf16.weight.dtype == torch.float8_e4m3fn
    assert table_bf16.weight.device.type == "cpu"
    assert table_bf16.weight_scale is not None and table_bf16.weight_scale.dtype == torch.float32

    out_fp8 = table_bf16(ids)
    expected_fp8 = (table_bf16.weight[ids].to(torch.float32) * scale).to(torch.bfloat16)
    assert torch.equal(out_fp8, expected_fp8)

    if torch.cuda.is_available():
        # Moving module to CUDA must keep the offloaded table on CPU RAM and preserve FP8 dtype!
        table_bf16.to(device="cuda", dtype=torch.bfloat16)
        assert table_bf16.weight.device.type == "cpu"
        assert table_bf16.weight.dtype == torch.float8_e4m3fn
        out_gpu = table_bf16(ids.cuda())
        assert out_gpu.device.type == "cuda"
        assert out_gpu.dtype == torch.bfloat16
        assert torch.equal(out_gpu.cpu(), expected_fp8)


def test_qwen4_state_dict_adapter_nvfp4_experts_and_fp8_ple(tmp_path):
    cfg = _tiny_qwen4_config(ple_cpu_offload=True, ple_freeze=True)
    backend = BackendConfig(
        attn="sdpa",
        linear="torch",
        rms_norm="torch_fp32",
        experts="torch_mm",
        dispatcher="torch",
        rope_fusion=False,
        enable_hf_state_dict_adapter=True,
    )
    model = Qwen3_8_FlashNextForConditionalGeneration(cfg, backend=backend)
    model.model.language_model.init_weights(torch.device("cpu"))
    model.to(dtype=torch.bfloat16)
    adapter = model.state_dict_adapter
    assert isinstance(adapter, Qwen3_8_FlashNextStateDictAdapter)
    adapter.set_expert_storage_format("nvfp4")

    # Build a synthetic ModelOpt NVFP4 expert HF state dict for layer 0
    torch.manual_seed(0)
    hf_sd = {}
    expected_gu = []
    expected_dn = []
    for e in range(cfg.text_config.num_experts):
        w_gate = torch.randn(32, 64, dtype=torch.bfloat16)
        w_up = torch.randn(32, 64, dtype=torch.bfloat16)
        w_down = torch.randn(64, 32, dtype=torch.bfloat16)
        for proj_name, w in (("gate_proj", w_gate), ("up_proj", w_up), ("down_proj", w_down)):
            p, s, s2 = quantize_nvfp4_modelopt(w)
            prefix = f"model.language_model.layers.0.mlp.experts.{e}.{proj_name}"
            hf_sd[f"{prefix}.weight"] = p
            hf_sd[f"{prefix}.weight_scale"] = s
            hf_sd[f"{prefix}.weight_scale_2"] = s2
            hf_sd[f"{prefix}.input_scale"] = torch.tensor(1.0, dtype=torch.float32)
        expected_gu.append(torch.cat([w_gate, w_up], dim=0))
        expected_dn.append(w_down)

    native_sd = adapter.from_hf(hf_sd)
    assert "model.language_model.layers.0.mlp.experts.gate_and_up_projs_nvfp4" in native_sd
    assert "model.language_model.layers.0.mlp.experts.gate_and_up_projs_scales" in native_sd
    assert "model.language_model.layers.0.mlp.experts.gate_and_up_projs_global" in native_sd
    assert "model.language_model.layers.0.mlp.experts.down_projs_nvfp4" in native_sd
    # Verify decoded values match original weights within NVFP4 quantization tolerance
    deq_gu = dequantize_nvfp4(
        native_sd["model.language_model.layers.0.mlp.experts.gate_and_up_projs_nvfp4"],
        native_sd["model.language_model.layers.0.mlp.experts.gate_and_up_projs_scales"],
        native_sd["model.language_model.layers.0.mlp.experts.gate_and_up_projs_global"],
        torch.bfloat16,
    )
    ref_gu = torch.stack(expected_gu, dim=0)
    assert (deq_gu.float() - ref_gu.float()).norm() / ref_gu.float().norm() < 0.12

    # Round-trip back via to_hf
    re_hf = adapter.to_hf(native_sd)
    assert "model.language_model.layers.0.mlp.experts.0.gate_proj.weight" in re_hf
    assert "model.language_model.layers.0.mlp.experts.0.up_proj.weight_scale" in re_hf
    assert "model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale_2" in re_hf

    # Verify FP8 PLE auto-detection from safetensors directory
    ple_prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    table = model.model.language_model.layers["1"].ple.ple_embedding.ngram_embedding
    rows_per_shard = table.num_embeddings // cfg.text_config.split_ngram_parts
    tensors = {
        f"{ple_prefix}.shard_0.weight": torch.zeros((rows_per_shard, table.embedding_dim), dtype=torch.float8_e4m3fn),
        f"{ple_prefix}.weight_scale": torch.tensor([0.25], dtype=torch.float32),
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    with open(tmp_path / "model.safetensors.index.json", "w") as f:
        json.dump({"weight_map": {k: "model.safetensors" for k in tensors}}, f)

    adapter_fp8 = Qwen3_8_FlashNextStateDictAdapter(
        cfg.text_config,
        model.moe_config,
        backend,
        table,
        dtype=torch.bfloat16,
        pretrained_model_name_or_path=str(tmp_path),
    )
    assert table.weight.dtype == torch.float8_e4m3fn
    assert table.weight_scale is not None
    assert adapter_fp8._table_scale_key in adapter_fp8.get_hf_state_dict_keys(
        {adapter_fp8._table_scale_key: table.weight_scale}
    )


def test_qwen4_tiny_qfura_nvfp4_end_to_end_training_step():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _tiny_qwen4_config(ple_cpu_offload=True, ple_freeze=True)
    backend = BackendConfig(
        attn="flex" if torch.cuda.is_available() else "sdpa",
        linear="torch",
        rms_norm="torch_fp32",
        experts="torch_mm",
        dispatcher="torch",
        rope_fusion=False,
        enable_hf_state_dict_adapter=True,
    )
    model = Qwen3_8_FlashNextForConditionalGeneration(cfg, backend=backend)
    model.model.language_model.init_weights(torch.device("cpu"))
    model.to(dtype=torch.bfloat16)
    peft_cfg = QFuRAConfig(
        target_modules=[
            "*.self_attn.q_proj",
            "*.self_attn.k_proj",
            "*.self_attn.v_proj",
            "*.self_attn.o_proj",
            "*.linear_attn.in_proj_qkv",
            "*.linear_attn.in_proj_z",
            "*.linear_attn.out_proj",
            "*.mlp.shared_experts.*",
            "*.mlp.experts",
        ],
        quant_format="nvfp4",
        nvfp4_compute_mode="auto",
        expert_weight_format="nvfp4",
        expert_block_size=16,
        fura_dtype=torch.bfloat16,
    )

    model = apply_model_infrastructure(
        model,
        is_meta_device=False,
        device=device,
        peft_config=peft_cfg,
        load_base_model=False,
    )
    # Verify PLE table remained on CPU RAM and frozen!
    ple_table = model.model.language_model.layers["1"].ple.ple_embedding.ngram_embedding
    assert ple_table.weight.device.type == "cpu"
    assert not ple_table.weight.requires_grad

    # Verify QFuRA modules were installed and PEFT checkpoint validation passes
    assert any(isinstance(m, LinearQFuRA) for m in model.modules())
    assert any(isinstance(m, GroupedExpertsQFuRANVFP4) for m in model.modules())
    validate_peft_trainable_modules(model)

    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) > 0
    optimizer = torch.optim.AdamW(trainable, lr=5e-3)

    input_ids = torch.randint(0, cfg.text_config.vocab_size, (2, 16), device=device)
    labels = input_ids.clone()
    losses = []
    for _ in range(4):
        optimizer.zero_grad()
        out = model(input_ids=input_ids)
        logits = out.logits[:, :-1, :].float()
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1))
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    assert all(torch.isfinite(torch.tensor(v)) for v in losses)
    assert losses[-1] < losses[0], f"Expected training loss to decrease, got {losses}"


def test_qwen4_qfura_peft_state_dict_mixed_device_round_trip(tmp_path):
    """Verify PEFT ModelState save/restore works with mixed CPU PLE + GPU QFuRA and mixed-precision validation."""
    from nemo_automodel.components.checkpoint.checkpointing import to_empty_parameters_only
    from nemo_automodel.components.checkpoint.stateful_wrappers import ModelState
    from nemo_automodel.components.moe.quantized_experts import validate_nvfp4_checkpoint_config

    # 1. Verify ModelOpt MIXED_PRECISION validation (NVFP4 experts + FP8 PLE)
    hf_quant = {
        "producer": {"name": "modelopt", "version": "0.48.0"},
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.language_model.layers.0.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": {"quant_algo": "FP8"},
            },
        },
    }
    with open(tmp_path / "hf_quant_config.json", "w") as f:
        json.dump(hf_quant, f)
    validate_nvfp4_checkpoint_config(str(tmp_path))

    # 2. Verify to_empty_parameters_only honors cpu_offload=True when materializing meta models
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _tiny_qwen4_config(ple_cpu_offload=True, ple_freeze=True)
    backend = BackendConfig(
        attn="flex" if torch.cuda.is_available() else "sdpa",
        linear="torch",
        rms_norm="torch_fp32",
        experts="torch_mm",
        dispatcher="torch",
        rope_fusion=False,
        enable_hf_state_dict_adapter=True,
    )
    with torch.device("meta"):
        meta_model = Qwen3_8_FlashNextForConditionalGeneration(cfg, backend=backend)
    to_empty_parameters_only(meta_model, device=device)
    meta_ple = meta_model.model.language_model.layers["1"].ple.ple_embedding.ngram_embedding
    assert meta_ple.weight.device.type == "cpu"
    assert meta_model.model.language_model.embed_tokens.weight.device.type == device.type

    # 3. Verify ModelState PEFT save -> corrupt -> restore round-trip produces identical logits
    torch.manual_seed(11)
    model = Qwen3_8_FlashNextForConditionalGeneration(cfg, backend=backend)
    model.model.language_model.init_weights(torch.device("cpu"))
    model.to(dtype=torch.bfloat16)
    peft_cfg = QFuRAConfig(
        target_modules=["*.self_attn.q_proj", "*.self_attn.o_proj", "*.mlp.experts"],
        quant_format="nvfp4",
        expert_weight_format="nvfp4",
        expert_block_size=16,
        fura_dtype=torch.bfloat16,
    )
    model = apply_model_infrastructure(
        model,
        is_meta_device=False,
        device=device,
        peft_config=peft_cfg,
        load_base_model=False,
    )
    ms = ModelState(model, is_peft=True, is_init_step=False)
    saved_sd = {k: v.detach().cpu().clone() for k, v in ms.state_dict().items()}
    assert len(saved_sd) > 0
    assert all("fura_" in k for k in saved_sd)

    input_ids = torch.randint(0, cfg.text_config.vocab_size, (1, 16), device=device)
    with torch.no_grad():
        logits_before = model(input_ids=input_ids).logits.clone()

    # Corrupt all trainable QFuRA parameters
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(1.0)
    with torch.no_grad():
        logits_corrupted = model(input_ids=input_ids).logits
    assert not torch.equal(logits_before, logits_corrupted)

    # Restore via ModelState.load_state_dict (must handle mixed CPU PLE + GPU QFuRA cleanly)
    ms.load_state_dict(saved_sd, strict=False, broadcast_from_rank0=False)
    with torch.no_grad():
        logits_after = model(input_ids=input_ids).logits
    assert torch.equal(logits_before, logits_after)

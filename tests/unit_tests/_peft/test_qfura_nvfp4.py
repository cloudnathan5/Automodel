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

"""Unit tests for NVFP4-native QFuRA linear and MoE expert modules."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from nemo_automodel.components._peft.fura import (
    LinearQFuRA,
    QFuRAConfig,
    apply_qfura_to_model,
    closest_factor_pair,
    fast_block_svd,
    init_qfura_adapters,
    merge_qfura_to_linear,
    normalize_qfura_cores_,
)
from nemo_automodel.components._peft.fura_experts_nvfp4 import GroupedExpertsQFuRANVFP4
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.experts import GroupedExperts
from nemo_automodel.components.quantization.nvfp4 import can_use_nvfp4_scaled_mm, quantize_nvfp4


def test_closest_factor_pair_alignment():
    assert closest_factor_pair(2048) == (32, 64)
    assert closest_factor_pair(512) == (16, 32)
    assert closest_factor_pair(2048, max_block_size=32, align_to=16) == (64, 32)
    assert closest_factor_pair(4096, max_block_size=64, align_to=16) == (64, 64)
    n, b = closest_factor_pair(1024, align_to=16)
    assert n * b == 1024 and b % 16 == 0


@pytest.mark.parametrize("shape", [(4, 128, 16), (3, 64, 32), (2, 16, 64), (2, 32, 32)])
def test_fast_block_svd_matches_linalg_svd_and_is_deterministic(shape):
    torch.manual_seed(0)
    blocks = torch.randn(shape, dtype=torch.float32)
    # Also make block 0 rank-deficient to exercise the ill-conditioned fallback path.
    blocks[0, :, -1] = blocks[0, :, 0]

    u, s, vh = fast_block_svd(blocks)
    u2, s2, vh2 = fast_block_svd(blocks)
    assert torch.equal(u, u2)
    assert torch.equal(s, s2)
    assert torch.equal(vh, vh2)

    rec = (u * s.unsqueeze(1)) @ vh
    rel_err = (rec - blocks).norm() / blocks.norm()
    assert rel_err < 1e-5

    _, s_ref, _ = torch.linalg.svd(blocks, full_matrices=False)
    assert torch.allclose(s, s_ref, atol=1e-4, rtol=1e-4)

    # Orthonormality of U columns
    eye = torch.eye(u.shape[-1]).unsqueeze(0).expand(u.shape[0], -1, -1)
    assert torch.allclose(torch.bmm(u.transpose(-2, -1), u), eye, atol=1e-4)


def test_linear_qfura_unquantized_exact_parity_and_spectral_preconditioning():
    torch.manual_seed(42)
    lin = nn.Linear(128, 256, bias=True, dtype=torch.float32)
    qfura = LinearQFuRA(
        lin,
        decomp_mode="output_one_block",
        rank="full",
        train_position="small",
        s_merged_to="keep_trainable",
        quant_format="none",
    )
    assert qfura.fura_r is not None and qfura.fura_r.requires_grad
    assert qfura.fura_s is not None and qfura.fura_s.requires_grad
    assert qfura.fura_l is not None and not qfura.fura_l.requires_grad

    # Lossless weight reconstruction
    w_rec = qfura.materialize_dense_weight()
    assert torch.allclose(w_rec, lin.weight, atol=1e-4, rtol=1e-4)

    # Exact forward & input gradient parity
    x = torch.randn(2, 7, 128, requires_grad=True)
    y_ref = lin(x)
    y_fura = qfura(x)
    assert torch.allclose(y_fura, y_ref, atol=1e-4, rtol=1e-4)

    # Spectral preconditioning (FuRA Claim 2): updates to R and S keep each block's delta_W
    # strictly inside col(U_k) = col(L_k).
    loss = (y_fura**2).mean()
    loss.backward()
    assert qfura.fura_r.grad is not None and qfura.fura_r.grad.abs().max() > 0
    assert qfura.fura_s.grad is not None and qfura.fura_s.grad.abs().max() > 0
    assert qfura.fura_l.grad is None

    w_before = qfura.materialize_dense_weight().clone()
    with torch.no_grad():
        qfura.fura_r.sub_(0.1 * qfura.fura_r.grad)
        qfura.fura_s.sub_(0.1 * qfura.fura_s.grad)
    w_after = qfura.materialize_dense_weight()
    delta_w = w_after - w_before  # [256, 128]
    # Check each input block k: (I - U_k U_k^T) delta_W_k == 0
    l_blocks = qfura.fura_l.reshape(1, qfura.n, qfura.rank, qfura.a)[0]  # [n, r, a]
    dw_blocks = delta_w.reshape(qfura.a, qfura.n, qfura.b).permute(1, 0, 2)  # [n, a, b]
    for k in range(qfura.n):
        u_k = l_blocks[k].t()  # [a, r]
        proj = u_k @ (u_k.t() @ dw_blocks[k])
        orth_ratio = (dw_blocks[k] - proj).norm() / dw_blocks[k].norm().clamp_min(1e-12)
        assert orth_ratio < 1e-4


def test_linear_qfura_nvfp4_dequant_and_merge_cpu():
    torch.manual_seed(7)
    lin = nn.Linear(128, 256, bias=False, dtype=torch.bfloat16)
    qfura = LinearQFuRA(
        lin,
        quant_format="nvfp4",
        nvfp4_compute_mode="dequant",
        fura_dtype=torch.bfloat16,
    )
    assert qfura._use_nvfp4
    assert qfura.fura_l is None
    assert qfura.fura_l_nvfp4 is not None and qfura.fura_l_nvfp4.dtype == torch.uint8
    assert qfura.fura_l_scales is not None and qfura.fura_l_scales.dtype == torch.float8_e4m3fn

    x = torch.randn(3, 5, 128, dtype=torch.bfloat16, requires_grad=True)
    y_ref = lin(x)
    y_q = qfura(x)
    rel_err = (y_q.float() - y_ref.float()).norm() / y_ref.float().norm()
    assert rel_err < 0.12

    y_q.float().square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert qfura.fura_r.grad is not None and torch.isfinite(qfura.fura_r.grad).all()
    assert qfura.fura_s.grad is not None and torch.isfinite(qfura.fura_s.grad).all()

    # Merge back to standard nn.Linear and verify exact match with materialized weight
    wrapper = nn.Sequential(qfura)
    y_before_merge = wrapper(x.detach())
    assert merge_qfura_to_linear(wrapper) == 1
    assert isinstance(wrapper[0], nn.Linear)
    y_after_merge = wrapper(x.detach())
    assert torch.allclose(y_before_merge, y_after_merge, atol=2e-2, rtol=2e-2)


def test_linear_qfura_meta_deferred_init_and_normalize():
    torch.manual_seed(11)
    with torch.device("meta"):
        meta_lin = nn.Linear(128, 256, bias=False, dtype=torch.bfloat16)
        qfura = LinearQFuRA(meta_lin, quant_format="nvfp4", nvfp4_compute_mode="dequant")
    assert qfura.weight is not None and qfura.weight.is_meta
    assert not qfura._fura_initialized

    # Materialize + load dense base weight as Checkpointer does
    qfura = qfura.to_empty(device="cpu")
    src_w = torch.randn(256, 128, dtype=torch.bfloat16)
    qfura.weight.data.copy_(src_w)

    count = init_qfura_adapters(nn.Sequential(qfura))
    assert count == 1
    assert qfura._fura_initialized
    assert qfura.weight is None  # Dense base weight freed!

    x = torch.randn(4, 128, dtype=torch.bfloat16)
    out = qfura(x)
    ref = torch.nn.functional.linear(x, src_w)
    assert (out.float() - ref.float()).norm() / ref.float().norm() < 0.12

    assert normalize_qfura_cores_(qfura) == 1
    norms = torch.linalg.vector_norm(qfura.fura_r.float(), dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("backward_mode", ["dequantized", "quantized"])
def test_linear_qfura_nvfp4_cuda_blackwell_scaled_mm(backward_mode):
    device = torch.device("cuda")
    torch.manual_seed(123)
    lin = nn.Linear(256, 512, bias=False, device=device, dtype=torch.bfloat16)
    compute_mode = "fp4_tc" if can_use_nvfp4_scaled_mm(device, 256, 512) else "dequant"
    qfura = LinearQFuRA(
        lin,
        quant_format="nvfp4",
        nvfp4_compute_mode=compute_mode,
        nvfp4_backward_mode=backward_mode,
        nvfp4_stochastic_rounding=True,
        fura_dtype=torch.bfloat16,
    )
    x = torch.randn(4, 17, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    y = qfura(x)
    y_ref = lin(x.detach())
    rel_err = (y.float() - y_ref.float()).norm() / y_ref.float().norm()
    assert rel_err < 0.18

    loss = (y.float() ** 2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().max() > 0
    assert qfura.fura_r.grad is not None and torch.isfinite(qfura.fura_r.grad).all()
    assert qfura.fura_s.grad is not None and torch.isfinite(qfura.fura_s.grad).all()


@pytest.mark.parametrize("device_str", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_grouped_experts_qfura_nvfp4_forward_backward_and_meta_init(device_str):
    device = torch.device(device_str)
    torch.manual_seed(9)
    moe_cfg = MoEConfig(
        dim=64,
        inter_dim=64,
        moe_inter_dim=32,
        n_routed_experts=4,
        n_shared_experts=0,
        n_activated_experts=2,
        n_expert_groups=0,
        n_limited_groups=0,
        train_gate=True,
        gate_bias_update_factor=0.0,
        score_func="softmax",
        route_scale=1.0,
        aux_loss_coeff=0.0,
        norm_topk_prob=True,
        expert_bias=False,
        router_bias=False,
        expert_activation="swiglu",
        softmax_before_topk=True,
        dtype=torch.bfloat16,
    )
    from nemo_automodel.components.models.common import BackendConfig

    backend = BackendConfig(experts="torch_mm", dispatcher="torch")
    orig = GroupedExperts(moe_cfg, backend=backend).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        orig.gate_and_up_projs.normal_(0.0, 0.05)
        orig.down_projs.normal_(0.0, 0.05)

    qfura_exp = GroupedExpertsQFuRANVFP4(orig, block_size=16, fura_dtype=torch.bfloat16)
    assert qfura_exp._fura_initialized
    assert qfura_exp.fura_gate_and_up_r.requires_grad
    assert qfura_exp.fura_gate_and_up_s.requires_grad
    assert qfura_exp.fura_down_r.requires_grad
    assert qfura_exp.fura_down_s.requires_grad
    assert not qfura_exp.gate_and_up_projs_nvfp4.requires_grad

    x = torch.randn(10, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    token_mask = torch.ones(10, device=device, dtype=torch.bool)
    indices = torch.randint(0, 4, (10, 2), device=device)
    weights = torch.softmax(torch.randn(10, 2, device=device, dtype=torch.float32), dim=-1).requires_grad_(True)

    y_ref = orig(x.detach(), token_mask, weights.detach(), indices)
    y_q = qfura_exp(x, token_mask, weights, indices)
    rel_err = (y_q.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-6)
    assert rel_err < 0.25

    y_q.float().square().mean().backward()
    for p in (
        x,
        weights,
        qfura_exp.fura_gate_and_up_r,
        qfura_exp.fura_gate_and_up_s,
        qfura_exp.fura_down_r,
        qfura_exp.fura_down_s,
    ):
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # Verify deferred meta-device init from pre-packed NVFP4 checkpoint tensors!
    with torch.device("meta"):
        meta_orig = GroupedExperts(moe_cfg, backend=backend)
        meta_qfura = GroupedExpertsQFuRANVFP4(meta_orig, block_size=16, fura_dtype=torch.bfloat16)
    assert not meta_qfura._fura_initialized
    meta_qfura = meta_qfura.to_empty(device=device)
    # Populate packed NVFP4 weights as ModelOpt checkpoint load does
    gu_p, gu_s, gu_g = quantize_nvfp4(orig.gate_and_up_projs.detach().transpose(-2, -1).contiguous())
    dn_p, dn_s, dn_g = quantize_nvfp4(orig.down_projs.detach().transpose(-2, -1).contiguous())
    meta_qfura.gate_and_up_projs_nvfp4.data.copy_(gu_p)
    meta_qfura.gate_and_up_projs_scales.data.copy_(gu_s)
    meta_qfura.gate_and_up_projs_global.data.copy_(gu_g)
    meta_qfura.down_projs_nvfp4.data.copy_(dn_p)
    meta_qfura.down_projs_scales.data.copy_(dn_s)
    meta_qfura.down_projs_global.data.copy_(dn_g)

    meta_qfura.init_fura_from_weights()
    assert meta_qfura._fura_initialized
    y_meta = meta_qfura(x.detach(), token_mask, weights.detach(), indices)
    rel_err_meta = (y_meta.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-6)
    assert rel_err_meta < 0.30

    # Verify empty-token dummy gradient path does not crash
    empty_mask = torch.zeros(10, device=device, dtype=torch.bool)
    x_empty = torch.randn(10, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    y_empty = qfura_exp(x_empty, empty_mask, weights.detach().requires_grad_(True), indices)
    y_empty.float().sum().backward()
    assert x_empty.grad is not None


def test_apply_qfura_to_model_matches_targets():
    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(64, 64, bias=False)
            self.k_proj = nn.Linear(64, 32, bias=False)
            self.lm_head = nn.Linear(64, 100, bias=False)

    model = TinyBlock()
    cfg = QFuRAConfig(target_modules=["q_proj", "k_proj"], quant_format="nvfp4", nvfp4_compute_mode="dequant")
    matched = apply_qfura_to_model(model, cfg)
    assert matched == 2
    assert isinstance(model.q_proj, LinearQFuRA)
    assert isinstance(model.k_proj, LinearQFuRA)
    assert isinstance(model.lm_head, nn.Linear)
    assert not model.lm_head.weight.requires_grad

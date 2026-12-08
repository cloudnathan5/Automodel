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

"""NVFP4-native QFuRA implementations for routed MoE grouped experts."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import torch
import torch.distributed.nn.functional as dist_nn_f
import torch.nn as nn
from torch.distributed import ProcessGroup, ReduceOp
from torch.distributed.tensor import DTensor

from nemo_automodel.components._peft.fura import (
    _qr_decompose_blocks,
    closest_factor_pair,
    fast_block_svd,
    resolve_fura_s_merged_to,
)
from nemo_automodel.components._peft.lora_experts import _to_local
from nemo_automodel.components.moe.experts import (
    GroupedExperts,
    GroupedExpertsDeepEP,
    _apply_bias,
    _permute_tokens_for_grouped_mm,
)
from nemo_automodel.components.moe.quantized_experts import NVFP4ExpertStorageMixin
from nemo_automodel.components.quantization.nvfp4 import (
    NVFP4_BLOCK_SIZE,
    dequantize_nvfp4,
    quantize_nvfp4,
)
from nemo_automodel.shared.utils import dtype_from_str

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_GROUPED_MM_ALIGN = 16


if _HAS_TRITON:

    @triton.jit
    def _qfura_block_grouped_fwd_kernel(
        x_ptr,
        r_ptr,
        s_ptr,
        out_ptr,
        offs_ptr,
        stride_xt,
        stride_re,
        stride_rn,
        stride_rb,
        stride_rr,
        stride_se,
        stride_sn,
        stride_sr,
        stride_ot,
        B_DIM: tl.constexpr,
        R_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_R: tl.constexpr,
        HAS_S: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Fused per-expert block-diagonal forward ``Z[t, blk, :] = (X[t, blk, :] @ R[e, blk]) * S[e, blk]``."""
        e = tl.program_id(0)
        blk = tl.program_id(1)
        start = tl.load(offs_ptr + e - 1) if e > 0 else 0
        end = tl.load(offs_ptr + e)
        count = end - start
        if count <= 0:
            return

        offs_b = tl.arange(0, BLOCK_B)
        offs_r = tl.arange(0, BLOCK_R)
        mask_b = offs_b < B_DIM
        mask_r = offs_r < R_DIM

        r_tile = tl.load(
            r_ptr + e * stride_re + blk * stride_rn + offs_b[:, None] * stride_rb + offs_r[None, :] * stride_rr,
            mask=mask_b[:, None] & mask_r[None, :],
            other=0.0,
        )
        if HAS_S:
            s_vec = tl.load(
                s_ptr + e * stride_se + blk * stride_sn + offs_r * stride_sr,
                mask=mask_r,
                other=0.0,
            ).to(tl.float32)

        x_col_base = blk * B_DIM
        o_col_base = blk * R_DIM
        out_dtype = out_ptr.dtype.element_ty

        for m0 in range(0, count, BLOCK_M):
            offs_m = start + m0 + tl.arange(0, BLOCK_M)
            mask_m = offs_m < end
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * stride_xt + (x_col_base + offs_b[None, :]),
                mask=mask_m[:, None] & mask_b[None, :],
                other=0.0,
            )
            acc = tl.dot(x_tile, r_tile, out_dtype=tl.float32, input_precision=INPUT_PRECISION)
            if HAS_S:
                acc = acc * s_vec[None, :]
            tl.store(
                out_ptr + offs_m[:, None] * stride_ot + (o_col_base + offs_r[None, :]),
                acc.to(out_dtype),
                mask=mask_m[:, None] & mask_r[None, :],
            )

    @triton.jit
    def _qfura_block_grouped_bwd_dx_kernel(
        dz_ptr,
        r_ptr,
        s_ptr,
        dx_ptr,
        offs_ptr,
        stride_dzt,
        stride_re,
        stride_rn,
        stride_rb,
        stride_rr,
        stride_se,
        stride_sn,
        stride_sr,
        stride_dxt,
        B_DIM: tl.constexpr,
        R_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_R: tl.constexpr,
        HAS_S: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Fused per-expert block-diagonal backward ``dX[t, blk, :] = (dZ[t, blk, :] * S[e, blk]) @ R[e, blk]^T``."""
        e = tl.program_id(0)
        blk = tl.program_id(1)
        start = tl.load(offs_ptr + e - 1) if e > 0 else 0
        end = tl.load(offs_ptr + e)
        count = end - start
        if count <= 0:
            return

        offs_b = tl.arange(0, BLOCK_B)
        offs_r = tl.arange(0, BLOCK_R)
        mask_b = offs_b < B_DIM
        mask_r = offs_r < R_DIM

        r_tile = tl.load(
            r_ptr + e * stride_re + blk * stride_rn + offs_b[:, None] * stride_rb + offs_r[None, :] * stride_rr,
            mask=mask_b[:, None] & mask_r[None, :],
            other=0.0,
        )
        dz_dtype = dz_ptr.dtype.element_ty
        if HAS_S:
            s_vec = tl.load(
                s_ptr + e * stride_se + blk * stride_sn + offs_r * stride_sr,
                mask=mask_r,
                other=0.0,
            ).to(tl.float32)
            rs_t = tl.trans((r_tile.to(tl.float32) * s_vec[None, :]).to(dz_dtype))
        else:
            rs_t = tl.trans(r_tile.to(dz_dtype))

        dz_col_base = blk * R_DIM
        dx_col_base = blk * B_DIM
        dx_dtype = dx_ptr.dtype.element_ty

        for m0 in range(0, count, BLOCK_M):
            offs_m = start + m0 + tl.arange(0, BLOCK_M)
            mask_m = offs_m < end
            dz_tile = tl.load(
                dz_ptr + offs_m[:, None] * stride_dzt + (dz_col_base + offs_r[None, :]),
                mask=mask_m[:, None] & mask_r[None, :],
                other=0.0,
            )
            acc = tl.dot(dz_tile, rs_t, out_dtype=tl.float32, input_precision=INPUT_PRECISION)
            tl.store(
                dx_ptr + offs_m[:, None] * stride_dxt + (dx_col_base + offs_b[None, :]),
                acc.to(dx_dtype),
                mask=mask_m[:, None] & mask_b[None, :],
            )

    @triton.jit
    def _qfura_block_grouped_bwd_drs_kernel(
        x_ptr,
        dz_ptr,
        r_ptr,
        s_ptr,
        dr_ptr,
        ds_ptr,
        offs_ptr,
        stride_xt,
        stride_dzt,
        stride_re,
        stride_rn,
        stride_rb,
        stride_rr,
        stride_se,
        stride_sn,
        stride_sr,
        B_DIM: tl.constexpr,
        R_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_R: tl.constexpr,
        HAS_S: tl.constexpr,
        NEED_DR: tl.constexpr,
        NEED_DS: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Fused zero-atomic per-expert block-diagonal weight gradients ``dR`` and ``dS`` in FP32."""
        e = tl.program_id(0)
        blk = tl.program_id(1)
        start = tl.load(offs_ptr + e - 1) if e > 0 else 0
        end = tl.load(offs_ptr + e)
        count = end - start

        offs_b = tl.arange(0, BLOCK_B)
        offs_r = tl.arange(0, BLOCK_R)
        mask_b = offs_b < B_DIM
        mask_r = offs_r < R_DIM

        acc = tl.zeros((BLOCK_B, BLOCK_R), dtype=tl.float32)
        x_col_base = blk * B_DIM
        dz_col_base = blk * R_DIM

        for m0 in range(0, count, BLOCK_M):
            offs_m = start + m0 + tl.arange(0, BLOCK_M)
            mask_m = offs_m < end
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * stride_xt + (x_col_base + offs_b[None, :]),
                mask=mask_m[:, None] & mask_b[None, :],
                other=0.0,
            )
            dz_tile = tl.load(
                dz_ptr + offs_m[:, None] * stride_dzt + (dz_col_base + offs_r[None, :]),
                mask=mask_m[:, None] & mask_r[None, :],
                other=0.0,
            )
            acc += tl.dot(tl.trans(x_tile), dz_tile, out_dtype=tl.float32, input_precision=INPUT_PRECISION)

        if HAS_S:
            if NEED_DR:
                s_vec = tl.load(
                    s_ptr + e * stride_se + blk * stride_sn + offs_r * stride_sr,
                    mask=mask_r,
                    other=0.0,
                ).to(tl.float32)
                dr_val = acc * s_vec[None, :]
                tl.store(
                    dr_ptr
                    + e * stride_re
                    + blk * stride_rn
                    + offs_b[:, None] * stride_rb
                    + offs_r[None, :] * stride_rr,
                    dr_val.to(dr_ptr.dtype.element_ty),
                    mask=mask_b[:, None] & mask_r[None, :],
                )
            if NEED_DS:
                r_tile = tl.load(
                    r_ptr + e * stride_re + blk * stride_rn + offs_b[:, None] * stride_rb + offs_r[None, :] * stride_rr,
                    mask=mask_b[:, None] & mask_r[None, :],
                    other=0.0,
                ).to(tl.float32)
                ds_val = tl.sum(acc * r_tile, axis=0)
                tl.store(
                    ds_ptr + e * stride_se + blk * stride_sn + offs_r * stride_sr,
                    ds_val.to(ds_ptr.dtype.element_ty),
                    mask=mask_r,
                )
        else:
            if NEED_DR:
                tl.store(
                    dr_ptr
                    + e * stride_re
                    + blk * stride_rn
                    + offs_b[:, None] * stride_rb
                    + offs_r[None, :] * stride_rr,
                    acc.to(dr_ptr.dtype.element_ty),
                    mask=mask_b[:, None] & mask_r[None, :],
                )


class _FusedBlockGroupedMM(torch.autograd.Function):
    """Fused Triton autograd function for ``z = (x R) * S`` across all experts and input blocks.

    Eliminates the Python loop over ``n_blocks`` calls to ``torch._grouped_mm`` (and its host-side
    ``offs`` syncs and per-expert GEMM launch overhead on SM120) as well as the ``[E, n, b, r]``
    ``rs`` intermediate materialization and transposes in both forward and backward.
    """

    @staticmethod
    def forward(
        ctx,
        permuted_x: torch.Tensor,
        r_local: torch.Tensor,
        s_local: torch.Tensor | None,
        offs: torch.Tensor,
    ) -> torch.Tensor:
        x = permuted_x.contiguous()
        r = r_local.to(x.dtype).contiguous()
        has_s = s_local is not None
        s = s_local.to(x.dtype).contiguous() if has_s else x.new_empty(0)
        offs_i32 = offs.contiguous().to(torch.int32)

        e_local, n_blocks, b_dim, r_dim = r.shape
        num_tokens = x.shape[0]
        out = torch.empty((num_tokens, n_blocks * r_dim), dtype=x.dtype, device=x.device)
        if num_tokens > 0 and e_local > 0:
            block_b = max(16, triton.next_power_of_2(b_dim))
            block_r = max(16, triton.next_power_of_2(r_dim))
            block_m = 64
            input_precision = "ieee" if x.dtype == torch.float32 else "tf32"
            _qfura_block_grouped_fwd_kernel[(e_local, n_blocks)](
                x,
                r,
                s,
                out,
                offs_i32,
                x.stride(0),
                r.stride(0),
                r.stride(1),
                r.stride(2),
                r.stride(3),
                s.stride(0) if has_s else 0,
                s.stride(1) if has_s else 0,
                s.stride(2) if has_s else 0,
                out.stride(0),
                B_DIM=b_dim,
                R_DIM=r_dim,
                BLOCK_M=block_m,
                BLOCK_B=block_b,
                BLOCK_R=block_r,
                HAS_S=has_s,
                INPUT_PRECISION=input_precision,
                num_warps=4,
                num_stages=2,
            )

        ctx.save_for_backward(x, r, s, offs_i32)
        ctx.has_s = has_s
        ctx.r_orig_dtype = r_local.dtype
        ctx.s_orig_dtype = s_local.dtype if has_s else None
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, r, s, offs_i32 = ctx.saved_tensors
        dz = grad_out.contiguous()
        has_s = ctx.has_s
        e_local, n_blocks, b_dim, r_dim = r.shape
        num_tokens = x.shape[0]

        need_dx = ctx.needs_input_grad[0]
        need_dr = ctx.needs_input_grad[1]
        need_ds = has_s and ctx.needs_input_grad[2]

        if num_tokens == 0 or e_local == 0:
            dx = torch.zeros_like(x) if need_dx else None
            dr = (
                torch.zeros((e_local, n_blocks, b_dim, r_dim), dtype=ctx.r_orig_dtype, device=x.device)
                if need_dr
                else None
            )
            ds = torch.zeros((e_local, n_blocks, r_dim), dtype=ctx.s_orig_dtype, device=x.device) if need_ds else None
            return dx, dr, ds, None

        block_b = max(16, triton.next_power_of_2(b_dim))
        block_r = max(16, triton.next_power_of_2(r_dim))
        block_m = 64
        input_precision = "ieee" if x.dtype == torch.float32 else "tf32"

        dx = None
        if need_dx:
            dx = torch.empty_like(x)
            _qfura_block_grouped_bwd_dx_kernel[(e_local, n_blocks)](
                dz,
                r,
                s,
                dx,
                offs_i32,
                dz.stride(0),
                r.stride(0),
                r.stride(1),
                r.stride(2),
                r.stride(3),
                s.stride(0) if has_s else 0,
                s.stride(1) if has_s else 0,
                s.stride(2) if has_s else 0,
                dx.stride(0),
                B_DIM=b_dim,
                R_DIM=r_dim,
                BLOCK_M=block_m,
                BLOCK_B=block_b,
                BLOCK_R=block_r,
                HAS_S=has_s,
                INPUT_PRECISION=input_precision,
                num_warps=4,
                num_stages=2,
            )

        dr = (
            torch.empty((e_local, n_blocks, b_dim, r_dim), dtype=ctx.r_orig_dtype, device=x.device) if need_dr else None
        )
        ds = torch.empty((e_local, n_blocks, r_dim), dtype=ctx.s_orig_dtype, device=x.device) if need_ds else None
        if need_dr or need_ds:
            dr_buf = dr if dr is not None else r
            ds_buf = ds if ds is not None else s
            _qfura_block_grouped_bwd_drs_kernel[(e_local, n_blocks)](
                x,
                dz,
                r,
                s,
                dr_buf,
                ds_buf,
                offs_i32,
                x.stride(0),
                dz.stride(0),
                r.stride(0),
                r.stride(1),
                r.stride(2),
                r.stride(3),
                s.stride(0) if has_s else 0,
                s.stride(1) if has_s else 0,
                s.stride(2) if has_s else 0,
                B_DIM=b_dim,
                R_DIM=r_dim,
                BLOCK_M=block_m,
                BLOCK_B=block_b,
                BLOCK_R=block_r,
                HAS_S=has_s,
                NEED_DR=need_dr,
                NEED_DS=need_ds,
                INPUT_PRECISION=input_precision,
                num_warps=4,
                num_stages=2,
            )
        return dx, dr, ds, None


def _block_grouped_mm_cpu(
    permuted_x: torch.Tensor,
    rs_blocks: torch.Tensor,
    tokens_per_expert: torch.Tensor,
) -> torch.Tensor:
    """CPU reference block-grouped projection ``(T, n, b) x (E, n, b, r) -> (T, n * r)``."""
    n_blocks, b_dim, r_dim = rs_blocks.shape[1], rs_blocks.shape[2], rs_blocks.shape[3]
    x_blocks = permuted_x.reshape(permuted_x.shape[0], n_blocks, b_dim)
    out = permuted_x.new_empty((permuted_x.shape[0], n_blocks, r_dim))
    offset = 0
    for expert_idx, count in enumerate(tokens_per_expert.tolist()):
        if count == 0:
            continue
        x_e = x_blocks[offset : offset + count]  # [count, n, b]
        rs_e = rs_blocks[expert_idx]  # [n, b, r]
        # [n, count, b] @ [n, b, r] -> [n, count, r] -> [count, n, r]
        out[offset : offset + count] = torch.bmm(x_e.transpose(0, 1), rs_e).transpose(0, 1)
        offset += count
    return out.reshape(permuted_x.shape[0], n_blocks * r_dim)


def _block_grouped_mm(
    permuted_x: torch.Tensor,
    r_param: torch.Tensor,
    s_param: torch.Tensor | None,
    offs: torch.Tensor,
    tokens_per_expert: torch.Tensor,
) -> torch.Tensor:
    """Compute per-expert block-diagonal input projection ``z = (x R) * S`` without gathering ``R``.

    Args:
        permuted_x: Routed tokens ``[T, n * b]`` grouped contiguously by local expert.
        r_param: Trainable right core ``[E_local, n, b, r]``.
        s_param: Optional trainable singular values ``[E_local, n, r]``.
        offs: Int32 cumulative token counts ``[E_local]`` on device.
        tokens_per_expert: Per-expert token counts ``[E_local]``.

    Returns:
        Projected activations ``[T, n * r]`` in ``permuted_x.dtype``.
    """
    r_raw = _to_local(r_param)
    s_raw = _to_local(s_param) if s_param is not None else None
    if _HAS_TRITON and permuted_x.is_cuda and r_raw.shape[2] <= 128 and r_raw.shape[3] <= 128:
        return _FusedBlockGroupedMM.apply(permuted_x, r_raw, s_raw, offs)

    x_dtype = permuted_x.dtype
    r_local = r_raw.to(x_dtype)
    if s_raw is not None:
        s_local = s_raw.to(x_dtype)
        # By linearity, x_k @ (R_k * diag(S_k)) == (x_k @ R_k) * S_k in both forward and backward.
        rs = r_local * s_local.unsqueeze(-2)
    else:
        rs = r_local

    if not permuted_x.is_cuda:
        return _block_grouped_mm_cpu(permuted_x, rs, tokens_per_expert)

    n_blocks, b_dim, r_dim = rs.shape[1], rs.shape[2], rs.shape[3]
    x_blocks = permuted_x.reshape(permuted_x.shape[0], n_blocks, b_dim).transpose(0, 1).contiguous()  # [n, T, b]
    rs_t = rs.transpose(0, 1).contiguous()  # [n, E_local, b, r]

    pad_b = (-b_dim) % _GROUPED_MM_ALIGN
    pad_r = (-r_dim) % _GROUPED_MM_ALIGN
    if pad_b:
        x_blocks = torch.nn.functional.pad(x_blocks, (0, pad_b))
        rs_t = torch.nn.functional.pad(rs_t, (0, 0, 0, pad_b))
    if pad_r:
        rs_t = torch.nn.functional.pad(rs_t, (0, pad_r))

    out_blocks = []
    for block_idx in range(n_blocks):
        blk = torch._grouped_mm(x_blocks[block_idx], rs_t[block_idx], offs=offs)
        if pad_r:
            blk = blk[:, :r_dim]
        out_blocks.append(blk)
    return torch.cat(out_blocks, dim=-1)


class _QFuRAExpertMixin(NVFP4ExpertStorageMixin):
    """Shared NVFP4-native QFuRA storage, block-SVD init, and forward helpers for MoE experts.

    Under ``output_one_block`` (``m = 1``), each expert projection ``W [out_dim, in_dim]`` is
    factorized along ``in_dim = n * b`` into blocks ``W_k = U_k diag(S_k) V_k^T``:
      - Frozen large core ``L = [U_0 | ... | U_{n-1}]`` has exact shape ``[E_local, out_dim, n * r]``.
        When ``rank == "full"`` and ``b <= out_dim``, ``n * r == in_dim``, so ``L`` uses the exact
        same packed NVFP4 parameter names and shapes as ``NVFP4ExpertStorageMixin``. ModelOpt NVFP4
        checkpoints therefore load straight into packed storage with zero BF16 full-model allocation,
        and ``init_fura_from_weights()`` decomposes experts in small chunks (default 32 experts at a
        time) and re-quantizes the orthonormal ``L`` basis in place.
      - Trainable compact core ``R`` has shape ``[E_local, n, b, r]`` and singular values ``S`` have
        shape ``[E_local, n, r]``.
    """

    _QFURA_CHUNK_EXPERTS: int = 32

    def _init_qfura_expert_params(
        self,
        *,
        block_size: int | None = 32,
        rank: int | Literal["full"] = "full",
        s_merged_to: str = "keep_trainable",
        convert_mode: Literal["svd", "qr"] = "svd",
        fura_dtype: torch.dtype | str | None = None,
        train_bias: bool = False,
        defer_init: bool | None = None,
    ) -> None:
        """Create QFuRA adapter parameters and initialize NVFP4 storage (or deferred placeholders)."""
        if convert_mode not in ("svd", "qr"):
            raise ValueError(f"convert_mode must be 'svd' or 'qr', got {convert_mode!r}")
        self.convert_mode = convert_mode
        self.train_bias = bool(train_bias)
        self.s_merged_to = None if convert_mode == "qr" else resolve_fura_s_merged_to("small", s_merged_to, 2, 1)
        self.has_s = self.s_merged_to in ("keep_trainable", "keep_frozen")
        self.train_s = self.s_merged_to == "keep_trainable"

        cfg = self.config
        up_out = cfg.moe_inter_dim * 2 if self.is_gated else cfg.moe_inter_dim
        gu_in, gu_out = cfg.expert_dim, up_out
        dn_in, dn_out = cfg.moe_inter_dim, cfg.expert_dim

        self.gu_n, self.gu_b = closest_factor_pair(gu_in, max_block_size=block_size, align_to=NVFP4_BLOCK_SIZE)
        self.dn_n, self.dn_b = closest_factor_pair(dn_in, max_block_size=block_size, align_to=NVFP4_BLOCK_SIZE)

        gu_max_r = min(gu_out, self.gu_b)
        dn_max_r = min(dn_out, self.dn_b)
        if rank == "full":
            self.gu_rank = gu_max_r
            self.dn_rank = dn_max_r
        elif isinstance(rank, int) and rank > 0:
            self.gu_rank = min(rank, gu_max_r)
            self.dn_rank = min(rank, dn_max_r)
        else:
            raise ValueError(f"rank must be 'full' or a positive integer, got {rank!r}")

        if self.gu_n * self.gu_rank != gu_in or self.dn_n * self.dn_rank != dn_in:
            raise ValueError(
                "NVFP4-native MoE QFuRA requires full-rank lossless factorization (n * rank == in_dim) "
                f"so the frozen NVFP4 L core matches checkpoint layout; got gate_and_up n*r={self.gu_n * self.gu_rank} "
                f"vs {gu_in}, down n*r={self.dn_n * self.dn_rank} vs {dn_in}."
            )

        base_param = self.gate_and_up_projs
        is_meta = _to_local(base_param).is_meta
        n_experts_local = _to_local(base_param).shape[0]
        device = base_param.device
        if isinstance(fura_dtype, str):
            fura_dtype = dtype_from_str(fura_dtype)
        self.fura_dtype = fura_dtype or base_param.dtype

        def _make_param(shape: tuple[int, ...], *, requires_grad: bool) -> nn.Parameter:
            tensor = torch.empty(shape, device=device, dtype=self.fura_dtype)
            if isinstance(base_param, DTensor):
                tensor = DTensor.from_local(tensor, base_param.device_mesh, base_param.placements)
            return nn.Parameter(tensor, requires_grad=requires_grad)

        self.fura_gate_and_up_r = _make_param((n_experts_local, self.gu_n, self.gu_b, self.gu_rank), requires_grad=True)
        self.fura_down_r = _make_param((n_experts_local, self.dn_n, self.dn_b, self.dn_rank), requires_grad=True)
        if self.has_s:
            self.fura_gate_and_up_s: nn.Parameter | None = _make_param(
                (n_experts_local, self.gu_n, self.gu_rank), requires_grad=self.train_s
            )
            self.fura_down_s: nn.Parameter | None = _make_param(
                (n_experts_local, self.dn_n, self.dn_rank), requires_grad=self.train_s
            )
        else:
            self.register_parameter("fura_gate_and_up_s", None)
            self.register_parameter("fura_down_s", None)

        if self.expert_bias:
            if self.gate_up_proj_bias is not None:
                self.gate_up_proj_bias.requires_grad_(self.train_bias)
            if self.down_proj_bias is not None:
                self.down_proj_bias.requires_grad_(self.train_bias)

        self._fura_initialized = False
        should_defer = is_meta if defer_init is None else bool(defer_init)
        if should_defer:
            # Replace floating-point base params with packed NVFP4 placeholders for direct checkpoint load.
            if is_meta:
                self._init_nvfp4_storage()
            else:
                self._validate_nvfp4_config()
                for base_name in self._NVFP4_BASE_NAMES:
                    orig = getattr(self, base_name)
                    local_orig = _to_local(orig)
                    n_exp, in_dim, out_dim = local_orig.shape
                    if in_dim % NVFP4_BLOCK_SIZE != 0:
                        raise ValueError(
                            f"{base_name}: contracting dim {in_dim} must be divisible by {NVFP4_BLOCK_SIZE}."
                        )
                    packed = torch.empty((n_exp, out_dim, in_dim // 2), dtype=torch.uint8, device=local_orig.device)
                    scales = torch.empty(
                        (n_exp, out_dim, in_dim // NVFP4_BLOCK_SIZE),
                        dtype=torch.float8_e4m3fn,
                        device=local_orig.device,
                    )
                    global_s = torch.ones((n_exp, out_dim), dtype=torch.float32, device=local_orig.device)
                    delattr(self, base_name)
                    for suffix, tensor in (
                        ("_nvfp4", packed),
                        ("_scales", scales),
                        ("_global", global_s),
                    ):
                        if isinstance(orig, DTensor):
                            tensor = DTensor.from_local(tensor, orig.device_mesh, orig.placements)
                        setattr(self, f"{base_name}{suffix}", nn.Parameter(tensor, requires_grad=False))
        else:
            # Materialized BF16/FP32 weights: decompose directly into NVFP4 frozen L + trainable R/S.
            self._init_from_materialized_fp_weights()

    def qfura_trainable_param_names(self) -> set[str]:
        """Return local parameter names that should be trainable for this QFuRA MoE module."""
        names = {"fura_gate_and_up_r", "fura_down_r"}
        if self.train_s:
            names.update({"fura_gate_and_up_s", "fura_down_s"})
        if self.train_bias and self.expert_bias:
            names.update({"gate_up_proj_bias", "down_proj_bias"})
        return names

    @torch.no_grad()
    def _decompose_expert_chunk(
        self,
        w_chunk: torch.Tensor,
        n_blocks: int,
        b_dim: int,
        rank: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run block-SVD/QR on one expert chunk ``[chunk, out_dim, in_dim]``."""
        chunk, out_dim, _ = w_chunk.shape
        # [chunk, out_dim, n, b] -> [chunk * n, out_dim, b]
        blocks = (
            w_chunk.reshape(chunk, out_dim, n_blocks, b_dim)
            .permute(0, 2, 1, 3)
            .reshape(chunk * n_blocks, out_dim, b_dim)
        )
        if self.convert_mode == "qr":
            l_used, r_used = _qr_decompose_blocks(blocks.float(), rank)
            s_out = None
        else:
            u, s, vh = fast_block_svd(blocks)
            u_used = u[:, :, :rank]
            vh_used = vh[:, :rank, :]
            s_used = s[:, :rank]
            if self.s_merged_to in ("keep_trainable", "keep_frozen"):
                l_used, r_used = u_used, vh_used
                s_out = s_used.reshape(chunk, n_blocks, rank)
            elif self.s_merged_to == "split":
                sqrt_s = s_used.sqrt()
                l_used = u_used * sqrt_s.unsqueeze(1)
                r_used = sqrt_s.unsqueeze(-1) * vh_used
                s_out = None
            elif self.s_merged_to == "output":
                l_used = u_used * s_used.unsqueeze(1)
                r_used = vh_used
                s_out = None
            else:
                l_used = u_used
                r_used = s_used.unsqueeze(-1) * vh_used
                s_out = None

        # l_used: [chunk * n, out_dim, r] -> [chunk, out_dim, n * r] (checkpoint orientation [E, out, in])
        l_mat = (
            l_used.reshape(chunk, n_blocks, out_dim, rank)
            .permute(0, 2, 1, 3)
            .reshape(chunk, out_dim, n_blocks * rank)
            .contiguous()
        )
        # r_used: [chunk * n, r, b] -> [chunk, n, b, r]
        r_mat = r_used.reshape(chunk, n_blocks, rank, b_dim).transpose(-2, -1).contiguous()
        return l_mat, r_mat, s_out

    @torch.no_grad()
    def _init_from_materialized_fp_weights(self) -> None:
        """Decompose materialized ``[E, in, out]`` base weights into NVFP4 frozen L + trainable R/S."""
        self._validate_nvfp4_config()
        specs = (
            ("gate_and_up_projs", self.gu_n, self.gu_b, self.gu_rank, self.fura_gate_and_up_r, self.fura_gate_and_up_s),
            ("down_projs", self.dn_n, self.dn_b, self.dn_rank, self.fura_down_r, self.fura_down_s),
        )
        for name, n_blocks, b_dim, rank, r_param, s_param in specs:
            param = getattr(self, name)
            local_w = _to_local(param)  # [E_local, in, out]
            n_local = local_w.shape[0]
            out_dim, in_dim = local_w.shape[2], local_w.shape[1]
            device = local_w.device
            compute_device = (
                torch.device("cuda", torch.cuda.current_device())
                if (not local_w.is_cuda and torch.cuda.is_available())
                else device
            )
            packed_all = torch.empty((n_local, out_dim, in_dim // 2), dtype=torch.uint8, device=device)
            scales_all = torch.empty(
                (n_local, out_dim, in_dim // NVFP4_BLOCK_SIZE), dtype=torch.float8_e4m3fn, device=device
            )
            global_all = torch.empty((n_local, out_dim), dtype=torch.float32, device=device)
            r_local = _to_local(r_param)
            s_local = _to_local(s_param) if s_param is not None else None

            for e0 in range(0, n_local, self._QFURA_CHUNK_EXPERTS):
                e1 = min(e0 + self._QFURA_CHUNK_EXPERTS, n_local)
                # [chunk, in, out] -> [chunk, out, in]
                w_chunk = local_w[e0:e1].transpose(-2, -1).contiguous().to(device=compute_device, dtype=torch.float32)
                l_chunk, r_chunk, s_chunk = self._decompose_expert_chunk(w_chunk, n_blocks, b_dim, rank)
                q_packed, q_scales, q_global = quantize_nvfp4(l_chunk)
                packed_all[e0:e1].copy_(q_packed.to(device=device))
                scales_all[e0:e1].copy_(q_scales.to(device=device))
                global_all[e0:e1].copy_(q_global.to(device=device))
                r_local[e0:e1].copy_(r_chunk.to(device=r_local.device, dtype=r_local.dtype))
                if s_local is not None and s_chunk is not None:
                    s_local[e0:e1].copy_(s_chunk.to(device=s_local.device, dtype=s_local.dtype))

            if isinstance(param, DTensor):
                packed_all = DTensor.from_local(packed_all, param.device_mesh, param.placements)
                scales_all = DTensor.from_local(scales_all, param.device_mesh, param.placements)
                global_all = DTensor.from_local(global_all, param.device_mesh, param.placements)
            self._register_nvfp4_base_weight(name, packed_all, scales_all, global_all)

        self._nvfp4_resident = True
        self._fura_initialized = True

    @torch.no_grad()
    def init_fura_from_weights(self) -> None:
        """Finalize deferred QFuRA initialization in-place from loaded NVFP4 expert weights.

        Iterates in small expert chunks (default 32 experts) so peak transient GPU memory stays
        below ~0.3 GiB even for 256-expert layers, dequantizing each chunk, running ``fast_block_svd``,
        populating ``fura_*_r`` / ``fura_*_s``, and overwriting the packed NVFP4 parameters with
        the quantized orthonormal ``L`` basis.
        """
        if self._fura_initialized:
            return
        specs = (
            ("gate_and_up_projs", self.gu_n, self.gu_b, self.gu_rank, self.fura_gate_and_up_r, self.fura_gate_and_up_s),
            ("down_projs", self.dn_n, self.dn_b, self.dn_rank, self.fura_down_r, self.fura_down_s),
        )
        for name, n_blocks, b_dim, rank, r_param, s_param in specs:
            packed_name, scales_name, global_name = self.nvfp4_parameter_names(name)
            packed = _to_local(getattr(self, packed_name))
            scales = _to_local(getattr(self, scales_name))
            global_scale = _to_local(getattr(self, global_name))
            if packed.is_meta:
                raise RuntimeError(f"QFuRA expert {packed_name} is still on meta; load checkpoint before init.")
            n_local = packed.shape[0]
            device = packed.device
            compute_device = (
                torch.device("cuda", torch.cuda.current_device())
                if (not packed.is_cuda and torch.cuda.is_available())
                else device
            )
            r_local = _to_local(r_param)
            s_local = _to_local(s_param) if s_param is not None else None

            for e0 in range(0, n_local, self._QFURA_CHUNK_EXPERTS):
                e1 = min(e0 + self._QFURA_CHUNK_EXPERTS, n_local)
                w_chunk = dequantize_nvfp4(
                    packed[e0:e1].to(compute_device),
                    scales[e0:e1].to(compute_device),
                    global_scale[e0:e1].to(compute_device),
                    torch.float32,
                )
                l_chunk, r_chunk, s_chunk = self._decompose_expert_chunk(w_chunk, n_blocks, b_dim, rank)
                q_packed, q_scales, q_global = quantize_nvfp4(l_chunk)
                packed[e0:e1].copy_(q_packed.to(device=device))
                scales[e0:e1].copy_(q_scales.to(device=device))
                global_scale[e0:e1].copy_(q_global.to(device=device))
                r_local[e0:e1].copy_(r_chunk.to(device=r_local.device, dtype=r_local.dtype))
                if s_local is not None and s_chunk is not None:
                    s_local[e0:e1].copy_(s_chunk.to(device=s_local.device, dtype=s_local.dtype))

        self._fura_initialized = True

    def _qfura_expert_mm(
        self,
        permuted_x: torch.Tensor,
        proj_name: str,
        offs: torch.Tensor,
        tokens_per_expert: torch.Tensor,
    ) -> torch.Tensor:
        """Run one QFuRA MoE projection: trainable ``R * S`` block-grouped MM -> frozen NVFP4 ``L``."""
        if not self._fura_initialized:
            raise RuntimeError("QFuRA MoE expert forward called before init_fura_from_weights().")
        if proj_name == "gate_and_up_projs":
            r_param, s_param = self.fura_gate_and_up_r, self.fura_gate_and_up_s
        else:
            r_param, s_param = self.fura_down_r, self.fura_down_s
        z = _block_grouped_mm(permuted_x, r_param, s_param, offs, tokens_per_expert)
        if not permuted_x.is_cuda:
            # CPU fallback for unit tests (torch._grouped_mm is CUDA-only).
            packed_name, scales_name, global_name = self.nvfp4_parameter_names(proj_name)
            w_t = dequantize_nvfp4(
                _to_local(getattr(self, packed_name)),
                _to_local(getattr(self, scales_name)),
                _to_local(getattr(self, global_name)),
                z.dtype,
            )  # [E_local, out_dim, in_dim]
            out = z.new_empty((z.shape[0], w_t.shape[1]))
            offset = 0
            for expert_idx, count in enumerate(tokens_per_expert.tolist()):
                if count == 0:
                    continue
                out[offset : offset + count] = torch.nn.functional.linear(z[offset : offset + count], w_t[expert_idx])
                offset += count
            return out
        return self._nvfp4_base_mm(z, proj_name, offs)

    def _qfura_dummy_expert0(self, x0: torch.Tensor, proj_name: str) -> torch.Tensor:
        """Differentiable zero-token dummy path touching expert 0's QFuRA parameters."""
        if proj_name == "gate_and_up_projs":
            r0 = _to_local(self.fura_gate_and_up_r)[0].to(x0.dtype)  # [n, b, r]
            s0 = _to_local(self.fura_gate_and_up_s)[0].to(x0.dtype) if self.fura_gate_and_up_s is not None else None
        else:
            r0 = _to_local(self.fura_down_r)[0].to(x0.dtype)
            s0 = _to_local(self.fura_down_s)[0].to(x0.dtype) if self.fura_down_s is not None else None
        rs0 = r0 * s0.unsqueeze(-2) if s0 is not None else r0
        n_blocks, b_dim, r_dim = rs0.shape
        x_blk = x0.reshape(-1, n_blocks, b_dim)  # [1, n, b]
        z0 = torch.einsum("tnb,nbr->tnr", x_blk, rs0).reshape(-1, n_blocks * r_dim)
        l0 = self._nvfp4_dequant_expert0(proj_name, x0.dtype)  # [in, out]
        return torch.matmul(z0, l0)

    @torch.no_grad()
    def materialize_dense_weights(self, proj_name: str, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Reconstruct dense ``[E_local, out_dim, in_dim]`` weights for ``proj_name``."""
        target_dtype = dtype or self.fura_dtype
        packed_name, scales_name, global_name = self.nvfp4_parameter_names(proj_name)
        packed = _to_local(getattr(self, packed_name))
        scales = _to_local(getattr(self, scales_name))
        global_scale = _to_local(getattr(self, global_name))
        if proj_name == "gate_and_up_projs":
            r_local = _to_local(self.fura_gate_and_up_r).float()
            s_local = _to_local(self.fura_gate_and_up_s).float() if self.fura_gate_and_up_s is not None else None
            n_blocks, b_dim, rank = self.gu_n, self.gu_b, self.gu_rank
        else:
            r_local = _to_local(self.fura_down_r).float()
            s_local = _to_local(self.fura_down_s).float() if self.fura_down_s is not None else None
            n_blocks, b_dim, rank = self.dn_n, self.dn_b, self.dn_rank

        n_local, out_dim = packed.shape[0], packed.shape[1]
        in_dim = n_blocks * b_dim
        out = torch.empty((n_local, out_dim, in_dim), dtype=target_dtype, device=packed.device)
        for e0 in range(0, n_local, self._QFURA_CHUNK_EXPERTS):
            e1 = min(e0 + self._QFURA_CHUNK_EXPERTS, n_local)
            l_chunk = dequantize_nvfp4(packed[e0:e1], scales[e0:e1], global_scale[e0:e1], torch.float32)
            # l_chunk: [c, out, n*r] -> [c, n, out, r]
            l_blk = l_chunk.reshape(e1 - e0, out_dim, n_blocks, rank).permute(0, 2, 1, 3)
            r_blk = r_local[e0:e1]  # [c, n, b, r]
            if s_local is not None:
                l_blk = l_blk * s_local[e0:e1].unsqueeze(2)
            # [c, n, out, r] x [c, n, b, r] -> [c, n, out, b] -> [c, out, n*b]
            w_blk = torch.einsum("cnor,cnbr->conb", l_blk, r_blk).reshape(e1 - e0, out_dim, in_dim)
            out[e0:e1] = w_blk.to(target_dtype)
        return out


class GroupedExpertsQFuRANVFP4(_QFuRAExpertMixin, GroupedExperts):
    """``GroupedExperts`` with NVFP4-native QFuRA (frozen NVFP4 ``L`` + trainable ``R`` and ``S``)."""

    def __init__(
        self,
        orig_module: GroupedExperts,
        *,
        block_size: int | None = 32,
        rank: int | Literal["full"] = "full",
        s_merged_to: str = "keep_trainable",
        convert_mode: Literal["svd", "qr"] = "svd",
        fura_dtype: torch.dtype | str | None = None,
        train_bias: bool = False,
        defer_init: bool | None = None,
    ) -> None:
        """Replace ``orig_module`` with an NVFP4-native QFuRA grouped experts module."""
        with torch.device(orig_module.gate_and_up_projs.device):
            super().__init__(orig_module.config, backend=None)
        self.use_torch_mm = orig_module.use_torch_mm
        for name in self._NVFP4_BASE_NAMES:
            src = getattr(orig_module, name)
            getattr(self, name).data = _to_local(src).clone() if not _to_local(src).is_meta else src.data
            if isinstance(src, DTensor):
                setattr(self, name, nn.Parameter(src.detach(), requires_grad=False))
        if self.expert_bias:
            self.gate_up_proj_bias.data = _to_local(orig_module.gate_up_proj_bias).clone()
            self.down_proj_bias.data = _to_local(orig_module.down_proj_bias).clone()
        self.requires_grad_(False)
        self._init_qfura_expert_params(
            block_size=block_size,
            rank=rank,
            s_merged_to=s_merged_to,
            convert_mode=convert_mode,
            fura_dtype=fura_dtype,
            train_bias=train_bias,
            defer_init=defer_init,
        )

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        post_expert_output: Callable[[torch.Tensor], torch.Tensor] | None = None,
        per_expert_output: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Forward pass with NVFP4 frozen ``L`` cores and trainable QFuRA ``R``/``S`` cores."""
        if per_expert_output is not None:
            raise NotImplementedError("per_expert_output is not supported with packed QFuRA expert weights")
        assert not isinstance(x, DTensor)
        input_dtype = x.dtype

        if isinstance(self.gate_and_up_projs_nvfp4, DTensor):
            ep_mesh = self.gate_and_up_projs_nvfp4.device_mesh
            assert ep_mesh is not None and ep_mesh.ndim == 1
            ep_size = ep_mesh.size()
            ep_rank = ep_mesh.get_local_rank()
        else:
            ep_mesh = None
            ep_size = 1
            ep_rank = 0

        assert self.n_routed_experts % ep_size == 0
        ep_group: ProcessGroup | None = None
        gathered_lens: list[int] = []
        local_num_tokens = x.size(0)
        if ep_size > 1:
            assert ep_mesh is not None
            ep_group = ep_mesh.get_group()
            x, weights, indices, token_mask, gathered_lens = self._gather_ep_inputs(
                x, token_mask, weights, indices, ep_group=ep_group, ep_size=ep_size
            )

        n_local_experts = self.n_routed_experts // ep_size
        experts_start_idx = ep_rank * n_local_experts

        sorted_token_ids, sorted_weights, tokens_per_expert, offs = _permute_tokens_for_grouped_mm(
            indices, weights, token_mask, n_local_experts, experts_start_idx
        )
        y = torch.zeros(x.shape, dtype=torch.float32, device=x.device)

        if sorted_token_ids.numel() > 0:
            permuted_x = x[sorted_token_ids]
            permuted_probs = sorted_weights.unsqueeze(-1)
            output1 = self._qfura_expert_mm(permuted_x, "gate_and_up_projs", offs, tokens_per_expert)
            if self.expert_bias:
                assert self.gate_up_proj_bias is not None
                output1 = _apply_bias(output1, _to_local(self.gate_up_proj_bias), tokens_per_expert)
            output1 = self.expert_activation_grouped(output1, permuted_probs)
            output2 = self._qfura_expert_mm(output1, "down_projs", offs, tokens_per_expert)
            if self.expert_bias:
                assert self.down_proj_bias is not None
                output2 = _apply_bias(output2, _to_local(self.down_proj_bias), tokens_per_expert, permuted_probs)
            if post_expert_output is not None:
                output2 = post_expert_output(output2)
            scatter_ids = sorted_token_ids.unsqueeze(1).expand_as(output2)
            y.scatter_add_(0, scatter_ids, output2.float())
        else:
            output1 = self._qfura_dummy_expert0(x[0:1] * 0, "gate_and_up_projs")
            output1_ = self.expert_activation_grouped(output1, weights[0, 0, None].unsqueeze(0))
            output2 = self._qfura_dummy_expert0(output1_ * 0, "down_projs")
            if post_expert_output is not None:
                output2 = post_expert_output(output2) * 0
            y[0] += output2[0]

        if ep_size > 1:
            y.add_(x.sum(dtype=torch.float32) * 0.0)
            assert ep_group is not None
            y = dist_nn_f.all_reduce(y, op=ReduceOp.SUM, group=ep_group)
            start = sum(gathered_lens[:ep_rank])
            y = y.narrow(0, start, local_num_tokens).contiguous()

        return y.to(input_dtype)


class GroupedExpertsDeepEPQFuRANVFP4(_QFuRAExpertMixin, GroupedExpertsDeepEP):
    """``GroupedExpertsDeepEP`` with NVFP4-native QFuRA (frozen NVFP4 ``L`` + trainable ``R`` and ``S``)."""

    def __init__(
        self,
        orig_module: GroupedExpertsDeepEP,
        *,
        block_size: int | None = 32,
        rank: int | Literal["full"] = "full",
        s_merged_to: str = "keep_trainable",
        convert_mode: Literal["svd", "qr"] = "svd",
        fura_dtype: torch.dtype | str | None = None,
        train_bias: bool = False,
        defer_init: bool | None = None,
    ) -> None:
        """Replace ``orig_module`` with an NVFP4-native DeepEP QFuRA grouped experts module."""
        with torch.device(orig_module.gate_and_up_projs.device):
            super().__init__(
                orig_module.config,
                backend=None,
                dispatcher_backend=orig_module.dispatcher_backend,
                dispatcher_num_sms=orig_module.dispatcher_num_sms,
                dispatcher_share_token_dispatcher=orig_module.dispatcher_share_token_dispatcher,
                dispatcher_async_dispatch=orig_module.dispatcher_async_dispatch,
            )
        self.nccl_ep = orig_module.nccl_ep
        self.dispatcher_hybridep_permute_fusion = orig_module.dispatcher_hybridep_permute_fusion
        self.dispatcher_hybridep_compact_routing = orig_module.dispatcher_hybridep_compact_routing
        self.dispatcher_hybridep_num_sms_preprocessing = orig_module.dispatcher_hybridep_num_sms_preprocessing
        self.dispatcher_hybridep_num_blocks_permute = orig_module.dispatcher_hybridep_num_blocks_permute
        self.dispatcher_hybridep_num_blocks_unpermute = orig_module.dispatcher_hybridep_num_blocks_unpermute
        self.dispatcher_hybridep_max_tokens_per_rank = orig_module.dispatcher_hybridep_max_tokens_per_rank
        self.dispatcher_capacity_factor = orig_module.dispatcher_capacity_factor
        self.dispatcher_equal_token_counts = orig_module.dispatcher_equal_token_counts
        self.dispatch_rows_never_empty = orig_module.dispatch_rows_never_empty
        self.dispatcher_recompute_cache = orig_module.dispatcher_recompute_cache

        for name in self._NVFP4_BASE_NAMES:
            src = getattr(orig_module, name)
            getattr(self, name).data = _to_local(src).clone() if not _to_local(src).is_meta else src.data
            if isinstance(src, DTensor):
                setattr(self, name, nn.Parameter(src.detach(), requires_grad=False))
        if self.expert_bias:
            self.gate_up_proj_bias.data = _to_local(orig_module.gate_up_proj_bias).clone()
            self.down_proj_bias.data = _to_local(orig_module.down_proj_bias).clone()
        self.requires_grad_(False)
        self._init_qfura_expert_params(
            block_size=block_size,
            rank=rank,
            s_merged_to=s_merged_to,
            convert_mode=convert_mode,
            fura_dtype=fura_dtype,
            train_bias=train_bias,
            defer_init=defer_init,
        )

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        post_expert_output: Callable[[torch.Tensor], torch.Tensor] | None = None,
        per_expert_output: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Forward pass with DeepEP/HybridEP dispatch and NVFP4-native QFuRA projections."""
        if per_expert_output is not None:
            raise NotImplementedError("per_expert_output is not supported with packed QFuRA expert weights")
        assert not isinstance(x, DTensor)
        assert self.n_routed_experts % self.ep_size == 0

        permuted_local_hidden_states, tokens_per_expert, permuted_probs = self._dispatch_tokens(
            x, token_mask, weights, indices
        )
        if self.dispatch_rows_never_empty or torch.count_nonzero(tokens_per_expert) > 0:
            tokens_per_expert_gpu = tokens_per_expert.to(device=permuted_local_hidden_states.device, non_blocking=True)
            offs = tokens_per_expert_gpu.cumsum(dim=0).to(torch.int32)
            output1 = self._qfura_expert_mm(permuted_local_hidden_states, "gate_and_up_projs", offs, tokens_per_expert)
            if self.expert_bias:
                assert self.gate_up_proj_bias is not None
                output1 = _apply_bias(output1, _to_local(self.gate_up_proj_bias), tokens_per_expert)
            output1 = self.expert_activation(output1, permuted_probs)
            output2 = self._qfura_expert_mm(output1, "down_projs", offs, tokens_per_expert)
            if self.expert_bias:
                assert self.down_proj_bias is not None
                output2 = _apply_bias(output2, _to_local(self.down_proj_bias), tokens_per_expert, permuted_probs)
        else:
            output1 = self._qfura_dummy_expert0(x[0:1] * 0, "gate_and_up_projs")
            output1_ = self.expert_activation(output1, permuted_probs)
            output2 = self._qfura_dummy_expert0(output1_ * 0, "down_projs")

        if post_expert_output is not None:
            output2 = post_expert_output(output2)
        assert self.token_dispatcher is not None
        return self.token_dispatcher.token_unpermutation(output2)


__all__ = [
    "GroupedExpertsDeepEPQFuRANVFP4",
    "GroupedExpertsQFuRANVFP4",
]

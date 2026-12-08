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

"""Fused Triton kernels for NVFP4 dequantization, activation quantization, and grouped MoE GEMM.

Provides drop-in CUDA accelerations for ``nemo_automodel.components.quantization.nvfp4``:
- ``triton_dequantize_nvfp4``: single-pass register-based FP4 E2M1 decode (~10x faster, bit-exact).
- ``triton_quantize_nvfp4_activation``: fused dynamic NVFP4 quantization + packing + ``SWIZZLE_32_4_4``
  block-scale layout (eliminates ~12 eager PyTorch ops and H2D LUT copies per dense linear).
- ``triton_nvfp4_grouped_mm_fwd`` / ``triton_nvfp4_grouped_mm_bwd_dx``: fused W4A16 NVFP4 grouped GEMM
  with zero BF16 weight materialization and zero host-device synchronization on ``offs`` (~20x faster
  than ``dequantize_nvfp4`` + ``torch._grouped_mm`` on SM120).
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

NVFP4_BLOCK_SIZE = 16
E2M1_MAX = 6.0
E4M3_MAX = 448.0
E4M3_MIN_SUBNORMAL = 2.0**-9


if HAS_TRITON:

    @triton.jit
    def _decode_e2m1_nibble(code):
        """Bit-exact register decode of a 4-bit FP4 E2M1 code (0..15) to float32."""
        c = code.to(tl.int32)
        sign = (c & 8) << 28
        m = c & 7
        normal = (((m >> 1) + 126) << 23) | ((m & 1) << 22)
        mag = tl.where(m == 0, 0, tl.where(m == 1, 0x3F000000, normal))
        return (sign | mag).to(tl.float32, bitcast=True)

    @triton.jit
    def _encode_e2m1_nibble(val):
        """Round float32 values to 4-bit FP4 E2M1 codes (matching ``torch.bucketize`` midpoints)."""
        sign = tl.where(val < 0.0, 8, 0)
        av = tl.abs(val)
        # Midpoints: [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
        # Note: torch.bucketize(..., right=False) places x <= midpoint into the lower bucket.
        mag = (
            (av > 0.25).to(tl.int32)
            + (av > 0.75).to(tl.int32)
            + (av > 1.25).to(tl.int32)
            + (av > 1.75).to(tl.int32)
            + (av > 2.50).to(tl.int32)
            + (av > 3.50).to(tl.int32)
            + (av > 5.00).to(tl.int32)
        )
        return (sign | mag).to(tl.uint8)

    @triton.jit
    def _dequantize_nvfp4_kernel(
        packed_ptr,
        scales_ptr,
        global_ptr,
        out_ptr,
        n_rows,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Single-pass NVFP4 dequantization: [n_rows, K // 2] uint8 -> [n_rows, K] dtype."""
        row = tl.program_id(0)
        k_blk = tl.program_id(1)
        if row >= n_rows:
            return

        k0 = k_blk * BLOCK_K
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K

        byte_idx = offs_k >> 1
        shift = (offs_k & 1) << 2
        b = tl.load(packed_ptr + row * (K // 2) + byte_idx, mask=mask_k, other=0)
        val = _decode_e2m1_nibble((b >> shift) & 0x0F)

        scale_idx = offs_k >> 4
        blk_scale = tl.load(scales_ptr + row * (K // 16) + scale_idx, mask=mask_k, other=0.0).to(tl.float32)
        g_scale = tl.load(global_ptr + row).to(tl.float32)

        out = val * (blk_scale * g_scale)
        tl.store(out_ptr + row * K + offs_k, out.to(out_ptr.dtype.element_ty), mask=mask_k)

    @triton.jit
    def _quantize_nvfp4_activation_kernel(
        x_ptr,
        tensor_scale_ptr,
        packed_ptr,
        scales_sw_ptr,
        M,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        BLOCKS_PER_CTA: tl.constexpr,
    ):
        """Fused NVFP4 activation quantization + nibble packing + SWIZZLE_32_4_4 scale store."""
        row = tl.program_id(0)
        blk_group = tl.program_id(1)
        if row >= M:
            return

        t_scale = tl.load(tensor_scale_ptr).to(tl.float32)
        k_blocks = K // 16
        k_outer_stride = K_PAD // 4

        # Precompute row components of SWIZZLE_32_4_4: (m_outer, k_outer, m_inner, m_mid, k_inner).
        m_outer = row >> 7
        m_mid = (row >> 5) & 3
        m_inner = row & 31

        offs_pair = tl.arange(0, 8)
        for bi in tl.static_range(0, BLOCKS_PER_CTA):
            blk = blk_group * BLOCKS_PER_CTA + bi
            if blk < k_blocks:
                base_col = blk * 16
                even_cols = base_col + offs_pair * 2
                odd_cols = even_cols + 1
                x_even = tl.load(x_ptr + row * K + even_cols).to(tl.float32)
                x_odd = tl.load(x_ptr + row * K + odd_cols).to(tl.float32)

                b_amax = tl.maximum(tl.max(tl.abs(x_even), axis=0), tl.max(tl.abs(x_odd), axis=0))
                raw_scale = b_amax / (6.0 * t_scale)
                clamped_scale = tl.minimum(tl.maximum(raw_scale, 0.001953125), 448.0)
                fp8_scale = clamped_scale.to(tl.float8e4nv)
                eff_scale = fp8_scale.to(tl.float32) * t_scale

                inv_scale = 1.0 / eff_scale
                c_even = _encode_e2m1_nibble(x_even * inv_scale)
                c_odd = _encode_e2m1_nibble(x_odd * inv_scale)
                packed_bytes = c_even | (c_odd << 4)
                tl.store(packed_ptr + row * (K // 2) + blk * 8 + offs_pair, packed_bytes)

                k_outer = blk >> 2
                k_inner = blk & 3
                sw_idx = (((m_outer * k_outer_stride + k_outer) * 32 + m_inner) * 4 + m_mid) * 4 + k_inner
                tl.store(scales_sw_ptr + sw_idx, fp8_scale)

    @triton.jit
    def _compute_tile_prefix_kernel(
        offs_ptr,
        tile_offs_ptr,
        E: tl.constexpr,
        E_PAD: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """1-CTA prefix sum computing cumulative M-tile counts across local experts."""
        e = tl.arange(0, E_PAD)
        valid = e < E
        end = tl.load(offs_ptr + e, mask=valid, other=0)
        prev_e = tl.maximum(e - 1, 0)
        start = tl.where(e == 0, 0, tl.load(offs_ptr + prev_e, mask=valid, other=0))
        count = tl.where(valid, tl.maximum(end - start, 0), 0)
        n_tiles = (count + BLOCK_M - 1) // BLOCK_M
        tile_offs = tl.cumsum(n_tiles, axis=0)
        tl.store(tile_offs_ptr + e, tile_offs, mask=valid)

    @triton.jit
    def _scatter_tile_map_kernel(
        offs_ptr,
        tile_offs_ptr,
        tile_expert_ptr,
        tile_m_start_ptr,
        tile_m_end_ptr,
        E: tl.constexpr,
        BLOCK_M: tl.constexpr,
        MAX_TILES: tl.constexpr,
    ):
        """Populate GPU-resident M-tile descriptors (expert, m_start, m_end) with zero host sync."""
        e = tl.program_id(0)
        if e >= E:
            return
        start = tl.load(offs_ptr + e - 1) if e > 0 else 0
        end = tl.load(offs_ptr + e)
        count = end - start
        if count <= 0:
            return
        t_end = tl.load(tile_offs_ptr + e)
        t_start = tl.load(tile_offs_ptr + e - 1) if e > 0 else 0
        n_tiles = t_end - t_start
        for i in range(0, n_tiles):
            tid = t_start + i
            if tid < MAX_TILES:
                m0 = start + i * BLOCK_M
                m1 = tl.minimum(m0 + BLOCK_M, end)
                tl.store(tile_expert_ptr + tid, e)
                tl.store(tile_m_start_ptr + tid, m0)
                tl.store(tile_m_end_ptr + tid, m1)

    @triton.jit
    def _nvfp4_grouped_mm_fwd_kernel(
        x_ptr,
        packed_ptr,
        scales_ptr,
        global_ptr,
        out_ptr,
        tile_expert_ptr,
        tile_m_start_ptr,
        tile_m_end_ptr,
        stride_xm,
        stride_xk,
        stride_pe,
        stride_pn,
        stride_pk,
        stride_se,
        stride_sn,
        stride_sk,
        stride_ge,
        stride_gn,
        stride_om,
        stride_on,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Fused W4A16 NVFP4 grouped GEMM forward: ``out[m, n] = sum_k x[m, k] * W[e, n, k]``."""
        tid = tl.program_id(0)
        pid_n = tl.program_id(1)

        e = tl.load(tile_expert_ptr + tid)
        if e < 0:
            return
        m_start = tl.load(tile_m_start_ptr + tid)
        m_end = tl.load(tile_m_end_ptr + tid)

        offs_m = m_start + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < m_end
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        p_base = packed_ptr + e * stride_pe
        s_base = scales_ptr + e * stride_se
        x_dtype = x_ptr.dtype.element_ty

        # Load per-row global_scale[e, n] once in registers so W dequantization is bit-exact
        # to dequantize_nvfp4 before casting to x_dtype.
        g_scale = tl.load(global_ptr + e * stride_ge + offs_n * stride_gn, mask=mask_n, other=0.0).to(tl.float32)

        offs_k_init = tl.arange(0, BLOCK_K)
        byte_k_init = offs_k_init >> 1
        shift_k_init = (offs_k_init & 1) << 2
        scale_k_init = offs_k_init >> 4

        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + offs_k_init
            mask_k = offs_k < K
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            b_col = (k0 >> 1) + byte_k_init
            w_bytes = tl.load(
                p_base + offs_n[:, None] * stride_pn + b_col[None, :] * stride_pk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0,
            )
            w_fp4 = _decode_e2m1_nibble((w_bytes >> shift_k_init[None, :]) & 0x0F)

            s_col = (k0 >> 4) + scale_k_init
            w_scale = tl.load(
                s_base + offs_n[:, None] * stride_sn + s_col[None, :] * stride_sk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)

            w_tile = (w_fp4 * (w_scale * g_scale[:, None])).to(x_dtype)
            acc += tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.float32, input_precision=INPUT_PRECISION)

        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            acc.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _nvfp4_grouped_mm_bwd_dx_kernel(
        grad_out_ptr,
        packed_ptr,
        scales_ptr,
        global_ptr,
        grad_x_ptr,
        tile_expert_ptr,
        tile_m_start_ptr,
        tile_m_end_ptr,
        stride_gm,
        stride_gn,
        stride_pe,
        stride_pn,
        stride_pk,
        stride_se,
        stride_sn,
        stride_sk,
        stride_ge,
        stride_ggn,
        stride_dxm,
        stride_dxk,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
    ):
        """Fused W4A16 NVFP4 grouped GEMM backward dX: ``grad_x[m, k] = sum_n grad_out[m, n] * W[e, n, k]``."""
        tid = tl.program_id(0)
        pid_k = tl.program_id(1)

        e = tl.load(tile_expert_ptr + tid)
        if e < 0:
            return
        m_start = tl.load(tile_m_start_ptr + tid)
        m_end = tl.load(tile_m_end_ptr + tid)

        offs_m = m_start + tl.arange(0, BLOCK_M)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_m = offs_m < m_end
        mask_k = offs_k < K

        acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)

        p_base = packed_ptr + e * stride_pe
        s_base = scales_ptr + e * stride_se
        g_base = global_ptr + e * stride_ge
        go_dtype = grad_out_ptr.dtype.element_ty

        b_col = offs_k >> 1
        shift_k = (offs_k & 1) << 2
        s_col = offs_k >> 4

        for n0 in range(0, N, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N

            go_tile = tl.load(
                grad_out_ptr + offs_m[:, None] * stride_gm + offs_n[None, :] * stride_gn,
                mask=mask_m[:, None] & mask_n[None, :],
                other=0.0,
            )
            g_scale = tl.load(g_base + offs_n * stride_ggn, mask=mask_n, other=0.0).to(tl.float32)

            w_bytes = tl.load(
                p_base + offs_n[:, None] * stride_pn + b_col[None, :] * stride_pk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0,
            )
            w_fp4 = _decode_e2m1_nibble((w_bytes >> shift_k[None, :]) & 0x0F)

            w_scale = tl.load(
                s_base + offs_n[:, None] * stride_sn + s_col[None, :] * stride_sk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)

            w_tile = (w_fp4 * (w_scale * g_scale[:, None])).to(go_dtype)
            acc += tl.dot(go_tile, w_tile, out_dtype=tl.float32, input_precision=INPUT_PRECISION)

        tl.store(
            grad_x_ptr + offs_m[:, None] * stride_dxm + offs_k[None, :] * stride_dxk,
            acc.to(grad_x_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_k[None, :],
        )


def triton_dequantize_nvfp4(
    packed: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Single-pass CUDA Triton NVFP4 dequantization (bit-exact to reference ``dequantize_nvfp4``)."""
    packed_u8 = packed.contiguous().view(torch.uint8)
    lead_shape = packed_u8.shape[:-1]
    k = packed_u8.shape[-1] * 2
    n_rows = packed_u8.numel() // (k // 2)
    out = torch.empty((n_rows, k), dtype=dtype, device=packed_u8.device)
    if n_rows == 0:
        return out.view(*lead_shape, k)
    scales_c = scales.contiguous().reshape(n_rows, k // NVFP4_BLOCK_SIZE)
    global_c = global_scale.contiguous().reshape(n_rows)
    block_k = 256 if k >= 256 else triton.next_power_of_2(k)
    grid = (n_rows, triton.cdiv(k, block_k))
    _dequantize_nvfp4_kernel[grid](
        packed_u8.reshape(n_rows, k // 2),
        scales_c,
        global_c,
        out,
        n_rows,
        K=k,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return out.view(*lead_shape, k)


def triton_quantize_nvfp4_activation(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused CUDA Triton dynamic NVFP4 quantization + packing + ``SWIZZLE_32_4_4`` block scales."""
    x_c = x.contiguous()
    m, k = x_c.shape
    k_blocks = k // NVFP4_BLOCK_SIZE
    m_pad = ((m + 127) // 128) * 128
    k_pad = ((k_blocks + 3) // 4) * 4

    amax = x_c.abs().amax().to(torch.float32)
    tensor_scale = torch.where(amax > 0, amax / (E2M1_MAX * E4M3_MAX), torch.ones_like(amax)).reshape(1)

    packed_u8 = torch.empty((m, k // 2), dtype=torch.uint8, device=x_c.device)
    # Zero-initialize so padded tail slots in SWIZZLE_32_4_4 match swizzle_nvfp4_scales.
    scales_sw = torch.zeros((m_pad, k_pad), dtype=torch.float8_e4m3fn, device=x_c.device)

    if m > 0:
        blocks_per_cta = 8 if k_blocks >= 8 else (4 if k_blocks >= 4 else 1)
        grid = (m, triton.cdiv(k_blocks, blocks_per_cta))
        _quantize_nvfp4_activation_kernel[grid](
            x_c,
            tensor_scale,
            packed_u8,
            scales_sw.view(-1),
            m,
            K=k,
            K_PAD=k_pad,
            BLOCKS_PER_CTA=blocks_per_cta,
            num_warps=2,
        )

    packed = packed_u8.view(torch.float4_e2m1fn_x2) if hasattr(torch, "float4_e2m1fn_x2") else packed_u8
    return packed, scales_sw, tensor_scale


def build_expert_tile_map(
    offs: torch.Tensor,
    num_tokens: int,
    block_m: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build GPU-resident M-tile schedule ``(tile_expert, tile_m_start, tile_m_end, max_tiles)``."""
    e_local = offs.shape[0]
    max_tiles = (num_tokens + block_m - 1) // block_m + e_local
    tile_offs = torch.empty((e_local,), dtype=torch.int32, device=offs.device)
    tile_expert = torch.full((max_tiles,), -1, dtype=torch.int32, device=offs.device)
    tile_m_start = torch.empty((max_tiles,), dtype=torch.int32, device=offs.device)
    tile_m_end = torch.empty((max_tiles,), dtype=torch.int32, device=offs.device)
    e_pad = triton.next_power_of_2(max(e_local, 16))
    _compute_tile_prefix_kernel[(1,)](offs, tile_offs, E=e_local, E_PAD=e_pad, BLOCK_M=block_m, num_warps=4)
    _scatter_tile_map_kernel[(e_local,)](
        offs,
        tile_offs,
        tile_expert,
        tile_m_start,
        tile_m_end,
        E=e_local,
        BLOCK_M=block_m,
        MAX_TILES=max_tiles,
        num_warps=1,
    )
    return tile_expert, tile_m_start, tile_m_end, max_tiles


def _select_grouped_mm_tiles(num_tokens: int, num_experts: int, n_dim: int, k_dim: int) -> tuple[int, int, int]:
    """Pick (BLOCK_M, BLOCK_N, BLOCK_K) without host synchronization."""
    block_m = 32 if (num_experts > 0 and num_tokens < num_experts * 32) else 64
    block_n = 64
    block_k = 128 if (k_dim >= 128 and k_dim % 128 == 0) else 64
    return block_m, block_n, block_k


def triton_nvfp4_grouped_mm_fwd(
    x: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor,
    offs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Run fused W4A16 NVFP4 grouped GEMM forward and return ``(out, tile_expert, tile_m_start, tile_m_end, block_m)``."""
    x_c = x.contiguous()
    packed_u8 = packed.contiguous().view(torch.uint8)
    scales_c = scales.contiguous()
    global_c = global_scale.contiguous()
    offs_i32 = offs.contiguous().to(torch.int32)

    num_tokens, k_dim = x_c.shape
    num_experts, n_dim, _ = packed_u8.shape
    out = torch.empty((num_tokens, n_dim), dtype=x_c.dtype, device=x_c.device)
    if num_tokens == 0 or num_experts == 0:
        empty_i32 = torch.empty((0,), dtype=torch.int32, device=x_c.device)
        return out, empty_i32, empty_i32, empty_i32, 64

    block_m, block_n, block_k = _select_grouped_mm_tiles(num_tokens, num_experts, n_dim, k_dim)
    tile_expert, tile_m_start, tile_m_end, max_tiles = build_expert_tile_map(offs_i32, num_tokens, block_m)
    input_precision = "ieee" if x_c.dtype == torch.float32 else "tf32"
    grid = (max_tiles, triton.cdiv(n_dim, block_n))
    _nvfp4_grouped_mm_fwd_kernel[grid](
        x_c,
        packed_u8,
        scales_c,
        global_c,
        out,
        tile_expert,
        tile_m_start,
        tile_m_end,
        x_c.stride(0),
        x_c.stride(1),
        packed_u8.stride(0),
        packed_u8.stride(1),
        packed_u8.stride(2),
        scales_c.stride(0),
        scales_c.stride(1),
        scales_c.stride(2),
        global_c.stride(0),
        global_c.stride(1),
        out.stride(0),
        out.stride(1),
        N=n_dim,
        K=k_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        INPUT_PRECISION=input_precision,
        num_warps=4,
        num_stages=3,
    )
    return out, tile_expert, tile_m_start, tile_m_end, block_m


def triton_nvfp4_grouped_mm_bwd_dx(
    grad_out: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_m_start: torch.Tensor,
    tile_m_end: torch.Tensor,
    block_m: int,
) -> torch.Tensor:
    """Run fused W4A16 NVFP4 grouped GEMM backward ``grad_x = grad_out @ W`` reusing forward tile map."""
    go_c = grad_out.contiguous()
    packed_u8 = packed.contiguous().view(torch.uint8)
    scales_c = scales.contiguous()
    global_c = global_scale.contiguous()

    num_tokens, n_dim = go_c.shape
    k_dim = packed_u8.shape[2] * 2
    grad_x = torch.empty((num_tokens, k_dim), dtype=go_c.dtype, device=go_c.device)
    max_tiles = tile_expert.shape[0]
    if num_tokens == 0 or max_tiles == 0:
        return grad_x

    block_n = 64
    block_k = 128 if (k_dim >= 128 and k_dim % 128 == 0) else 64
    input_precision = "ieee" if go_c.dtype == torch.float32 else "tf32"
    grid = (max_tiles, triton.cdiv(k_dim, block_k))
    _nvfp4_grouped_mm_bwd_dx_kernel[grid](
        go_c,
        packed_u8,
        scales_c,
        global_c,
        grad_x,
        tile_expert,
        tile_m_start,
        tile_m_end,
        go_c.stride(0),
        go_c.stride(1),
        packed_u8.stride(0),
        packed_u8.stride(1),
        packed_u8.stride(2),
        scales_c.stride(0),
        scales_c.stride(1),
        scales_c.stride(2),
        global_c.stride(0),
        global_c.stride(1),
        grad_x.stride(0),
        grad_x.stride(1),
        N=n_dim,
        K=k_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        INPUT_PRECISION=input_precision,
        num_warps=4,
        num_stages=3,
    )
    return grad_x

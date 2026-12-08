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

"""NVFP4 (fp4 e2m1 + fp8-e4m3 block scales + fp32 tensor scale) pack/unpack and GEMM utilities.

The packed layout matches the ModelOpt NVFP4 checkpoint format (``hf_quant_config.json``:
``quant_algo: NVFP4, group_size: 16``): two e2m1 values per ``uint8`` byte (the even column in
the low nibble, the following odd column in the high nibble), one ``float8_e4m3fn`` scale per
16 contiguous columns (``weight_scale``) and one ``float32`` scale per tensor
(``weight_scale_2``), so a value decodes as ``e2m1 * e4m3 * fp32``. In-model storage keeps the
per-tensor scale per output row, which lets fused gate/up projections carry the two tensor scales
of their halves exactly: 0.5625 bytes per parameter plus 4 bytes per row.

``NVFP4GroupedMM`` provides a grouped GEMM over packed weights that re-dequantizes in backward
instead of saving the dequantized tensor, so frozen expert weights stay packed at steady state
during LoRA or QFuRA training. ``NVFP4LinearMM`` provides a 2-D linear GEMM over frozen NVFP4
weights that runs natively on Blackwell FP4 Tensor Cores via ``torch.nn.functional.scaled_mm``
(with CuBLASLt ``SWIZZLE_32_4_4`` block scales and optional stochastic rounding in backward),
falling back cleanly to on-the-fly dequantization on non-Blackwell devices or unaligned shapes.
"""

from typing import Literal, Protocol

import torch
import torch.nn.functional as F
from torch.autograd.function import FunctionCtx

from nemo_automodel.components.quantization.mxfp4 import (
    _FP4_BYTE_TABLE,
    _FP4_E2M1_MIDPOINTS,
)
from nemo_automodel.components.quantization.nvfp4_triton import (
    HAS_TRITON as _HAS_TRITON,
)
from nemo_automodel.components.quantization.nvfp4_triton import (
    triton_dequantize_nvfp4,
    triton_nvfp4_grouped_mm_bwd_dx,
    triton_nvfp4_grouped_mm_fwd,
    triton_quantize_nvfp4_activation,
)

# Per-device cache for small constant FP4 lookup tables to avoid per-call H2D copies.
_FP4_CONST_CACHE: dict[tuple[str, torch.device, torch.dtype], torch.Tensor] = {}


def _get_cached_const(
    name: str, tensor: torch.Tensor, device: torch.device, dtype: torch.dtype | None = None
) -> torch.Tensor:
    target_dtype = dtype or tensor.dtype
    key = (name, device, target_dtype)
    cached = _FP4_CONST_CACHE.get(key)
    if cached is None:
        cached = tensor.to(device=device, dtype=target_dtype)
        _FP4_CONST_CACHE[key] = cached
    return cached


NVFP4_BLOCK_SIZE = 16
E2M1_MAX = 6.0
E4M3_MAX = 448.0
# Smallest positive e4m3 value (a subnormal, 2^-9): the smallest block scale the format can store. Zero blocks
# get this scale and all-zero codes, which decodes to exactly zero.
E4M3_MIN_SUBNORMAL = 2.0**-9


# Elements per dequantization chunk: bounds the fp32 transients (index, values, scaled product) to ~1.5 GiB
# regardless of the local expert count, so a per-layer EP shard (hundreds of millions of weights) never
# materializes a full-size fp32 copy.
_DEQUANT_CHUNK_ELEMS = 2**27


def _check_last_dim(k: int) -> None:
    """Reject contraction dims that are not a whole number of 16-column blocks."""
    if k % NVFP4_BLOCK_SIZE != 0:
        raise ValueError(f"last dim {k} must be divisible by {NVFP4_BLOCK_SIZE} for NVFP4 block quantization")


def dequantize_nvfp4(
    packed: torch.Tensor, scales: torch.Tensor, global_scale: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Unpack fp4 e2m1 packed-uint8 values and apply the per-16-column e4m3 scale and the row scale.

    Each value decodes as ``e2m1 * float(e4m3 block scale) * row scale`` with fp32 intermediates and a single
    final rounding to ``dtype``; the work runs in row chunks of ``_DEQUANT_CHUNK_ELEMS`` elements to bound the
    transients.

    Args:
        packed: ``uint8`` (or ``int8``) tensor of shape ``[..., K // 2]`` holding two e2m1 values per byte
            (even column in the low nibble).
        scales: ``float8_e4m3fn`` tensor of shape ``[..., K // 16]``.
        global_scale: ``float32`` tensor of shape ``[...]`` (one value per row of ``packed``), broadcast
            over the row's blocks.
        dtype: Output dtype.

    Returns:
        Dequantized tensor of shape ``[..., K]`` in ``dtype``.
    """
    packed_u8 = packed.contiguous().view(torch.uint8)
    lead_shape = packed_u8.shape[:-1]
    k = packed_u8.shape[-1] * 2
    n_blocks = k // NVFP4_BLOCK_SIZE
    if scales.shape != (*lead_shape, n_blocks):
        raise ValueError(f"scales shape {tuple(scales.shape)} does not match packed {tuple(packed_u8.shape)}")
    if global_scale.shape != tuple(lead_shape):
        raise ValueError(f"global_scale shape {tuple(global_scale.shape)} must equal the row shape {tuple(lead_shape)}")
    if _HAS_TRITON and packed_u8.is_cuda:
        return triton_dequantize_nvfp4(packed_u8, scales, global_scale, dtype)
    rows = packed_u8.reshape(-1, k // 2)
    scale_rows = scales.reshape(-1, n_blocks)
    global_rows = global_scale.reshape(-1)
    out = torch.empty((rows.shape[0], k), dtype=dtype, device=packed_u8.device)
    # One gather over the 256-row byte table yields both e2m1 values per byte, interleaved (low, high) so
    # column indices match the original layout. An int32 index halves the index memory of ``.long()``.
    table = _get_cached_const("byte_table", _FP4_BYTE_TABLE, packed_u8.device, torch.bfloat16)
    step = max(1, _DEQUANT_CHUNK_ELEMS // k)
    for r0 in range(0, rows.shape[0], step):
        chunk = rows[r0 : r0 + step]
        pairs = torch.index_select(table, 0, chunk.reshape(-1).to(torch.int32))  # [n * K // 2, 2]
        fp4_vals = pairs.view(chunk.shape[0], n_blocks, NVFP4_BLOCK_SIZE).to(torch.float32)  # exact: |v| <= 6
        # Block scale times row scale, an fp32 intermediate (the e2m1 values are exact in fp32).
        scale = scale_rows[r0 : r0 + step].to(torch.float32) * global_rows[r0 : r0 + step].unsqueeze(-1)
        out[r0 : r0 + step] = (fp4_vals * scale.unsqueeze(-1)).view(chunk.shape[0], k).to(dtype)
    return out.view(*lead_shape, k)


def quantize_nvfp4(
    weight: torch.Tensor, *, global_scale: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize along the last dim to the packed NVFP4 layout used by ``dequantize_nvfp4``.

    Follows the ModelOpt convention ``global = amax / (6 * 448)``, ``block_scale = e4m3(amax(block) / 6 / global)``
    and ``code = round_to_e2m1(w / (block_scale * global))``, with one global scale per row unless
    ``global_scale`` is given (see ``quantize_nvfp4_modelopt`` for the per-tensor checkpoint convention).

    Args:
        weight: Floating-point tensor of shape ``[..., K]`` with ``K`` divisible by 16.
        global_scale: Optional ``float32`` tensor broadcastable to ``weight.shape[:-1]`` with the row scales
            to use instead of the per-row amax rule.

    Returns:
        Tuple of (``uint8`` packed codes ``[..., K // 2]``, ``float8_e4m3fn`` block scales ``[..., K // 16]``,
        ``float32`` row scales ``[...]``).
    """
    k = weight.shape[-1]
    _check_last_dim(k)
    w = weight.to(torch.float32)
    row_shape = w.shape[:-1]
    blocks = w.reshape(*row_shape, k // NVFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE)
    if global_scale is None:
        row_amax = w.abs().amax(dim=-1)  # [...]
        global_scale = torch.where(row_amax > 0, row_amax / (E2M1_MAX * E4M3_MAX), torch.ones_like(row_amax))
    else:
        global_scale = (
            torch.as_tensor(global_scale, dtype=torch.float32, device=w.device).expand(row_shape).contiguous()
        )
    block_amax = blocks.abs().amax(dim=-1)  # [..., K // 16]
    block_scale = block_amax / E2M1_MAX / global_scale.unsqueeze(-1)
    block_scale = block_scale.clamp(min=E4M3_MIN_SUBNORMAL, max=E4M3_MAX).to(torch.float8_e4m3fn)
    scale = block_scale.to(torch.float32) * global_scale.unsqueeze(-1)  # exact decode scale, [..., K // 16]
    scaled = blocks / scale.unsqueeze(-1)  # nominally in [-6, 6]; block-scale rounding can push |x| slightly past 6
    magnitude = torch.bucketize(
        scaled.abs().clamp(max=E2M1_MAX),
        _get_cached_const("midpoints", _FP4_E2M1_MIDPOINTS, w.device),
    ).to(torch.uint8)
    codes = torch.where(scaled < 0, magnitude | 8, magnitude).reshape(*row_shape, k)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)  # low nibble = even column
    return packed.contiguous(), block_scale.contiguous(), global_scale.contiguous()


def quantize_nvfp4_modelopt(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2-D ``[out, in]`` matrix with one tensor scale, as a ModelOpt NVFP4 checkpoint stores it.

    Returns:
        Tuple of (``weight``: ``uint8`` ``[out, in // 2]``, ``weight_scale``: ``float8_e4m3fn`` ``[out, in // 16]``,
        ``weight_scale_2``: 0-dim ``float32``). ``dequantize_nvfp4`` takes ``weight_scale_2`` expanded to one
        value per row.
    """
    amax = weight.to(torch.float32).abs().amax()
    tensor_scale = torch.where(amax > 0, amax / (E2M1_MAX * E4M3_MAX), torch.ones_like(amax))
    packed, block_scale, _ = quantize_nvfp4(weight, global_scale=tensor_scale)
    return packed, block_scale, tensor_scale.reshape(())


class _NVFP4Context(Protocol):
    """Autograd context retaining the 4 packed-weight tensors for backward."""

    @property
    def saved_tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...


class NVFP4GroupedMM(torch.autograd.Function):
    """Grouped GEMM over NVFP4-packed frozen weights with dequantization on the fly.

    Saves only the packed codes and scales for backward and re-dequantizes there, so the
    floating-point weight tensor is a transient in both passes instead of being kept alive
    by autograd. Weights are stored as ``[E, N, K]`` packed along ``K``, the natural
    dequantization output and the operand the backward GEMM needs directly
    (``grad_x = grad_out @ W``). The forward needs ``[E, K, N]``, which ``torch._grouped_mm``
    consumes as a transposed view (cuBLAS transB) without a contiguous copy.

    No weight gradient is produced: the base weights are frozen under LoRA.
    """

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        x: torch.Tensor,
        packed: torch.Tensor,
        scales: torch.Tensor,
        global_scale: torch.Tensor,
        offs: torch.Tensor,
    ) -> torch.Tensor:
        """Multiply activations grouped by expert by packed frozen weights.

        Args:
            x: Tensor of shape [tokens, in_dim], grouped contiguously by local expert.
            packed: ``uint8`` tensor of shape [local_experts, out_dim, in_dim // 2].
            scales: ``float8_e4m3fn`` tensor of shape [local_experts, out_dim, in_dim // 16].
            global_scale: ``float32`` tensor of shape [local_experts, out_dim].
            offs: Int32 tensor of shape [local_experts], holding cumulative token counts.
                All tensors must be on the same device.

        Returns:
            Tensor of shape [tokens, out_dim] with the activation dtype.
        """
        if _HAS_TRITON and x.is_cuda and packed.shape[0] <= 4096:
            out, tile_expert, tile_m_start, tile_m_end, block_m = triton_nvfp4_grouped_mm_fwd(
                x, packed, scales, global_scale, offs
            )
            ctx.use_triton = True  # type: ignore[attr-defined]
            ctx.block_m = block_m  # type: ignore[attr-defined]
            ctx.save_for_backward(packed, scales, global_scale, tile_expert, tile_m_start, tile_m_end)
            return out
        w_t = dequantize_nvfp4(packed, scales, global_scale, x.dtype)  # [E, N, K]
        out = torch._grouped_mm(x, w_t.transpose(-2, -1), offs=offs)
        ctx.use_triton = False  # type: ignore[attr-defined]
        ctx.save_for_backward(packed, scales, global_scale, offs)
        return out

    @staticmethod
    def backward(ctx: _NVFP4Context, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:
        """Backpropagate through the activations while keeping the packed base frozen.

        Args:
            grad_outputs: Exactly one gradient tensor of shape [tokens, out_dim] with the activation dtype,
                grouped by local expert like the forward input.

        Returns:
            Tuple of (grad_x of shape [tokens, in_dim] in the activation dtype, None for packed, scales,
            global_scale and offs, which receive no gradient).
        """
        (grad_out,) = grad_outputs
        if getattr(ctx, "use_triton", False):
            packed, scales, global_scale, tile_expert, tile_m_start, tile_m_end = ctx.saved_tensors  # type: ignore[misc]
            grad_x = triton_nvfp4_grouped_mm_bwd_dx(
                grad_out,
                packed,
                scales,
                global_scale,
                tile_expert,
                tile_m_start,
                tile_m_end,
                int(ctx.block_m),  # type: ignore[attr-defined]
            )
            return grad_x, None, None, None, None
        packed, scales, global_scale, offs = ctx.saved_tensors
        w_t = dequantize_nvfp4(packed, scales, global_scale, grad_out.dtype)  # [E, N, K] == W^T
        grad_x = torch._grouped_mm(grad_out.contiguous(), w_t, offs=offs)
        return grad_x, None, None, None, None


# Ordered positive e2m1 quantization levels for stochastic rounding.
_FP4_E2M1_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def swizzle_nvfp4_scales(scales: torch.Tensor) -> torch.Tensor:
    """Swizzle 2-D or 3-D NVFP4 block scales into the CuBLASLt ``SWIZZLE_32_4_4`` (128x4 tile) layout.

    Args:
        scales: ``float8_e4m3fn`` tensor of shape ``[M, K_blocks]`` or ``[E, M, K_blocks]``.

    Returns:
        Contiguous ``float8_e4m3fn`` tensor padded to multiples of ``(128, 4)`` and permuted into
        CuBLASLt's 32x4x4 blocked tile layout.
    """
    orig_ndim = scales.ndim
    if orig_ndim not in (2, 3):
        raise ValueError(f"swizzle_nvfp4_scales expects a 2-D or 3-D tensor, got shape {tuple(scales.shape)}")
    s = scales.unsqueeze(0) if orig_ndim == 2 else scales
    e, m, k = s.shape
    m_pad = ((m + 127) // 128) * 128
    k_pad = ((k + 3) // 4) * 4
    if m_pad != m or k_pad != k:
        padded = torch.zeros((e, m_pad, k_pad), dtype=s.dtype, device=s.device)
        padded[:, :m, :k] = s
    else:
        padded = s
    swizzled = (
        padded.view(e, m_pad // 128, 4, 32, k_pad // 4, 4).permute(0, 1, 4, 3, 2, 5).contiguous().view(e, m_pad, k_pad)
    )
    return swizzled.squeeze(0) if orig_ndim == 2 else swizzled


def quantize_nvfp4_activation(
    x: torch.Tensor,
    *,
    stochastic_rounding: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2-D activation or gradient tensor ``[M, K]`` to NVFP4 with swizzled block scales.

    Uses a single FP32 per-tensor scale and per-16-element ``float8_e4m3fn`` block scales
    (matching the ModelOpt / Blackwell ``BlockWise1x16`` + ``TensorWise`` recipe).

    Args:
        x: 2-D floating-point tensor of shape ``[M, K]`` with ``K`` divisible by 16.
        stochastic_rounding: When ``True``, applies unbiased stochastic rounding between adjacent
            e2m1 representable levels (recommended for NVFP4 backward gradients).

    Returns:
        Tuple of:
        - ``packed``: ``float4_e2m1fn_x2`` (or ``uint8`` if unavailable) tensor of shape ``[M, K // 2]``
        - ``swizzled_scales``: ``float8_e4m3fn`` tensor swizzled to ``SWIZZLE_32_4_4``
        - ``tensor_scale``: 1-element ``float32`` tensor scale ``amax / (6 * 448)``
    """
    if x.ndim != 2:
        raise ValueError(f"quantize_nvfp4_activation expects a 2-D tensor [M, K], got shape {tuple(x.shape)}")
    m, k = x.shape
    _check_last_dim(k)
    if _HAS_TRITON and x.is_cuda and not stochastic_rounding:
        return triton_quantize_nvfp4_activation(x)
    xf = x.to(torch.float32)
    amax = xf.abs().amax()
    tensor_scale = torch.where(amax > 0, amax / (E2M1_MAX * E4M3_MAX), torch.ones_like(amax))
    blocks = xf.reshape(m, k // NVFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE)
    block_amax = blocks.abs().amax(dim=-1)
    block_scale = (
        (block_amax / E2M1_MAX / tensor_scale).clamp(min=E4M3_MIN_SUBNORMAL, max=E4M3_MAX).to(torch.float8_e4m3fn)
    )
    eff_scale = block_scale.to(torch.float32) * tensor_scale
    scaled = blocks / eff_scale.unsqueeze(-1)
    abs_scaled = scaled.abs().clamp(max=E2M1_MAX)
    if stochastic_rounding:
        levels = _get_cached_const("levels", _FP4_E2M1_LEVELS, xf.device)
        # Find lower bracket index in [0, 6] so levels[lo] <= abs_scaled <= levels[lo + 1].
        hi_idx = torch.bucketize(abs_scaled, levels, right=False).clamp(min=1, max=7)
        lo_idx = hi_idx - 1
        lo_val = levels[lo_idx]
        hi_val = levels[hi_idx]
        prob_hi = (abs_scaled - lo_val) / (hi_val - lo_val).clamp_min(1e-12)
        choose_hi = torch.rand_like(prob_hi) < prob_hi
        magnitude = torch.where(choose_hi, hi_idx, lo_idx).to(torch.uint8)
    else:
        magnitude = torch.bucketize(
            abs_scaled,
            _get_cached_const("midpoints", _FP4_E2M1_MIDPOINTS, xf.device),
        ).to(torch.uint8)
    codes = torch.where(scaled < 0, magnitude | 8, magnitude).reshape(m, k)
    packed_u8 = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    packed = packed_u8.view(torch.float4_e2m1fn_x2) if hasattr(torch, "float4_e2m1fn_x2") else packed_u8
    return packed, swizzle_nvfp4_scales(block_scale.contiguous()), tensor_scale.reshape(1).to(torch.float32)


def can_use_nvfp4_scaled_mm(device: torch.device, k: int, n: int) -> bool:
    """Return whether Blackwell native NVFP4 ``torch.nn.functional.scaled_mm`` can run on ``device``.

    Checks CUDA Blackwell compute capability (>= 10.0), PyTorch ``float4_e2m1fn_x2`` + ``scaled_mm``
    API availability, and 16-element alignment on both ``k`` and ``n``.
    """
    if device.type != "cuda":
        return False
    if k <= 0 or n <= 0 or (k % NVFP4_BLOCK_SIZE) != 0 or (n % NVFP4_BLOCK_SIZE) != 0:
        return False
    if not hasattr(torch, "float4_e2m1fn_x2"):
        return False
    if not (hasattr(F, "scaled_mm") and hasattr(F, "ScalingType") and hasattr(F, "SwizzleType")):
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 10


def _nvfp4_scaled_mm_2d(
    x_2d: torch.Tensor,
    w_packed_u8: torch.Tensor,
    w_scales_swizzled: torch.Tensor,
    w_tensor_scale: torch.Tensor,
    *,
    stochastic_rounding: bool = False,
) -> torch.Tensor:
    """Execute one 2-D Blackwell native NVFP4 GEMM ``x_2d @ W^T`` via ``torch.nn.functional.scaled_mm``."""
    x_fp4, x_scales_sw, x_tensor_scale = quantize_nvfp4_activation(x_2d, stochastic_rounding=stochastic_rounding)
    w_fp4 = w_packed_u8.view(torch.float4_e2m1fn_x2)
    out = F.scaled_mm(
        x_fp4,
        w_fp4.t(),
        scale_a=[x_scales_sw, x_tensor_scale],
        scale_recipe_a=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        scale_b=[w_scales_swizzled, w_tensor_scale.reshape(1).to(torch.float32)],
        scale_recipe_b=[F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        output_dtype=x_2d.dtype,
    )
    return out


class NVFP4LinearMM(torch.autograd.Function):
    """2-D linear projection ``x @ W^T`` over a frozen NVFP4-packed weight matrix ``W [N, K]``.

    Supports two execution paths without ever keeping a dequantized floating-point weight alive
    across forward and backward:

    - ``use_fp4_tc=True`` (Blackwell SM100/SM120): quantizes activations on the fly and runs
      native FP4 Tensor Core ``torch.nn.functional.scaled_mm`` in forward. In backward, when
      ``backward_mode="quantized"`` and transposed NVFP4 buffers ``(w_t_packed, w_t_scales_sw,
      w_t_tensor_scale)`` are supplied, ``grad_x = grad_out @ W`` also runs on FP4 Tensor Cores
      with optional stochastic rounding; otherwise ``W`` is dequantized transiently to
      ``grad_out.dtype`` for exact high-precision ``dgrad``.
    - ``use_fp4_tc=False`` (universal fallback for Hopper/Ampere/CPU or unaligned shapes):
      dequantizes ``W`` transiently in both forward and backward.

    No weight gradient is computed because ``W`` is frozen (e.g. the frozen core ``L`` of QFuRA).
    """

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        x: torch.Tensor,
        packed: torch.Tensor,
        scales: torch.Tensor,
        global_scale: torch.Tensor,
        scales_swizzled: torch.Tensor | None,
        tensor_scale: torch.Tensor | None,
        t_packed: torch.Tensor | None,
        t_scales_swizzled: torch.Tensor | None,
        t_tensor_scale: torch.Tensor | None,
        use_fp4_tc: bool,
        quantized_backward: bool,
        stochastic_rounding: bool,
    ) -> torch.Tensor:
        """Compute ``x @ W^T`` for 2-D ``x [M, K]`` and frozen NVFP4 ``W [N, K]``."""
        if use_fp4_tc and scales_swizzled is not None and tensor_scale is not None:
            out = _nvfp4_scaled_mm_2d(x, packed, scales_swizzled, tensor_scale, stochastic_rounding=False)
        else:
            w = dequantize_nvfp4(packed, scales, global_scale, x.dtype)  # [N, K]
            out = F.linear(x, w)
        ctx.use_fp4_tc = use_fp4_tc  # type: ignore[attr-defined]
        ctx.quantized_backward = quantized_backward  # type: ignore[attr-defined]
        ctx.stochastic_rounding = stochastic_rounding  # type: ignore[attr-defined]
        ctx.save_for_backward(
            packed,
            scales,
            global_scale,
            t_packed if t_packed is not None else packed.new_empty(0),
            t_scales_swizzled if t_scales_swizzled is not None else scales.new_empty(0),
            t_tensor_scale if t_tensor_scale is not None else global_scale.new_empty(0),
        )
        return out

    @staticmethod
    def backward(ctx: FunctionCtx, *grad_outputs: torch.Tensor):
        """Compute ``grad_x = grad_out @ W`` while keeping ``W`` frozen."""
        (grad_out,) = grad_outputs
        packed, scales, global_scale, t_packed, t_scales_swizzled, t_tensor_scale = ctx.saved_tensors
        if (
            ctx.use_fp4_tc  # type: ignore[attr-defined]
            and ctx.quantized_backward  # type: ignore[attr-defined]
            and t_packed.numel() > 0
            and can_use_nvfp4_scaled_mm(grad_out.device, grad_out.shape[-1], packed.shape[-1] * 2)
        ):
            grad_x = _nvfp4_scaled_mm_2d(
                grad_out.contiguous(),
                t_packed,
                t_scales_swizzled,
                t_tensor_scale,
                stochastic_rounding=bool(ctx.stochastic_rounding),  # type: ignore[attr-defined]
            )
        else:
            w = dequantize_nvfp4(packed, scales, global_scale, grad_out.dtype)  # [N, K]
            grad_x = torch.matmul(grad_out, w)
        return (grad_x,) + (None,) * 11


def nvfp4_linear(
    x: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    scales_swizzled: torch.Tensor | None = None,
    tensor_scale: torch.Tensor | None = None,
    t_packed: torch.Tensor | None = None,
    t_scales_swizzled: torch.Tensor | None = None,
    t_tensor_scale: torch.Tensor | None = None,
    compute_mode: Literal["auto", "fp4_tc", "dequant"] = "auto",
    backward_mode: Literal["dequantized", "quantized"] = "dequantized",
    stochastic_rounding: bool = True,
) -> torch.Tensor:
    """Apply frozen NVFP4 matrix ``W [N, K]`` to ``x [..., K]`` returning ``[..., N]``."""
    orig_shape = x.shape
    k = orig_shape[-1]
    n = packed.shape[0]
    x_2d = x.reshape(-1, k).contiguous()
    if compute_mode == "dequant":
        use_fp4_tc = False
    elif compute_mode == "fp4_tc":
        if not can_use_nvfp4_scaled_mm(x_2d.device, k, n):
            raise RuntimeError(
                f"nvfp4_compute_mode='fp4_tc' requires a Blackwell CUDA GPU (SM >= 10.0) and "
                f"16-aligned dims, got device={x_2d.device}, K={k}, N={n}"
            )
        use_fp4_tc = True
    elif compute_mode == "auto":
        use_fp4_tc = (
            scales_swizzled is not None and tensor_scale is not None and can_use_nvfp4_scaled_mm(x_2d.device, k, n)
        )
    else:
        raise ValueError(f"Unsupported nvfp4 compute_mode: {compute_mode!r}")

    out_2d = NVFP4LinearMM.apply(
        x_2d,
        packed,
        scales,
        global_scale,
        scales_swizzled,
        tensor_scale,
        t_packed,
        t_scales_swizzled,
        t_tensor_scale,
        use_fp4_tc,
        backward_mode == "quantized",
        stochastic_rounding,
    )
    return out_2d.reshape(*orig_shape[:-1], n)

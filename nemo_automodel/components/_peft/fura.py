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

"""NVFP4-native QFuRA (Full-Rank Parameter-Efficient Fine-Tuning with Spectral Preconditioning).

Implements the 2-core Block Tensor-Train (BTT) factorization ``W = L S R`` introduced in
*FuRA: Full-Rank Parameter-Efficient Fine-Tuning with Spectral Preconditioning* (Zhao et al.,
UC Santa Barbara & Amazon Lab126, arXiv:2605.22869) with native Blackwell NVFP4 storage and
computation for the frozen large core ``L``.

Key architectural optimization for NVFP4-native execution under the paper default
(``decomp_mode="output_one_block"``, ``m = 1``, ``a = out_features``, ``n * b = in_features``):
applying the diagonal singular values ``S`` to the compact intermediate activation
``z = (x R) * S`` rather than scaling the frozen weight ``L * S`` leaves ``L`` completely
unmodified in NVFP4 format, enabling direct Blackwell FP4 Tensor Core ``scaled_mm`` execution
in forward (and optionally backward) without ever materializing a full-precision ``L``.
"""

from __future__ import annotations

import logging
import math
from typing import Literal

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor

from nemo_automodel.components._peft.module_matcher import ModuleMatcher
from nemo_automodel.components.models.common.lm_head import LMHead
from nemo_automodel.components.moe.layers import GroupedExperts, GroupedExpertsDeepEP, GroupedExpertsTE
from nemo_automodel.components.moe.mok_experts import GroupedExpertsMoK
from nemo_automodel.components.quantization.nvfp4 import (
    NVFP4_BLOCK_SIZE,
    dequantize_nvfp4,
    nvfp4_linear,
    quantize_nvfp4_modelopt,
    swizzle_nvfp4_scales,
)
from nemo_automodel.shared.peft_config import PeftConfig, QFuRAConfig
from nemo_automodel.shared.utils import dtype_from_str

logger = logging.getLogger(__name__)

VALID_DECOMP_MODES = ("output_one_block", "input_one_block", "square")
VALID_TRAIN_POSITIONS = ("small", "large", "both")
VALID_S_MERGED_TO = ("keep_trainable", "keep_frozen", "frozen", "trainable", "output", "input", "split")
VALID_CONVERT_MODES = ("svd", "qr")

# Suffixes of trainable QFuRA adapter parameters (excludes frozen NVFP4 storage buffers/params).
QFURA_TRAINABLE_PARAM_NAMES = frozenset(
    {
        "fura_r",
        "fura_l",
        "fura_s",
        "fura_gate_and_up_r",
        "fura_gate_and_up_s",
        "fura_down_r",
        "fura_down_s",
    }
)


def is_qfura_trainable_param(param_name: str) -> bool:
    """Return whether a parameter FQN refers to a QFuRA trainable adapter tensor.

    Frozen NVFP4 storage tensors (``*_nvfp4``, ``*_scales``, ``*_global``, ``*_scales_sw``,
    ``*_tensor_scale``) are explicitly excluded.
    """
    leaf = param_name.rsplit(".", 1)[-1]
    return leaf in QFURA_TRAINABLE_PARAM_NAMES


def closest_factor_pair(
    d: int,
    *,
    max_block_size: int | None = None,
    align_to: int = 1,
) -> tuple[int, int]:
    """Factorize ``d = n * b`` with ``n`` blocks of size ``b`` as balanced as possible.

    When ``max_block_size`` is set, picks the largest divisor ``b <= max_block_size`` (preferring
    multiples of ``align_to`` when available). Otherwise returns the closest factor pair
    ``(n, b)`` with ``n <= b`` (matching the FuRA paper's ``b ≈ sqrt(d)`` default).

    Args:
        d: Positive integer dimension to factorize.
        max_block_size: Optional upper bound on block size ``b``.
        align_to: Preferred alignment divisor for ``b`` (e.g. 16 for NVFP4/grouped_mm).

    Returns:
        Tuple ``(n, b)`` satisfying ``n * b == d``.
    """
    if d <= 0:
        raise ValueError(f"Dimension to factorize must be positive, got {d}")
    if max_block_size is not None:
        if max_block_size <= 0:
            raise ValueError(f"max_block_size must be positive, got {max_block_size}")
        cap = min(d, max_block_size)
        if align_to > 1:
            for b in range((cap // align_to) * align_to, 0, -align_to):
                if d % b == 0:
                    return d // b, b
        for b in range(cap, 0, -1):
            if d % b == 0:
                return d // b, b
        return d, 1

    root = math.isqrt(d)
    best_a, best_b = 1, d
    best_diff = d - 1
    for a in range(1, root + 1):
        if d % a == 0:
            b = d // a
            diff = abs(b - a)
            if diff < best_diff:
                best_a, best_b, best_diff = a, b, diff
    # If align_to > 1 and best_b is not aligned, check whether a nearby aligned factor exists.
    if align_to > 1 and (best_b % align_to) != 0 and (d % align_to) == 0:
        aligned_best: tuple[int, int] | None = None
        aligned_diff = d
        for b in range(align_to, d + 1, align_to):
            if d % b == 0:
                a = d // b
                diff = abs(b - a)
                if diff < aligned_diff:
                    aligned_diff = diff
                    aligned_best = (a, b)
        if aligned_best is not None:
            return aligned_best
    return best_a, best_b


def resolve_fura_trainable_sides(
    left_size: int,
    right_size: int,
    train_position: Literal["small", "large", "both"],
) -> tuple[bool, bool]:
    """Determine ``(train_left, train_right)`` from core element counts and ``train_position``."""
    if train_position not in VALID_TRAIN_POSITIONS:
        raise ValueError(f"train_position must be one of {VALID_TRAIN_POSITIONS}, got {train_position!r}")
    if train_position == "both":
        return True, True
    if train_position == "small":
        train_left = left_size <= right_size
        return train_left, not train_left
    train_left = left_size >= right_size
    return train_left, not train_left


def resolve_fura_s_merged_to(
    train_position: Literal["small", "large", "both"],
    s_merged_to: str | None,
    left_size: int,
    right_size: int,
) -> str:
    """Resolve ``s_merged_to`` aliases (``frozen``/``trainable``) into canonical placements."""
    if s_merged_to is None:
        s_merged_to = "split" if train_position == "both" else "keep_trainable"
    if s_merged_to not in VALID_S_MERGED_TO:
        raise ValueError(f"s_merged_to must be one of {VALID_S_MERGED_TO}, got {s_merged_to!r}")
    if s_merged_to in ("output", "input", "split", "keep_frozen", "keep_trainable"):
        return s_merged_to
    train_left, train_right = resolve_fura_trainable_sides(left_size, right_size, train_position)
    if train_left and train_right:
        raise ValueError("s_merged_to='frozen'/'trainable' is invalid when train_position='both'")
    if s_merged_to == "trainable":
        return "output" if train_left else "input"
    return "input" if train_left else "output"


def _canonicalize_svd_signs(
    u: torch.Tensor,
    vh: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Make SVD singular-vector signs deterministic across devices and solvers.

    Flips each singular pair ``(u[:, j], vh[j, :])`` so the largest-magnitude element of
    ``u[:, j]`` is non-negative. This guarantees that re-running block-SVD on a base checkpoint
    at adapter resume time produces the exact same frozen ``L`` basis.
    """
    # u: [B, a, r], vh: [B, r, b]
    max_idx = u.abs().argmax(dim=1, keepdim=True)  # [B, 1, r]
    pivots = u.gather(1, max_idx)  # [B, 1, r]
    signs = torch.where(pivots < 0, -1.0, 1.0).to(u.dtype)  # [B, 1, r]
    return u * signs, vh * signs.transpose(-2, -1)


def _robust_svd(blocks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute thin SVD with automatic fallback to gesvd/CPU if cuSOLVER Jacobi fails to converge."""
    try:
        return torch.linalg.svd(blocks, full_matrices=False)
    except torch._C._LinAlgError:
        if blocks.is_cuda:
            try:
                return torch.linalg.svd(blocks, full_matrices=False, driver="gesvd")
            except torch._C._LinAlgError:
                u, s, vh = torch.linalg.svd(blocks.cpu().to(torch.float64), full_matrices=False)
                return (
                    u.to(device=blocks.device, dtype=torch.float32),
                    s.to(device=blocks.device, dtype=torch.float32),
                    vh.to(device=blocks.device, dtype=torch.float32),
                )
        u, s, vh = torch.linalg.svd(blocks.to(torch.float64), full_matrices=False)
        return u.to(torch.float32), s.to(torch.float32), vh.to(torch.float32)


@torch.no_grad()
def fast_block_svd(blocks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact full-rank batched SVD for blocks ``[B, a, b]`` with deterministic signs.

    For tall blocks (``a >= 2 * b``), normalizes each block by its infinity norm and computes
    ``U, S, Vh`` via the tiny ``b x b`` Gram matrix ``G = A^T A`` + ``torch.linalg.eigh``
    (~200x faster than cuSOLVER Jacobi SVD on GPU), automatically falling back to
    ``torch.linalg.svd`` for any ill-conditioned block (``s_min <= 1e-4 * s_max`` or zero block)
    to guarantee machine-precision orthonormality.

    Args:
        blocks: Floating-point tensor of shape ``[B, a, b]``.

    Returns:
        Tuple ``(U, S, Vh)`` in ``float32`` with shapes ``[B, a, r]``, ``[B, r]``, ``[B, r, b]``
        where ``r = min(a, b)``, singular values in descending order, and deterministic signs.
    """
    orig_blocks = blocks.to(torch.float32)
    _, a, b = orig_blocks.shape
    block_scale = orig_blocks.abs().amax(dim=(-2, -1), keepdim=True)  # [B, 1, 1]
    nonzero = (block_scale > 0).squeeze(-1).squeeze(-1)
    safe_scale = block_scale.clamp_min(1e-30)
    scaled = orig_blocks / safe_scale

    if a >= 2 * b and b > 0:
        gram = torch.bmm(scaled.transpose(-2, -1), scaled)  # [B, b, b]
        eigvals, v = torch.linalg.eigh(gram)
        eigvals = eigvals.flip(-1)
        v = v.flip(-1)
        s = eigvals.clamp_min(0.0).sqrt()  # [B, b]
        s_max = s[:, :1].clamp_min(1e-12)
        cond_ok = (s[:, -1:] > s_max * 1e-2).squeeze(-1) & (s[:, 0] > 0) & nonzero
        u = torch.bmm(scaled, v) / s.clamp_min(1e-12).unsqueeze(1)
        vh = v.transpose(-2, -1)
        if not cond_ok.all():
            bad_idx = (~cond_ok).nonzero(as_tuple=False).squeeze(-1)
            u_bad, s_bad, vh_bad = _robust_svd(scaled[bad_idx])
            u[bad_idx] = u_bad
            s[bad_idx] = s_bad
            vh[bad_idx] = vh_bad
    else:
        u, s, vh = _robust_svd(scaled)
    s = s * block_scale.squeeze(-1)
    u, vh = _canonicalize_svd_signs(u, vh)
    return u, s.clamp_min(0.0), vh


@torch.no_grad()
def _qr_decompose_blocks(blocks: torch.Tensor, use_rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-block QR/LQ factorization matching the reference FuRA ``convert_mode='qr'`` path."""
    _, a, b = blocks.shape
    if a >= b:
        qp, rp = torch.linalg.qr(blocks.transpose(-1, -2), mode="reduced")
        l_used = rp.transpose(-1, -2)[:, :, :use_rank]
        r_used = qp.transpose(-1, -2)[:, :use_rank, :]
    else:
        q, r = torch.linalg.qr(blocks, mode="reduced")
        l_used = q[:, :, :use_rank]
        r_used = r[:, :use_rank, :]
    return l_used.contiguous(), r_used.contiguous()


def _pin_packed_storage_dtype(param: nn.Parameter) -> None:
    """Prevent Automodel's generic dtype casts from corrupting packed NVFP4 parameters."""
    orig_dtype = param.dtype

    def _keep_dtype(tensor: torch.Tensor) -> torch.Tensor:
        return tensor if tensor.dtype == orig_dtype else tensor.to(dtype=orig_dtype)

    param._keep_storage_dtype = orig_dtype  # type: ignore[attr-defined]


class LinearQFuRA(nn.Module):
    """Linear layer reparameterized by 2-core Block Tensor-Train with NVFP4-native frozen core.

    Canonical BTT dimensions for weight ``W [out_features, in_features]``:
      - ``out_features = m * a``, ``in_features = n * b``, ``rank <= min(a, b)``
      - ``fura_r``: ``[n, b, m * rank]`` (small input core; trainable under default ``output_one_block``)
      - ``fura_s``: ``[m, n, rank]`` (block-wise singular values; trainable under ``keep_trainable``)
      - Frozen large core ``L``: logically ``[m, n * rank, a]``. Under ``output_one_block``
        (``m = 1, a = out_features``) with ``quant_format="nvfp4"``, ``L`` is stored in checkpoint
        orientation ``[out_features, n * rank]`` as packed NVFP4 (``fura_l_nvfp4`` ``uint8``,
        ``fura_l_scales`` ``float8_e4m3fn``, ``fura_l_global`` ``float32``), plus swizzled scales
        for native Blackwell ``scaled_mm``.

    Supports both immediate initialization (from materialized ``nn.Linear``) and deferred meta-device
    initialization (checkpoint loads into temporary ``weight``, then ``init_fura_from_weights()``
    performs block-SVD + NVFP4 quantization and frees the dense weight).
    """

    def __init__(
        self,
        orig_linear: nn.Linear,
        *,
        decomp_mode: Literal["output_one_block", "input_one_block", "square"] = "output_one_block",
        rank: int | Literal["full"] = "full",
        train_position: Literal["small", "large", "both"] = "small",
        s_merged_to: str = "keep_trainable",
        convert_mode: Literal["svd", "qr"] = "svd",
        quant_format: Literal["nvfp4", "none"] = "nvfp4",
        nvfp4_compute_mode: Literal["auto", "fp4_tc", "dequant"] = "auto",
        nvfp4_backward_mode: Literal["dequantized", "quantized"] = "dequantized",
        nvfp4_stochastic_rounding: bool = True,
        max_block_size: int | None = None,
        fura_dtype: torch.dtype | str | None = None,
        train_bias: bool = False,
        layer_name: str | None = None,
        defer_init: bool | None = None,
    ) -> None:
        """Build a ``LinearQFuRA`` module from ``orig_linear``."""
        super().__init__()
        if not isinstance(orig_linear, nn.Linear):
            raise TypeError(f"LinearQFuRA expects nn.Linear, got {type(orig_linear).__name__}")
        if decomp_mode not in VALID_DECOMP_MODES:
            raise ValueError(f"decomp_mode must be one of {VALID_DECOMP_MODES}, got {decomp_mode!r}")
        if convert_mode not in VALID_CONVERT_MODES:
            raise ValueError(f"convert_mode must be one of {VALID_CONVERT_MODES}, got {convert_mode!r}")
        if quant_format not in ("nvfp4", "none"):
            raise ValueError(f"quant_format must be 'nvfp4' or 'none', got {quant_format!r}")

        self.in_features = orig_linear.in_features
        self.out_features = orig_linear.out_features
        self.decomp_mode = decomp_mode
        self.train_position = train_position
        self.s_merged_to_cfg = s_merged_to
        self.convert_mode = convert_mode
        self.quant_format = quant_format
        self.nvfp4_compute_mode = nvfp4_compute_mode
        self.nvfp4_backward_mode = nvfp4_backward_mode
        self.nvfp4_stochastic_rounding = bool(nvfp4_stochastic_rounding)
        self.train_bias = bool(train_bias)
        self._layer_name = layer_name

        # Align input blocks to 16 when quantizing to NVFP4 so n*rank is divisible by 16.
        align_in = NVFP4_BLOCK_SIZE if (quant_format == "nvfp4" and self.in_features % NVFP4_BLOCK_SIZE == 0) else 1
        out_blocks, out_block_size = closest_factor_pair(self.out_features, max_block_size=max_block_size)
        in_blocks, in_block_size = closest_factor_pair(
            self.in_features, max_block_size=max_block_size, align_to=align_in
        )
        if decomp_mode == "output_one_block":
            self.m, self.a = 1, self.out_features
            self.n, self.b = in_blocks, in_block_size
        elif decomp_mode == "input_one_block":
            self.m, self.a = out_blocks, out_block_size
            self.n, self.b = 1, self.in_features
        else:
            self.m, self.a = out_blocks, out_block_size
            self.n, self.b = in_blocks, in_block_size

        max_rank = min(self.a, self.b)
        if rank == "full":
            self.rank = max_rank
        elif isinstance(rank, int) and rank > 0:
            self.rank = min(rank, max_rank)
        else:
            raise ValueError(f"rank must be 'full' or a positive integer, got {rank!r}")

        left_numel = self.m * self.n * self.rank * self.a
        right_numel = self.n * self.b * self.m * self.rank
        self.train_left, self.train_right = resolve_fura_trainable_sides(left_numel, right_numel, train_position)
        self.s_merged_to = (
            None
            if convert_mode == "qr"
            else resolve_fura_s_merged_to(train_position, s_merged_to, left_numel, right_numel)
        )
        self.has_s = self.s_merged_to in ("keep_trainable", "keep_frozen")
        self.train_s = self.s_merged_to == "keep_trainable"

        # NVFP4 quantization applies to the frozen large core when contraction dim is divisible by 16.
        if quant_format == "nvfp4":
            if self.train_left and self.train_right:
                raise ValueError("quant_format='nvfp4' requires one frozen core (train_position != 'both')")
            self.frozen_side: Literal["left", "right"] | None = "right" if self.train_left else "left"
            frozen_k = self.n * self.rank if self.frozen_side == "left" else self.b
            self._use_nvfp4 = (frozen_k % NVFP4_BLOCK_SIZE) == 0
            if not self._use_nvfp4:
                logger.debug(
                    "LinearQFuRA(%s): frozen contraction dim %d not divisible by %d; keeping core in floating point.",
                    layer_name or "",
                    frozen_k,
                    NVFP4_BLOCK_SIZE,
                )
        else:
            self.frozen_side = None
            self._use_nvfp4 = False

        base_dtype = orig_linear.weight.dtype
        if isinstance(fura_dtype, str):
            fura_dtype = dtype_from_str(fura_dtype)
        self.fura_dtype = fura_dtype or base_dtype
        device = orig_linear.weight.device

        # Allocate trainable core(s) and singular values.
        if self.train_right or not (self._use_nvfp4 and self.frozen_side == "right"):
            self.fura_r: nn.Parameter | None = nn.Parameter(
                torch.empty(self.n, self.b, self.m * self.rank, device=device, dtype=self.fura_dtype),
                requires_grad=self.train_right,
            )
        else:
            self.register_parameter("fura_r", None)

        if self.train_left or not (self._use_nvfp4 and self.frozen_side == "left"):
            self.fura_l: nn.Parameter | None = nn.Parameter(
                torch.empty(self.m, self.n * self.rank, self.a, device=device, dtype=self.fura_dtype),
                requires_grad=self.train_left,
            )
        else:
            self.register_parameter("fura_l", None)

        if self.has_s:
            self.fura_s: nn.Parameter | None = nn.Parameter(
                torch.ones(self.m, self.n, self.rank, device=device, dtype=self.fura_dtype),
                requires_grad=self.train_s,
            )
        else:
            self.register_parameter("fura_s", None)

        # Allocate NVFP4 storage buffers/parameters for the frozen core.
        if self._use_nvfp4:
            if self.frozen_side == "left":
                # Stored as [m * a, n * rank] packed along n * rank (exact [out_features, n*rank] when m=1).
                rows, cols = self.m * self.a, self.n * self.rank
            else:
                # Frozen right core stored as [n * m * rank, b] packed along b.
                rows, cols = self.n * self.m * self.rank, self.b
            self._nvfp4_rows = rows
            self._nvfp4_cols = cols
            self.register_buffer(
                "fura_l_nvfp4",
                torch.empty((rows, cols // 2), dtype=torch.uint8, device=device),
                persistent=False,
            )
            self.register_buffer(
                "fura_l_scales",
                torch.empty((rows, cols // NVFP4_BLOCK_SIZE), dtype=torch.float8_e4m3fn, device=device),
                persistent=False,
            )
            self.register_buffer(
                "fura_l_global",
                torch.empty((rows,), dtype=torch.float32, device=device),
                persistent=False,
            )
            sw_rows = ((rows + 127) // 128) * 128
            sw_cols = (((cols // NVFP4_BLOCK_SIZE) + 3) // 4) * 4
            self.register_buffer(
                "fura_l_scales_sw",
                torch.empty((sw_rows, sw_cols), dtype=torch.float8_e4m3fn, device=device),
                persistent=False,
            )
            self.register_buffer(
                "fura_l_tensor_scale",
                torch.ones((1,), dtype=torch.float32, device=device),
                persistent=False,
            )
            if (
                self.nvfp4_backward_mode == "quantized"
                and self.frozen_side == "left"
                and self.m == 1
                and (rows % NVFP4_BLOCK_SIZE) == 0
            ):
                t_sw_rows = ((cols + 127) // 128) * 128
                t_sw_cols = (((rows // NVFP4_BLOCK_SIZE) + 3) // 4) * 4
                self.register_buffer(
                    "fura_l_t_nvfp4",
                    torch.empty((cols, rows // 2), dtype=torch.uint8, device=device),
                    persistent=False,
                )
                self.register_buffer(
                    "fura_l_t_scales_sw",
                    torch.empty((t_sw_rows, t_sw_cols), dtype=torch.float8_e4m3fn, device=device),
                    persistent=False,
                )
                self.register_buffer(
                    "fura_l_t_tensor_scale",
                    torch.ones((1,), dtype=torch.float32, device=device),
                    persistent=False,
                )
            else:
                self.fura_l_t_nvfp4 = None
                self.fura_l_t_scales_sw = None
                self.fura_l_t_tensor_scale = None
        else:
            self.fura_l_nvfp4 = None
            self.fura_l_scales = None
            self.fura_l_global = None
            self.fura_l_scales_sw = None
            self.fura_l_tensor_scale = None
            self.fura_l_t_nvfp4 = None
            self.fura_l_t_scales_sw = None
            self.fura_l_t_tensor_scale = None

        if orig_linear.bias is not None:
            self.bias: nn.Parameter | None = nn.Parameter(
                orig_linear.bias.detach().clone(), requires_grad=self.train_bias
            )
        else:
            self.register_parameter("bias", None)

        self._fura_initialized = False
        should_defer = orig_linear.weight.is_meta if defer_init is None else bool(defer_init)
        if should_defer:
            # Retain base weight so standard checkpoint loading populates it before SVD.
            w_placeholder = (
                torch.empty_like(orig_linear.weight)
                if orig_linear.weight.is_meta
                else orig_linear.weight.detach().clone()
            )
            self.weight: nn.Parameter | None = nn.Parameter(w_placeholder, requires_grad=False)
        else:
            self.register_parameter("weight", None)
            self._init_from_dense_weight(orig_linear.weight.detach())

    def _apply(self, fn, recurse: bool = True):
        """Keep packed NVFP4 buffers in their exact storage dtypes across model-wide dtype casts."""
        nvfp4_buf_dtypes = {
            name: buf.dtype
            for name in (
                "fura_l_nvfp4",
                "fura_l_scales",
                "fura_l_global",
                "fura_l_scales_sw",
                "fura_l_tensor_scale",
                "fura_l_t_nvfp4",
                "fura_l_t_scales_sw",
                "fura_l_t_tensor_scale",
            )
            if (buf := self._buffers.get(name)) is not None
        }
        result = super()._apply(fn, recurse=recurse)
        for name, expected_dtype in nvfp4_buf_dtypes.items():
            buf = self._buffers.get(name)
            if buf is not None and buf.dtype != expected_dtype:
                self._buffers[name] = buf.to(dtype=expected_dtype)
        return result

    def qfura_trainable_param_names(self) -> set[str]:
        """Return local parameter names that should be trainable for this QFuRA layer."""
        names: set[str] = set()
        if self.train_right and self.fura_r is not None:
            names.add("fura_r")
        if self.train_left and self.fura_l is not None:
            names.add("fura_l")
        if self.train_s and self.fura_s is not None:
            names.add("fura_s")
        if self.train_bias and self.bias is not None:
            names.add("bias")
        return names

    @torch.no_grad()
    def _init_from_dense_weight(self, weight: torch.Tensor) -> None:
        """Decompose ``weight [out_features, in_features]`` into BTT cores and quantize frozen core."""
        local_w = weight.to_local() if isinstance(weight, DTensor) else weight
        target_device = local_w.device
        # Run SVD on CUDA when available for speed even if weights were staged on CPU.
        compute_device = (
            torch.device("cuda", torch.cuda.current_device())
            if (not local_w.is_cuda and torch.cuda.is_available())
            else target_device
        )
        w_work = local_w.to(device=compute_device, dtype=torch.float32)

        # Reshape [m*a, n*b] -> [m*n, a, b]
        blocks = (
            w_work.reshape(self.m, self.a, self.n, self.b).permute(0, 2, 1, 3).reshape(self.m * self.n, self.a, self.b)
        )
        use_rank = min(self.rank, min(self.a, self.b))
        core_l = torch.zeros(self.m * self.n, self.a, self.rank, device=compute_device, dtype=torch.float32)
        core_r = torch.zeros(self.m * self.n, self.rank, self.b, device=compute_device, dtype=torch.float32)

        if self.convert_mode == "qr":
            l_used, r_used = _qr_decompose_blocks(blocks, use_rank)
            core_l[:, :, :use_rank] = l_used
            core_r[:, :use_rank, :] = r_used
        else:
            u, s, vh = fast_block_svd(blocks)
            u_used = u[:, :, :use_rank]
            vh_used = vh[:, :use_rank, :]
            s_used = s[:, :use_rank]
            if self.s_merged_to in ("keep_trainable", "keep_frozen"):
                core_l[:, :, :use_rank] = u_used
                core_r[:, :use_rank, :] = vh_used
                s_keep = torch.zeros(self.m * self.n, self.rank, device=compute_device, dtype=torch.float32)
                s_keep[:, :use_rank] = s_used
                assert self.fura_s is not None
                s_target = s_keep.reshape(self.m, self.n, self.rank).to(
                    device=self.fura_s.device, dtype=self.fura_s.dtype
                )
                self._copy_into_param(self.fura_s, s_target)
            elif self.s_merged_to == "split":
                sqrt_s = s_used.sqrt()
                core_l[:, :, :use_rank] = u_used * sqrt_s.unsqueeze(1)
                core_r[:, :use_rank, :] = sqrt_s.unsqueeze(-1) * vh_used
            elif self.s_merged_to == "output":
                core_l[:, :, :use_rank] = u_used * s_used.unsqueeze(1)
                core_r[:, :use_rank, :] = vh_used
            else:
                core_l[:, :, :use_rank] = u_used
                core_r[:, :use_rank, :] = s_used.unsqueeze(-1) * vh_used

        core_l_4d = core_l.reshape(self.m, self.n, self.a, self.rank)
        core_r_4d = core_r.reshape(self.m, self.n, self.rank, self.b)
        packed_l = core_l_4d.permute(0, 1, 3, 2).reshape(self.m, self.n * self.rank, self.a)
        packed_r = core_r_4d.permute(1, 3, 0, 2).reshape(self.n, self.b, self.m * self.rank)

        if self.fura_r is not None:
            self._copy_into_param(self.fura_r, packed_r.to(device=self.fura_r.device, dtype=self.fura_r.dtype))
        if self.fura_l is not None:
            self._copy_into_param(self.fura_l, packed_l.to(device=self.fura_l.device, dtype=self.fura_l.dtype))

        if self._use_nvfp4:
            assert self.fura_l_nvfp4 is not None
            assert self.fura_l_scales is not None
            assert self.fura_l_global is not None
            assert self.fura_l_scales_sw is not None
            assert self.fura_l_tensor_scale is not None
            if self.frozen_side == "left":
                # Transpose [m, n*r, a] -> [m*a, n*r] so contraction dim n*r is contiguous last axis.
                frozen_2d = packed_l.permute(0, 2, 1).reshape(self.m * self.a, self.n * self.rank).contiguous()
            else:
                # Transpose [n, b, m*r] -> [n*m*r, b] so contraction dim b is contiguous last axis.
                frozen_2d = packed_r.permute(0, 2, 1).reshape(self.n * self.m * self.rank, self.b).contiguous()
            q_packed, q_scales, q_tensor_scale = quantize_nvfp4_modelopt(frozen_2d)
            q_global = q_tensor_scale.expand(frozen_2d.shape[0]).contiguous()
            q_scales_sw = swizzle_nvfp4_scales(q_scales)
            buf_device = self.fura_l_nvfp4.device
            self.fura_l_nvfp4.copy_(q_packed.to(device=buf_device))
            self.fura_l_scales.copy_(q_scales.to(device=buf_device))
            self.fura_l_global.copy_(q_global.to(device=buf_device))
            self.fura_l_scales_sw.copy_(q_scales_sw.to(device=buf_device))
            self.fura_l_tensor_scale.copy_(q_tensor_scale.reshape(1).to(device=buf_device))
            if self.fura_l_t_nvfp4 is not None:
                assert self.fura_l_t_scales_sw is not None and self.fura_l_t_tensor_scale is not None
                t_packed, t_scales, t_tensor_scale = quantize_nvfp4_modelopt(frozen_2d.t().contiguous())
                self.fura_l_t_nvfp4.copy_(t_packed.to(device=buf_device))
                self.fura_l_t_scales_sw.copy_(swizzle_nvfp4_scales(t_scales).to(device=buf_device))
                self.fura_l_t_tensor_scale.copy_(t_tensor_scale.reshape(1).to(device=buf_device))

        self._fura_initialized = True

    @staticmethod
    def _copy_into_param(param: nn.Parameter, src: torch.Tensor) -> None:
        if isinstance(param, DTensor):
            local = param.to_local()
            local.copy_(src.to(device=local.device, dtype=local.dtype))
        else:
            param.data.copy_(src)

    @torch.no_grad()
    def init_fura_from_weights(self) -> None:
        """Finalize deferred meta-device QFuRA initialization from the loaded base ``weight``."""
        if self._fura_initialized:
            return
        if self.weight is None or self.weight.is_meta or self.weight.numel() == 0:
            raise RuntimeError(f"LinearQFuRA({self._layer_name}) cannot initialize: base weight is not materialized.")
        weight_data = self.weight.full_tensor() if isinstance(self.weight, DTensor) else self.weight.detach()
        self._init_from_dense_weight(weight_data)
        # Release dense BF16 base weight storage now that frozen NVFP4 L and trainable R/S are populated.
        if isinstance(self.weight, DTensor):
            self.weight.data = torch.empty(0, device=self.weight.device, dtype=self.weight.dtype)
        else:
            del self._parameters["weight"]
            self.register_parameter("weight", None)

    def _dequantize_frozen_core(self, dtype: torch.dtype) -> torch.Tensor:
        """Dequantize frozen NVFP4 core back to its 3-D BTT layout."""
        assert self.fura_l_nvfp4 is not None
        assert self.fura_l_scales is not None
        assert self.fura_l_global is not None
        dense_2d = dequantize_nvfp4(self.fura_l_nvfp4, self.fura_l_scales, self.fura_l_global, dtype)
        if self.frozen_side == "left":
            return dense_2d.reshape(self.m, self.a, self.n * self.rank).permute(0, 2, 1).contiguous()
        return dense_2d.reshape(self.n, self.m * self.rank, self.b).permute(0, 2, 1).contiguous()

    def forward(self, input: torch.Tensor | None = None, *, x: torch.Tensor | None = None) -> torch.Tensor:
        """Run the FuRA / NVFP4-native QFuRA linear forward pass."""
        if input is not None:
            if x is not None:
                raise TypeError("Pass either input or x to LinearQFuRA.forward, not both")
            x = input
        if x is None:
            raise TypeError("LinearQFuRA.forward requires an input tensor")
        if not self._fura_initialized:
            if self.weight is not None and not self.weight.is_meta and self.weight.numel() > 0:
                self.init_fura_from_weights()
            else:
                raise RuntimeError(f"LinearQFuRA({self._layer_name}) forward called before block-SVD initialization.")
        if x.shape[-1] != self.in_features:
            raise ValueError(f"LinearQFuRA expected last dim {self.in_features}, got {x.shape[-1]}")

        orig_shape = x.shape
        x_dtype = x.dtype
        x_3d = x.reshape(-1, self.n, self.b)  # [T, n, b]
        batch_t = x_3d.shape[0]
        x_t = x_3d.transpose(0, 1).contiguous()  # [n, T, b]

        # Step 1: apply right core R: (n, T, b) @ (n, b, m*r) -> (m, T, n, r)
        if self._use_nvfp4 and self.frozen_side == "right":
            btt_r = self._dequantize_frozen_core(x_dtype)
        else:
            assert self.fura_r is not None
            btt_r = (self.fura_r.to_local() if isinstance(self.fura_r, DTensor) else self.fura_r).to(x_dtype)
        inner = torch.bmm(x_t, btt_r)  # [n, T, m*r]
        inner = inner.reshape(self.n, batch_t, self.m, self.rank).permute(2, 1, 0, 3).contiguous()  # [m, T, n, r]

        # Apply diagonal singular values S to the compact intermediate activation (not huge L!).
        if self.fura_s is not None:
            s = (self.fura_s.to_local() if isinstance(self.fura_s, DTensor) else self.fura_s).to(x_dtype)
            inner = inner * s.unsqueeze(1)  # [m, T, n, r] * [m, 1, n, r]

        # Step 2: apply left core L: (m, T, n*r) @ (m, n*r, a) -> (m, T, a)
        if self._use_nvfp4 and self.frozen_side == "left":
            assert self.fura_l_nvfp4 is not None
            assert self.fura_l_scales is not None
            assert self.fura_l_global is not None
            if self.m == 1:
                # Native 2-D NVFP4 GEMM (Blackwell FP4 Tensor Cores when compute_mode allows!).
                inner_2d = inner.reshape(batch_t, self.n * self.rank)
                out_2d = nvfp4_linear(
                    inner_2d,
                    self.fura_l_nvfp4,
                    self.fura_l_scales,
                    self.fura_l_global,
                    scales_swizzled=self.fura_l_scales_sw,
                    tensor_scale=self.fura_l_tensor_scale,
                    t_packed=self.fura_l_t_nvfp4,
                    t_scales_swizzled=self.fura_l_t_scales_sw,
                    t_tensor_scale=self.fura_l_t_tensor_scale,
                    compute_mode=self.nvfp4_compute_mode,
                    backward_mode=self.nvfp4_backward_mode,
                    stochastic_rounding=self.nvfp4_stochastic_rounding,
                )
                out = out_2d.reshape(*orig_shape[:-1], self.out_features)
            else:
                btt_l = self._dequantize_frozen_core(x_dtype)
                out_3d = torch.bmm(inner.reshape(self.m, batch_t, self.n * self.rank), btt_l)
                out = out_3d.permute(1, 0, 2).contiguous().reshape(*orig_shape[:-1], self.out_features)
        else:
            assert self.fura_l is not None
            btt_l = (self.fura_l.to_local() if isinstance(self.fura_l, DTensor) else self.fura_l).to(x_dtype)
            out_3d = torch.bmm(inner.reshape(self.m, batch_t, self.n * self.rank), btt_l)
            out = out_3d.permute(1, 0, 2).contiguous().reshape(*orig_shape[:-1], self.out_features)

        if self.bias is not None:
            bias = (self.bias.to_local() if isinstance(self.bias, DTensor) else self.bias).to(x_dtype)
            out = out + bias
        return out

    @torch.no_grad()
    def materialize_dense_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Reconstruct the dense ``[out_features, in_features]`` weight ``W = L S R``."""
        target_dtype = dtype or self.fura_dtype
        if self._use_nvfp4 and self.frozen_side == "left":
            btt_l = self._dequantize_frozen_core(torch.float32)
        else:
            assert self.fura_l is not None
            btt_l = (self.fura_l.to_local() if isinstance(self.fura_l, DTensor) else self.fura_l).float()
        if self._use_nvfp4 and self.frozen_side == "right":
            btt_r = self._dequantize_frozen_core(torch.float32)
        else:
            assert self.fura_r is not None
            btt_r = (self.fura_r.to_local() if isinstance(self.fura_r, DTensor) else self.fura_r).float()

        r = btt_r.reshape(self.n, self.b, self.m, self.rank).permute(2, 0, 3, 1)  # [m, n, r, b]
        l_mat = btt_l.reshape(self.m, self.n, self.rank, self.a)  # [m, n, r, a]
        if self.fura_s is not None:
            s = (self.fura_s.to_local() if isinstance(self.fura_s, DTensor) else self.fura_s).float()
            l_mat = l_mat * s.unsqueeze(-1)
        w_blocks = torch.einsum("mnra,mnrb->mnab", l_mat, r)
        return w_blocks.permute(0, 2, 1, 3).reshape(self.out_features, self.in_features).to(target_dtype)

    @torch.no_grad()
    def normalize_trainable_cores_(self, eps: float = 1e-12) -> None:
        """Optionally re-normalize trainable BTT core vectors to unit L2 norm after an optimizer step."""
        if self.fura_r is not None and self.fura_r.requires_grad:
            norms = torch.linalg.vector_norm(self.fura_r, dim=1, keepdim=True).clamp_min(eps)
            self.fura_r.div_(norms)
        if self.fura_l is not None and self.fura_l.requires_grad:
            norms = torch.linalg.vector_norm(self.fura_l, dim=2, keepdim=True).clamp_min(eps)
            self.fura_l.div_(norms)

    def extra_repr(self) -> str:
        """Return human-readable summary of the QFuRA layer geometry and quantization mode."""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"mode={self.decomp_mode}, blocks=({self.m}x{self.n}), block_size=({self.a}x{self.b}), "
            f"rank={self.rank}, quant={self.quant_format if self._use_nvfp4 else 'none'}, "
            f"compute={self.nvfp4_compute_mode}, backward={self.nvfp4_backward_mode}"
        )


def apply_qfura_to_model(
    model: nn.Module,
    peft_config: QFuRAConfig,
    *,
    skip_freeze: bool = False,
    defer_init: bool | None = None,
) -> int:
    """Replace matched ``nn.Linear`` and MoE expert modules in ``model`` with NVFP4-native QFuRA modules.

    Args:
        model: Model to patch in-place (on real device or under ``init_empty_weights()`` meta device).
        peft_config: ``QFuRAConfig`` specifying target modules, BTT factorization, and NVFP4 compute options.
        skip_freeze: When ``True``, skips freezing unmatched parameters (handled by infrastructure later).

    Returns:
        Number of modules replaced with QFuRA adapters.
    """
    from nemo_automodel.components._peft.fura_experts_nvfp4 import (
        GroupedExpertsDeepEPQFuRANVFP4,
        GroupedExpertsQFuRANVFP4,
    )

    if not skip_freeze:
        for param in model.parameters():
            param.requires_grad_(False)

    architectures = getattr(getattr(model, "config", None), "architectures", None)
    is_causal_lm = (
        isinstance(architectures, (list, tuple))
        and bool(architectures)
        and isinstance(architectures[0], str)
        and "CausalLM" in architectures[0]
    )
    matcher = ModuleMatcher(
        peft_config.target_modules,
        peft_config.exclude_modules,
        peft_config.match_all_linear,
        is_causal_lm,
    )
    num_matched = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, (GroupedExperts, GroupedExpertsDeepEP, GroupedExpertsTE, GroupedExpertsMoK)):
            if not matcher.match(module, name):
                continue
            if isinstance(module, (GroupedExpertsTE, GroupedExpertsMoK)):
                raise NotImplementedError(
                    f"QFuRA is not supported for {type(module).__name__}; use backend.experts='torch_mm'."
                )
            num_matched += 1
            if isinstance(module, GroupedExpertsDeepEP):
                new_mod: nn.Module = GroupedExpertsDeepEPQFuRANVFP4(
                    module,
                    block_size=peft_config.expert_block_size,
                    rank=peft_config.rank,
                    s_merged_to=peft_config.s_merged_to,
                    convert_mode=peft_config.convert_mode,
                    fura_dtype=peft_config.fura_dtype,
                    train_bias=peft_config.train_bias,
                    defer_init=defer_init,
                )
            else:
                new_mod = GroupedExpertsQFuRANVFP4(
                    module,
                    block_size=peft_config.expert_block_size,
                    rank=peft_config.rank,
                    s_merged_to=peft_config.s_merged_to,
                    convert_mode=peft_config.convert_mode,
                    fura_dtype=peft_config.fura_dtype,
                    train_bias=peft_config.train_bias,
                    defer_init=defer_init,
                )
            model.set_submodule(name, new_mod)
        elif isinstance(module, nn.Linear) and not isinstance(module, LinearQFuRA):
            if not matcher.match(module, name):
                continue
            if isinstance(module, LMHead) and module.logits_dtype is not None:
                raise ValueError(
                    "QFuRA replaces a linear's projection, which would drop this LM head's logits_dtype; "
                    "exclude lm_head via exclude_modules=['*.lm_head']."
                )
            num_matched += 1
            new_linear = LinearQFuRA(
                module,
                decomp_mode=peft_config.decomp_mode,
                rank=peft_config.rank,
                train_position=peft_config.train_position,
                s_merged_to=peft_config.s_merged_to,
                convert_mode=peft_config.convert_mode,
                quant_format=peft_config.quant_format,
                nvfp4_compute_mode=peft_config.nvfp4_compute_mode,
                nvfp4_backward_mode=peft_config.nvfp4_backward_mode,
                nvfp4_stochastic_rounding=peft_config.nvfp4_stochastic_rounding,
                max_block_size=peft_config.max_block_size,
                fura_dtype=peft_config.fura_dtype,
                train_bias=peft_config.train_bias,
                layer_name=name,
                defer_init=defer_init,
            )
            model.set_submodule(name, new_linear)

    logger.info("Applied QFuRA (%s) to %d module(s)", peft_config.quant_format, num_matched)
    return num_matched


@torch.no_grad()
def init_qfura_adapters(model: nn.Module) -> int:
    """Run deferred block-SVD + NVFP4 quantization on every QFuRA module in ``model``.

    Called automatically after base checkpoint weights are loaded on the meta-device path.
    """
    count = 0
    for module in model.modules():
        if hasattr(module, "init_fura_from_weights"):
            module.init_fura_from_weights()
            count += 1
    if count:
        logger.info("Initialized %d QFuRA module(s) from checkpoint weights via block-SVD", count)
    return count


@torch.no_grad()
def normalize_qfura_cores_(model: nn.Module, eps: float = 1e-12) -> int:
    """Normalize trainable QFuRA core columns/rows in place across ``model``."""
    count = 0
    for module in model.modules():
        if hasattr(module, "normalize_trainable_cores_"):
            module.normalize_trainable_cores_(eps=eps)
            count += 1
    return count


@torch.no_grad()
def merge_qfura_to_linear(model: nn.Module, *, dtype: torch.dtype | None = None) -> int:
    """Materialize every ``LinearQFuRA`` back into a standard ``nn.Linear`` for HF export."""
    replacements = [(name, mod) for name, mod in model.named_modules() if isinstance(mod, LinearQFuRA)]
    for name, qfura_mod in replacements:
        dense_w = qfura_mod.materialize_dense_weight(dtype=dtype)
        linear = nn.Linear(
            qfura_mod.in_features,
            qfura_mod.out_features,
            bias=qfura_mod.bias is not None,
            device=dense_w.device,
            dtype=dense_w.dtype,
        )
        linear.weight.data.copy_(dense_w)
        if qfura_mod.bias is not None:
            linear.bias.data.copy_(qfura_mod.bias.data.to(device=dense_w.device, dtype=dense_w.dtype))
        model.set_submodule(name, linear)
    return len(replacements)


__all__ = [
    "LinearQFuRA",
    "PeftConfig",
    "QFuRAConfig",
    "QFURA_TRAINABLE_PARAM_NAMES",
    "apply_qfura_to_model",
    "closest_factor_pair",
    "fast_block_svd",
    "init_qfura_adapters",
    "is_qfura_trainable_param",
    "merge_qfura_to_linear",
    "normalize_qfura_cores_",
]

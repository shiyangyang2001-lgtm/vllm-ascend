# SPDX-License-Identifier: Apache-2.0
"""Group dequant matching compressed-tensors ``_dequantize`` + ``_process_group``.

For this checkpoint the stored integers are already quantized. The float
weight is ``(q - zero_point) * scale`` with both ``q`` and ``zero_point``
cast to the scale dtype before the arithmetic. Scales are BF16, so the
subtraction and multiply round in BF16. That is the reference linear, not
an fp32 dequant and not the pre-quant BF16 model.
"""

from __future__ import annotations

import torch

from experimental.d3_ultra_int4.schema import GROUP_SIZE, SIGNED_INT4_MAX, SIGNED_INT4_MIN


def dequantize_group_int(
    quantized: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    group_size: int = GROUP_SIZE,
) -> torch.Tensor:
    """Dequantize a ``(N, K)`` signed integer matrix with group scales.

    ``scale`` and ``zero_point`` are ``(N, K / group_size)``. ``K`` must be
    divisible by ``group_size``. compressed-tensors raises in that case as
    well; this function does not pad a partial group.
    """

    if quantized.ndim != 2 or scale.ndim != 2 or zero_point.ndim != 2:
        raise ValueError("dequant expects 2D quantized, scale, and zero_point tensors.")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}.")
    rows, cols = quantized.shape
    if cols % group_size != 0:
        raise ValueError(
            f"K={cols} is not divisible by group_size={group_size}. Partial groups are rejected, not padded."
        )
    groups = cols // group_size
    if scale.shape != (rows, groups) or zero_point.shape != (rows, groups):
        raise ValueError(
            f"scale/zero_point shape must be {(rows, groups)}, "
            f"got scale {tuple(scale.shape)} and zero_point {tuple(zero_point.shape)}."
        )
    if not scale.dtype.is_floating_point:
        raise ValueError(f"scale must be floating point, got {scale.dtype}.")
    if quantized.numel():
        minimum = int(quantized.min().item())
        maximum = int(quantized.max().item())
        if minimum < SIGNED_INT4_MIN or maximum > SIGNED_INT4_MAX:
            raise ValueError(
                f"quantized int4 values must be in [{SIGNED_INT4_MIN}, {SIGNED_INT4_MAX}], got [{minimum}, {maximum}]."
            )
        zp_min = int(zero_point.min().item())
        zp_max = int(zero_point.max().item())
        if zp_min < SIGNED_INT4_MIN or zp_max > SIGNED_INT4_MAX:
            raise ValueError(f"zero-point must be in [{SIGNED_INT4_MIN}, {SIGNED_INT4_MAX}], got [{zp_min}, {zp_max}].")

    # Match compressed-tensors: cast integers to the scale dtype, then
    # subtract and multiply in that dtype. Group g covers columns
    # [g * group_size, (g + 1) * group_size).
    grouped = quantized.reshape(rows, groups, group_size).to(scale.dtype)
    zp = zero_point.to(scale.dtype).unsqueeze(-1)
    scales = scale.unsqueeze(-1)
    return ((grouped - zp) * scales).reshape(rows, cols)

# SPDX-License-Identifier: Apache-2.0
"""Unpack one compressed linear into signed integers and a BF16 weight."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from experimental.d3_ultra_int4.dequant import dequantize_group_int
from experimental.d3_ultra_int4.npu_layout import NpuInt4Weight, convert_unpacked_to_npu_int4
from experimental.d3_ultra_int4.pack import unpack_from_int32
from experimental.d3_ultra_int4.schema import GROUP_SIZE, NUM_BITS, SCALE_DTYPE


@dataclass(frozen=True)
class UnpackedInt4Linear:
    quantized: torch.Tensor
    zero_point: torch.Tensor
    scale: torch.Tensor
    weight_bf16: torch.Tensor
    npu: NpuInt4Weight
    data_origin: str


def _shape_pair(weight_shape: torch.Tensor) -> tuple[int, int]:
    if weight_shape.dtype not in (torch.int32, torch.int64) or weight_shape.numel() != 2:
        raise ValueError(
            "weight_shape must be an int32 or int64 pair [N, K], "
            f"got dtype={weight_shape.dtype} numel={weight_shape.numel()}."
        )
    rows, cols = (int(item) for item in weight_shape.reshape(-1).tolist())
    return rows, cols


def unpack_compressed_linear(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_zero_point: torch.Tensor,
    weight_shape: torch.Tensor,
    *,
    group_size: int = GROUP_SIZE,
    num_bits: int = NUM_BITS,
    data_origin: str = "unspecified",
) -> UnpackedInt4Linear:
    """Unpack pack-quantized tensors and build the NPU layout.

    ``weight_packed`` is int32 ``(N, ceil(K * num_bits / 32))``, packed on K.
    ``weight_zero_point`` is int32 ``(ceil(N * num_bits / 32), K / group_size)``,
    packed on N. ``weight_scale`` is BF16 ``(N, K / group_size)``.
    """

    if num_bits != NUM_BITS or group_size != GROUP_SIZE:
        raise ValueError("this step only converts the checkpoint's int4 group-32 weights.")
    rows, cols = _shape_pair(weight_shape)
    quantized = unpack_from_int32(weight_packed, num_bits, (rows, cols), packed_dim=1)
    groups = cols // group_size
    zero_point = unpack_from_int32(
        weight_zero_point,
        num_bits,
        (rows, groups),
        packed_dim=0,
    )
    if weight_scale.dtype != SCALE_DTYPE or tuple(weight_scale.shape) != (rows, groups):
        raise ValueError(
            f"weight_scale must be BF16 {(rows, groups)}, got {weight_scale.dtype} {tuple(weight_scale.shape)}."
        )
    weight_bf16 = dequantize_group_int(quantized, weight_scale, zero_point, group_size=group_size)
    npu = convert_unpacked_to_npu_int4(quantized, weight_scale, zero_point, group_size=group_size)
    return UnpackedInt4Linear(
        quantized=quantized,
        zero_point=zero_point,
        scale=weight_scale,
        weight_bf16=weight_bf16,
        npu=npu,
        data_origin=data_origin,
    )

# SPDX-License-Identifier: Apache-2.0
"""Convert unpacked d3-ultra-INT4 weights into the NPU weight-quant layout.

``npu_weight_quant_batchmatmul`` on Atlas A2 (910B) computes

    ANTIQUANT(weight) = (weight + antiquant_offset) * antiquant_scale

compressed-tensors dequantizes asymmetric INT4 as ``(q - zero_point) * scale``.
With the same signed ``q``, that forces

    antiquant_offset = -zero_point

The operator wants ``x`` as ``(M, K)`` and ``weight`` as ``(K, N)``. INT4 is
carried in int32, eight two's-complement nibbles along N. Per-group BF16
scale and offset are ``(ceil(K / group_size), N)`` in ND format.
``antiquant_group_size`` must be a multiple of 32 in ``[32, K - 1]``.

FRACTAL_NZ per-group INT4 on A2 is a graph-mode path and the public op-plugin
constraint for that path asks for group size 64 or 128. Group 32 therefore
uses ND, not NZ. This module only builds the ND tensors. It does not call
the NPU operator.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from experimental.d3_ultra_int4.pack import pack_signed_int4_twos_complement
from experimental.d3_ultra_int4.schema import GROUP_SIZE, SCALE_DTYPE

# Atlas A2 / 910B public constraint: per-group size is a multiple of 32
# and lies in [32, K - 1]. NZ is not the group-32 path.
NPU_GROUP_MULTIPLE = 32
NPU_INT4_PACK = 8


@dataclass(frozen=True)
class NpuInt4Weight:
    """ND tensors for one ``npu_weight_quant_batchmatmul`` call."""

    weight_int32: torch.Tensor
    antiquant_scale: torch.Tensor
    antiquant_offset: torch.Tensor
    antiquant_group_size: int
    input_features: int
    output_features: int
    storage: str = "nd_int32_twos_complement_int4"
    nz_supported_for_this_group: bool = False
    offset_definition: str = "antiquant_offset = -zero_point (signed int4, stored bf16)"


def npu_group32_nd_supported(input_features: int, output_features: int, group_size: int) -> str | None:
    """Return a rejection reason, or None when the ND group path is in range."""

    if group_size % NPU_GROUP_MULTIPLE != 0 or group_size < NPU_GROUP_MULTIPLE:
        return (
            f"antiquant_group_size={group_size} must be a multiple of "
            f"{NPU_GROUP_MULTIPLE} and at least {NPU_GROUP_MULTIPLE}."
        )
    if input_features % group_size != 0:
        return (
            f"K={input_features} is not divisible by group_size={group_size}. "
            "NPU conversion rejects this shape instead of padding K."
        )
    if group_size > input_features - 1:
        return f"antiquant_group_size={group_size} is outside [32, K-1] for K={input_features}."
    if output_features % NPU_INT4_PACK != 0:
        return (
            f"N={output_features} is not divisible by {NPU_INT4_PACK}. "
            "INT32 INT4 packing is along N; this step does not pad N."
        )
    if output_features <= 0 or input_features <= 0:
        return "empty K or N is not a supported matmul."
    return None


def convert_unpacked_to_npu_int4(
    quantized_nk: torch.Tensor,
    scale_nk: torch.Tensor,
    zero_point_nk: torch.Tensor,
    group_size: int = GROUP_SIZE,
) -> NpuInt4Weight:
    """Transpose checkpoint ``(N, K)`` tensors into the NPU ``(K, N)`` layout.

    ``quantized_nk`` is signed int4 in int8, range ``[-8, 7]``.
    ``scale_nk`` is BF16 ``(N, K / group_size)``.
    ``zero_point_nk`` is signed int4 ``(N, K / group_size)``.
    """

    if quantized_nk.ndim != 2:
        raise ValueError(f"quantized weight must be (N, K), got {tuple(quantized_nk.shape)}.")
    output_features, input_features = quantized_nk.shape
    reason = npu_group32_nd_supported(input_features, output_features, group_size)
    if reason is not None:
        raise ValueError(reason)
    groups = input_features // group_size
    if scale_nk.shape != (output_features, groups) or zero_point_nk.shape != (output_features, groups):
        raise ValueError(
            "scale and zero_point must be "
            f"{(output_features, groups)}, got {tuple(scale_nk.shape)} and {tuple(zero_point_nk.shape)}."
        )
    if scale_nk.dtype != SCALE_DTYPE:
        raise ValueError(f"d3-ultra-INT4 scales are BF16, got {scale_nk.dtype}.")

    signed_kn = quantized_nk.transpose(0, 1).contiguous()
    weight_int32 = pack_signed_int4_twos_complement(signed_kn)
    # (N, G) -> (G, N). Offset is the negation of the signed zero-point.
    # Integers in [-8, 8] are exact in BF16, so this cast does not round.
    antiquant_scale = scale_nk.transpose(0, 1).contiguous()
    antiquant_offset = (-zero_point_nk.to(torch.int16)).to(SCALE_DTYPE).transpose(0, 1).contiguous()
    return NpuInt4Weight(
        weight_int32=weight_int32,
        antiquant_scale=antiquant_scale,
        antiquant_offset=antiquant_offset,
        antiquant_group_size=group_size,
        input_features=input_features,
        output_features=output_features,
    )

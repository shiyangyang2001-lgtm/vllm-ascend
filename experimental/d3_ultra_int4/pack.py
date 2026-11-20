# SPDX-License-Identifier: Apache-2.0
"""Dense int32 pack/unpack matching compressed-tensors 0.19.0.

The checkpoint version string is 0.19.0. That release packs signed integers
by adding ``2^(num_bits-1)`` and writing a little-endian bit stream along the
packed axis: element ``i`` starts at bit ``i * num_bits``. Four-bit values
never cross an int32 boundary, so each int32 holds eight nibbles, lowest
nibble first. The stored nibble is ``signed + 8``, not two's complement.

Zero-points use the same bit stream with ``packed_dim=0`` (the output axis).
Weights use ``packed_dim=1`` (the input axis). Padding exists only inside the
int32 container; callers pass the original shape and the unpack trims to it.

This module does not call compressed-tensors. Tests compare it with
``compressed_tensors.compressors.pack_quantized.helpers``.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import torch

from experimental.d3_ultra_int4.schema import SIGNED_INT4_MAX, SIGNED_INT4_MIN

PackedDim = Literal[0, 1]


def _signed_bounds(num_bits: int) -> tuple[int, int]:
    if not 1 <= num_bits <= 8:
        raise ValueError(f"num_bits must be in [1, 8], got {num_bits}.")
    offset = 1 << (num_bits - 1)
    return -offset, offset - 1


def _check_signed(value: torch.Tensor, num_bits: int) -> None:
    if value.dtype != torch.int8:
        raise ValueError(f"quantized values must be int8 before packing, got {value.dtype}.")
    low, high = _signed_bounds(num_bits)
    if value.numel() == 0:
        return
    minimum = int(value.min().item())
    maximum = int(value.max().item())
    if minimum < low or maximum > high:
        raise ValueError(f"signed int{num_bits} values must be in [{low}, {high}], got [{minimum}, {maximum}].")


def _as_signed_int32(acc: torch.Tensor) -> torch.Tensor:
    """Reinterpret a non-negative int64 bit pattern as int32."""

    raw = acc.detach().cpu().contiguous().numpy()
    if raw.dtype != np.int64:
        raw = raw.astype(np.int64, copy=False)
    signed = (raw & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.int32)
    return torch.from_numpy(np.array(signed, copy=True))


def _as_uint32_int64(value: torch.Tensor) -> torch.Tensor:
    raw = value.detach().cpu().contiguous().numpy()
    unsigned = raw.view(np.uint32).astype(np.int64)
    return torch.from_numpy(np.array(unsigned, copy=True))


def pack_to_int32(
    value: torch.Tensor,
    num_bits: int,
    packed_dim: PackedDim = 1,
) -> torch.Tensor:
    """Pack signed int8 values into int32 words.

    ``packed_dim`` 1 packs each row. ``packed_dim`` 0 packs each column, which
    is how compressed-tensors stores group zero-points.
    """

    if packed_dim not in (0, 1):
        raise ValueError(f"packed_dim must be 0 or 1, got {packed_dim}.")
    if value.ndim != 2:
        raise ValueError(
            f"step 1 packs a single 2D linear weight, got ndim={value.ndim}. Expert batches are out of scope."
        )
    _check_signed(value, num_bits)
    if packed_dim == 0:
        value = value.transpose(0, 1).contiguous()

    offset = 1 << (num_bits - 1)
    unsigned = value.to(torch.int64) + offset
    rows, cols = unsigned.shape
    packed_cols = math.ceil(cols * num_bits / 32) if cols else 0
    acc = torch.zeros(rows, packed_cols, dtype=torch.int64)
    if cols and packed_cols:
        positions = torch.arange(cols, dtype=torch.int64)
        bit_start = positions * num_bits
        word = torch.div(bit_start, 32, rounding_mode="floor")
        bit_off = bit_start % 32
        bits = unsigned & ((1 << num_bits) - 1)
        low_width = torch.clamp(32 - bit_off, max=num_bits)
        low = bits & ((1 << low_width) - 1)
        acc.scatter_add_(1, word.expand(rows, -1), low << bit_off)
        high_width = num_bits - low_width
        straddles = high_width > 0
        if bool(straddles.any()):
            high = bits[:, straddles] >> low_width[straddles]
            acc.scatter_add_(1, (word[straddles] + 1).expand(rows, -1), high)
    packed = _as_signed_int32(acc)
    if packed_dim == 0:
        packed = packed.transpose(0, 1).contiguous()
    return packed


def unpack_from_int32(
    value: torch.Tensor,
    num_bits: int,
    shape: torch.Size | tuple[int, ...],
    packed_dim: PackedDim = 1,
) -> torch.Tensor:
    """Unpack int32 words back to signed int8 and trim container padding."""

    if packed_dim not in (0, 1):
        raise ValueError(f"packed_dim must be 0 or 1, got {packed_dim}.")
    if value.dtype != torch.int32:
        raise ValueError(f"packed values must be int32, got {value.dtype}.")
    if value.ndim != 2:
        raise ValueError(f"step 1 unpacks a 2D packed tensor, got ndim={value.ndim}.")
    if not 1 <= num_bits <= 8:
        raise ValueError(f"num_bits must be in [1, 8], got {num_bits}.")
    original = torch.Size(shape)
    if len(original) != 2:
        raise ValueError(f"original shape must be 2D, got {tuple(original)}.")

    if packed_dim == 0:
        value = value.transpose(0, 1).contiguous()
    rows, num_words = value.shape
    cols = int(original[packed_dim])
    if rows != int(original[1 - packed_dim]):
        raise ValueError(f"packed rows {rows} do not match the unpacked axis {original[1 - packed_dim]}.")
    if cols < 0:
        raise ValueError(f"unpacked length must be non-negative, got {cols}.")
    need_words = math.ceil(cols * num_bits / 32) if cols else 0
    if num_words < need_words:
        raise ValueError(
            f"packed width {num_words} is shorter than {need_words} words for {cols} int{num_bits} values."
        )

    words = _as_uint32_int64(value[:, :need_words] if need_words else value[:, :0])
    if cols == 0:
        output = torch.empty(rows, 0, dtype=torch.int8)
    else:
        positions = torch.arange(cols, dtype=torch.int64)
        bit_start = positions * num_bits
        word = torch.div(bit_start, 32, rounding_mode="floor")
        bit_off = bit_start % 32
        low_width = torch.clamp(32 - bit_off, max=num_bits)
        if int(word.max().item()) >= words.shape[1]:
            raise ValueError("bit stream points past the packed int32 buffer.")
        gathered = words[:, word]
        low = (gathered >> bit_off.unsqueeze(0)) & ((1 << low_width) - 1).unsqueeze(0)
        values = low
        high_width = num_bits - low_width
        straddles = high_width > 0
        if bool(straddles.any()):
            next_word = word[straddles] + 1
            if int(next_word.max().item()) >= words.shape[1]:
                raise ValueError("a value straddles past the last packed int32.")
            high = words[:, next_word] & ((1 << high_width[straddles]) - 1).unsqueeze(0)
            values = values.clone()
            values[:, straddles] = values[:, straddles] | (high << low_width[straddles].unsqueeze(0))
        offset = 1 << (num_bits - 1)
        output = (values - offset).to(torch.int8)

    if packed_dim == 0:
        output = output.transpose(0, 1).contiguous()
    return output


def pack_signed_int4_twos_complement(weight_kn: torch.Tensor) -> torch.Tensor:
    """Pack signed INT4 as two's-complement nibbles along N.

    ``weight_kn`` is ``(K, N)`` with values in ``[-8, 7]`` and ``N`` divisible
    by 8. Nibble ``j`` of each group occupies bits ``[4j, 4j+4)``. This is the
    layout described by the Ascend ``npu_convert_weight_to_int4pack`` reference
    (``value & 0x0F``), and it is not the compressed-tensors ``signed + 8``
    nibble. ``-1`` is stored as ``0xF`` here and as ``0x7`` in the checkpoint.
    """

    if weight_kn.ndim != 2:
        raise ValueError(f"NPU INT4 weight must be (K, N), got ndim={weight_kn.ndim}.")
    if weight_kn.dtype not in (torch.int8, torch.int32, torch.int64):
        raise ValueError(f"NPU INT4 weight must be an integer tensor, got {weight_kn.dtype}.")
    rows, cols = weight_kn.shape
    if cols % 8 != 0:
        raise ValueError(f"N={cols} is not divisible by 8. Step 1 rejects this shape instead of padding N.")
    signed = weight_kn.to(torch.int64)
    if signed.numel():
        minimum = int(signed.min().item())
        maximum = int(signed.max().item())
        if minimum < SIGNED_INT4_MIN or maximum > SIGNED_INT4_MAX:
            raise ValueError(
                f"signed int4 values must be in [{SIGNED_INT4_MIN}, {SIGNED_INT4_MAX}], got [{minimum}, {maximum}]."
            )
    grouped = signed.reshape(rows, cols // 8, 8) & 0xF
    shifts = torch.arange(8, dtype=torch.int64) * 4
    packed = (grouped << shifts).sum(dim=-1)
    return _as_signed_int32(packed)


def unpack_signed_int4_twos_complement(packed_kn: torch.Tensor, output_features: int) -> torch.Tensor:
    """Invert :func:`pack_signed_int4_twos_complement` for tests and checks."""

    if packed_kn.dtype != torch.int32 or packed_kn.ndim != 2:
        raise ValueError("twos-complement packed weight must be int32 (K, N/8).")
    rows, words = packed_kn.shape
    if words * 8 != output_features:
        raise ValueError(f"packed N/8={words} does not expand to N={output_features}.")
    unsigned = _as_uint32_int64(packed_kn)
    shifts = torch.arange(8, dtype=torch.int64) * 4
    nibbles = (unsigned.unsqueeze(-1) >> shifts) & 0xF
    signed = nibbles.to(torch.int8)
    signed = torch.where(signed >= 8, signed - 16, signed)
    return signed.reshape(rows, output_features)

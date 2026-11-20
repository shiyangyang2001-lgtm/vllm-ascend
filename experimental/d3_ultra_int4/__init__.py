# SPDX-License-Identifier: Apache-2.0
"""Step-1 d3-ultra-INT4 compressed-tensors conversion.

This package unpacks official pack-quantized INT4 group-32 asymmetric
weights and lays them out for ``npu_weight_quant_batchmatmul``. It does not
register a vLLM Linear method and does not implement tensor parallel or
fused layers.
"""

from experimental.d3_ultra_int4.dequant import dequantize_group_int
from experimental.d3_ultra_int4.npu_entry import run_npu_acceptance
from experimental.d3_ultra_int4.npu_layout import convert_unpacked_to_npu_int4
from experimental.d3_ultra_int4.pack import pack_to_int32, unpack_from_int32

__all__ = [
    "convert_unpacked_to_npu_int4",
    "dequantize_group_int",
    "pack_to_int32",
    "run_npu_acceptance",
    "unpack_from_int32",
]

# SPDX-License-Identifier: Apache-2.0
"""Frozen public-checkpoint observations.

``model.safetensors`` at the pinned revision is about 17.6 GiB. These values
come from the safetensors header plus three tiny payload ranges (weight
shape, 8 packed int32s, 8 zero-point int32s, 16 BF16 scales). They are not a
full layer and not a substitute for loading the checkpoint.
"""

from __future__ import annotations

# Header length was read from the first 8 bytes. Payload bytes below are
# additional range reads, not the shard.
SAFETENSORS_BYTES = 17581064752
HEADER_BYTES = 298824
PAYLOAD_BYTES_READ = 96 + 32 + 32 + 32
TENSOR_COUNTS = {
    "tensors": 2383,
    "weight_packed_i32": 400,
    "weight_zero_point_i32": 400,
    "weight_scale_bf16": 400,
    "weight_shape_i64": 400,
}

# First six weight_shape int64 pairs, file order, layer 0.
LAYER0_WEIGHT_SHAPES = {
    "language_model.layers.0.linear_attn.in_proj_qkv.weight_shape": (10240, 5120),
    "language_model.layers.0.linear_attn.in_proj_z.weight_shape": (6144, 5120),
    "language_model.layers.0.linear_attn.out_proj.weight_shape": (5120, 6144),
    "language_model.layers.0.mlp.down_proj.weight_shape": (5120, 17408),
    "language_model.layers.0.mlp.gate_proj.weight_shape": (17408, 5120),
    "language_model.layers.0.mlp.up_proj.weight_shape": (17408, 5120),
}

# language_model.layers.0.mlp.down_proj, row 0, K columns 0..63 (two groups).
DOWN_PROJ_PACKED_SHAPE = (5120, 2176)  # (N, K/8) with K=17408
DOWN_PROJ_ZERO_POINT_SHAPE = (640, 544)  # (ceil(N/8), K/32)
DOWN_PROJ_SCALE_SHAPE = (5120, 544)  # (N, K/32), BF16
DOWN_PROJ_ROW0_PACKED_INT32 = (
    549606006,
    -546588576,
    357920400,
    1950619991,
    -1213825224,
    1699046753,
    1234268245,
    961990790,
)
# zp[0, 0] and zp[0, 1]: rows 0..7 of groups 0 and 1. Row 0 is the low nibble.
DOWN_PROJ_ROW0_ZP_GROUPS01 = (-1450665865, 1702323590)
# scale[0, 0] and scale[0, 1] as raw BF16 bits.
DOWN_PROJ_ROW0_SCALE_BF16_BITS = (15033, 15066)

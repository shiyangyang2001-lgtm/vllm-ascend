# SPDX-License-Identifier: Apache-2.0
"""Checkpoint schema for vllm-sr/d3-ultra-INT4 pack-quantized INT4 weights."""

from __future__ import annotations

from typing import Any

import torch

# compressed-tensors 0.19.0 dense pack. Later revisions changed helper code;
# this step is pinned to the version string stored in the checkpoint.
COMPRESSED_TENSORS_VERSION = "0.19.0"
QUANT_METHOD = "compressed-tensors"
COMPRESSION_FORMAT = "pack-quantized"
NUM_BITS = 4
GROUP_SIZE = 32
SIGNED_INT4_MIN = -8
SIGNED_INT4_MAX = 7
ACTIVATION_DTYPE = torch.bfloat16
SCALE_DTYPE = torch.bfloat16
CHECKPOINT_REPO = "vllm-sr/d3-ultra-INT4"
CHECKPOINT_REVISION = "e38699a582c7538322cf975fe3ea9360811c2774"

# quantization_config copied from config.json at CHECKPOINT_REVISION.
# input_activations and output_activations are null: activations stay BF16.
CHECKPOINT_QUANTIZATION_CONFIG: dict[str, Any] = {
    "quant_method": "compressed-tensors",
    "format": "pack-quantized",
    "config_groups": {
        "group_0": {
            "targets": [
                "re:(.*\\.)?layers\\.\\d+\\.mlp\\.(gate|up|down)_proj$",
                "re:(.*\\.)?layers\\.\\d+\\.self_attn\\.(q|k|v|o)_proj$",
                "re:(.*\\.)?layers\\.\\d+\\.linear_attn\\.(in_proj_qkv|in_proj_z|out_proj)$",
            ],
            "weights": {
                "actorder": None,
                "block_structure": None,
                "dynamic": False,
                "group_size": 32,
                "num_bits": 4,
                "observer": "memoryless_minmax",
                "observer_kwargs": {},
                "scale_dtype": None,
                "strategy": "group",
                "symmetric": False,
                "type": "int",
                "zp_dtype": None,
            },
            "input_activations": None,
            "output_activations": None,
            "format": "pack-quantized",
        }
    },
    "ignore": [
        "re:.*visual\\..*",
        "re:.*linear_attn\\.in_proj_(a|b)$",
    ],
    "global_compression_ratio": None,
    "kv_cache_scheme": None,
    "quantization_status": "compressed",
    "sparsity_config": {},
    "transform_config": {},
    "version": "0.19.0",
}

MODEL_DTYPE = "bfloat16"
TEXT_HIDDEN_SIZE = 5120
TEXT_INTERMEDIATE_SIZE = 17408


class SchemaError(ValueError):
    """The checkpoint is not the d3-ultra-INT4 pack-quantized layout."""


def validate_quantization_config(config: dict[str, Any]) -> dict[str, Any]:
    """Check the compressed-tensors block independently of AWQ/GPTQ loaders.

    ``scale_dtype`` and ``zp_dtype`` are null in this config. On disk, scales
    follow the model dtype (BF16) and zero-points are packed int32. Null does
    not mean symmetric: ``symmetric`` is false and ``weight_zero_point`` exists.
    """

    if config.get("quant_method") != QUANT_METHOD:
        raise SchemaError(
            f"quant_method must be {QUANT_METHOD!r}, got {config.get('quant_method')!r}. "
            "AWQ/GPTQ checkpoints are a different load format."
        )
    if config.get("format") != COMPRESSION_FORMAT:
        raise SchemaError(f"format must be {COMPRESSION_FORMAT!r}, got {config.get('format')!r}.")
    if config.get("version") != COMPRESSED_TENSORS_VERSION:
        raise SchemaError(
            f"This step is pinned to compressed-tensors {COMPRESSED_TENSORS_VERSION}, got {config.get('version')!r}."
        )
    if config.get("quantization_status") != "compressed":
        raise SchemaError("quantization_status must be 'compressed'.")
    if config.get("kv_cache_scheme") not in (None, {}):
        raise SchemaError("kv_cache_scheme is not part of this step.")

    groups = config.get("config_groups") or {}
    if set(groups) != {"group_0"}:
        raise SchemaError(f"expected a single group_0, got {sorted(groups)}.")
    group = groups["group_0"]
    if group.get("format") != COMPRESSION_FORMAT:
        raise SchemaError("group_0.format must be pack-quantized.")
    if group.get("input_activations") is not None or group.get("output_activations") is not None:
        raise SchemaError("d3-ultra-INT4 keeps activations unquantized (W4A16 BF16).")

    weights = group.get("weights") or {}
    expected = {
        "dynamic": False,
        "group_size": GROUP_SIZE,
        "num_bits": NUM_BITS,
        "strategy": "group",
        "symmetric": False,
        "type": "int",
    }
    for key, value in expected.items():
        if weights.get(key) != value:
            raise SchemaError(f"weights.{key} must be {value!r}, got {weights.get(key)!r}.")
    if weights.get("scale_dtype") is not None:
        raise SchemaError(
            "This checkpoint leaves scale_dtype null and stores BF16 scales. "
            f"Got scale_dtype={weights.get('scale_dtype')!r}."
        )
    if weights.get("zp_dtype") is not None:
        raise SchemaError(
            "This checkpoint leaves zp_dtype null and stores packed int32 zero-points. "
            f"Got zp_dtype={weights.get('zp_dtype')!r}."
        )
    return {
        "num_bits": NUM_BITS,
        "group_size": GROUP_SIZE,
        "symmetric": False,
        "strategy": "group",
        "activation_dtype": ACTIVATION_DTYPE,
        "scale_dtype": SCALE_DTYPE,
        "packed_weight_dim": 1,
        "packed_zero_point_dim": 0,
    }

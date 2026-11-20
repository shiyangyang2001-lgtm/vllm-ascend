# SPDX-License-Identifier: Apache-2.0
"""CPU checks against compressed-tensors 0.19.0 and the frozen checkpoint slice.

The oracle is ``compressed_tensors.compressors.pack_quantized.helpers`` and
``compressed_tensors.quantization.lifecycle.forward.dequantize``. Packing with
this package and unpacking with this package is not the pass condition.
"""

from __future__ import annotations

import unittest

import torch
from compressed_tensors.compressors.pack_quantized.helpers import (
    pack_to_int32 as official_pack_to_int32,
)
from compressed_tensors.compressors.pack_quantized.helpers import (
    unpack_from_int32 as official_unpack_from_int32,
)
from compressed_tensors.quantization.lifecycle.forward import dequantize as official_dequantize
from compressed_tensors.quantization.quant_args import QuantizationArgs

from experimental.d3_ultra_int4.dequant import dequantize_group_int
from experimental.d3_ultra_int4.fixture import (
    DOWN_PROJ_PACKED_SHAPE,
    DOWN_PROJ_ROW0_PACKED_INT32,
    DOWN_PROJ_ROW0_SCALE_BF16_BITS,
    DOWN_PROJ_ROW0_ZP_GROUPS01,
    DOWN_PROJ_SCALE_SHAPE,
    DOWN_PROJ_ZERO_POINT_SHAPE,
    LAYER0_WEIGHT_SHAPES,
)
from experimental.d3_ultra_int4.layer import unpack_compressed_linear
from experimental.d3_ultra_int4.npu_entry import run_npu_acceptance
from experimental.d3_ultra_int4.npu_layout import convert_unpacked_to_npu_int4
from experimental.d3_ultra_int4.pack import (
    pack_signed_int4_twos_complement,
    pack_to_int32,
    unpack_from_int32,
    unpack_signed_int4_twos_complement,
)
from experimental.d3_ultra_int4.schema import (
    CHECKPOINT_QUANTIZATION_CONFIG,
    GROUP_SIZE,
    TEXT_HIDDEN_SIZE,
    TEXT_INTERMEDIATE_SIZE,
    validate_quantization_config,
)

CPU_METRICS: dict[str, object] = {}


def _args() -> QuantizationArgs:
    return QuantizationArgs(
        num_bits=4,
        type="int",
        strategy="group",
        group_size=GROUP_SIZE,
        symmetric=False,
        dynamic=False,
    )


def _legacy_w4a16_nibble_unpack(packed: torch.Tensor, logical_cols: int) -> torch.Tensor:
    """The in-tree W4A16 strided unpack, copied here only as a comparison."""

    mask = (1 << 4) - 1
    unpacked = torch.zeros(packed.shape[0], packed.shape[1] * 8, dtype=torch.int32)
    for index in range(8):
        unpacked[:, index::8] = (packed >> (4 * index)) & mask
    return (unpacked[:, :logical_cols] - 8).to(torch.int8)


class Step1CpuTests(unittest.TestCase):
    def test_schema_matches_checkpoint_and_rejects_other_formats(self) -> None:
        parsed = validate_quantization_config(CHECKPOINT_QUANTIZATION_CONFIG)
        self.assertFalse(parsed["symmetric"])
        self.assertEqual(parsed["group_size"], 32)
        self.assertEqual(parsed["packed_weight_dim"], 1)
        self.assertEqual(parsed["packed_zero_point_dim"], 0)
        awq = dict(CHECKPOINT_QUANTIZATION_CONFIG)
        awq["quant_method"] = "awq"
        with self.assertRaises(ValueError):
            validate_quantization_config(awq)
        symmetric = {
            **CHECKPOINT_QUANTIZATION_CONFIG,
            "config_groups": {
                "group_0": {
                    **CHECKPOINT_QUANTIZATION_CONFIG["config_groups"]["group_0"],
                    "weights": {
                        **CHECKPOINT_QUANTIZATION_CONFIG["config_groups"]["group_0"]["weights"],
                        "symmetric": True,
                    },
                }
            },
        }
        with self.assertRaises(ValueError):
            validate_quantization_config(symmetric)

    def test_official_pack_unpack_bit_order_and_signed_range(self) -> None:
        patterns = [
            torch.tensor([[-8, -1, 0, 1, 7, 3, -3, 4]], dtype=torch.int8),
            torch.randint(-8, 8, (5, 36), dtype=torch.int8),
            torch.randint(-8, 8, (7, 1), dtype=torch.int8),
            torch.randint(-8, 8, (4, 64), dtype=torch.int8),
        ]
        for quantized in patterns:
            official = official_pack_to_int32(quantized, 4, 1)
            ours = pack_to_int32(quantized, 4, 1)
            self.assertTrue(torch.equal(official.contiguous(), ours.contiguous()))
            official_unpacked = official_unpack_from_int32(official, 4, quantized.shape, 1)
            our_unpacked = unpack_from_int32(official, 4, quantized.shape, 1)
            self.assertTrue(torch.equal(official_unpacked, quantized))
            self.assertTrue(torch.equal(our_unpacked, official_unpacked))
            legacy = _legacy_w4a16_nibble_unpack(official, quantized.shape[1])
            self.assertTrue(torch.equal(legacy, quantized))

        # Checkpoint nibble is signed+8. NPU nibble is two's complement.
        signed = torch.tensor([[-1, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.int8)
        checkpoint_word = int(official_pack_to_int32(signed, 4, 1).item()) & 0xF
        npu_word = int(pack_signed_int4_twos_complement(signed.to(torch.int32)).item()) & 0xF
        self.assertEqual(checkpoint_word, 7)
        self.assertEqual(npu_word, 15)
        self.assertNotEqual(checkpoint_word, npu_word)

        with self.assertRaises(ValueError):
            pack_to_int32(torch.tensor([[8]], dtype=torch.int8), 4, 1)

        # 5-bit values straddle int32 boundaries. The 4-bit W4A16 loop does not
        # describe that layout; the official 0.19 helper does.
        straddling = torch.randint(-16, 16, (3, 13), dtype=torch.int8)
        official_wide = official_pack_to_int32(straddling, 5, 1)
        self.assertTrue(torch.equal(pack_to_int32(straddling, 5, 1), official_wide.contiguous()))
        self.assertTrue(
            torch.equal(
                unpack_from_int32(official_wide, 5, straddling.shape, 1),
                official_unpack_from_int32(official_wide, 5, straddling.shape, 1),
            )
        )

    def test_zero_point_is_packed_on_output_axis(self) -> None:
        zero_point = torch.randint(-8, 8, (13, 5), dtype=torch.int8)
        official = official_pack_to_int32(zero_point, 4, 0)
        ours = pack_to_int32(zero_point, 4, 0)
        self.assertTrue(torch.equal(official.contiguous(), ours.contiguous()))
        self.assertEqual(tuple(official.shape), (2, 5))  # ceil(13/8), groups
        unpacked = unpack_from_int32(official, 4, zero_point.shape, 0)
        self.assertTrue(torch.equal(unpacked, zero_point))
        self.assertTrue(torch.equal(official_unpack_from_int32(official, 4, zero_point.shape, 0), zero_point))
        # Packing on the wrong axis is not the checkpoint layout.
        self.assertFalse(torch.equal(ours, pack_to_int32(zero_point, 4, 1)))

    def test_group_boundary_zero_point_and_bf16_rounding(self) -> None:
        generator = torch.Generator().manual_seed(7)
        rows, cols = 8, 64
        quantized = torch.randint(-8, 8, (rows, cols), dtype=torch.int8, generator=generator)
        scale = (torch.randn(rows, cols // GROUP_SIZE, generator=generator) * 0.02).to(torch.bfloat16)
        zero_point = torch.randint(-8, 8, (rows, cols // GROUP_SIZE), dtype=torch.int8, generator=generator)
        official = official_dequantize(quantized, scale, zero_point, _args())
        ours = dequantize_group_int(quantized, scale, zero_point)
        self.assertTrue(torch.equal(ours, official))

        changed_scale = scale.clone()
        changed_scale[:, 1] = (changed_scale[:, 1].float() * 3).to(torch.bfloat16)
        changed_zp = zero_point.clone()
        changed_zp[:, 1] = torch.clamp(changed_zp[:, 1] + 3, -8, 7)
        moved = dequantize_group_int(quantized, changed_scale, changed_zp)
        self.assertTrue(torch.equal(moved[:, :GROUP_SIZE], ours[:, :GROUP_SIZE]))
        self.assertFalse(torch.equal(moved[:, GROUP_SIZE:], ours[:, GROUP_SIZE:]))

        without_zp = dequantize_group_int(quantized, scale, torch.zeros_like(zero_point))
        self.assertFalse(torch.equal(without_zp, ours))

        fp32 = (
            (quantized.reshape(rows, cols // GROUP_SIZE, GROUP_SIZE).float() - zero_point.float().unsqueeze(-1))
            * scale.float().unsqueeze(-1)
        ).reshape(rows, cols)
        rounding = (fp32 - ours.float()).abs()
        max_abs = float(rounding.max().item())
        self.assertGreater(max_abs, 0.0)
        CPU_METRICS["bf16_dequant_vs_fp32_max_abs"] = max_abs

        prepared = convert_unpacked_to_npu_int4(quantized, scale, zero_point)
        # Operator formula is (q + antiquant_offset) * scale, with offset = -zp.
        offset_nk = prepared.antiquant_offset.transpose(0, 1)
        self.assertTrue(torch.equal(offset_nk, (-zero_point.to(torch.int16)).to(torch.bfloat16)))
        grouped = quantized.reshape(rows, cols // GROUP_SIZE, GROUP_SIZE).to(torch.bfloat16)
        formula = ((grouped + offset_nk.unsqueeze(-1)) * scale.unsqueeze(-1)).reshape(rows, cols)
        self.assertTrue(torch.equal(formula, ours))
        wrong_sign = ((grouped - offset_nk.unsqueeze(-1)) * scale.unsqueeze(-1)).reshape(rows, cols)
        self.assertFalse(torch.equal(wrong_sign, ours))

    def test_uneven_shapes_are_trimmed_or_rejected(self) -> None:
        uneven_k = torch.randint(-8, 8, (3, 36), dtype=torch.int8)
        packed = official_pack_to_int32(uneven_k, 4, 1)
        self.assertEqual(packed.shape[1], 5)  # ceil(36/8), container padding
        self.assertTrue(torch.equal(unpack_from_int32(packed, 4, uneven_k.shape, 1), uneven_k))
        scale = torch.randn(3, 1, dtype=torch.bfloat16)
        zero_point = torch.zeros(3, 1, dtype=torch.int8)
        with self.assertRaisesRegex(ValueError, "not divisible"):
            dequantize_group_int(uneven_k, scale, zero_point, group_size=32)

        aligned = torch.randint(-8, 8, (12, 64), dtype=torch.int8)
        good_scale = torch.randn(12, 2, dtype=torch.bfloat16)
        good_zp = torch.randint(-8, 8, (12, 2), dtype=torch.int8)
        with self.assertRaisesRegex(ValueError, "not divisible by 8"):
            convert_unpacked_to_npu_int4(aligned, good_scale, good_zp)

        short_k = torch.randint(-8, 8, (8, 32), dtype=torch.int8)
        with self.assertRaisesRegex(ValueError, "outside"):
            convert_unpacked_to_npu_int4(
                short_k,
                torch.randn(8, 1, dtype=torch.bfloat16),
                torch.zeros(8, 1, dtype=torch.int8),
            )

        accepted = convert_unpacked_to_npu_int4(
            torch.randint(-8, 8, (16, 64), dtype=torch.int8),
            torch.randn(16, 2, dtype=torch.bfloat16),
            torch.randint(-8, 8, (16, 2), dtype=torch.int8),
        )
        self.assertEqual(tuple(accepted.weight_int32.shape), (64, 2))
        self.assertEqual(tuple(accepted.antiquant_scale.shape), (2, 16))
        self.assertEqual(tuple(accepted.antiquant_offset.shape), (2, 16))
        self.assertFalse(accepted.nz_supported_for_this_group)

    def test_single_layer_matches_bf16_linear_of_dequantized_int4(self) -> None:
        generator = torch.Generator().manual_seed(20261119)
        rows, cols, tokens = 16, 64, 5
        quantized = torch.randint(-8, 8, (rows, cols), dtype=torch.int8, generator=generator)
        scale = (torch.randn(rows, cols // GROUP_SIZE, generator=generator) * 0.015).to(torch.bfloat16)
        zero_point = torch.randint(-8, 8, (rows, cols // GROUP_SIZE), dtype=torch.int8, generator=generator)
        shape = torch.tensor([rows, cols], dtype=torch.int64)
        packed_weight = official_pack_to_int32(quantized, 4, 1)
        packed_zp = official_pack_to_int32(zero_point, 4, 0)
        layer = unpack_compressed_linear(
            packed_weight,
            scale,
            packed_zp,
            shape,
            data_origin="synthetic",
        )
        self.assertEqual(layer.data_origin, "synthetic")
        self.assertTrue(torch.equal(layer.quantized, quantized))
        self.assertTrue(torch.equal(layer.zero_point, zero_point))
        official_weight = official_dequantize(quantized, scale, zero_point, _args())
        self.assertTrue(torch.equal(layer.weight_bf16, official_weight))

        restored = unpack_signed_int4_twos_complement(layer.npu.weight_int32, rows).transpose(0, 1)
        self.assertTrue(torch.equal(restored, quantized))

        activation = torch.randn(tokens, cols, dtype=torch.bfloat16, generator=generator)
        bf16_linear = torch.nn.functional.linear(activation, layer.weight_bf16)
        fp32_weight = (
            (quantized.reshape(rows, cols // GROUP_SIZE, GROUP_SIZE).float() - zero_point.float().unsqueeze(-1))
            * scale.float().unsqueeze(-1)
        ).reshape(rows, cols)
        fp32_linear = torch.nn.functional.linear(activation.float(), fp32_weight)
        gap = (bf16_linear.float() - fp32_linear).abs()
        max_abs = float(gap.max().item())
        CPU_METRICS["synthetic_layer"] = {
            "data_origin": "synthetic",
            "shape_mnk": [tokens, rows, cols],
            "bf16_linear_vs_fp32_dequant_linear_max_abs": max_abs,
            "our_bf16_weight_equals_official_dequantize": True,
        }
        self.assertGreater(max_abs, 0.0)
        self.assertEqual(layer.npu.antiquant_group_size, 32)
        self.assertEqual(layer.npu.storage, "nd_int32_twos_complement_int4")

    def test_real_checkpoint_slice_two_groups(self) -> None:
        down = LAYER0_WEIGHT_SHAPES["language_model.layers.0.mlp.down_proj.weight_shape"]
        gate = LAYER0_WEIGHT_SHAPES["language_model.layers.0.mlp.gate_proj.weight_shape"]
        up = LAYER0_WEIGHT_SHAPES["language_model.layers.0.mlp.up_proj.weight_shape"]
        self.assertEqual(down, (TEXT_HIDDEN_SIZE, TEXT_INTERMEDIATE_SIZE))
        self.assertEqual(gate, (TEXT_INTERMEDIATE_SIZE, TEXT_HIDDEN_SIZE))
        self.assertEqual(up, (TEXT_INTERMEDIATE_SIZE, TEXT_HIDDEN_SIZE))
        self.assertEqual(DOWN_PROJ_PACKED_SHAPE, (5120, 17408 // 8))
        self.assertEqual(DOWN_PROJ_SCALE_SHAPE, (5120, 17408 // 32))
        self.assertEqual(DOWN_PROJ_ZERO_POINT_SHAPE, (5120 // 8, 17408 // 32))

        packed = torch.tensor(DOWN_PROJ_ROW0_PACKED_INT32, dtype=torch.int32).reshape(1, 8)
        quantized = unpack_from_int32(packed, 4, (1, 64), 1)
        official = official_unpack_from_int32(packed, 4, (1, 64), 1)
        self.assertTrue(torch.equal(quantized, official))
        self.assertTrue(int(quantized.min()) >= -8 and int(quantized.max()) <= 7)

        zp_words = torch.tensor(DOWN_PROJ_ROW0_ZP_GROUPS01, dtype=torch.int32).reshape(1, 2)
        # packed_dim=0 stores one word per group for the first 8 rows. Keep row 0.
        zero_rows = unpack_from_int32(zp_words, 4, (8, 2), 0)
        zero_point = zero_rows[:1]
        scale_bits = torch.tensor(DOWN_PROJ_ROW0_SCALE_BF16_BITS, dtype=torch.int16)
        scale = scale_bits.view(torch.bfloat16).reshape(1, 2)
        weight = dequantize_group_int(quantized, scale, zero_point)
        official_weight = official_dequantize(quantized, scale, zero_point, _args())
        self.assertTrue(torch.equal(weight, official_weight))
        group0 = weight[:, :32]
        group1 = weight[:, 32:]
        manual0 = (quantized[:, :32].to(torch.bfloat16) - zero_point[:, :1]) * scale[:, :1]
        manual1 = (quantized[:, 32:].to(torch.bfloat16) - zero_point[:, 1:]) * scale[:, 1:]
        self.assertTrue(torch.equal(group0, manual0))
        self.assertTrue(torch.equal(group1, manual1))
        self.assertNotEqual(int(zero_point[0, 0]), int(zero_point[0, 1]))
        CPU_METRICS["real_slice"] = {
            "data_origin": "public_checkpoint_slice",
            "tensor": "language_model.layers.0.mlp.down_proj row 0, K 0:64",
            "full_layer_verified": False,
            "full_shard_downloaded": False,
            "quantized_min": int(quantized.min()),
            "quantized_max": int(quantized.max()),
            "zero_point_group0": int(zero_point[0, 0]),
            "zero_point_group1": int(zero_point[0, 1]),
            "scale_group0": float(scale[0, 0].float()),
            "scale_group1": float(scale[0, 1].float()),
            "matches_official_unpack_and_dequantize": True,
        }

    def test_npu_entry_is_skipped_without_device(self) -> None:
        report = run_npu_acceptance()
        CPU_METRICS["npu_acceptance"] = report
        self.assertEqual(report["status"], "skipped")
        self.assertFalse(report["npu_verified"])
        self.assertFalse(report["hardware"]["cpu_fallback_used_as_npu"])
        self.assertFalse(report["hardware"]["torch_npu_importable"])
        self.assertFalse(report["hardware"]["torch_npu_is_available"])
        self.assertIsNone(report["hardware"]["npu_smi"])


if __name__ == "__main__":
    unittest.main()

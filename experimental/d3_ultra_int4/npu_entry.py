# SPDX-License-Identifier: Apache-2.0
"""NPU entry for one INT4 group-32 layer.

The reference is a BF16 linear layer whose weight is the dequantized INT4
matrix ``(q - zero_point) * scale``. It is not the original unquantized
checkpoint. Without an Ascend device this module returns ``skipped`` and
does not run a CPU matmul under the NPU name.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from typing import Any

import torch

from experimental.d3_ultra_int4.dequant import dequantize_group_int
from experimental.d3_ultra_int4.npu_layout import convert_unpacked_to_npu_int4
from experimental.d3_ultra_int4.schema import GROUP_SIZE

ACCEPTANCE_COMMAND = (
    "python -m experimental.d3_ultra_int4.npu_entry --accept --output /tmp/d3-ultra-int4-npu-acceptance.json"
)

# Proposed on-device threshold against the BF16 dequant linear. The CPU
# suite does not use this threshold to claim an NPU pass.
NPU_ATOL = 1e-2
NPU_RTOL = 1e-2


def probe_hardware() -> dict[str, Any]:
    """Report what this process can actually see. Never treats CPU as NPU."""

    torch_npu_error = None
    torch_npu_version = None
    try:
        import torch_npu  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001 - record the real import failure
        torch_npu = None
        torch_npu_error = f"{type(exc).__name__}: {exc}"
    else:
        torch_npu_version = getattr(torch_npu, "__version__", "unknown")

    npu_mod = getattr(torch, "npu", None)
    npu_available = False
    npu_available_error = None
    if npu_mod is not None and hasattr(npu_mod, "is_available"):
        try:
            npu_available = bool(npu_mod.is_available())
        except Exception as exc:  # noqa: BLE001
            npu_available_error = f"{type(exc).__name__}: {exc}"

    return {
        "torch_version": torch.__version__,
        "torch_cuda_is_available": bool(torch.cuda.is_available()),
        "torch_npu_importable": torch_npu is not None,
        "torch_npu_version": torch_npu_version,
        "torch_npu_import_error": torch_npu_error,
        "torch_npu_is_available": npu_available,
        "torch_npu_is_available_error": npu_available_error,
        "npu_smi": shutil.which("npu-smi"),
        "ascend_toolkit_dir_present": os.path.isdir("/usr/local/Ascend"),
        "cpu_fallback_used_as_npu": False,
    }


def _synthetic_layer(seed: int = 20261119) -> dict[str, torch.Tensor]:
    """Labeled synthetic layer. Not a slice of d3-ultra-INT4."""

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    rows = 16
    cols = 64
    groups = cols // GROUP_SIZE
    quantized = torch.randint(-8, 8, (rows, cols), dtype=torch.int8, generator=generator)
    zero_point = torch.randint(-8, 8, (rows, groups), dtype=torch.int8, generator=generator)
    scale = torch.randn(rows, groups, dtype=torch.float32, generator=generator).to(torch.bfloat16)
    scale = torch.where(scale == 0, torch.tensor(0.01, dtype=torch.bfloat16), scale)
    activation = torch.randn(4, cols, dtype=torch.bfloat16, generator=generator)
    return {
        "data_origin": "synthetic",
        "quantized": quantized,
        "zero_point": zero_point,
        "scale": scale,
        "activation": activation,
    }


def run_npu_acceptance(seed: int = 20261119) -> dict[str, Any]:
    """Run the real operator when an NPU is present, otherwise skip."""

    hardware = probe_hardware()
    base: dict[str, Any] = {
        "entry": "torch_npu.npu_weight_quant_batchmatmul",
        "reference": "bf16_linear_of_same_int4_dequant_not_original_bf16_model",
        "data_origin": "synthetic",
        "hardware": hardware,
        "npu_verified": False,
        "acceptance_command": ACCEPTANCE_COMMAND,
        "target_machine": "Ascend 910B2, CANN 9.2, torch 2.10, matching torch_npu",
        "layout": {
            "x": "(M, K) bfloat16 ND, not transposed",
            "weight": "(K, N/8) int32, two's-complement nibbles along N",
            "antiquant_scale": "(K/32, N) bfloat16 ND",
            "antiquant_offset": "(K/32, N) bfloat16 ND, value = -zero_point",
            "antiquant_group_size": GROUP_SIZE,
            "nz": "not used; A2 per-group NZ expects group 64 or 128 and graph mode",
        },
    }
    if not hardware["torch_npu_importable"] or not hardware["torch_npu_is_available"]:
        base["status"] = "skipped"
        base["reason"] = "No usable Ascend NPU in this process. CPU dequant tests are separate and are not an NPU pass."
        return base

    import torch_npu  # type: ignore[import-not-found]

    sample = _synthetic_layer(seed)
    weight_bf16 = dequantize_group_int(sample["quantized"], sample["scale"], sample["zero_point"])
    prepared = convert_unpacked_to_npu_int4(sample["quantized"], sample["scale"], sample["zero_point"])
    signed_kn = sample["quantized"].transpose(0, 1).to(torch.int32).contiguous()

    device = torch.device("npu")
    activation = sample["activation"].to(device)
    reference_weight = weight_bf16.to(device)
    reference = torch.nn.functional.linear(activation, reference_weight)

    op_packed = torch_npu.npu_convert_weight_to_int4pack(signed_kn.to(device))
    our_packed = prepared.weight_int32.to(device)
    pack_equal = bool(torch.equal(op_packed.cpu(), our_packed.cpu()))

    output = torch_npu.npu_weight_quant_batchmatmul(
        activation,
        op_packed,
        prepared.antiquant_scale.to(device),
        prepared.antiquant_offset.to(device),
        antiquant_group_size=prepared.antiquant_group_size,
    )
    difference = (output - reference).abs()
    denominator = reference.abs().clamp_min(1e-8)
    max_abs = float(difference.max().item())
    max_rel = float((difference / denominator).max().item())
    passed = pack_equal and bool(torch.allclose(output, reference, rtol=NPU_RTOL, atol=NPU_ATOL))
    base.update(
        {
            "status": "passed" if passed else "failed",
            "npu_verified": passed,
            "torch_npu_version": getattr(torch_npu, "__version__", "unknown"),
            "pack_matches_npu_convert_weight_to_int4pack": pack_equal,
            "max_abs_error_vs_bf16_dequant_linear": max_abs,
            "max_rel_error_vs_bf16_dequant_linear": max_rel,
            "atol": NPU_ATOL,
            "rtol": NPU_RTOL,
            "reason": None if passed else "NPU output or INT4 packing did not match the BF16 dequant linear.",
        }
    )
    return base


def main() -> None:
    parser = argparse.ArgumentParser(description="d3-ultra-INT4 single-layer NPU acceptance")
    parser.add_argument("--accept", action="store_true", help="run the NPU check or record skipped")
    parser.add_argument("--output", default="", help="optional JSON path")
    args = parser.parse_args()
    if not args.accept:
        parser.error("pass --accept; this entry does not guess a CPU substitute")
    report = run_npu_acceptance()
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.write("\n")
    print(text)
    if report["status"] == "failed":
        raise SystemExit(1)
    raise SystemExit(0)


if __name__ == "__main__":
    main()

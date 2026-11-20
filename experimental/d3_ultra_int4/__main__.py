# SPDX-License-Identifier: Apache-2.0
"""Run the step-1 CPU suite and the NPU probe."""

from __future__ import annotations

import json
import unittest

from experimental.d3_ultra_int4 import test_step1
from experimental.d3_ultra_int4.npu_entry import ACCEPTANCE_COMMAND


def main() -> None:
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_step1)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {
        "step": 1,
        "cpu_status": "passed" if result.wasSuccessful() else "failed",
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "metrics": test_step1.CPU_METRICS,
        "npu_acceptance_command": ACCEPTANCE_COMMAND,
        "prefix_bidir": "not_started",
    }
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()

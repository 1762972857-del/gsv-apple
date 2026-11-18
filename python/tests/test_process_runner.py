"""Tests for `gsv_apple.core.process_runner` subprocess & GIL isolation."""

from __future__ import annotations

import os
import pathlib
import tempfile
import unittest

import numpy as np

from gsv_apple.core.contract import OutputPathFirewallError
from gsv_apple.core.process_runner import (
    StageExecutionError,
    StageTimeoutError,
    SubprocessStageRunner,
)


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


class ProcessRunnerTest(unittest.TestCase):
    """Verify separate-process execution, GIL import firewall, and error handling."""

    def test_paired_pytorch_and_apple_runtime_subprocesses(self) -> None:
        """Paired stages run in distinct PIDs and exchange arrays outside the repo."""
        runner = SubprocessStageRunner(default_timeout_s=15.0)
        with runner.external_workspace() as ext_dir:
            helper_mod = ext_dir / "stage_helpers.py"
            helper_mod.write_text(
                "\n".join(
                    [
                        "import os, pathlib, numpy as np",
                        "def emit_golden(payload, work_dir):",
                        "    arr = np.arange(payload['n'], dtype=np.float32)",
                        "    out = pathlib.Path(work_dir) / 'golden.npy'",
                        "    np.save(out, arr)",
                        "    return {'golden_file': out.name, 'role': os.environ['GSV_STAGE_ROLE']}",
                        "def eval_apple(payload, work_dir):",
                        "    arr = np.load(pathlib.Path(work_dir) / payload['golden_file'])",
                        "    return {'sum': float(arr.sum()), 'role': os.environ['GSV_STAGE_ROLE']}",
                        "def sleep_forever(payload, work_dir):",
                        "    import time",
                        "    time.sleep(payload['seconds'])",
                        "    return {}",
                        "def try_import_coreml(payload, work_dir):",
                        "    import coremltools",
                        "    return {'ok': True}",
                        "def try_import_torch(payload, work_dir):",
                        "    import torch",
                        "    return {'ok': True}",
                    ]
                ),
                encoding="utf-8",
            )

            r_pt = runner.run_stage(
                "pytorch",
                "stage_helpers:emit_golden",
                {"n": 6},
                work_dir=ext_dir,
                extra_python_paths=[ext_dir],
            )
            r_ap = runner.run_stage(
                "apple_runtime",
                "stage_helpers:eval_apple",
                {"golden_file": r_pt.payload["golden_file"]},
                work_dir=ext_dir,
                extra_python_paths=[ext_dir],
            )

            self.assertEqual(r_pt.payload["role"], "pytorch")
            self.assertEqual(r_ap.payload["role"], "apple_runtime")
            self.assertAlmostEqual(r_ap.payload["sum"], 15.0)
            self.assertNotEqual(r_pt.pid, os.getpid())
            self.assertNotEqual(r_ap.pid, os.getpid())
            self.assertNotEqual(r_pt.pid, r_ap.pid)

            # Verify GIL role import firewall blocks cross-runtime imports.
            with self.assertRaises(StageExecutionError) as pt_ctx:
                runner.run_stage(
                    "pytorch",
                    "stage_helpers:try_import_coreml",
                    {},
                    work_dir=ext_dir,
                    extra_python_paths=[ext_dir],
                )
            self.assertEqual(pt_ctx.exception.error_type, "ImportError")
            self.assertIn("coremltools", pt_ctx.exception.error_message)

            with self.assertRaises(StageExecutionError) as ap_ctx:
                runner.run_stage(
                    "apple_runtime",
                    "stage_helpers:try_import_torch",
                    {},
                    work_dir=ext_dir,
                    extra_python_paths=[ext_dir],
                )
            self.assertEqual(ap_ctx.exception.error_type, "ImportError")
            self.assertIn("torch", ap_ctx.exception.error_message)

            # Verify timeout handling.
            with self.assertRaises(StageTimeoutError):
                runner.run_stage(
                    "pytorch",
                    "stage_helpers:sleep_forever",
                    {"seconds": 5.0},
                    work_dir=ext_dir,
                    timeout_s=0.3,
                    extra_python_paths=[ext_dir],
                )

    def test_in_repo_work_dir_refused(self) -> None:
        """Passing a `work_dir` inside the git worktree must raise `OutputPathFirewallError`."""
        runner = SubprocessStageRunner()
        with self.assertRaises(OutputPathFirewallError):
            runner.run_stage(
                "pytorch",
                "does.not:matter",
                {},
                work_dir=REPO_ROOT / "outputs",
            )


if __name__ == "__main__":
    unittest.main()

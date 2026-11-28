from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import unittest
import wave
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from gsv_apple.cli.main import main as cli_main
from gsv_apple.cli.pipeline_ops import (
    DEFAULT_MAX_TOKENS_PER_PHONE,
    MIN_SAFE_TARGET_PHONES,
    WARN_SAFE_TARGET_PHONES,
    VoicePromptTooLongError,
    compute_safe_max_target_phones,
    evaluate_voice_headroom,
)
from gsv_apple.core.contract import validate_manifest_file
from gsv_apple.core.process_runner import SubprocessStageRunner
from gsv_apple.plugins.frontend_ja_openjtalk import DICT_DIR_NAME, REQUIRED_DICT_SHA256


def _write_synthetic_wav(path: Path, sample_rate: int = 32000, duration_s: float = 0.4, freq: float = 440.0) -> None:
    n = int(sample_rate * duration_s)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    sig = 0.25 * np.sin(2.0 * math.pi * freq * t) + 0.1 * np.sin(2.0 * math.pi * (freq * 2.5) * t)
    pcm16 = np.clip(sig * 32767.0, -32768.0, 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


# Executed strictly inside a role="pytorch" worker so the test process never imports torch.
def _make_tiny_checkpoints_worker(payload: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    del work_dir
    from gsv_apple.plugins.family_vits import VITSFamilyPlugin

    out_dir = Path(payload["out_dir"])
    seed = int(payload.get("seed", 2026))
    family = VITSFamilyPlugin(use_subprocess=False)
    paths = family.make_tiny_model(seed=seed, output_dir=out_dir, variant="v2ProPlus")
    return {
        "gpt": str(paths["gpt"]),
        "sovits": str(paths["sovits"]),
        "pid": os.getpid(),
    }


def _invoke_cli(argv: list[str]) -> tuple[int, str, str]:
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        rc = cli_main(argv)
    return rc, buf_out.getvalue(), buf_err.getvalue()


class CLIExportVerifyBundleTests(unittest.TestCase):
    def test_cli_inspect_plan_export_verify_bundle_and_firewall(self) -> None:
        had_torch = "torch" in sys.modules
        had_coremltools = "coremltools" in sys.modules
        runner = SubprocessStageRunner(default_timeout_s=300.0)
        repo_root = Path(__file__).resolve().parents[2]

        with runner.external_workspace(prefix="gsv_cli_e2e_") as tmp_dir:
            ckpt_dir = tmp_dir / "tiny_ckpts"
            mk_res = runner.run_stage(
                role="pytorch",
                entrypoint="tests.test_cli_export_bundle:_make_tiny_checkpoints_worker",
                payload={"out_dir": str(ckpt_dir), "seed": 2026},
                work_dir=tmp_dir,
            )
            gpt_ckpt = Path(mk_res.payload["gpt"])
            sovits_ckpt = Path(mk_res.payload["sovits"])

            ref_wav_1 = tmp_dir / "ref_default.wav"
            ref_wav_2 = tmp_dir / "ref_soft.wav"
            ref_wav_3 = tmp_dir / "ref_bright.wav"
            _write_synthetic_wav(ref_wav_1, freq=440.0)
            _write_synthetic_wav(ref_wav_2, freq=520.0)
            _write_synthetic_wav(ref_wav_3, freq=600.0)

            # Create a mock OpenJTalk dict + user.dict with valid SHA-256 constants patched during test.
            mock_dic_dir = tmp_dir / DICT_DIR_NAME
            mock_dic_dir.mkdir(parents=True)
            mock_files = {
                "sys.dic": b"synthetic-sys-dic-payload",
                "unk.dic": b"synthetic-unk-dic-payload",
                "matrix.bin": b"synthetic-matrix-bin-payload",
                "char.bin": b"synthetic-char-bin-payload",
            }
            mock_hashes = {
                name: hashlib.sha256(data).hexdigest() for name, data in mock_files.items()
            }
            for name, data in mock_files.items():
                (mock_dic_dir / name).write_bytes(data)

            user_dict_file = tmp_dir / "custom_user.dict"
            user_dict_file.write_bytes(b"synthetic-user-dict-v1")

            # 1) inspect --json
            rc, out, err = _invoke_cli(
                ["inspect", "--gpt", str(gpt_ckpt), "--sovits", str(sovits_ckpt), "--json"]
            )
            self.assertEqual(rc, 0, f"inspect failed: {err}")
            insp_doc = json.loads(out)
            self.assertEqual(insp_doc["inspection"]["family_id"], "gsv-vits")
            self.assertEqual(insp_doc["inspection"]["variant"], "v2ProPlus")
            self.assertEqual(insp_doc["inspection"]["sample_rate"], 32000)
            self.assertEqual(insp_doc["inspection"]["hop_samples"], 640)
            self.assertEqual(insp_doc["inspection"]["receptive_field_frames"], 12)
            self.assertNotEqual(insp_doc["pytorch_pid"], os.getpid())
            if not had_torch:
                self.assertNotIn("torch", sys.modules)
            if not had_coremltools:
                self.assertNotIn("coremltools", sys.modules)

            # 2) plan --policy balanced_dialogue --set ... --corpus ... --out ... --json
            corpus_txt = tmp_dir / "corpus.txt"
            corpus_txt.write_text(
                "おはよう。\n今日はとても良い天気ですね。\n成功率は99.9％？\nちょっと待って！\n",
                encoding="utf-8",
            )
            plan_out = tmp_dir / "resolved_policy.json"
            rc, out, err = _invoke_cli(
                [
                    "plan",
                    "--policy",
                    "balanced_dialogue",
                    "--set",
                    "buckets.acoustic=64,96",
                    "--set",
                    "vocoder_window.core_frames=64",
                    "--set",
                    "memory.prewarm=false",
                    "--corpus",
                    str(corpus_txt),
                    "--out",
                    str(plan_out),
                    "--json",
                ]
            )
            self.assertEqual(rc, 0, f"plan failed: {err}")
            plan_doc = json.loads(out)
            self.assertEqual(plan_doc["resolved_policy"]["buckets"]["acoustic"], [64, 96])
            self.assertEqual(plan_doc["vocoder_window"]["core"], 64)
            self.assertEqual(plan_doc["vocoder_window"]["halo"], 17)
            self.assertEqual(plan_doc["vocoder_window"]["frames"], 98)
            self.assertFalse(plan_doc["memory_policy"]["prewarm"]["enabled"])
            self.assertIn("corpus_stats", plan_doc["resolved_policy"]["buckets"])
            self.assertEqual(plan_doc["resolved_policy"]["buckets"]["corpus_stats"]["lines"], 4)
            self.assertGreater(plan_doc["memory_estimate"]["total_bytes"], 0)
            self.assertTrue(plan_out.is_file())

            # Invalid --set override must fail cleanly with non-zero exit.
            rc_bad, _, err_bad = _invoke_cli(
                ["plan", "--policy", "balanced_dialogue", "--set", "unknown.key=123", "--json"]
            )
            self.assertNotEqual(rc_bad, 0)
            self.assertIn("unknown.key", err_bad)

            # 3) L4 firewall: --out inside git repo MUST fail with non-zero exit and create nothing.
            forbidden_plan = repo_root / "_should_never_exist_plan.json"
            rc_fw1, _, _ = _invoke_cli(
                ["plan", "--policy", "balanced_dialogue", "--out", str(forbidden_plan), "--json"]
            )
            self.assertEqual(rc_fw1, 2)
            self.assertFalse(forbidden_plan.exists())

            forbidden_bundle = repo_root / "_should_never_exist_bundle.gsvbundle"
            rc_fw2, _, _ = _invoke_cli(
                [
                    "export",
                    "--gpt",
                    str(gpt_ckpt),
                    "--sovits",
                    str(sovits_ckpt),
                    "--bundle-id",
                    "firewall-test",
                    "--ref-audio",
                    str(ref_wav_1),
                    "--ref-text",
                    "おはよう。",
                    "--out",
                    str(forbidden_bundle),
                    "--json",
                ]
            )
            self.assertEqual(rc_fw2, 2)
            self.assertFalse(forbidden_bundle.exists())

            # 4) export (multi-voice + mock verified dict + dual-process verify)
            bundle_dir = tmp_dir / "tiny_exported.gsvbundle"
            report_path = tmp_dir / "custom_run_report.json"

            # Patch REQUIRED_DICT_SHA256 only for dict validation; pass --no-dict to OpenJTalk runtime
            # inside worker via mock_dic_dir not matching real MeCab unless we keep dict_dir for bundling only.
            # Notice: when pyopenjtalk is installed, passing a fake mock_dic_dir directly to OpenJTalk()
            # would fail MeCab init. Instead test with real pyopenjtalk bundled dict if present, OR
            # export with --no-dict then attach verified mock dict during export via real dict!
            import importlib.util

            real_dic_dir: Path | None = None
            if importlib.util.find_spec("pyopenjtalk") is not None:
                import pyopenjtalk

                cand = Path(os.fsdecode(pyopenjtalk.OPEN_JTALK_DICT_DIR))
                if cand.is_dir() and (cand / "sys.dic").is_file():
                    real_dic_dir = cand

            export_argv = [
                "export",
                "--gpt",
                str(gpt_ckpt),
                "--sovits",
                str(sovits_ckpt),
                "--bundle-id",
                "tiny-cli-v2pp",
                "--display-name",
                "Tiny CLI Test Voice",
                "--policy",
                "balanced_dialogue",
                "--set",
                "buckets.semantic_prefill=32,64",
                "--set",
                "buckets.acoustic=16,40",
                "--set",
                "vocoder_window.core_frames=32",
                "--set",
                "vocoder_window.halo_frames=16",
                "--set",
                "vocoder_window.safety_margin_frames=4",
                "--voice",
                f"default={ref_wav_1}::おはよう。::ja",
                "--voice",
                f"soft={ref_wav_2}::今日はとても良い天気ですね。::ja",
                "--default-voice",
                "default",
                "--out",
                str(bundle_dir),
                "--report-out",
                str(report_path),
                "--json",
            ]
            if real_dic_dir is not None:
                export_argv.extend(["--dict-dir", str(real_dic_dir)])
            else:
                export_argv.extend(["--no-dict"])

            rc, out, err = _invoke_cli(export_argv)
            self.assertEqual(rc, 0, f"export failed:\nSTDOUT:\n{out}\nSTDERR:\n{err}")
            exp_doc = json.loads(out)
            self.assertTrue(exp_doc["ok"])
            self.assertEqual(exp_doc["quality_gate"]["numeric"]["status"], "pass")
            self.assertEqual(exp_doc["quality_gate"]["ear_review"], "pending")
            self.assertEqual(err, "")
            self.assertIn("voice_headroom", exp_doc)
            self.assertGreaterEqual(exp_doc["voice_headroom"]["min_safe_target_phones"], MIN_SAFE_TARGET_PHONES)
            self.assertEqual(sorted(exp_doc["voice_headroom"]["voices"].keys()), ["default", "soft"])
            self.assertGreater(len(exp_doc["warnings"]), 0)

            # Verify bundle layout, manifest validity, zero host paths, run_report, and disjoint PIDs.
            manifest_path = bundle_dir / "bundle_manifest.json"
            manifest = validate_manifest_file(manifest_path, verify_files=True)
            manifest_text = manifest_path.read_text(encoding="utf-8")
            self.assertNotIn(str(tmp_dir), manifest_text)
            self.assertNotIn("/Users/", manifest_text)
            self.assertEqual(manifest["artifacts"]["semantic"]["path"], "models/semantic.mlmodelc")
            self.assertEqual(manifest["artifacts"]["acoustic"]["path"], "models/acoustic.mlmodelc")
            self.assertEqual(manifest["artifacts"]["vocoder"]["path"], "models/vocoder.mlmodelc")
            self.assertEqual(sorted(manifest["voices"]["prompts"].keys()), ["default", "soft"])
            self.assertEqual(manifest["quality_gate"]["ear_review"], "pending")
            self.assertEqual(manifest["quality_gate"]["numeric"]["metrics_file"], "metrics/numeric.json")
            self.assertTrue((bundle_dir / "metrics" / "numeric.json").is_file())
            if real_dic_dir is not None:
                fe_assets = manifest["frontend"].get("assets", [])
                self.assertGreaterEqual(len(fe_assets), 4)
                paths = [a["path"] for a in fe_assets]
                self.assertEqual(paths, sorted(paths))
                self.assertTrue(any(p.endswith("sys.dic") for p in paths))

            self.assertTrue(report_path.is_file())
            run_report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(run_report["ear_review"], "pending")
            self.assertEqual(run_report["numeric_status"], "pass")
            self.assertEqual(run_report["bundle_id"], "tiny-cli-v2pp")
            self.assertEqual(run_report["voice_headroom"], exp_doc["voice_headroom"])
            self.assertEqual(run_report["warnings"], exp_doc["warnings"])
            proc_iso = run_report["process_isolation"]
            self.assertTrue(proc_iso["disjoint"])
            self.assertIsNotNone(proc_iso["pytorch_pid"])
            self.assertGreater(len(proc_iso["apple_runtime_pids"]), 0)
            self.assertNotIn(proc_iso["pytorch_pid"], proc_iso["apple_runtime_pids"])
            self.assertNotIn(os.getpid(), proc_iso["apple_runtime_pids"])
            if not had_torch:
                self.assertNotIn("torch", sys.modules)
            if not had_coremltools:
                self.assertNotIn("coremltools", sys.modules)

            # 5) verify passes on clean bundle (offline + dual-process parity)
            rc, out, err = _invoke_cli(["verify", str(bundle_dir), "--json"])
            self.assertEqual(rc, 0, f"verify failed: {out}\n{err}")
            ver_doc = json.loads(out)
            self.assertTrue(ver_doc["ok"])
            self.assertTrue(ver_doc["checks"]["manifest"])

            rc, out, err = _invoke_cli(
                [
                    "verify",
                    str(bundle_dir),
                    "--gpt",
                    str(gpt_ckpt),
                    "--sovits",
                    str(sovits_ckpt),
                    "--json",
                ]
            )
            self.assertEqual(rc, 0, f"verify parity failed: {out}\n{err}")
            ver_parity = json.loads(out)
            self.assertTrue(ver_parity["ok"])
            self.assertTrue(ver_parity["numeric"]["process_isolation"]["disjoint"])
            self.assertEqual(ver_parity["quality_gate"]["ear_review"], "pending")

            # 6) bundle: repackage WITHOUT recompiling models -> add 3rd voice, attach user.dict & mock dict,
            #    switch memory_policy to low_memory_iphone, and verify ear_review resets to "pending".
            # Temporarily mark source manifest as ear_review='approved' to verify bundle resets it.
            approved_src = tmp_dir / "approved_src.gsvbundle"
            import shutil

            shutil.copytree(bundle_dir, approved_src)
            src_m = json.loads((approved_src / "bundle_manifest.json").read_text(encoding="utf-8"))
            src_m["quality_gate"]["ear_review"] = "approved"
            src_m["quality_gate"]["reviewed_at"] = "2026-11-28T00:00:00Z"
            (approved_src / "bundle_manifest.json").write_text(json.dumps(src_m, indent=2), encoding="utf-8")

            repacked_dir = tmp_dir / "tiny_repacked.gsvbundle"
            with mock.patch.dict(REQUIRED_DICT_SHA256, mock_hashes, clear=True):
                rc, out, err = _invoke_cli(
                    [
                        "bundle",
                        str(approved_src),
                        "--out",
                        str(repacked_dir),
                        "--bundle-id",
                        "tiny-cli-repacked",
                        "--gpt",
                        str(gpt_ckpt),
                        "--sovits",
                        str(sovits_ckpt),
                        "--voice",
                        f"bright={ref_wav_3}::ちょっと待って！::ja",
                        "--user-dict",
                        str(user_dict_file),
                        "--memory-policy",
                        "low_memory_iphone",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0, f"bundle failed: {out}\n{err}")
            rep_doc = json.loads(out)
            self.assertTrue(rep_doc["ok"])
            self.assertEqual(rep_doc["ear_review"], "pending")
            self.assertEqual(sorted(rep_doc["voices"]), ["bright", "default", "soft"])
            self.assertIn("voice_headroom", rep_doc)
            self.assertEqual(sorted(rep_doc["voice_headroom"]["voices"].keys()), ["bright", "default", "soft"])
            self.assertGreater(len(rep_doc["warnings"]), 0)
            self.assertEqual(rep_doc["memory_policy"]["max_resident_buckets"], 1)
            self.assertFalse(rep_doc["memory_policy"]["prewarm"]["enabled"])
            self.assertFalse(rep_doc["memory_policy"]["kv_state"]["retain_between_utterances"])

            repacked_manifest = validate_manifest_file(
                repacked_dir / "bundle_manifest.json", verify_files=True
            )
            self.assertEqual(repacked_manifest["quality_gate"]["ear_review"], "pending")
            self.assertNotIn("reviewed_at", repacked_manifest["quality_gate"])
            # Compiled artifacts were copied verbatim (exact same SHA-256).
            for stage in ("semantic", "acoustic", "vocoder"):
                self.assertEqual(
                    repacked_manifest["artifacts"][stage]["sha256"],
                    manifest["artifacts"][stage]["sha256"],
                )
            fe_asset_paths = [a["path"] for a in repacked_manifest["frontend"].get("assets", [])]
            self.assertIn("frontend/user.dict", fe_asset_paths)

            # Repacked bundle passes verify cleanly.
            rc, out, err = _invoke_cli(["verify", str(repacked_dir), "--json"])
            self.assertEqual(rc, 0, f"verify repacked failed: {out}\n{err}")
            self.assertTrue(json.loads(out)["ok"])

            # L4 firewall on bundle --out inside git repo.
            forbidden_repack = repo_root / "_should_never_exist_repack.gsvbundle"
            rc_fw3, _, _ = _invoke_cli(
                ["bundle", str(bundle_dir), "--out", str(forbidden_repack), "--json"]
            )
            self.assertEqual(rc_fw3, 2)
            self.assertFalse(forbidden_repack.exists())

            # 7) Tamper checks on verify:
            # 7a) Tamper voice .bin -> verify MUST fail.
            tamper_bin_bundle = tmp_dir / "tamper_bin.gsvbundle"
            shutil.copytree(repacked_dir, tamper_bin_bundle)
            voice_bin = tamper_bin_bundle / "voices" / "default.bin"
            raw_bytes = bytearray(voice_bin.read_bytes())
            raw_bytes[0] ^= 0xFF
            voice_bin.write_bytes(bytes(raw_bytes))
            rc, out, _ = _invoke_cli(["verify", str(tamper_bin_bundle), "--json"])
            self.assertNotEqual(rc, 0)
            self.assertFalse(json.loads(out)["ok"])

            # 7b) Tamper frontend asset (user.dict) -> verify MUST fail.
            tamper_fe_bundle = tmp_dir / "tamper_fe.gsvbundle"
            shutil.copytree(repacked_dir, tamper_fe_bundle)
            (tamper_fe_bundle / "frontend" / "user.dict").write_bytes(b"corrupted-user-dict")
            rc, out, _ = _invoke_cli(["verify", str(tamper_fe_bundle), "--json"])
            self.assertNotEqual(rc, 0)
            self.assertFalse(json.loads(out)["ok"])

            # 7c) Tamper bundle_manifest.json -> verify MUST fail.
            tamper_manifest_bundle = tmp_dir / "tamper_manifest.gsvbundle"
            shutil.copytree(repacked_dir, tamper_manifest_bundle)
            bad_m = json.loads((tamper_manifest_bundle / "bundle_manifest.json").read_text(encoding="utf-8"))
            bad_m["bundle_id"] = "INVALID SLUG WITH SPACES!"
            (tamper_manifest_bundle / "bundle_manifest.json").write_text(
                json.dumps(bad_m, indent=2), encoding="utf-8"
            )
            rc, out, _ = _invoke_cli(["verify", str(tamper_manifest_bundle), "--json"])
            self.assertNotEqual(rc, 0)
            self.assertFalse(json.loads(out)["ok"])

            # 7d) Missing model.mil inside .mlmodelc -> verify must NOT crash with unhandled
            #     StageExecutionError; must still run voices & frontend checks and return structured ok=False.
            missing_mil_bundle = tmp_dir / "missing_mil.gsvbundle"
            shutil.copytree(repacked_dir, missing_mil_bundle)
            voc_mil = missing_mil_bundle / "models" / "vocoder.mlmodelc" / "model.mil"
            if voc_mil.is_file():
                voc_mil.unlink()
            rc, out, err = _invoke_cli(["verify", str(missing_mil_bundle), "--json"])
            self.assertEqual(rc, 1, f"expected rc=1, got {rc}, stderr={err}")
            mm_doc = json.loads(out)
            self.assertFalse(mm_doc["ok"])
            self.assertIn("default", mm_doc["checks"]["voices"])
            self.assertTrue(mm_doc["checks"]["voices"]["default"]["ok"])
            self.assertIn("frontend/user.dict", mm_doc["checks"]["frontend_assets"])
            self.assertFalse(mm_doc["checks"]["artifacts"]["vocoder"]["ok"])

            # 8) Regression: unknown --default-voice on bundle must raise ValueError (rc != 0)
            #    and not modify/create dst.
            untouched_dst = tmp_dir / "untouched_existing.gsvbundle"
            shutil.copytree(repacked_dir, untouched_dst)
            sentinel_manifest = (untouched_dst / "bundle_manifest.json").read_text(encoding="utf-8")
            rc_bad_dv, _, err_bad_dv = _invoke_cli(
                [
                    "bundle",
                    str(repacked_dir),
                    "--out",
                    str(untouched_dst),
                    "--default-voice",
                    "nonexistent",
                    "--json",
                ]
            )
            self.assertNotEqual(rc_bad_dv, 0)
            self.assertIn("nonexistent", err_bad_dv)
            self.assertEqual(
                (untouched_dst / "bundle_manifest.json").read_text(encoding="utf-8"),
                sentinel_manifest,
            )

            # 9) Regression: bundle failure inside _worker_extract_voices must NOT destroy existing dst
            #    and must clean up staging directory.
            corrupt_wav = tmp_dir / "corrupt.wav"
            corrupt_wav.write_bytes(b"not-a-valid-wav-file")
            rc_fail_b, _, _ = _invoke_cli(
                [
                    "bundle",
                    str(repacked_dir),
                    "--out",
                    str(untouched_dst),
                    "--gpt",
                    str(gpt_ckpt),
                    "--sovits",
                    str(sovits_ckpt),
                    "--voice",
                    f"broken={corrupt_wav}::おはよう。::ja",
                    "--json",
                ]
            )
            self.assertNotEqual(rc_fail_b, 0)
            self.assertTrue((untouched_dst / "bundle_manifest.json").is_file())
            self.assertEqual(
                (untouched_dst / "bundle_manifest.json").read_text(encoding="utf-8"),
                sentinel_manifest,
            )
            leftover_staging = list(tmp_dir.glob(f".{untouched_dst.name}.staging_*"))
            self.assertEqual(leftover_staging, [])

            # 10) Regression: re-exporting to an existing --out with --no-dict must NOT carry over
            #     stale frontend/ or voices/ files from the previous bundle.
            reexport_dir = tmp_dir / "reexport_target.gsvbundle"
            (reexport_dir / "frontend").mkdir(parents=True)
            (reexport_dir / "frontend" / "stale.dict").write_bytes(b"stale-frontend-data")
            (reexport_dir / "voices").mkdir(parents=True)
            (reexport_dir / "voices" / "stale.bin").write_bytes(b"stale-voice-data")
            rc_re, out_re, err_re = _invoke_cli(
                [
                    "export",
                    "--gpt",
                    str(gpt_ckpt),
                    "--sovits",
                    str(sovits_ckpt),
                    "--bundle-id",
                    "tiny-reexport-nodict",
                    "--policy",
                    "balanced_dialogue",
                    "--set",
                    "buckets.semantic_prefill=32,64",
                    "--set",
                    "buckets.acoustic=16,40",
                    "--set",
                    "vocoder_window.core_frames=32",
                    "--set",
                    "vocoder_window.halo_frames=16",
                    "--set",
                    "vocoder_window.safety_margin_frames=4",
                    "--ref-audio",
                    str(ref_wav_1),
                    "--ref-text",
                    "おはよう。",
                    "--no-dict",
                    "--skip-verify",
                    "--out",
                    str(reexport_dir),
                ]
            )
            self.assertEqual(rc_re, 0, f"re-export failed: {out_re}\n{err_re}")
            self.assertIn("warning:", err_re)
            self.assertIn("safe_max_target_phones=", err_re)
            self.assertFalse((reexport_dir / "frontend" / "stale.dict").exists())
            self.assertFalse((reexport_dir / "voices" / "stale.bin").exists())
            re_m = validate_manifest_file(reexport_dir / "bundle_manifest.json", verify_files=True)
            self.assertNotIn("assets", re_m["frontend"])

            # 11) Regression: verify --gpt --sovits handles schema-valid manifest omitting optional artifact.state.
            no_state_bundle = tmp_dir / "no_state.gsvbundle"
            shutil.copytree(bundle_dir, no_state_bundle)
            ns_m = json.loads((no_state_bundle / "bundle_manifest.json").read_text(encoding="utf-8"))
            ns_m["backend"]["required_capabilities"] = ["multifunction"]
            ns_m["artifacts"]["semantic"].pop("state", None)
            (no_state_bundle / "bundle_manifest.json").write_text(json.dumps(ns_m, indent=2), encoding="utf-8")
            rc_ns, out_ns, err_ns = _invoke_cli(
                [
                    "verify",
                    str(no_state_bundle),
                    "--gpt",
                    str(gpt_ckpt),
                    "--sovits",
                    str(sovits_ckpt),
                    "--json",
                ]
            )
            self.assertEqual(rc_ns, 0, f"verify without artifact.state failed: {out_ns}\n{err_ns}")
            self.assertTrue(json.loads(out_ns)["ok"])

            # 12) Safe target-phone gate: export aborts with VoicePromptTooLongError when P_safe < 16,
            #     cleaning staging and preserving existing destination bundle untouched.
            rc_short_aco, _, err_short_aco = _invoke_cli(
                [
                    "export",
                    "--gpt",
                    str(gpt_ckpt),
                    "--sovits",
                    str(sovits_ckpt),
                    "--bundle-id",
                    "too-tight-acoustic",
                    "--policy",
                    "balanced_dialogue",
                    "--set",
                    "buckets.semantic_prefill=32,64",
                    "--set",
                    "buckets.acoustic=16,32",
                    "--set",
                    "vocoder_window.core_frames=32",
                    "--set",
                    "vocoder_window.halo_frames=16",
                    "--set",
                    "vocoder_window.safety_margin_frames=4",
                    "--ref-audio",
                    str(ref_wav_1),
                    "--ref-text",
                    "おはよう。",
                    "--no-dict",
                    "--skip-verify",
                    "--out",
                    str(untouched_dst),
                    "--json",
                ]
            )
            self.assertNotEqual(rc_short_aco, 0)
            err_doc = json.loads(err_short_aco)
            self.assertEqual(err_doc["error_type"], "VoicePromptTooLongError")
            self.assertIn("safe_max_target_phones=12", err_doc["error"])
            self.assertIn("3-10s", err_doc["error"])
            self.assertEqual(
                (untouched_dst / "bundle_manifest.json").read_text(encoding="utf-8"),
                sentinel_manifest,
            )
            self.assertEqual(list(tmp_dir.glob(f".{untouched_dst.name}.staging_*")), [])

            # 13) Safe target-phone gate on bundle: adding an overlong reference prompt aborts with
            #     VoicePromptTooLongError, cleans staging, and preserves existing destination bundle.
            long_ref_wav = tmp_dir / "long_ref.wav"
            _write_synthetic_wav(long_ref_wav, duration_s=1.8, freq=330.0)
            rc_long_b, _, err_long_b = _invoke_cli(
                [
                    "bundle",
                    str(repacked_dir),
                    "--out",
                    str(untouched_dst),
                    "--gpt",
                    str(gpt_ckpt),
                    "--sovits",
                    str(sovits_ckpt),
                    "--voice",
                    f"too_long={long_ref_wav}::今日は朝からよく晴れていて、午後も穏やかな風が続きます。::ja",
                    "--json",
                ]
            )
            self.assertNotEqual(rc_long_b, 0)
            err_b_doc = json.loads(err_long_b)
            self.assertEqual(err_b_doc["error_type"], "VoicePromptTooLongError")
            self.assertIn("too_long", err_b_doc["error"])
            self.assertEqual(
                (untouched_dst / "bundle_manifest.json").read_text(encoding="utf-8"),
                sentinel_manifest,
            )
            self.assertEqual(list(tmp_dir.glob(f".{untouched_dst.name}.staging_*")), [])

            # Human-mode bundle with 16 <= P_safe < 48 succeeds and emits concise warning to stderr.
            human_bundle_dir = tmp_dir / "human_warn_repacked.gsvbundle"
            rc_hw, out_hw, err_hw = _invoke_cli(
                [
                    "bundle",
                    str(repacked_dir),
                    "--out",
                    str(human_bundle_dir),
                ]
            )
            self.assertEqual(rc_hw, 0, f"human bundle failed: {out_hw}\n{err_hw}")
            self.assertIn("warning:", err_hw)
            self.assertIn("safe_max_target_phones=", err_hw)
            self.assertIn("bundle=", out_hw)

    def test_safe_target_phone_four_wall_formula_and_headroom_gate(self) -> None:
        self.assertEqual(DEFAULT_MAX_TOKENS_PER_PHONE, 2.5)
        self.assertEqual(MIN_SAFE_TARGET_PHONES, 16)
        self.assertEqual(WARN_SAFE_TARGET_PHONES, 48)

        # Spec table concrete checks: prefill_max=640, kv_capacity=1024, acoustic_max=512, max_new=1000.
        self.assertEqual(
            compute_safe_max_target_phones(
                prompt_phone_count=85,
                prompt_code_count=190,
                max_prefill=640,
                kv_capacity=1024,
                max_acoustic=512,
                max_new_tokens=1000,
            ),
            204,
        )
        self.assertEqual(
            compute_safe_max_target_phones(
                prompt_phone_count=160,
                prompt_code_count=290,
                max_prefill=640,
                kv_capacity=1024,
                max_acoustic=512,
                max_new_tokens=1000,
            ),
            164,
        )
        self.assertEqual(
            compute_safe_max_target_phones(
                prompt_phone_count=230,
                prompt_code_count=400,
                max_prefill=640,
                kv_capacity=1024,
                max_acoustic=512,
                max_new_tokens=1000,
            ),
            10,
        )
        self.assertEqual(
            compute_safe_max_target_phones(
                prompt_phone_count=10,
                prompt_code_count=10,
                max_prefill=640,
                kv_capacity=1024,
                max_acoustic=512,
                max_new_tokens=1000,
                max_tokens_per_phone=0.0,
            ),
            0,
        )

        def _prompt(phones: int, codes: int) -> dict[str, Any]:
            return {
                "tensors": {
                    "prompt_phone_ids": {"shape": [phones]},
                    "prompt_codes": {"shape": [1, codes]},
                }
            }

        # Healthy headroom (>= 48) -> zero warnings.
        summary_ok, warnings_ok = evaluate_voice_headroom(
            prompts={"normal": _prompt(85, 190), "long_ok": _prompt(160, 290)},
            max_prefill=640,
            kv_capacity=1024,
            max_acoustic=512,
            max_new_tokens=1000,
        )
        self.assertEqual(summary_ok["min_safe_target_phones"], 164)
        self.assertEqual(summary_ok["voices"]["normal"]["ref_total"], 275)
        self.assertEqual(summary_ok["voices"]["normal"]["safe_max_target_phones"], 204)
        self.assertEqual(summary_ok["voices"]["long_ok"]["safe_max_target_phones"], 164)
        self.assertEqual(warnings_ok, [])

        # Low headroom (16 <= P_safe < 48) -> succeeds with structured warning.
        summary_warn, warnings_low = evaluate_voice_headroom(
            prompts={"tight": _prompt(200, 400)},  # R=600 -> wall_prefill=40
            max_prefill=640,
            kv_capacity=1024,
            max_acoustic=512,
            max_new_tokens=1000,
        )
        self.assertEqual(summary_warn["min_safe_target_phones"], 40)
        self.assertEqual(len(warnings_low), 1)
        self.assertEqual(warnings_low[0]["voice"], "tight")
        self.assertEqual(warnings_low[0]["safe_max_target_phones"], 40)

        # Illegal headroom (< 16) -> raises VoicePromptTooLongError.
        with self.assertRaises(VoicePromptTooLongError) as ctx:
            evaluate_voice_headroom(
                prompts={"normal": _prompt(85, 190), "too_long": _prompt(230, 400)},
                max_prefill=640,
                kv_capacity=1024,
                max_acoustic=512,
                max_new_tokens=1000,
            )
        msg = str(ctx.exception)
        self.assertIn("too_long", msg)
        self.assertIn("R=630", msg)
        self.assertIn("230 phones", msg)
        self.assertIn("400 codes", msg)
        self.assertIn("safe_max_target_phones=10", msg)
        self.assertIn("3-10s", msg)

    def test_policy_six_dimensions_jsonl_from_corpus_and_voices_json(self) -> None:
        from gsv_apple.cli.pipeline_ops import parse_voice_specs

        runner = SubprocessStageRunner(default_timeout_s=60.0)
        with runner.external_workspace(prefix="gsv_cli_policy_") as tmp_dir:
            corpus_jsonl = tmp_dir / "corpus.jsonl"
            lines = [
                json.dumps({"text": "おはよう。"}),
                json.dumps({"length": 48}),
                json.dumps({"phones": 92}),
                json.dumps({"phone_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}),
                json.dumps({"length": 140}),
            ]
            corpus_jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

            rc, out, err = _invoke_cli(
                [
                    "plan",
                    "--policy",
                    "balanced_dialogue",
                    "--set",
                    "buckets.strategy=from_corpus",
                    "--set",
                    "buckets.coverage=p95",
                    "--set",
                    "buckets.max_buckets_per_stage=3",
                    "--set",
                    "vocoder_window.core_frames=96",
                    "--set",
                    "vocoder_window.safety_margin_frames=4",
                    "--set",
                    "precision.semantic=w8",
                    "--set",
                    "compute_units.vocoder=cpu_and_gpu",
                    "--set",
                    "memory.max_resident_buckets=1",
                    "--set",
                    "memory.retain_kv_state=false",
                    "--set",
                    "cfm.steps=6",
                    "--corpus",
                    str(corpus_jsonl),
                    "--json",
                ]
            )
            self.assertEqual(rc, 0, f"plan from_corpus failed: {err}")
            doc = json.loads(out)
            self.assertEqual(doc["resolved_policy"]["buckets"]["strategy"], "from_corpus")
            self.assertLessEqual(len(doc["resolved_policy"]["buckets"]["acoustic"]), 3)
            self.assertEqual(doc["resolved_policy"]["precision"]["semantic"], "w8")
            self.assertEqual(doc["resolved_policy"]["compute_units"]["vocoder"], "cpu_and_gpu")
            self.assertEqual(doc["memory_policy"]["max_resident_buckets"], 1)
            self.assertFalse(doc["memory_policy"]["kv_state"]["retain_between_utterances"])
            self.assertEqual(doc["effective_policy"]["cfm"]["steps"], 6)
            self.assertEqual(doc["vocoder_window"]["halo"], 16)
            self.assertEqual(doc["vocoder_window"]["frames"], 96 + 32)

            # Explicit halo < receptive_field (12) must fail contract validation (exit code 3).
            rc_halo, _, _ = _invoke_cli(
                [
                    "plan",
                    "--policy",
                    "balanced_dialogue",
                    "--set",
                    "vocoder_window.halo_frames=4",
                    "--json",
                ]
            )
            self.assertEqual(rc_halo, 3)

            # voices-json parsing
            wav_a = tmp_dir / "a.wav"
            wav_b = tmp_dir / "b.wav"
            _write_synthetic_wav(wav_a)
            _write_synthetic_wav(wav_b)
            vj = tmp_dir / "voices.json"
            vj.write_text(
                json.dumps(
                    {
                        "default_voice": "calm",
                        "voices": [
                            {"name": "calm", "ref_audio": "a.wav", "ref_text": "おはよう。", "language": "ja"},
                            {"name": "happy", "ref_audio": str(wav_b), "ref_text": "こんにちは。", "language": "ja"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            specs, default_v = parse_voice_specs(voices_json=vj)
            self.assertEqual(default_v, "calm")
            self.assertEqual([s["name"] for s in specs], ["calm", "happy"])

            # Verify fresh CLI process never imports torch or coremltools directly.
            python_root = Path(__file__).resolve().parents[1]
            env = os.environ.copy()
            env["PYTHONPATH"] = str(python_root)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            probe = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    (
                        "import sys; from gsv_apple.cli.main import main; "
                        "rc = main(['plan', '--policy', 'balanced_dialogue', '--json']); "
                        "assert rc == 0; "
                        "assert 'torch' not in sys.modules, 'torch leaked'; "
                        "assert 'coremltools' not in sys.modules, 'coremltools leaked'"
                    ),
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(probe.returncode, 0, f"Fresh CLI import hygiene failed: {probe.stderr}")


if __name__ == "__main__":
    unittest.main()

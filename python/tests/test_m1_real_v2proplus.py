from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from gsv_apple.core.contract import (
    ensure_output_outside_git_worktree,
    validate_manifest,
    validate_manifest_file,
)
from gsv_apple.core.interfaces import StageExportSpec
from gsv_apple.core.metrics import NumericRuler, NumericThresholds, QualityGate
from gsv_apple.core.process_runner import SubprocessStageRunner


_REQUIRED_ENV_VARS: tuple[str, ...] = (
    "GSV_REAL_V2PP_GPT",
    "GSV_REAL_V2PP_SOVITS",
    "GSV_REAL_V2PP_REF_WAV",
    "GSV_REAL_V2PP_REF_TEXT",
)


def _real_v2pp_enabled() -> bool:
    return all(bool(os.environ.get(k)) for k in _REQUIRED_ENV_VARS)


def _extract_vocoder_window_np(
    latent: np.ndarray,
    core_start: int,
    *,
    core_frames: int,
    halo_frames: int,
    oob_rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    total_frames = int(latent.shape[-1])
    channels = int(latent.shape[1])
    w_frames = core_frames + 2 * halo_frames
    valid_core = min(core_start + core_frames, total_frames) - core_start
    win_start = core_start - halo_frames
    win_end = core_start + core_frames + halo_frames

    if oob_rng is not None:
        win_lat = (oob_rng.standard_normal((1, channels, w_frames)) * 10.0).astype(np.float32)
    else:
        win_lat = np.zeros((1, channels, w_frames), dtype=np.float32)
    win_mask = np.zeros((1, 1, w_frames), dtype=np.float32)

    src0 = max(0, win_start)
    src1 = min(total_frames, win_end)
    dst0 = src0 - win_start
    dst1 = dst0 + (src1 - src0)
    win_lat[:, :, dst0:dst1] = latent[:, :, src0:src1]
    win_mask[:, :, dst0:dst1] = 1.0
    return win_lat, win_mask, valid_core


# Runs strictly inside role="pytorch" subprocess (zero coremltools imports).
def _prepare_real_v2pp_pytorch_stage(payload: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    from gsv_apple.plugins.family_vits import VITSFamilyPlugin, run_real_pytorch_reference

    ckpt_paths = {k: Path(v) for k, v in payload["checkpoint_paths"].items()}
    policy = dict(payload["policy"])
    bundle_dir = Path(payload["bundle_dir"])
    ref_wav = Path(payload["ref_wav"])
    ref_text = str(payload["ref_text"])

    family = VITSFamilyPlugin(use_subprocess=False)
    inspection = family.inspect_checkpoints(ckpt_paths)
    voice_prompt = family.extract_voice_prompt(
        checkpoint_paths=ckpt_paths,
        ref_audio_path=ref_wav,
        ref_text=ref_text,
        frontend=None,
        output_bin_path=bundle_dir / "voices" / "default.bin",
    )
    stage_specs = family.build_export_wrappers(
        ckpt_paths,
        work_dir / "wrappers",
        policy,
    )
    ref_res = run_real_pytorch_reference(
        {
            "checkpoint_paths": {k: str(v) for k, v in ckpt_paths.items()},
            "voice_bin_path": str(bundle_dir / "voices" / "default.bin"),
            "voice_tensor_meta": voice_prompt["tensors"],
            "prefill_bucket": int(policy["buckets"]["semantic_prefill"][0]),
            "kv_capacity": int(stage_specs[0].metadata["state"]["kv_capacity"]),
            "decode_steps": int(payload.get("decode_steps", 8)),
            "acoustic_buckets": list(policy["buckets"]["acoustic"]),
            "vocoder_core_frames": int(policy["vocoder_window"]["core_frames"]),
            "vocoder_halo_frames": int(stage_specs[2].metadata["window"]["halo"]),
            "upstream_commit": family.upstream_commit,
        },
        work_dir / "reference",
    )

    return {
        "pid": os.getpid(),
        "stage_role": os.environ.get("GSV_STAGE_ROLE", ""),
        "upstream_commit": family.upstream_commit,
        "inspection": {
            "family_id": inspection.family_id,
            "variant": inspection.variant,
            "sample_rate": inspection.sample_rate,
            "hop_samples": inspection.hop_samples,
            "receptive_field_frames": inspection.receptive_field_frames,
            "source_sha256": dict(inspection.source_sha256),
            "model_config": dict(inspection.model_config),
        },
        "voice_prompt": dict(voice_prompt),
        "stage_specs": [
            {
                "stage_name": s.stage_name,
                "wrapper_path": str(s.wrapper_path),
                "input_specs": dict(s.input_specs),
                "compute_units": s.compute_units,
                "precision": s.precision,
                "metadata": dict(s.metadata),
            }
            for s in stage_specs
        ],
        "reference": ref_res,
    }


@unittest.skipUnless(
    _real_v2pp_enabled(),
    "Opt-in real v2ProPlus test; set GSV_REAL_V2PP_{GPT,SOVITS,REF_WAV,REF_TEXT} to run.",
)
class RealV2ProPlusCoreMLTest(unittest.TestCase):
    def test_real_v2proplus_export_compile_and_dual_process_parity(self) -> None:
        from gsv_apple.plugins.backend_coreml import CoreMLBackendPlugin

        ckpt_paths: dict[str, str] = {
            "gpt": str(Path(os.environ["GSV_REAL_V2PP_GPT"]).expanduser().resolve()),
            "sovits": str(Path(os.environ["GSV_REAL_V2PP_SOVITS"]).expanduser().resolve()),
        }
        for env_key, role_key in (
            ("GSV_REAL_V2PP_UPSTREAM", "upstream_dir"),
            ("GSV_REAL_V2PP_HUBERT", "hubert"),
            ("GSV_REAL_V2PP_SV", "sv"),
        ):
            val = os.environ.get(env_key)
            if val:
                ckpt_paths[role_key] = str(Path(val).expanduser().resolve())

        ref_wav = str(Path(os.environ["GSV_REAL_V2PP_REF_WAV"]).expanduser().resolve())
        ref_text = os.environ["GSV_REAL_V2PP_REF_TEXT"]

        policy: dict[str, Any] = {
            "policy_version": 1,
            "profile": "real_v2proplus_m1_verify",
            "backend": "coreml",
            "buckets": {
                "strategy": "fixed",
                "semantic_prefill": [256, 384],
                "acoustic": [96, 128],
            },
            "vocoder_window": {
                "core_frames": 128,
                "halo_frames": 16,
                "safety_margin_frames": 4,
            },
            "precision": {
                "semantic": "fp16",
                "acoustic": "fp16",
                "vocoder": "fp16",
            },
            "compute_units": {
                "semantic": "cpu_and_gpu",
                "acoustic": "cpu_and_gpu",
                "vocoder": "all",
            },
        }

        out_env = os.environ.get("GSV_REAL_V2PP_OUT")
        tmp_ctx = None if out_env else tempfile.TemporaryDirectory(prefix="gsv_real_v2pp_")
        try:
            root_dir = (
                ensure_output_outside_git_worktree(Path(out_env))
                if out_env
                else ensure_output_outside_git_worktree(Path(tmp_ctx.name))  # type: ignore[union-attr]
            )
            root_dir.mkdir(parents=True, exist_ok=True)
            pt_work = root_dir / "pytorch_work"
            cml_work = root_dir / "coreml_work"
            bundle_dir = root_dir / "bundle"
            bundle_dir.mkdir(parents=True, exist_ok=True)

            # Step 1: Run all PyTorch inspection, voice prompt, wrapper export & goldens in role="pytorch".
            runner = SubprocessStageRunner(default_timeout_s=900.0)
            pt_res = runner.run_stage(
                "pytorch",
                "tests.test_m1_real_v2proplus:_prepare_real_v2pp_pytorch_stage",
                {
                    "checkpoint_paths": ckpt_paths,
                    "policy": policy,
                    "bundle_dir": str(bundle_dir),
                    "ref_wav": ref_wav,
                    "ref_text": ref_text,
                    "decode_steps": 8,
                },
                work_dir=pt_work,
                extra_python_paths=(Path(__file__).resolve().parents[1],),
            )
            pt_payload = pt_res.payload
            self.assertEqual(pt_payload["stage_role"], "pytorch")
            insp = pt_payload["inspection"]
            self.assertEqual(insp["family_id"], "gsv-vits")
            self.assertEqual(insp["variant"], "v2ProPlus")
            self.assertEqual(int(insp["sample_rate"]), 32000)
            self.assertEqual(int(insp["hop_samples"]), 640)
            self.assertEqual(int(insp["receptive_field_frames"]), 12)

            stage_specs = [
                StageExportSpec(
                    stage_name=str(s["stage_name"]),
                    wrapper_path=Path(s["wrapper_path"]),
                    input_specs=dict(s["input_specs"]),
                    compute_units=str(s["compute_units"]),
                    precision=str(s["precision"]),
                    metadata=dict(s["metadata"]),
                )
                for s in pt_payload["stage_specs"]
            ]

            # Step 2: Compile all 3 stages with CoreMLBackendPlugin + verify MIL invariants.
            backend = CoreMLBackendPlugin()
            compiled_artifacts: dict[str, dict[str, Any]] = {}
            compiled_paths: dict[str, Path] = {}
            mil_reports: dict[str, dict[str, Any]] = {}

            for spec in stage_specs:
                art = backend.capture_and_compile(spec, cml_work / spec.stage_name, bundle_dir)
                compiled_artifacts[spec.stage_name] = dict(art)
                art_path = bundle_dir / str(art["path"])
                compiled_paths[spec.stage_name] = art_path

                ver = backend.verify_compiled_artifact(art_path)
                mil_reports[spec.stage_name] = dict(ver)
                self.assertGreater(int(ver["parsed_int32_consts"]), 0)
                self.assertEqual(int(ver["negative_axis_ops"]), 0, f"{spec.stage_name}: {ver}")
                self.assertEqual(int(ver["clamped_fp16_const_count"]), 0, f"{spec.stage_name}: {ver}")

            # Step 3: Load PyTorch reference fixtures and verify Core ML in role="apple_runtime".
            ref_npz = np.load(pt_payload["reference"]["reference_npz"])
            apple_pids: set[int] = set()

            # 3a) Stateful GPT prefill_256 + 8 decode steps.
            gpt_calls: list[tuple[str, dict[str, np.ndarray]]] = [
                (
                    "prefill_256",
                    {
                        "token_ids": ref_npz["gpt_token_ids"],
                        "pos_ids": ref_npz["gpt_pos_ids"],
                        "is_audio": ref_npz["gpt_is_audio"],
                        "attention_bias": ref_npz["gpt_attention_bias"],
                        "logit_pos": ref_npz["gpt_logit_pos"],
                    },
                )
            ]
            step_tokens = ref_npz["gpt_step_tokens"]
            step_apos = ref_npz["gpt_step_audio_pos"]
            step_cpos = ref_npz["gpt_step_cache_pos"]
            for i in range(step_tokens.shape[0]):
                gpt_calls.append(
                    (
                        "step",
                        {
                            "token": np.asarray([[int(step_tokens[i])]], dtype=np.int32),
                            "audio_pos": np.asarray([int(step_apos[i])], dtype=np.int32),
                            "cache_pos": np.asarray([int(step_cpos[i])], dtype=np.int32),
                        },
                    )
                )

            gpt_outs = backend.run_stateful_sequence(
                compiled_paths["semantic"],
                calls=gpt_calls,
                compute_units="cpu_and_gpu",
            )
            self.assertEqual(backend.last_stage_result.role, "apple_runtime")
            self.assertNotEqual(backend.last_stage_result.pid, pt_res.pid)
            apple_pids.add(backend.last_stage_result.pid)

            prefill_rep = NumericRuler.compare_logits(
                ref_npz["gpt_prefill_logits"], gpt_outs[0]["logits"]
            )
            self.assertEqual(prefill_rep.top1_agreement, 1.0)
            self.assertLess(prefill_rep.kl_divergence, 0.05)

            step_kls: list[float] = []
            step_top1s: list[float] = []
            step_max_abs: list[float] = []
            for i in range(step_tokens.shape[0]):
                rep = NumericRuler.compare_logits(
                    ref_npz["gpt_step_logits"][i], gpt_outs[i + 1]["logits"]
                )
                step_kls.append(float(rep.kl_divergence))
                step_top1s.append(float(rep.top1_agreement))
                step_max_abs.append(float(rep.max_abs))
                self.assertLess(rep.kl_divergence, 0.1)
            self.assertGreaterEqual(float(np.mean(step_top1s)), 0.875)

            # 3b) Acoustic bucket 96 vs 128 padding/mask invariance + Core ML vs PyTorch parity.
            valid_code_len = int(ref_npz["aco_valid_code_len"][0])
            valid_phone_len = int(ref_npz["aco_valid_phone_len"][0])
            valid_frames = 2 * valid_code_len

            pt_aco_bucket_diff = NumericRuler.max_abs_error(
                ref_npz["aco_b1_latent"][:, :, :valid_frames],
                ref_npz["aco_b2_latent"][:, :, :valid_frames],
            )
            self.assertLess(pt_aco_bucket_diff, 1e-4)

            cml_latents: dict[int, np.ndarray] = {}
            cml_means: dict[int, np.ndarray] = {}
            aco_parity: dict[int, dict[str, float]] = {}
            for tag, b in (("b1", 96), ("b2", 128)):
                p_out = backend.run_prediction(
                    compiled_paths["acoustic"],
                    function_name=f"prior_{b}",
                    inputs={
                        "codes": ref_npz[f"aco_{tag}_codes"],
                        "phones": ref_npz[f"aco_{tag}_phones"],
                        "ge_text": ref_npz["ge_text"],
                        "code_lengths": np.asarray([valid_code_len], dtype=np.int32),
                        "phone_lengths": np.asarray([valid_phone_len], dtype=np.int32),
                    },
                    compute_units="cpu_and_gpu",
                )
                self.assertEqual(backend.last_stage_result.role, "apple_runtime")
                apple_pids.add(backend.last_stage_result.pid)

                f_out = backend.run_prediction(
                    compiled_paths["acoustic"],
                    function_name=f"flow_{b}",
                    inputs={
                        "mean": p_out["mean"],
                        "log_scale": p_out["log_scale"],
                        "noise": ref_npz[f"aco_{tag}_noise"],
                        "mask": p_out["mask"],
                        "ge": ref_npz["ge"],
                    },
                    compute_units="cpu_and_gpu",
                )
                self.assertEqual(backend.last_stage_result.role, "apple_runtime")
                apple_pids.add(backend.last_stage_result.pid)

                cml_means[b] = p_out["mean"]
                cml_latents[b] = f_out["latent"]

                lat_snr = NumericRuler.snr_db(
                    ref_npz[f"aco_{tag}_latent"][:, :, :valid_frames],
                    f_out["latent"][:, :, :valid_frames],
                )
                lat_max = NumericRuler.max_abs_error(
                    ref_npz[f"aco_{tag}_latent"][:, :, :valid_frames],
                    f_out["latent"][:, :, :valid_frames],
                )
                aco_parity[b] = {"latent_snr_db": float(lat_snr), "latent_max_abs": float(lat_max)}
                self.assertGreater(lat_snr, 25.0)
                self.assertLess(float(np.max(np.abs(f_out["latent"][:, :, valid_frames:]))), 1e-3)

            cml_aco_bucket_diff = NumericRuler.max_abs_error(
                cml_latents[96][:, :, :valid_frames],
                cml_latents[128][:, :, :valid_frames],
            )
            self.assertLess(cml_aco_bucket_diff, 5e-2)

            # 3c) Vocoder sliding-window seam invariance + Core ML vs PyTorch waveform parity.
            voc_latent = ref_npz["voc_latent"]
            ref_full_wav = ref_npz["voc_full_wav"].reshape(-1)
            ref_win_wav = ref_npz["voc_windowed_wav"].reshape(-1)
            pt_voc_seam_diff = NumericRuler.max_abs_error(ref_full_wav, ref_win_wav)
            self.assertLess(pt_voc_seam_diff, 1e-4)

            core_frames = 128
            halo_frames = 16
            hop_samples = int(insp["hop_samples"])
            total_frames = int(voc_latent.shape[-1])

            def _run_cml_vocoder(cu: str, oob_seed: int | None) -> np.ndarray:
                oob_rng = np.random.default_rng(oob_seed) if oob_seed is not None else None
                out_chunks: list[np.ndarray] = []
                for idx in range(math.ceil(total_frames / core_frames)):
                    w_lat, w_mask, valid_core = _extract_vocoder_window_np(
                        voc_latent,
                        idx * core_frames,
                        core_frames=core_frames,
                        halo_frames=halo_frames,
                        oob_rng=oob_rng,
                    )
                    v_out = backend.run_prediction(
                        compiled_paths["vocoder"],
                        function_name="main",
                        inputs={
                            "latent": w_lat,
                            "mask": w_mask,
                            "ge": ref_npz["ge"],
                        },
                        compute_units=cu,
                    )
                    self.assertEqual(backend.last_stage_result.role, "apple_runtime")
                    apple_pids.add(backend.last_stage_result.pid)
                    s0 = halo_frames * hop_samples
                    s1 = (halo_frames + valid_core) * hop_samples
                    out_chunks.append(v_out["waveform"][:, :, s0:s1])
                return np.concatenate(out_chunks, axis=-1).reshape(-1)

            # Primary FP16 numeric parity ruler runs on Metal GPU (cpu_and_gpu), matching S5.
            cml_wav = _run_cml_vocoder("cpu_and_gpu", oob_seed=777)
            self.assertEqual(cml_wav.shape, ref_full_wav.shape)
            wav_report = NumericRuler.compare_waveforms(
                ref_full_wav, cml_wav, sample_rate=int(insp["sample_rate"])
            )
            mid_high_lsd = NumericRuler.high_band_lsd_db(
                ref_full_wav,
                cml_wav,
                sample_rate=int(insp["sample_rate"]),
                f_low_hz=4000.0,
                f_high_hz=12000.0,
            )
            self.assertGreater(wav_report.snr_db, 30.0)
            self.assertLess(wav_report.max_abs, 5e-2)
            self.assertLess(mid_high_lsd, 2.0)
            self.assertIsNotNone(wav_report.high_band_lsd_db)
            # 32 kHz speech has ~-90 dB floor above 12 kHz; pure FP16 cast alone has ~1.9 dB 4-16 kHz LSD.
            self.assertLess(wav_report.high_band_lsd_db, 3.5)

            seam_center = core_frames * hop_samples
            cml_seam_max_abs = NumericRuler.max_abs_error(
                ref_full_wav[seam_center - hop_samples : seam_center + hop_samples],
                cml_wav[seam_center - hop_samples : seam_center + hop_samples],
            )
            self.assertLess(cml_seam_max_abs, 5e-2)

            # Also smoke-check ANE path (compute_units="all"): finite, zero OOB leakage, high correlation.
            ane_wav_oob = _run_cml_vocoder("all", oob_seed=777)
            ane_wav_zero = _run_cml_vocoder("all", oob_seed=None)
            self.assertTrue(np.all(np.isfinite(ane_wav_oob)))
            ane_oob_diff = NumericRuler.max_abs_error(ane_wav_zero, ane_wav_oob)
            self.assertLess(ane_oob_diff, 1e-3)
            ane_corr = float(np.corrcoef(ref_full_wav, ane_wav_oob)[0, 1])
            self.assertGreater(ane_corr, 0.98)
            ane_report = NumericRuler.compare_waveforms(
                ref_full_wav, ane_wav_oob, sample_rate=int(insp["sample_rate"])
            )

            # Confirm strictly disjoint OS processes between PyTorch and Core ML.
            self.assertNotIn(pt_res.pid, apple_pids)
            self.assertNotIn(os.getpid(), apple_pids)

            # Step 4: QualityGate (ear_review stays pending) + VoiceBundle v1 manifest validation.
            gate = QualityGate.evaluate(
                wav_report,
                thresholds=NumericThresholds(
                    max_abs_max=5e-2,
                    min_snr_db=30.0,
                    max_high_band_lsd_db=3.5,
                ),
            )
            self.assertEqual(gate["numeric"]["status"], "pass")
            self.assertEqual(gate["ear_review"], "pending")

            cfg = insp["model_config"]
            gpt_cfg = cfg["gpt"]
            policy_sha = hashlib.sha256(
                json.dumps(policy, sort_keys=True).encode("utf-8")
            ).hexdigest()
            manifest: dict[str, Any] = {
                "schema": "gsv-voicebundle/1.0",
                "requires_runtime": "0.1",
                "bundle_id": "real-m1-v2proplus-verify",
                "family": {
                    "id": insp["family_id"],
                    "variant": insp["variant"],
                    "config_version": 1,
                },
                "audio": {
                    "sample_rate": int(insp["sample_rate"]),
                    "channels": 1,
                    "sample_format": "float32",
                },
                "frontend": {"id": "ja-openjtalk", "symbol_set": "gsv-symbols-v2"},
                "backend": {
                    "id": backend.backend_id,
                    "min_os": {"iOS": "18.0", "macOS": "15.0"},
                    "required_capabilities": ["stateful_kv", "multifunction"],
                },
                "artifacts": compiled_artifacts,
                "pipeline": {
                    "semantic": {
                        "artifact": "semantic",
                        "prefill_buckets": list(policy["buckets"]["semantic_prefill"]),
                        "functions": {"prefill": "prefill_{B}", "step": "step"},
                        "vocab_size": int(gpt_cfg["vocab_size"]),
                        "eos_token": int(gpt_cfg["eos_token"]),
                        "max_new_tokens": 1000,
                        "sampler_defaults": {
                            "top_k": 15,
                            "top_p": 1.0,
                            "temperature": 1.0,
                        },
                    },
                    "acoustic": {
                        "artifact": "acoustic",
                        "buckets": list(policy["buckets"]["acoustic"]),
                        "functions": {"prior": "prior_{B}", "flow": "flow_{B}"},
                        "bucket_key": "max_codes_phones",
                        "latent_frames_per_code": int(cfg["latent_frames_per_code"]),
                    },
                    "vocoder": {
                        "artifact": "vocoder",
                        "input": "latent",
                        "hop_samples": hop_samples,
                        "receptive_field_frames": int(insp["receptive_field_frames"]),
                        "window": {
                            "frames": core_frames + 2 * halo_frames,
                            "core": core_frames,
                            "halo": halo_frames,
                        },
                    },
                },
                "voices": {
                    "default_voice": "default",
                    "tensor_schema": {
                        "prompt_phone_ids": "int32[P]",
                        "prompt_codes": "int32[1,T]",
                        "ge": f"float32[1,{int(cfg['gin_channels'])},1]",
                        "ge_text": f"float32[1,{int(cfg['ge_text_channels'])},1]",
                    },
                    "prompts": {"default": dict(pt_payload["voice_prompt"])},
                },
                "memory_policy": {
                    "max_resident_buckets": 2,
                    "prewarm": {
                        "enabled": True,
                        "strategy": "predicted_bucket",
                        "min_available_mb": 400,
                    },
                    "kv_state": {"retain_between_utterances": True},
                    "pressure_response": {
                        "warning": ["evict_idle_buckets", "shrink_scratch"],
                        "critical": ["evict_idle_buckets", "shrink_scratch", "release_kv_state"],
                    },
                },
                "resolved_policy": {
                    "policy_version": 1,
                    "profile": str(policy["profile"]),
                    "policy_sha256": policy_sha,
                    "buckets": {
                        "strategy": "fixed",
                        "semantic_prefill": list(policy["buckets"]["semantic_prefill"]),
                        "acoustic": list(policy["buckets"]["acoustic"]),
                    },
                    "vocoder_window": {
                        "core_frames": core_frames,
                        "halo_frames": halo_frames,
                        "safety_margin_frames": int(policy["vocoder_window"]["safety_margin_frames"]),
                    },
                    "precision": dict(policy["precision"]),
                    "compute_units": dict(policy["compute_units"]),
                },
                "quality_gate": gate,
                "provenance": {
                    "tool_version": "gsv-apple 0.1.0",
                    "created_at": "2026-11-25T12:00:00Z",
                    "upstream_commit": str(pt_payload["upstream_commit"]),
                    "source_sha256": dict(insp["source_sha256"]),
                },
            }
            validate_manifest(manifest, bundle_dir=bundle_dir, verify_files=True)
            manifest_path = bundle_dir / "bundle_manifest.json"
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            validate_manifest_file(manifest_path, verify_files=True)

            summary = {
                "gpt_prefill": {
                    "top1": float(prefill_rep.top1_agreement),
                    "kl": float(prefill_rep.kl_divergence),
                    "max_abs": float(prefill_rep.max_abs),
                    "snr_db": float(prefill_rep.snr_db),
                },
                "gpt_steps": {
                    "count": len(step_kls),
                    "mean_top1": float(np.mean(step_top1s)),
                    "max_kl": float(np.max(step_kls)),
                    "max_abs": float(np.max(step_max_abs)),
                },
                "acoustic": {
                    "pt_bucket_96_vs_128_max_abs": float(pt_aco_bucket_diff),
                    "cml_bucket_96_vs_128_max_abs": float(cml_aco_bucket_diff),
                    "parity": aco_parity,
                },
                "vocoder": {
                    "pt_seam_max_abs": float(pt_voc_seam_diff),
                    "cpu_and_gpu": {
                        "seam_max_abs": float(cml_seam_max_abs),
                        "max_abs": float(wav_report.max_abs),
                        "snr_db": float(wav_report.snr_db),
                        "lsd_4_12khz_db": float(mid_high_lsd),
                        "lsd_4_16khz_db": float(wav_report.high_band_lsd_db),
                    },
                    "all_ane": {
                        "oob_diff": float(ane_oob_diff),
                        "corr": float(ane_corr),
                        "max_abs": float(ane_report.max_abs),
                        "snr_db": float(ane_report.snr_db),
                        "lsd_4_16khz_db": float(ane_report.high_band_lsd_db),
                    },
                },
                "mil_reports": mil_reports,
                "quality_gate": gate,
                "pytorch_pid": pt_res.pid,
                "apple_runtime_pids": sorted(apple_pids),
            }
            (root_dir / "parity_summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            print("REAL_V2PP_PARITY_SUMMARY:", json.dumps(summary), flush=True)
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()


if __name__ == "__main__":
    unittest.main()

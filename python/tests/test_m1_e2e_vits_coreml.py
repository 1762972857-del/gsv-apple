from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Sequence
import unittest
import wave

import numpy as np

from gsv_apple.core.contract import validate_manifest, validate_manifest_file
from gsv_apple.core.interfaces import (
    FrontendSegment,
    LanguageFrontendPlugin,
    PluginRegistry,
    StageExportSpec,
)
from gsv_apple.core.metrics import NumericRuler, NumericThresholds, QualityGate
from gsv_apple.core.process_runner import SubprocessStageRunner


class _StubJapaneseFrontend:
    @property
    def frontend_id(self) -> str:
        return "ja-openjtalk"

    @property
    def symbol_set(self) -> str:
        return "gsv-symbols-v2"

    def text_to_segments(
        self,
        text: str,
        language: str | None = None,
    ) -> Sequence[FrontendSegment]:
        ids = tuple(1 + (ord(ch) % 24) for ch in text) or (1, 2, 3, 4)
        return (FrontendSegment(text=text, phone_ids=ids, language=language or "ja"),)

    def verify_assets(self, assets_dir: Path | None = None) -> bool:
        return True


def _write_synthetic_wav(path: Path, sample_rate: int = 32000, duration_s: float = 0.5) -> None:
    n = int(sample_rate * duration_s)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    sig = 0.25 * np.sin(2.0 * math.pi * 440.0 * t) + 0.1 * np.sin(2.0 * math.pi * 1320.0 * t)
    pcm16 = np.clip(sig * 32767.0, -32768.0, 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


# Executed strictly inside a `role="pytorch"` subprocess (zero coremltools imports).
def _prepare_vits_and_goldens_pytorch(payload: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    import torch

    from gsv_apple.plugins.family_vits import VITSFamilyPlugin
    from gsv_apple.plugins.family_vits.tiny_model import load_tiny_vits_models
    from gsv_apple.plugins.family_vits.wrappers import (
        GPTPrefillWrapper,
        GPTStepWrapper,
        MaskedVocoderWrapper,
        VITSFlowWrapper,
        VITSPriorWrapper,
        build_prefill_pack,
    )

    seed = int(payload["seed"])
    policy: dict[str, Any] = dict(payload["policy"])
    bundle_dir = Path(payload["bundle_dir"])
    ckpt_dir = work_dir / "checkpoints"
    wrappers_dir = work_dir / "wrappers"

    family = VITSFamilyPlugin(use_subprocess=False)
    registry = PluginRegistry()
    registry.register_family(family)
    frontend = _StubJapaneseFrontend()
    assert isinstance(frontend, LanguageFrontendPlugin)
    registry.register_frontend(frontend)

    ckpt_paths = family.make_tiny_model(seed=seed, output_dir=ckpt_dir, variant="v2ProPlus")
    inspection = family.inspect_checkpoints(ckpt_paths)
    stage_specs = family.build_export_wrappers(ckpt_paths, wrappers_dir, policy)

    ref_wav = work_dir / "ref.wav"
    _write_synthetic_wav(ref_wav, sample_rate=inspection.sample_rate, duration_s=0.4)
    voice_prompt = family.extract_voice_prompt(
        checkpoint_paths=ckpt_paths,
        ref_audio_path=ref_wav,
        ref_text="おはよう世界",
        frontend=frontend,
        output_bin_path=bundle_dir / "voices" / "default.bin",
    )

    # Load tiny models read-only for PyTorch golden outputs.
    models = load_tiny_vits_models(ckpt_paths)
    gpt = models.gpt.eval()
    sovits = models.sovits.eval()
    if hasattr(sovits.dec, "remove_weight_norm"):
        sovits.dec.remove_weight_norm()

    cfg = inspection.model_config
    gpt_cfg = cfg["gpt"]
    kv_capacity = int(gpt_cfg["kv_capacity"])
    inter_ch = int(cfg["inter_channels"])
    gin_ch = int(cfg["gin_channels"])
    ge_text_ch = int(cfg["ge_text_channels"])

    rng = np.random.default_rng(seed + 101)

    # 1) Semantic stateful GPT golden: prefill_32 + 4 autoregressive steps.
    prefill_bucket = int(policy["buckets"]["semantic_prefill"][0])
    text_len = 8
    prompt_len = 6
    l0 = text_len + prompt_len
    phones_seq = rng.integers(1, int(gpt_cfg["phoneme_vocab_size"]), size=(1, text_len), dtype=np.int32)
    prompts_seq = rng.integers(0, int(gpt_cfg["vocab_size"]) - 1, size=(1, prompt_len), dtype=np.int32)
    pack = build_prefill_pack(phones_seq, prompts_seq, bucket=prefill_bucket)

    prefill_w = GPTPrefillWrapper(gpt, bucket=prefill_bucket, kv_capacity=kv_capacity).eval()
    step_w = GPTStepWrapper(gpt, kv_capacity=kv_capacity).eval()

    step_tokens: list[np.ndarray] = []
    step_audio_pos: list[np.ndarray] = []
    step_cache_pos: list[np.ndarray] = []
    ref_step_logits: list[np.ndarray] = []

    with torch.no_grad():
        prefill_w.k_cache.zero_()
        prefill_w.v_cache.zero_()
        ref_prefill_logits = (
            prefill_w(
                torch.from_numpy(pack["token_ids"]),
                torch.from_numpy(pack["pos_ids"]),
                torch.from_numpy(pack["is_audio"]),
                torch.from_numpy(pack["attention_bias"]),
                torch.from_numpy(pack["logit_pos"]),
            )
            .numpy()
            .astype(np.float32)
        )
        step_w.k_cache.copy_(prefill_w.k_cache)
        step_w.v_cache.copy_(prefill_w.v_cache)

        next_tok = int(np.argmax(ref_prefill_logits[0]))
        for s_idx in range(4):
            tok_arr = np.asarray([[next_tok]], dtype=np.int32)
            apos_arr = np.asarray([prompt_len + s_idx], dtype=np.int32)
            cpos_arr = np.asarray([l0 + s_idx], dtype=np.int32)
            logits = (
                step_w(
                    torch.from_numpy(tok_arr),
                    torch.from_numpy(apos_arr),
                    torch.from_numpy(cpos_arr),
                )
                .numpy()
                .astype(np.float32)
            )
            step_tokens.append(tok_arr)
            step_audio_pos.append(apos_arr)
            step_cache_pos.append(cpos_arr)
            ref_step_logits.append(logits)
            next_tok = int(np.argmax(logits[0]))

    # 2) Acoustic padding / mask invariance golden across buckets 16 and 32.
    prior_w = VITSPriorWrapper(sovits).eval()
    flow_w = VITSFlowWrapper(sovits).eval()
    n_codes = 10
    n_phones = 9
    valid_frames = 2 * n_codes
    valid_codes = rng.integers(0, int(cfg["codebook_size"]), size=(1, 1, n_codes), dtype=np.int32)
    valid_phones = rng.integers(1, int(gpt_cfg["phoneme_vocab_size"]), size=(1, n_phones), dtype=np.int32)
    ge_np = rng.standard_normal((1, gin_ch, 1)).astype(np.float32) * 0.5
    ge_text_np = rng.standard_normal((1, ge_text_ch, 1)).astype(np.float32) * 0.5
    base_noise = rng.standard_normal((1, inter_ch, valid_frames)).astype(np.float32)

    acoustic_arrays: dict[str, np.ndarray] = {
        "ge": ge_np,
        "ge_text": ge_text_np,
        "n_codes": np.asarray([n_codes], dtype=np.int32),
        "n_phones": np.asarray([n_phones], dtype=np.int32),
    }
    for b in policy["buckets"]["acoustic"]:
        # Fill padded slots with adversarial non-zero garbage to verify strict masking.
        codes_b = rng.integers(0, int(cfg["codebook_size"]), size=(1, 1, b), dtype=np.int32)
        codes_b[:, :, :n_codes] = valid_codes
        phones_b = rng.integers(1, int(gpt_cfg["phoneme_vocab_size"]), size=(1, b), dtype=np.int32)
        phones_b[:, :n_phones] = valid_phones
        noise_b = (rng.standard_normal((1, inter_ch, 2 * b)) * 7.0).astype(np.float32)
        noise_b[:, :, :valid_frames] = base_noise
        code_len = np.asarray([n_codes], dtype=np.int32)
        phone_len = np.asarray([n_phones], dtype=np.int32)

        with torch.no_grad():
            m_t, ls_t, mk_t = prior_w(
                torch.from_numpy(codes_b),
                torch.from_numpy(phones_b),
                torch.from_numpy(ge_text_np),
                torch.from_numpy(code_len),
                torch.from_numpy(phone_len),
            )
            lat_t = flow_w(
                m_t,
                ls_t,
                torch.from_numpy(noise_b),
                mk_t,
                torch.from_numpy(ge_np),
            )

        acoustic_arrays[f"codes_{b}"] = codes_b
        acoustic_arrays[f"phones_{b}"] = phones_b
        acoustic_arrays[f"noise_{b}"] = noise_b
        acoustic_arrays[f"code_lengths_{b}"] = code_len
        acoustic_arrays[f"phone_lengths_{b}"] = phone_len
        acoustic_arrays[f"ref_mean_{b}"] = m_t.numpy().astype(np.float32)
        acoustic_arrays[f"ref_log_scale_{b}"] = ls_t.numpy().astype(np.float32)
        acoustic_arrays[f"ref_mask_{b}"] = mk_t.numpy().astype(np.float32)
        acoustic_arrays[f"ref_latent_{b}"] = lat_t.numpy().astype(np.float32)

    # 3) Vocoder full-utterance golden (56 frames > core=32 to exercise sliding-window seam).
    voc_w = MaskedVocoderWrapper(sovits).eval()
    total_frames = 56
    voc_latent = rng.standard_normal((1, inter_ch, total_frames)).astype(np.float32) * 2.0
    voc_mask = np.ones((1, 1, total_frames), dtype=np.float32)
    with torch.no_grad():
        ref_full_wav = (
            voc_w(torch.from_numpy(voc_latent), torch.from_numpy(voc_mask), torch.from_numpy(ge_np))
            .numpy()
            .astype(np.float32)
        )

    goldens_npz = work_dir / "e2e_goldens.npz"
    np.savez(
        goldens_npz,
        **{f"sem_{k}": v for k, v in pack.items()},
        sem_ref_prefill=ref_prefill_logits,
        sem_step_tokens=np.stack(step_tokens, axis=0),
        sem_step_audio_pos=np.stack(step_audio_pos, axis=0),
        sem_step_cache_pos=np.stack(step_cache_pos, axis=0),
        sem_ref_steps=np.stack(ref_step_logits, axis=0),
        **acoustic_arrays,
        voc_latent=voc_latent,
        voc_ref_full_wav=ref_full_wav,
    )

    return {
        "inspection": {
            "family_id": inspection.family_id,
            "variant": inspection.variant,
            "sample_rate": inspection.sample_rate,
            "hop_samples": inspection.hop_samples,
            "receptive_field_frames": inspection.receptive_field_frames,
            "source_sha256": dict(inspection.source_sha256),
            "model_config": dict(inspection.model_config),
        },
        "upstream_commit": family.upstream_commit,
        "voice_prompt": dict(voice_prompt),
        "stages": [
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
        "goldens_npz": str(goldens_npz),
    }


def _extract_vocoder_window_np(
    latent: np.ndarray,
    core_start: int,
    *,
    core_frames: int,
    halo_frames: int,
    oob_rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int]:
    total_frames = int(latent.shape[-1])
    channels = int(latent.shape[1])
    window_frames = core_frames + 2 * halo_frames
    core_end = min(core_start + core_frames, total_frames)
    valid_core_len = core_end - core_start

    win_start = core_start - halo_frames
    win_end = core_start + core_frames + halo_frames

    # Adversarial non-zero garbage outside the valid mask verifies strict post-upsample masking.
    win_latent = (oob_rng.standard_normal((1, channels, window_frames)) * 8.0).astype(np.float32)
    win_mask = np.zeros((1, 1, window_frames), dtype=np.float32)

    src_start = max(0, win_start)
    src_end = min(total_frames, win_end)
    dst_start = src_start - win_start
    dst_end = dst_start + (src_end - src_start)
    win_latent[:, :, dst_start:dst_end] = latent[:, :, src_start:src_end]
    win_mask[:, :, dst_start:dst_end] = 1.0
    return win_latent, win_mask, valid_core_len


class M1EndToEndVitsCoreMLTests(unittest.TestCase):
    def test_m1_v2proplus_end_to_end_pipeline_and_all_properties(self) -> None:
        from gsv_apple.plugins.backend_coreml import CoreMLBackendPlugin

        runner = SubprocessStageRunner(default_timeout_s=300.0)
        backend = CoreMLBackendPlugin(timeout_s=300.0)
        registry = PluginRegistry()
        registry.register_backend(backend)

        policy: dict[str, Any] = {
            "policy_version": 1,
            "profile": "synthetic_m1_e2e",
            "backend": "coreml",
            "buckets": {
                "strategy": "fixed",
                "semantic_prefill": [32, 64],
                "acoustic": [16, 32],
            },
            "vocoder_window": {
                "core_frames": 32,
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

        with runner.external_workspace(prefix="gsv_m1_e2e_") as tmp_dir:
            bundle_dir = tmp_dir / "voice_bundle"
            models_dir = bundle_dir / "models"
            models_dir.mkdir(parents=True, exist_ok=True)

            # Stage 1: PyTorch worker creates tiny v2ProPlus checkpoints, wrappers, voice prompt, and goldens.
            pt_res = runner.run_stage(
                role="pytorch",
                entrypoint="tests.test_m1_e2e_vits_coreml:_prepare_vits_and_goldens_pytorch",
                payload={
                    "seed": 2026,
                    "policy": policy,
                    "bundle_dir": str(bundle_dir),
                },
                work_dir=tmp_dir,
            )
            self.assertEqual(pt_res.role, "pytorch")
            self.assertNotEqual(pt_res.pid, os.getpid())

            insp = pt_res.payload["inspection"]
            self.assertEqual(insp["family_id"], "gsv-vits")
            self.assertEqual(insp["variant"], "v2ProPlus")
            self.assertEqual(insp["sample_rate"], 32000)
            self.assertEqual(insp["hop_samples"], 640)
            self.assertEqual(insp["receptive_field_frames"], 12)

            # Stage 2: Compile all 3 stages to .mlmodelc via CoreMLBackendPlugin.
            compiled_artifacts: dict[str, dict[str, Any]] = {}
            compiled_paths: dict[str, Path] = {}
            stage_specs_by_name: dict[str, StageExportSpec] = {}
            for raw_spec in pt_res.payload["stages"]:
                meta = dict(raw_spec["metadata"])
                meta["path_prefix"] = "models"
                spec = StageExportSpec(
                    stage_name=str(raw_spec["stage_name"]),
                    wrapper_path=Path(raw_spec["wrapper_path"]),
                    input_specs=dict(raw_spec["input_specs"]),
                    compute_units=str(raw_spec["compute_units"]),
                    precision=str(raw_spec["precision"]),
                    metadata=meta,
                )
                stage_specs_by_name[spec.stage_name] = spec
                art = dict(
                    backend.capture_and_compile(
                        spec,
                        work_dir=tmp_dir / f"compile_{spec.stage_name}",
                        output_dir=models_dir,
                    )
                )
                compiled_artifacts[spec.stage_name] = art
                compiled_paths[spec.stage_name] = bundle_dir / art["path"]

            # Property 4: Zero negative axes & zero FP16 underflow clamp leakage on all 3 .mlmodelc artifacts.
            for stage_name in ("semantic", "acoustic", "vocoder"):
                report = backend.verify_compiled_artifact(compiled_paths[stage_name])
                self.assertTrue(report["ok"], f"{stage_name} MIL verify failed: {report}")
                self.assertGreater(report["parsed_int32_consts"], 0)
                self.assertEqual(report["negative_axis_ops"], 0)
                self.assertEqual(report["clamped_fp16_const_count"], 0)

            goldens = np.load(pt_res.payload["goldens_npz"])
            apple_pids: set[int] = set()

            # Property 5a: Stateful GPT parity (prefill_32 + 4 step calls) in isolated apple_runtime process.
            gpt_calls: list[tuple[str, dict[str, np.ndarray]]] = [
                (
                    "prefill_32",
                    {
                        "token_ids": goldens["sem_token_ids"],
                        "pos_ids": goldens["sem_pos_ids"],
                        "is_audio": goldens["sem_is_audio"],
                        "attention_bias": goldens["sem_attention_bias"],
                        "logit_pos": goldens["sem_logit_pos"],
                    },
                )
            ]
            step_tokens = goldens["sem_step_tokens"]
            step_apos = goldens["sem_step_audio_pos"]
            step_cpos = goldens["sem_step_cache_pos"]
            for idx in range(step_tokens.shape[0]):
                gpt_calls.append(
                    (
                        "step",
                        {
                            "token": step_tokens[idx],
                            "audio_pos": step_apos[idx],
                            "cache_pos": step_cpos[idx],
                        },
                    )
                )

            gpt_outputs = backend.run_stateful_sequence(
                compiled_paths["semantic"],
                calls=gpt_calls,
                compute_units="cpu_and_gpu",
            )
            self.assertIsNotNone(backend.last_stage_result)
            self.assertEqual(backend.last_stage_result.role, "apple_runtime")
            self.assertNotEqual(backend.last_stage_result.pid, pt_res.pid)
            apple_pids.add(backend.last_stage_result.pid)

            prefill_rep = NumericRuler.compare_logits(
                goldens["sem_ref_prefill"], gpt_outputs[0]["logits"]
            )
            self.assertEqual(prefill_rep.top1_agreement, 1.0)
            self.assertLess(prefill_rep.kl_divergence, 0.05)
            self.assertGreater(prefill_rep.snr_db, 30.0)

            ref_steps = goldens["sem_ref_steps"]
            for idx in range(ref_steps.shape[0]):
                step_rep = NumericRuler.compare_logits(
                    ref_steps[idx], gpt_outputs[idx + 1]["logits"]
                )
                self.assertEqual(step_rep.top1_agreement, 1.0)
                self.assertLess(step_rep.kl_divergence, 0.05)
                self.assertGreater(step_rep.snr_db, 30.0)

            # Property 2 & 5b: Padding / mask invariance across acoustic buckets 16 & 32 in PyTorch AND Core ML.
            valid_frames = 2 * int(goldens["n_codes"][0])
            self.assertLess(
                NumericRuler.max_abs_error(
                    goldens["ref_mean_16"][:, :, :valid_frames],
                    goldens["ref_mean_32"][:, :, :valid_frames],
                ),
                1e-5,
            )
            self.assertLess(
                NumericRuler.max_abs_error(
                    goldens["ref_latent_16"][:, :, :valid_frames],
                    goldens["ref_latent_32"][:, :, :valid_frames],
                ),
                1e-5,
            )

            cml_prior: dict[int, dict[str, np.ndarray]] = {}
            cml_latent: dict[int, np.ndarray] = {}
            for b in (16, 32):
                p_out = backend.run_prediction(
                    compiled_paths["acoustic"],
                    function_name=f"prior_{b}",
                    inputs={
                        "codes": goldens[f"codes_{b}"],
                        "phones": goldens[f"phones_{b}"],
                        "ge_text": goldens["ge_text"],
                        "code_lengths": goldens[f"code_lengths_{b}"],
                        "phone_lengths": goldens[f"phone_lengths_{b}"],
                    },
                    compute_units="cpu_and_gpu",
                )
                self.assertEqual(backend.last_stage_result.role, "apple_runtime")
                self.assertNotEqual(backend.last_stage_result.pid, pt_res.pid)
                apple_pids.add(backend.last_stage_result.pid)

                f_out = backend.run_prediction(
                    compiled_paths["acoustic"],
                    function_name=f"flow_{b}",
                    inputs={
                        "mean": p_out["mean"],
                        "log_scale": p_out["log_scale"],
                        "noise": goldens[f"noise_{b}"],
                        "mask": p_out["mask"],
                        "ge": goldens["ge"],
                    },
                    compute_units="cpu_and_gpu",
                )
                self.assertEqual(backend.last_stage_result.role, "apple_runtime")
                apple_pids.add(backend.last_stage_result.pid)

                cml_prior[b] = dict(p_out)
                cml_latent[b] = f_out["latent"]

                # Backend vs PyTorch parity on valid region for each bucket.
                self.assertLess(
                    NumericRuler.max_abs_error(
                        goldens[f"ref_mean_{b}"][:, :, :valid_frames],
                        p_out["mean"][:, :, :valid_frames],
                    ),
                    1e-2,
                )
                self.assertGreater(
                    NumericRuler.snr_db(
                        goldens[f"ref_mean_{b}"][:, :, :valid_frames],
                        p_out["mean"][:, :, :valid_frames],
                    ),
                    30.0,
                )
                self.assertLess(
                    NumericRuler.max_abs_error(
                        goldens[f"ref_latent_{b}"][:, :, :valid_frames],
                        f_out["latent"][:, :, :valid_frames],
                    ),
                    1e-2,
                )
                self.assertGreater(
                    NumericRuler.snr_db(
                        goldens[f"ref_latent_{b}"][:, :, :valid_frames],
                        f_out["latent"][:, :, :valid_frames],
                    ),
                    30.0,
                )
                # Padded tail must stay zero.
                self.assertLess(float(np.max(np.abs(f_out["latent"][:, :, valid_frames:]))), 1e-4)

            # Core ML bucket-16 vs bucket-32 valid region invariance.
            self.assertLess(
                NumericRuler.max_abs_error(
                    cml_prior[16]["mean"][:, :, :valid_frames],
                    cml_prior[32]["mean"][:, :, :valid_frames],
                ),
                1e-2,
            )
            self.assertLess(
                NumericRuler.max_abs_error(
                    cml_latent[16][:, :, :valid_frames],
                    cml_latent[32][:, :, :valid_frames],
                ),
                1e-2,
            )

            # Property 3 & 5c: Vocoder sliding-window seam equivalence (halo=16 >= rf=12) + waveform parity.
            voc_latent = goldens["voc_latent"]
            ref_full_wav = goldens["voc_ref_full_wav"].reshape(-1)
            core_frames = 32
            halo_frames = 16
            hop_samples = int(insp["hop_samples"])
            total_frames = int(voc_latent.shape[-1])
            oob_rng = np.random.default_rng(777)

            wav_chunks: list[np.ndarray] = []
            for win_idx in range(math.ceil(total_frames / core_frames)):
                w_lat, w_mask, valid_core = _extract_vocoder_window_np(
                    voc_latent,
                    win_idx * core_frames,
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
                        "ge": goldens["ge"],
                    },
                    compute_units="all",
                )
                self.assertEqual(backend.last_stage_result.role, "apple_runtime")
                self.assertNotEqual(backend.last_stage_result.pid, pt_res.pid)
                apple_pids.add(backend.last_stage_result.pid)

                s0 = halo_frames * hop_samples
                s1 = (halo_frames + valid_core) * hop_samples
                wav_chunks.append(v_out["waveform"][:, :, s0:s1])

            stitched_wav = np.concatenate(wav_chunks, axis=-1).reshape(-1)
            self.assertEqual(stitched_wav.shape, ref_full_wav.shape)

            wav_report = NumericRuler.compare_waveforms(
                ref_full_wav,
                stitched_wav,
                sample_rate=int(insp["sample_rate"]),
            )
            self.assertLess(wav_report.max_abs, 1e-2)
            self.assertGreater(wav_report.snr_db, 30.0)
            self.assertIsNotNone(wav_report.high_band_lsd_db)
            self.assertLess(wav_report.high_band_lsd_db, 2.0)

            # Check directly across the window seam boundary (frame 32 * hop_samples).
            seam_center = core_frames * hop_samples
            seam_max_abs = NumericRuler.max_abs_error(
                ref_full_wav[seam_center - hop_samples : seam_center + hop_samples],
                stitched_wav[seam_center - hop_samples : seam_center + hop_samples],
            )
            self.assertLess(seam_max_abs, 1e-2)

            # Confirm PyTorch and Core ML ran in strictly disjoint OS processes.
            self.assertNotIn(pt_res.pid, apple_pids)
            self.assertNotIn(os.getpid(), apple_pids)

            # Property 1: Assemble complete bundle_manifest.json and pass VoiceBundle v1 validation.
            gate = QualityGate.evaluate(
                wav_report,
                thresholds=NumericThresholds(
                    max_abs_max=1e-2,
                    min_snr_db=30.0,
                    max_high_band_lsd_db=2.0,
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
                "bundle_id": "synthetic-m1-v2proplus",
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
                "frontend": {
                    "id": "ja-openjtalk",
                    "symbol_set": "gsv-symbols-v2",
                },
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
                        "max_new_tokens": 64,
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
                    "prompts": {
                        "default": pt_res.payload["voice_prompt"],
                    },
                },
                "memory_policy": {
                    "max_resident_buckets": 2,
                    "prewarm": {"enabled": True, "strategy": "predicted_bucket", "min_available_mb": 256},
                    "kv_state": {"retain_between_utterances": True},
                    "pressure_response": {
                        "warning": ["evict_idle_buckets", "shrink_scratch"],
                        "critical": ["evict_idle_buckets", "release_kv_state", "release_all_models"],
                    },
                },
                "resolved_policy": {
                    "policy_version": 1,
                    "profile": "synthetic_m1_e2e",
                    "policy_sha256": policy_sha,
                    "buckets": {
                        "strategy": "fixed",
                        "semantic_prefill": list(policy["buckets"]["semantic_prefill"]),
                        "acoustic": list(policy["buckets"]["acoustic"]),
                    },
                    "vocoder_window": {
                        "core_frames": core_frames,
                        "halo_frames": halo_frames,
                        "safety_margin_frames": 4,
                    },
                    "precision": dict(policy["precision"]),
                    "compute_units": dict(policy["compute_units"]),
                },
                "quality_gate": gate,
                "provenance": {
                    "tool_version": "gsv-apple 0.1.0",
                    "created_at": "2026-11-25T12:00:00Z",
                    "upstream_commit": pt_res.payload["upstream_commit"],
                    "source_sha256": dict(insp["source_sha256"]),
                },
            }

            validate_manifest(manifest, bundle_dir=bundle_dir, verify_files=True)
            manifest_path = bundle_dir / "bundle_manifest.json"
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            loaded = validate_manifest_file(manifest_path, verify_files=True)
            self.assertEqual(loaded["bundle_id"], "synthetic-m1-v2proplus")


if __name__ == "__main__":
    unittest.main()

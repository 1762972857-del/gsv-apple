from __future__ import annotations

import ast
import hashlib
import math
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from gsv_apple.core.contract import (
    OutputPathFirewallError,
    validate_manifest,
)
from gsv_apple.core.interfaces import (
    FrontendSegment,
    ModelFamilyPlugin,
    PluginRegistry,
)
from gsv_apple.core.planners import VocoderWindowPlanner
from gsv_apple.plugins.family_vits import (
    DEFAULT_UPSTREAM_COMMIT,
    GPTPrefillWrapper,
    GPTStepWrapper,
    MaskedVocoderWrapper,
    REQUIRED_UPSTREAM_FILES,
    ReferenceConditionWrapper,
    UpstreamSourceManager,
    VITSFamilyPlugin,
    VITSFlowWrapper,
    VITSPriorWrapper,
    build_prefill_pack,
    detect_sovits_header_tag,
    discover_pretrained_assets,
    load_sovits_checkpoint,
    load_tiny_vits_models,
    probe_upstream_layout,
    run_sliding_window_vocoder,
    save_sovits_checkpoint,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
FAMILY_VITS_DIR = REPO_ROOT / "python" / "gsv_apple" / "plugins" / "family_vits"


class _StubFrontend:
    @property
    def frontend_id(self) -> str:
        return "ja-stub"

    @property
    def symbol_set(self) -> str:
        return "gsv-symbols-v2"

    def text_to_segments(self, text: str, language: str | None = None) -> Sequence[FrontendSegment]:
        ids = tuple((ord(ch) % 100) + 1 for ch in text if not ch.isspace()) or (1,)
        return (FrontendSegment(text=text, phone_ids=ids, language=language or "ja"),)

    def verify_assets(self, assets_dir: Path | None = None) -> bool:
        del assets_dir
        return True


def _write_test_wav(path: Path, *, sample_rate: int = 16000, duration_s: float = 0.6) -> None:
    n = int(sample_rate * duration_s)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    sig = 0.25 * np.sin(2.0 * math.pi * 220.0 * t) + 0.1 * np.cos(2.0 * math.pi * 440.0 * t)
    pcm16 = np.clip(sig * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


class FamilyVITSTest(unittest.TestCase):
    def test_registry_and_no_coremltools_import(self) -> None:
        plugin = VITSFamilyPlugin(use_subprocess=False)
        self.assertIsInstance(plugin, ModelFamilyPlugin)
        registry = PluginRegistry()
        registry.register_family(plugin)
        self.assertIs(registry.get_family("gsv-vits"), plugin)
        self.assertIn("v2ProPlus", plugin.supported_variants)
        self.assertEqual(plugin.config_version, 1)

        violations: list[str] = []
        for py_file in sorted(FAMILY_VITS_DIR.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "coremltools" or alias.name.startswith("coremltools."):
                            violations.append(f"{py_file.name}:{node.lineno}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "coremltools" or mod.startswith("coremltools."):
                        violations.append(f"{py_file.name}:{node.lineno}")
        self.assertEqual(violations, [], f"Forbidden coremltools import in family_vits: {violations}")

    def test_make_tiny_model_and_inspect_checkpoints_including_06_header(self) -> None:
        plugin = VITSFamilyPlugin(use_subprocess=False)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ckpts = plugin.make_tiny_model(seed=123, output_dir=td_path / "v2pp", variant="v2ProPlus")
            self.assertEqual(detect_sovits_header_tag(ckpts["sovits"]), b"06")
            self.assertEqual(ckpts["sovits"].read_bytes()[:2], b"06")

            loaded = load_sovits_checkpoint(ckpts["sovits"])
            self.assertEqual(loaded["config"]["model"]["version"], "v2ProPlus")

            info = plugin.inspect_checkpoints(ckpts)
            self.assertEqual(info.family_id, "gsv-vits")
            self.assertEqual(info.variant, "v2ProPlus")
            self.assertEqual(info.sample_rate, 32000)
            self.assertEqual(info.hop_samples, 640)
            self.assertEqual(info.receptive_field_frames, 12)
            self.assertEqual(set(info.source_sha256.keys()), {"gpt", "sovits"})
            self.assertEqual(plugin.compute_receptive_field_frames(info.model_config), 12)

            # Standard "PK" header checkpoint (v2) also loads cleanly.
            ckpts_v2 = plugin.make_tiny_model(seed=123, output_dir=td_path / "v2", variant="v2")
            self.assertIsNone(detect_sovits_header_tag(ckpts_v2["sovits"]))
            self.assertEqual(ckpts_v2["sovits"].read_bytes()[:2], b"PK")
            info_v2 = plugin.inspect_checkpoints(ckpts_v2)
            self.assertEqual(info_v2.variant, "v2")
            self.assertEqual(info_v2.receptive_field_frames, 12)

            with self.assertRaises(ValueError):
                VocoderWindowPlanner.plan_window(
                    core_frames=32,
                    receptive_field_frames=info.receptive_field_frames,
                    halo_frames=info.receptive_field_frames - 1,
                )

    def test_compute_bucket_key(self) -> None:
        plugin = VITSFamilyPlugin(use_subprocess=False)
        self.assertEqual(plugin.compute_bucket_key({"codes": 42, "phones": 19}), 42)
        self.assertEqual(plugin.compute_bucket_key({"codes": 15, "phones": 63}), 63)
        with self.assertRaises(ValueError):
            plugin.compute_bucket_key({"codes": 0, "phones": 0})

    def test_prior_and_flow_padding_mask_invariance_across_buckets(self) -> None:
        plugin = VITSFamilyPlugin(use_subprocess=False)
        with tempfile.TemporaryDirectory() as td:
            ckpts = plugin.make_tiny_model(seed=7, output_dir=Path(td))
            bundle = load_tiny_vits_models(ckpts)
            prior = VITSPriorWrapper(bundle.sovits).eval()
            flow = VITSFlowWrapper(bundle.sovits).eval()
            c_dim = bundle.sovits.inter_channels
            g_dim = bundle.sovits.gin_channels
            gt_dim = bundle.sovits.ge_text_channels

            rng = np.random.default_rng(2026)
            code_len = 11
            phone_len = 9
            valid_codes = rng.integers(0, 1024, size=(1, 1, code_len), dtype=np.int32)
            valid_phones = rng.integers(1, 120, size=(1, phone_len), dtype=np.int32)
            valid_noise = rng.standard_normal((1, c_dim, 2 * code_len)).astype(np.float32)
            ge_text = torch.from_numpy(rng.standard_normal((1, gt_dim, 1)).astype(np.float32))
            ge = torch.from_numpy(rng.standard_normal((1, g_dim, 1)).astype(np.float32))

            results: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            for bucket in (16, 32, 48):
                codes = np.zeros((1, 1, bucket), dtype=np.int32)
                codes[:, :, :code_len] = valid_codes
                codes[:, :, code_len:] = rng.integers(0, 1024, size=(1, 1, bucket - code_len), dtype=np.int32)

                phones = np.zeros((1, bucket), dtype=np.int32)
                phones[:, :phone_len] = valid_phones
                phones[:, phone_len:] = rng.integers(1, 120, size=(1, bucket - phone_len), dtype=np.int32)

                noise = np.zeros((1, c_dim, 2 * bucket), dtype=np.float32)
                noise[:, :, : 2 * code_len] = valid_noise
                noise[:, :, 2 * code_len :] = (
                    rng.standard_normal((1, c_dim, 2 * (bucket - code_len))) * 10.0
                ).astype(np.float32)

                with torch.no_grad():
                    mean, log_scale, mask = prior(
                        torch.from_numpy(codes),
                        torch.from_numpy(phones),
                        ge_text,
                        torch.tensor([code_len], dtype=torch.int32),
                        torch.tensor([phone_len], dtype=torch.int32),
                    )
                    latent = flow(mean, log_scale, torch.from_numpy(noise), mask, ge)

                self.assertEqual(float(mean[:, :, 2 * code_len :].abs().max()), 0.0)
                self.assertEqual(float(log_scale[:, :, 2 * code_len :].abs().max()), 0.0)
                self.assertEqual(float(latent[:, :, 2 * code_len :].abs().max()), 0.0)
                results[bucket] = (
                    mean[:, :, : 2 * code_len].numpy(),
                    log_scale[:, :, : 2 * code_len].numpy(),
                    mask[:, :, : 2 * code_len].numpy(),
                    latent[:, :, : 2 * code_len].numpy(),
                )

            ref_mean, ref_ls, ref_mask, ref_lat = results[16]
            for bucket in (32, 48):
                m, ls, mk, lat = results[bucket]
                self.assertLess(float(np.max(np.abs(ref_mean - m))), 1e-5)
                self.assertLess(float(np.max(np.abs(ref_ls - ls))), 1e-5)
                self.assertEqual(float(np.max(np.abs(ref_mask - mk))), 0.0)
                self.assertLess(float(np.max(np.abs(ref_lat - lat))), 1e-5)

    def test_vocoder_sliding_window_seam_equivalence(self) -> None:
        plugin = VITSFamilyPlugin(use_subprocess=False)
        with tempfile.TemporaryDirectory() as td:
            ckpts = plugin.make_tiny_model(seed=19, output_dir=Path(td))
            info = plugin.inspect_checkpoints(ckpts)
            rf = info.receptive_field_frames
            self.assertEqual(rf, 12)
            hop = info.hop_samples

            bundle = load_tiny_vits_models(ckpts)
            vocoder = MaskedVocoderWrapper(bundle.sovits).eval()

            rng = np.random.default_rng(99)
            total_frames = 70
            latent = rng.standard_normal((1, bundle.sovits.inter_channels, total_frames)).astype(np.float32)
            ge = rng.standard_normal((1, bundle.sovits.gin_channels, 1)).astype(np.float32)

            with torch.no_grad():
                full_wav = vocoder(
                    torch.from_numpy(latent),
                    torch.ones((1, 1, total_frames), dtype=torch.float32),
                    torch.from_numpy(ge),
                ).numpy()

            for halo in (rf, rf + 4):
                stitched = run_sliding_window_vocoder(
                    vocoder,
                    latent,
                    ge,
                    core_frames=24,
                    halo_frames=halo,
                    hop_samples=hop,
                    adversarial_oob_rng=np.random.default_rng(777),
                )
                self.assertEqual(stitched.shape, full_wav.shape)
                max_err = float(np.max(np.abs(stitched - full_wav)))
                self.assertLess(max_err, 1e-5, f"Seam error {max_err} >= 1e-5 for halo={halo}")

            # Insufficient halo breaks seam equivalence on real v2ProPlus conv geometry.
            under_halo = run_sliding_window_vocoder(
                vocoder,
                latent,
                ge,
                core_frames=24,
                halo_frames=4,
                hop_samples=hop,
            )
            self.assertGreater(float(np.max(np.abs(under_halo - full_wav))), 1e-4)

    def test_stateful_gpt_prefill_and_step_equivalence(self) -> None:
        plugin = VITSFamilyPlugin(use_subprocess=False)
        with tempfile.TemporaryDirectory() as td:
            ckpts = plugin.make_tiny_model(seed=31, output_dir=Path(td))
            bundle = load_tiny_vits_models(ckpts)
            gpt = bundle.gpt.eval()
            kv_cap = gpt.kv_capacity

            rng = np.random.default_rng(42)
            text_len = 12
            prompt_len = 10
            decode_steps = 8
            phones = rng.integers(1, 120, size=(1, text_len), dtype=np.int32)
            prompts = rng.integers(0, 1024, size=(1, prompt_len), dtype=np.int32)
            next_tokens = rng.integers(0, 1024, size=(decode_steps,), dtype=np.int32)
            all_audio = np.concatenate([prompts, next_tokens.reshape(1, -1)], axis=1)

            with torch.no_grad():
                full_logits = gpt.forward_full(
                    torch.from_numpy(phones), torch.from_numpy(all_audio)
                ).numpy()

            for bucket in (32, 64):
                prefill = GPTPrefillWrapper(gpt, bucket=bucket, kv_capacity=kv_cap).eval()
                step = GPTStepWrapper(gpt, kv_capacity=kv_cap).eval()
                pack = build_prefill_pack(phones, prompts, bucket=bucket)

                with torch.no_grad():
                    logits0 = prefill(
                        torch.from_numpy(pack["token_ids"]),
                        torch.from_numpy(pack["pos_ids"]),
                        torch.from_numpy(pack["is_audio"]),
                        torch.from_numpy(pack["attention_bias"]),
                        torch.from_numpy(pack["logit_pos"]),
                    ).numpy()
                    # Hand off shared MLState buffers from prefill to step.
                    step.k_cache.copy_(prefill.k_cache)
                    step.v_cache.copy_(prefill.v_cache)

                    ref0 = full_logits[:, prompt_len - 1, :]
                    self.assertTrue(np.all(np.isfinite(logits0)))
                    self.assertLess(float(np.max(np.abs(logits0 - ref0))), 1e-4)
                    self.assertEqual(int(np.argmax(logits0)), int(np.argmax(ref0)))

                    l0 = text_len + prompt_len
                    for s in range(decode_steps):
                        step_logits = step(
                            torch.tensor([[int(next_tokens[s])]], dtype=torch.int32),
                            torch.tensor([prompt_len + s], dtype=torch.int32),
                            torch.tensor([l0 + s], dtype=torch.int32),
                        ).numpy()
                        ref_s = full_logits[:, prompt_len + s, :]
                        self.assertTrue(np.all(np.isfinite(step_logits)))
                        # fp16 KV cache introduces tiny quantization delta vs fp32 full forward.
                        self.assertLess(float(np.max(np.abs(step_logits - ref_s))), 2e-2)
                        self.assertEqual(int(np.argmax(step_logits)), int(np.argmax(ref_s)))

    def test_reference_condition_prelu_rewrite_matches_prelu(self) -> None:
        plugin = VITSFamilyPlugin(use_subprocess=False)
        with tempfile.TemporaryDirectory() as td:
            ckpts = plugin.make_tiny_model(seed=55, output_dir=Path(td))
            bundle = load_tiny_vits_models(ckpts)
            sovits = bundle.sovits.eval()
            wrapper = ReferenceConditionWrapper(sovits).eval()

            rng = np.random.default_rng(55)
            refer = torch.from_numpy(
                rng.standard_normal((1, sovits.ref_spec_channels, 16)).astype(np.float32)
            )
            speaker = torch.from_numpy(rng.standard_normal((1, sovits.sv_dim)).astype(np.float32))
            with torch.no_grad():
                ge_w, ge_txt_w = wrapper(refer, speaker)
                mask = torch.ones_like(refer[:, :1, :])
                ge_ref = sovits.ref_enc(refer * mask, mask) + sovits.sv_emb(speaker).unsqueeze(-1)
                ge_ref = F.prelu(ge_ref.squeeze(-1), sovits.prelu.weight).unsqueeze(-1)
                ge_txt_ref = sovits.ge_to512(ge_ref.transpose(2, 1)).transpose(2, 1)
            self.assertLess(float((ge_w - ge_ref).abs().max()), 1e-6)
            self.assertLess(float((ge_txt_w - ge_txt_ref).abs().max()), 1e-6)

    def test_extract_voice_prompt_and_manifest_validation(self) -> None:
        plugin = VITSFamilyPlugin(use_subprocess=False)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ckpts = plugin.make_tiny_model(seed=11, output_dir=td_path / "ckpts")
            info = plugin.inspect_checkpoints(ckpts)
            wav_path = td_path / "ref.wav"
            _write_test_wav(wav_path)

            bundle_dir = td_path / "bundle"
            out_bin = bundle_dir / "voices" / "default.bin"
            desc = plugin.extract_voice_prompt(
                ckpts, wav_path, "konnichiwa", _StubFrontend(), out_bin
            )

            self.assertEqual(desc["path"], "voices/default.bin")
            self.assertEqual(desc["bytes"], out_bin.stat().st_size)
            self.assertEqual(desc["sha256"], hashlib.sha256(out_bin.read_bytes()).hexdigest())
            self.assertEqual(
                set(desc["tensors"].keys()),
                {"prompt_phone_ids", "prompt_codes", "ge", "ge_text"},
            )

            # Verify binary slices unpack cleanly with expected dtypes/shapes.
            raw = out_bin.read_bytes()
            t_phones = desc["tensors"]["prompt_phone_ids"]
            unpacked_phones = np.frombuffer(
                raw[t_phones["offset"] : t_phones["offset"] + t_phones["byte_length"]],
                dtype="<i4",
            )
            self.assertEqual(list(unpacked_phones.shape), t_phones["shape"])

            # Verify manifest-ready voice descriptor passes VoiceBundle v1 schema + file check.
            dummy_sha = "b" * 64
            manifest: dict[str, Any] = {
                "schema": "gsv-voicebundle/1.0",
                "requires_runtime": "0.1",
                "bundle_id": "tiny-vits-test",
                "family": {"id": "gsv-vits", "variant": info.variant, "config_version": 1},
                "audio": {"sample_rate": info.sample_rate, "channels": 1, "sample_format": "float32"},
                "frontend": {"id": "ja-stub", "symbol_set": "gsv-symbols-v2"},
                "backend": {
                    "id": "coreml",
                    "min_os": {"iOS": "18.0", "macOS": "15.0"},
                    "required_capabilities": ["stateful_kv", "multifunction"],
                },
                "artifacts": {
                    "semantic": {
                        "path": "models/semantic.mlmodelc",
                        "format": "mlmodelc",
                        "sha256": dummy_sha,
                        "bytes": 128,
                        "precision": "fp16",
                        "compute_units": "cpu_and_gpu",
                        "functions": ["prefill_32", "step"],
                        "state": {"kv_capacity": 128, "dtype": "fp16", "bytes": 32768},
                    },
                    "acoustic": {
                        "path": "models/acoustic.mlmodelc",
                        "format": "mlmodelc",
                        "sha256": dummy_sha,
                        "bytes": 128,
                        "precision": "fp16",
                        "compute_units": "cpu_and_gpu",
                        "functions": ["prior_16", "flow_16"],
                    },
                    "vocoder": {
                        "path": "models/vocoder.mlmodelc",
                        "format": "mlmodelc",
                        "sha256": dummy_sha,
                        "bytes": 128,
                        "precision": "fp16",
                        "compute_units": "all",
                    },
                },
                "pipeline": {
                    "semantic": {
                        "artifact": "semantic",
                        "prefill_buckets": [32],
                        "functions": {"prefill": "prefill_{B}", "step": "step"},
                        "eos_token": 1024,
                        "max_new_tokens": 128,
                        "sampler_defaults": {"top_k": 15, "top_p": 1.0, "temperature": 1.0},
                    },
                    "acoustic": {
                        "artifact": "acoustic",
                        "buckets": [16],
                        "functions": {"prior": "prior_{B}", "flow": "flow_{B}"},
                        "bucket_key": "max_codes_phones",
                        "latent_frames_per_code": 2,
                    },
                    "vocoder": {
                        "artifact": "vocoder",
                        "input": "latent",
                        "hop_samples": info.hop_samples,
                        "receptive_field_frames": info.receptive_field_frames,
                        "window": {"frames": 56, "core": 32, "halo": 12},
                    },
                },
                "voices": {
                    "default_voice": "default",
                    "tensor_schema": {
                        "prompt_phone_ids": "int32[P]",
                        "prompt_codes": "int32[1,T]",
                        "ge": f"float32[1,{info.model_config['gin_channels']},1]",
                        "ge_text": f"float32[1,{info.model_config['ge_text_channels']},1]",
                    },
                    "prompts": {"default": dict(desc)},
                },
                "memory_policy": {
                    "max_resident_buckets": 2,
                    "prewarm": {"enabled": True, "strategy": "predicted_bucket", "min_available_mb": 400},
                    "kv_state": {"retain_between_utterances": True},
                    "pressure_response": {
                        "warning": ["evict_idle_buckets"],
                        "critical": ["evict_idle_buckets", "release_kv_state"],
                    },
                },
                "resolved_policy": {
                    "policy_version": 1,
                    "profile": "tiny_test",
                    "policy_sha256": dummy_sha,
                    "buckets": {"strategy": "fixed", "semantic_prefill": [32], "acoustic": [16]},
                    "vocoder_window": {"core_frames": 32, "halo_frames": 12, "safety_margin_frames": 0},
                    "precision": {"semantic": "fp16", "acoustic": "fp16", "vocoder": "fp16"},
                    "compute_units": {"semantic": "cpu_and_gpu", "acoustic": "cpu_and_gpu", "vocoder": "all"},
                },
                "quality_gate": {"numeric": {"status": "not_run"}, "ear_review": "pending"},
                "provenance": {
                    "tool_version": "gsv-apple 0.1.0",
                    "created_at": "2026-11-25T12:00:00Z",
                    "upstream_commit": plugin.upstream_commit,
                    "source_sha256": dict(info.source_sha256),
                },
            }
            validate_manifest(manifest, bundle_dir=bundle_dir, verify_files=True)

            # L4 firewall refuses writing inside git worktree.
            with self.assertRaises(OutputPathFirewallError):
                plugin.extract_voice_prompt(
                    ckpts, wav_path, "hi", _StubFrontend(), REPO_ROOT / "illegal.bin"
                )

    def test_build_export_wrappers_subprocess_and_firewall(self) -> None:
        plugin = VITSFamilyPlugin(use_subprocess=True)
        policy = {
            "buckets": {"semantic_prefill": [32, 64], "acoustic": [16, 32]},
            "vocoder_window": {"core_frames": 32, "halo_frames": "auto", "safety_margin_frames": 4},
            "precision": {"semantic": "fp16", "acoustic": "fp16", "vocoder": "fp16"},
            "compute_units": {"semantic": "cpu_and_gpu", "acoustic": "cpu_and_gpu", "vocoder": "all"},
        }
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ckpts = plugin.make_tiny_model(seed=101, output_dir=td_path / "ckpts")

            with self.assertRaises(OutputPathFirewallError):
                plugin.build_export_wrappers(ckpts, REPO_ROOT / "illegal_work", policy)

            specs = plugin.build_export_wrappers(ckpts, td_path / "work", policy)
            self.assertEqual([s.stage_name for s in specs], ["semantic", "acoustic", "vocoder"])
            by_name = {s.stage_name: s for s in specs}

            sem = by_name["semantic"]
            self.assertEqual(sem.metadata["functions"], ["prefill_32", "prefill_64", "step"])
            self.assertEqual(sem.metadata["default_function"], "step")
            self.assertTrue(sem.metadata["multifunction"])
            self.assertEqual(sem.metadata["deployment_target"], "iOS18")
            self.assertEqual(sem.metadata["format"], "mlmodelc")
            self.assertEqual(sem.metadata["state"]["kv_capacity"], 128)
            self.assertEqual(sem.metadata["state"]["dtype"], "fp16")
            self.assertEqual(sem.compute_units, "cpu_and_gpu")
            self.assertEqual(sem.precision, "fp16")

            aco = by_name["acoustic"]
            self.assertEqual(aco.metadata["functions"], ["prior_16", "flow_16", "prior_32", "flow_32"])
            self.assertEqual(aco.metadata["default_function"], "prior_16")
            self.assertTrue(aco.metadata["multifunction"])

            voc = by_name["vocoder"]
            self.assertEqual(voc.metadata["functions"], ["main"])
            self.assertEqual(voc.metadata["default_function"], "main")
            self.assertFalse(voc.metadata["multifunction"])
            self.assertEqual(voc.metadata["window"], {"frames": 64, "core": 32, "halo": 16})
            self.assertEqual(voc.compute_units, "all")

            for spec in specs:
                for fn_name in spec.metadata["functions"]:
                    fn_spec = spec.input_specs[fn_name]
                    pt_file = spec.wrapper_path / fn_spec["wrapper_file"]
                    self.assertTrue(pt_file.is_file(), f"Missing traced file {pt_file}")
                    loaded = torch.jit.load(str(pt_file))
                    self.assertIsNotNone(loaded)

    def test_upstream_source_manager_local_isolation_and_commit_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            local_repo = td_path / "local_upstream"
            local_repo.mkdir()
            (local_repo / "marker.txt").write_text("original", encoding="utf-8")
            for cmd in (
                ["git", "-C", str(local_repo), "init"],
                ["git", "-C", str(local_repo), "config", "user.email", "test@example.com"],
                ["git", "-C", str(local_repo), "config", "user.name", "Tester"],
                ["git", "-C", str(local_repo), "add", "marker.txt"],
                ["git", "-C", str(local_repo), "commit", "-m", "init"],
            ):
                subprocess.run(cmd, check=True, capture_output=True)
            head_sha = subprocess.run(
                ["git", "-C", str(local_repo), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()

            mgr = UpstreamSourceManager(commit=head_sha)
            temp_copy = mgr.prepare_temp_copy(td_path / "work", local_source=local_repo)
            self.assertTrue((temp_copy / "marker.txt").is_file())
            self.assertFalse((temp_copy / ".git").exists())

            # Mutating temp copy must never dirty the original upstream checkout.
            (temp_copy / "marker.txt").write_text("mutated", encoding="utf-8")
            (temp_copy / "extra.txt").write_text("temp", encoding="utf-8")
            self.assertEqual((local_repo / "marker.txt").read_text(encoding="utf-8"), "original")
            self.assertFalse((local_repo / "extra.txt").exists())

            # Commit mismatch is rejected.
            wrong_mgr = UpstreamSourceManager(commit="0" * 40)
            with self.assertRaises(ValueError):
                wrong_mgr.prepare_temp_copy(td_path / "work2", local_source=local_repo)

            # L4 firewall refuses work_dir inside git repo.
            with self.assertRaises(OutputPathFirewallError):
                mgr.prepare_temp_copy(REPO_ROOT / "illegal_upstream", local_source=local_repo)

    def test_scheme1_non_git_snapshot_probe_strict_and_pretrained_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            snap = td_path / "snapshot"
            for rel in REQUIRED_UPSTREAM_FILES:
                f = snap / rel
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text("# stub\n", encoding="utf-8")

            # Add fake pretrained_models assets that should be discovered read-only and NOT copied.
            hubert_dir = snap / "GPT_SoVITS" / "pretrained_models" / "chinese-hubert-base"
            hubert_dir.mkdir(parents=True, exist_ok=True)
            (hubert_dir / "config.json").write_text("{}", encoding="utf-8")
            sv_file = snap / "GPT_SoVITS" / "pretrained_models" / "sv" / "pretrained_eres2netv2w24s4ep4.ckpt"
            sv_file.parent.mkdir(parents=True, exist_ok=True)
            sv_file.write_bytes(b"sv-stub")

            self.assertEqual(probe_upstream_layout(snap), [])
            discovered = discover_pretrained_assets(snap)
            self.assertEqual(discovered["hubert"], hubert_dir.resolve())
            self.assertEqual(discovered["sv"], sv_file.resolve())

            mgr = UpstreamSourceManager(commit=DEFAULT_UPSTREAM_COMMIT)
            ws = mgr.prepare_workspace(td_path / "work_ok", local_source=snap, strict_upstream=False)
            self.assertEqual(ws.source_mode, "local_unpinned")
            self.assertIsNone(ws.resolved_commit)
            self.assertTrue(len(ws.warnings) >= 1)
            self.assertEqual(ws.discovered_pretrained["hubert"], hubert_dir.resolve())
            self.assertEqual(ws.discovered_pretrained["sv"], sv_file.resolve())
            # Huge pretrained_models directory must NOT be copied into temp workspace.
            self.assertFalse((ws.root / "GPT_SoVITS" / "pretrained_models").exists())

            # strict_upstream=True rejects non-git snapshot.
            with self.assertRaises(ValueError):
                mgr.prepare_workspace(td_path / "work_strict", local_source=snap, strict_upstream=True)

            # Missing required module fails probe with clear actionable error.
            broken = td_path / "broken_snapshot"
            (broken / "GPT_SoVITS").mkdir(parents=True)
            missing = probe_upstream_layout(broken)
            self.assertEqual(len(missing), len(REQUIRED_UPSTREAM_FILES))
            with self.assertRaises(ValueError) as ctx:
                mgr.prepare_workspace(td_path / "work_broken", local_source=broken, strict_upstream=False)
            self.assertIn("t2s_model.py", str(ctx.exception))

            # Git checkout with mismatched commit passes with warning when strict=False, fails when strict=True.
            for cmd in (
                ["git", "-C", str(snap), "init"],
                ["git", "-C", str(snap), "config", "user.email", "test@example.com"],
                ["git", "-C", str(snap), "config", "user.name", "Tester"],
                ["git", "-C", str(snap), "add", "GPT_SoVITS/utils.py"],
                ["git", "-C", str(snap), "commit", "-m", "stub"],
            ):
                subprocess.run(cmd, check=True, capture_output=True)
            ws_git_mismatch = mgr.prepare_workspace(
                td_path / "work_git_unpinned", local_source=snap, strict_upstream=False
            )
            self.assertEqual(ws_git_mismatch.source_mode, "local_unpinned")
            self.assertIsNotNone(ws_git_mismatch.resolved_commit)
            self.assertTrue(len(ws_git_mismatch.warnings) >= 1)
            with self.assertRaises(ValueError):
                mgr.prepare_workspace(td_path / "work_git_strict", local_source=snap, strict_upstream=True)

    def test_load_sovits_checkpoint_unpickles_hparams_without_utils_on_sys_path(self) -> None:
        import sys
        import types

        # Temporarily register a fake utils.HParams to serialize a real-format pickled checkpoint,
        # then remove it from sys.modules and verify load_sovits_checkpoint resolves it cleanly.
        fake_utils = types.ModuleType("utils")

        class HParams:
            def __init__(self, **kwargs: Any) -> None:
                for k, v in kwargs.items():
                    setattr(self, k, HParams(**v) if type(v) is dict else v)

        HParams.__module__ = "utils"
        HParams.__qualname__ = "HParams"
        fake_utils.HParams = HParams  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "real_like_sovits.pth"
            prev_utils = sys.modules.get("utils")
            sys.modules["utils"] = fake_utils
            try:
                hps = HParams(
                    data={"sampling_rate": 32000, "hop_length": 640},
                    model={
                        "version": "v2ProPlus",
                        "upsample_rates": [10, 8, 2, 2, 2],
                        "upsample_kernel_sizes": [20, 16, 8, 2, 2],
                    },
                )
                save_sovits_checkpoint(
                    {"config": hps, "weight": {"dummy": torch.zeros(2, 2)}},
                    ckpt_path,
                    header_tag=b"06",
                )
            finally:
                if prev_utils is None:
                    sys.modules.pop("utils", None)
                else:
                    sys.modules["utils"] = prev_utils

            self.assertNotIn("utils", sys.modules)
            loaded = load_sovits_checkpoint(ckpt_path)
            self.assertIsInstance(loaded["config"], dict)
            self.assertEqual(loaded["config"]["data"]["sampling_rate"], 32000)
            self.assertEqual(loaded["config"]["model"]["upsample_kernel_sizes"], [20, 16, 8, 2, 2])


if __name__ == "__main__":
    unittest.main()

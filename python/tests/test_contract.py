"""Tests for `gsv_apple.core.contract` and `gsv_apple.core.interfaces`."""

from __future__ import annotations

import copy
import hashlib
import pathlib
import tempfile
import unittest
from typing import Any, Mapping, Sequence

from gsv_apple.core.contract import (
    ContractValidationError,
    OutputPathFirewallError,
    ensure_output_outside_git_worktree,
    load_and_validate_policy,
    validate_manifest,
    validate_manifest_file,
    validate_policy,
)
from gsv_apple.core.interfaces import (
    AppleBackendPlugin,
    BackendCapabilities,
    FamilyInspectionResult,
    FrontendSegment,
    LanguageFrontendPlugin,
    ModelFamilyPlugin,
    PluginRegistry,
    StageExportSpec,
)


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DUMMY_SHA = "a" * 64


def _make_vits_manifest() -> dict[str, Any]:
    """Return a valid VoiceBundle v1 manifest for `gsv-vits` + `coreml`."""
    return {
        "schema": "gsv-voicebundle/1.0",
        "requires_runtime": "0.1",
        "bundle_id": "synthetic-vits-voice",
        "family": {"id": "gsv-vits", "variant": "v2ProPlus", "config_version": 1},
        "audio": {"sample_rate": 32000, "channels": 1, "sample_format": "float32"},
        "frontend": {"id": "ja-openjtalk", "symbol_set": "gsv-symbols-v2"},
        "backend": {
            "id": "coreml",
            "min_os": {"iOS": "18.0", "macOS": "15.0"},
            "required_capabilities": ["stateful_kv", "multifunction"],
        },
        "artifacts": {
            "semantic": {
                "path": "models/semantic.mlmodelc",
                "format": "mlmodelc",
                "sha256": DUMMY_SHA,
                "bytes": 1024,
                "precision": "fp16",
                "compute_units": "cpu_and_gpu",
                "functions": ["prefill_256", "prefill_384", "step"],
                "state": {"kv_capacity": 1024, "dtype": "fp16", "bytes": 4096},
            },
            "acoustic": {
                "path": "models/acoustic.mlmodelc",
                "format": "mlmodelc",
                "sha256": DUMMY_SHA,
                "bytes": 2048,
                "precision": "fp16",
                "compute_units": "cpu_and_gpu",
                "functions": ["prior_96", "flow_96", "prior_128", "flow_128"],
            },
            "vocoder": {
                "path": "models/vocoder.mlmodelc",
                "format": "mlmodelc",
                "sha256": DUMMY_SHA,
                "bytes": 4096,
                "precision": "fp16",
                "compute_units": "all",
            },
        },
        "pipeline": {
            "semantic": {
                "artifact": "semantic",
                "prefill_buckets": [256, 384],
                "functions": {"prefill": "prefill_{B}", "step": "step"},
                "eos_token": 1024,
                "max_new_tokens": 1000,
                "sampler_defaults": {"top_k": 15, "top_p": 1.0, "temperature": 1.0},
            },
            "acoustic": {
                "artifact": "acoustic",
                "buckets": [96, 128],
                "functions": {"prior": "prior_{B}", "flow": "flow_{B}"},
                "bucket_key": "max_codes_phones",
                "latent_frames_per_code": 2,
            },
            "vocoder": {
                "artifact": "vocoder",
                "input": "latent",
                "hop_samples": 640,
                "receptive_field_frames": 11,
                "window": {"frames": 160, "core": 128, "halo": 16},
            },
        },
        "voices": {
            "default_voice": "default",
            "tensor_schema": {
                "prompt_phone_ids": "int32[P]",
                "prompt_codes": "int32[1,T]",
                "ge": "float32[1,1024,1]",
            },
            "prompts": {
                "default": {
                    "path": "voices/default.bin",
                    "sha256": DUMMY_SHA,
                    "bytes": 4176,
                    "tensors": {
                        "prompt_phone_ids": {
                            "dtype": "int32",
                            "shape": [10],
                            "offset": 0,
                            "byte_length": 40,
                        },
                        "prompt_codes": {
                            "dtype": "int32",
                            "shape": [1, 10],
                            "offset": 40,
                            "byte_length": 40,
                        },
                        "ge": {
                            "dtype": "float32",
                            "shape": [1, 1024, 1],
                            "offset": 80,
                            "byte_length": 4096,
                        },
                    },
                }
            },
        },
        "memory_policy": {
            "max_resident_buckets": 2,
            "prewarm": {"enabled": True, "strategy": "predicted_bucket", "min_available_mb": 400},
            "kv_state": {"retain_between_utterances": True},
            "pressure_response": {
                "warning": ["cancel_prewarm", "evict_idle_buckets", "shrink_scratch"],
                "critical": ["cancel_prewarm", "evict_idle_buckets", "shrink_scratch", "release_kv_state"],
            },
        },
        "resolved_policy": {
            "policy_version": 1,
            "profile": "balanced_dialogue",
            "policy_sha256": DUMMY_SHA,
            "buckets": {
                "strategy": "fixed",
                "semantic_prefill": [256, 384],
                "acoustic": [96, 128],
            },
            "vocoder_window": {"core_frames": 128, "halo_frames": 16, "safety_margin_frames": 5},
            "precision": {"semantic": "fp16", "acoustic": "fp16", "vocoder": "fp16"},
            "compute_units": {
                "semantic": "cpu_and_gpu",
                "acoustic": "cpu_and_gpu",
                "vocoder": "all",
            },
        },
        "quality_gate": {"numeric": {"status": "pass"}, "ear_review": "pending"},
        "provenance": {
            "tool_version": "gsv-apple 0.1.0",
            "created_at": "2026-11-18T00:00:00Z",
            "source_sha256": {"gpt": DUMMY_SHA, "sovits": DUMMY_SHA},
        },
        "x-experiment": {"note": "allowed extension"},
    }


def _make_cfm_manifest() -> dict[str, Any]:
    """Return a valid VoiceBundle v1 manifest for `gsv-cfm` + `coreai`."""
    return {
        "schema": "gsv-voicebundle/1.0",
        "requires_runtime": "0.1",
        "bundle_id": "synthetic-cfm-voice",
        "family": {"id": "gsv-cfm", "variant": "v4", "config_version": 1},
        "audio": {"sample_rate": 48000, "channels": 1, "sample_format": "float32"},
        "frontend": {"id": "ja-openjtalk", "symbol_set": "gsv-symbols-v2"},
        "backend": {
            "id": "coreai",
            "min_os": {"iOS": "27.0"},
            "required_capabilities": ["stateful_kv", "multifunction"],
        },
        "artifacts": {
            "semantic": {
                "path": "models/semantic.aimodel",
                "format": "aimodel",
                "sha256": DUMMY_SHA,
                "bytes": 1024,
                "precision": "fp16",
                "compute_units": "cpu_and_gpu",
                "functions": ["prefill_256", "step"],
                "state": {"kv_capacity": 512, "dtype": "fp16", "bytes": 2048},
            },
            "encoder": {
                "path": "models/encoder.aimodel",
                "format": "aimodel",
                "sha256": DUMMY_SHA,
                "bytes": 1024,
                "precision": "fp16",
                "compute_units": "cpu_and_gpu",
                "functions": ["encode_128", "encode_256"],
            },
            "cfm": {
                "path": "models/cfm.aimodel",
                "format": "aimodel",
                "sha256": DUMMY_SHA,
                "bytes": 1024,
                "precision": "fp16",
                "compute_units": "cpu_and_gpu",
                "functions": ["step"],
            },
            "vocoder": {
                "path": "models/vocoder.aimodel",
                "format": "aimodel",
                "sha256": DUMMY_SHA,
                "bytes": 2048,
                "precision": "fp16",
                "compute_units": "all",
            },
        },
        "pipeline": {
            "semantic": {
                "artifact": "semantic",
                "prefill_buckets": [256],
                "functions": {"prefill": "prefill_{B}", "step": "step"},
                "eos_token": 1024,
                "max_new_tokens": 500,
                "sampler_defaults": {"top_k": 15, "top_p": 1.0, "temperature": 1.0},
            },
            "encoder": {
                "artifact": "encoder",
                "buckets": [128, 256],
                "function": "encode_{B}",
                "bucket_key": "mel_frames",
                "mel_frames_per_code": 4,
            },
            "cfm": {
                "artifact": "cfm",
                "function": "step",
                "solver": "euler",
                "loop": "host",
                "steps": {"default": 8, "min": 4, "max": 32},
                "chunk_frames": 256,
                "overlap_frames": 16,
                "prompt_frames": 64,
                "mel_bins": 100,
            },
            "vocoder": {
                "artifact": "vocoder",
                "input": "mel",
                "hop_samples": 480,
                "receptive_field_frames": 12,
                "window": {"frames": 160, "core": 128, "halo": 16},
            },
        },
        "voices": {
            "default_voice": "default",
            "tensor_schema": {
                "prompt_phone_ids": "int32[P]",
                "prompt_codes": "int32[1,T]",
                "ge": "float32[1,C,1]",
                "ref_mel": "float32[1,M,Tm]",
            },
            "prompts": {
                "default": {
                    "path": "voices/default.bin",
                    "sha256": DUMMY_SHA,
                    "bytes": 32 + 12 + 400,
                    "tensors": {
                        "prompt_phone_ids": {"dtype": "int32", "shape": [4], "offset": 0, "byte_length": 16},
                        "prompt_codes": {"dtype": "int32", "shape": [1, 4], "offset": 16, "byte_length": 16},
                        "ge": {"dtype": "float32", "shape": [1, 3, 1], "offset": 32, "byte_length": 12},
                        "ref_mel": {"dtype": "float32", "shape": [1, 10, 10], "offset": 44, "byte_length": 400},
                    },
                }
            },
        },
        "memory_policy": {
            "max_resident_buckets": 2,
            "prewarm": {"enabled": False, "strategy": "none"},
            "kv_state": {"retain_between_utterances": True},
            "pressure_response": {
                "warning": ["evict_idle_buckets"],
                "critical": ["evict_idle_buckets", "release_kv_state"],
            },
        },
        "resolved_policy": {
            "policy_version": 1,
            "profile": "balanced_dialogue",
            "policy_sha256": DUMMY_SHA,
            "buckets": {
                "strategy": "fixed",
                "semantic_prefill": [256],
                "encoder": [128, 256],
            },
            "vocoder_window": {"core_frames": 128, "halo_frames": 16, "safety_margin_frames": 4},
            "precision": {"semantic": "fp16", "encoder": "fp16", "cfm": "fp16", "vocoder": "fp16"},
            "compute_units": {
                "semantic": "cpu_and_gpu",
                "encoder": "cpu_and_gpu",
                "cfm": "cpu_and_gpu",
                "vocoder": "all",
            },
            "cfm": {"steps": 8, "loop": "host"},
        },
        "quality_gate": {"numeric": {"status": "not_run"}, "ear_review": "pending"},
        "provenance": {
            "tool_version": "gsv-apple 0.1.0",
            "created_at": "2026-11-18T00:00:00Z",
            "source_sha256": {"gpt": DUMMY_SHA, "sovits": DUMMY_SHA},
        },
    }


class ContractValidationTest(unittest.TestCase):
    """Test schema validation, semantic checks, L4 firewall, and plugin registry."""

    def test_all_policy_presets_validate(self) -> None:
        """All YAML presets under `policies/presets/` must pass schema + semantic checks."""
        presets = sorted((REPO_ROOT / "policies" / "presets").glob("*.yaml"))
        self.assertEqual(len(presets), 3)
        for preset_path in presets:
            policy = load_and_validate_policy(preset_path, receptive_field_frames=11)
            self.assertEqual(policy["policy_version"], 1)

    def test_policy_explicit_halo_below_rf_rejected(self) -> None:
        """Explicit `halo_frames < receptive_field_frames` must be rejected."""
        policy = load_and_validate_policy(
            REPO_ROOT / "policies" / "presets" / "balanced_dialogue.yaml"
        )
        policy["vocoder_window"]["halo_frames"] = 8
        with self.assertRaises(ContractValidationError):
            validate_policy(policy, receptive_field_frames=11)

    def test_vits_and_cfm_positive_manifests(self) -> None:
        """Valid VITS and CFM manifests pass schema and semantic validation."""
        vits = _make_vits_manifest()
        cfm = _make_cfm_manifest()
        validate_manifest(vits)
        validate_manifest(cfm)

    def test_manifest_file_on_disk_bin_check(self) -> None:
        """`validate_manifest_file(..., verify_files=True)` validates prompt `.bin` size."""
        vits = _make_vits_manifest()
        with tempfile.TemporaryDirectory(prefix="gsv_bundle_") as tmp:
            bundle = pathlib.Path(tmp)
            (bundle / "voices").mkdir()
            prompt_bin = bundle / "voices" / "default.bin"
            prompt_bin.write_bytes(b"\x00" * 4176)
            vits["voices"]["prompts"]["default"]["sha256"] = hashlib.sha256(
                prompt_bin.read_bytes()
            ).hexdigest()
            manifest_path = bundle / "bundle_manifest.json"
            import json

            manifest_path.write_text(json.dumps(vits), encoding="utf-8")
            loaded = validate_manifest_file(manifest_path, verify_files=True)
            self.assertEqual(loaded["bundle_id"], "synthetic-vits-voice")

    def test_schema_negative_cases(self) -> None:
        """Structural contract violations must be rejected."""
        cases: list[Any] = []

        m1 = _make_vits_manifest()
        m1["artifacts"]["vocoder"]["path"] = "/abs/vocoder.mlmodelc"
        cases.append(m1)

        m2 = _make_vits_manifest()
        m2["artifacts"]["vocoder"]["path"] = "../vocoder.mlmodelc"
        cases.append(m2)

        m3 = _make_vits_manifest()
        m3["artifacts"]["vocoder"]["path"] = "~/vocoder.mlmodelc"
        cases.append(m3)

        m4 = _make_cfm_manifest()
        m4["artifacts"]["vocoder"]["format"] = "mlmodelc"
        cases.append(m4)

        m5 = _make_vits_manifest()
        m5["artifacts"]["vocoder"]["format"] = "aimodel"
        cases.append(m5)

        m6 = _make_cfm_manifest()
        m6["backend"]["min_os"]["iOS"] = "26.0"
        cases.append(m6)

        m7 = _make_cfm_manifest()
        m7["family"]["variant"] = "v5"
        cases.append(m7)

        m8 = _make_vits_manifest()
        m8["audio"]["channels"] = 2
        cases.append(m8)

        m9 = _make_vits_manifest()
        m9["provenance"]["extra_path"] = "x"
        cases.append(m9)

        m10 = _make_vits_manifest()
        m10["quality_gate"]["ear_review"] = "maybe"
        cases.append(m10)

        for idx, bad in enumerate(cases):
            with self.subTest(case=idx):
                with self.assertRaises(ContractValidationError):
                    validate_manifest(bad)

    def test_semantic_negative_cases(self) -> None:
        """Cross-field semantic violations must be rejected."""
        # 1. halo < receptive_field_frames
        m1 = _make_vits_manifest()
        m1["pipeline"]["vocoder"]["window"] = {"frames": 144, "core": 128, "halo": 8}
        m1["resolved_policy"]["vocoder_window"]["halo_frames"] = 8
        with self.assertRaises(ContractValidationError):
            validate_manifest(m1)

        # 2. window.frames != core + 2*halo
        m2 = _make_vits_manifest()
        m2["pipeline"]["vocoder"]["window"]["frames"] = 159
        with self.assertRaises(ContractValidationError):
            validate_manifest(m2)

        # 3. Non-ascending buckets
        m3 = _make_vits_manifest()
        m3["pipeline"]["acoustic"]["buckets"] = [128, 96]
        m3["resolved_policy"]["buckets"]["acoustic"] = [128, 96]
        with self.assertRaises(ContractValidationError):
            validate_manifest(m3)

        # 4. Missing declared function
        m4 = _make_vits_manifest()
        m4["artifacts"]["semantic"]["functions"] = ["prefill_256", "step"]
        with self.assertRaises(ContractValidationError):
            validate_manifest(m4)

        # 5. Voice prompt slice out of bounds
        m5 = _make_vits_manifest()
        m5["voices"]["prompts"]["default"]["bytes"] = 100
        with self.assertRaises(ContractValidationError):
            validate_manifest(m5)

        # 6. Overlapping voice prompt slices
        m6 = _make_vits_manifest()
        m6["voices"]["prompts"]["default"]["tensors"]["prompt_codes"]["offset"] = 20
        with self.assertRaises(ContractValidationError):
            validate_manifest(m6)

        # 7. Resolved policy mismatch
        m7 = _make_vits_manifest()
        m7["resolved_policy"]["precision"]["vocoder"] = "fp32"
        with self.assertRaises(ContractValidationError):
            validate_manifest(m7)

        # 8. Unrolled CFM with min != max
        m8 = _make_cfm_manifest()
        m8["pipeline"]["cfm"]["loop"] = "unrolled"
        m8["resolved_policy"]["cfm"]["loop"] = "unrolled"
        with self.assertRaises(ContractValidationError):
            validate_manifest(m8)

        # 9. Trailing newline bypass on `$` regexes must be rejected
        m9 = _make_vits_manifest()
        m9["artifacts"]["vocoder"]["sha256"] = DUMMY_SHA + "\n"
        with self.assertRaises(ContractValidationError):
            validate_manifest(m9)

        m10 = _make_vits_manifest()
        m10["artifacts"]["vocoder"]["path"] = "models/vocoder.mlmodelc\n"
        with self.assertRaises(ContractValidationError):
            validate_manifest(m10)

        m11 = _make_vits_manifest()
        m11["provenance"]["created_at"] = "2026-11-18T00:00:00Z\n"
        with self.assertRaises(ContractValidationError):
            validate_manifest(m11)

        # 10. Zero-length tensor at same offset as non-zero tensor does NOT overlap
        m12 = _make_vits_manifest()
        m12["voices"]["tensor_schema"]["empty_aux"] = "float32[0]"
        m12["voices"]["prompts"]["default"]["tensors"]["empty_aux"] = {
            "dtype": "float32",
            "shape": [0],
            "offset": 0,
            "byte_length": 0,
        }
        validate_manifest(m12)

        # 11. Unexpanded {B} rejected in single-function fields cfm.function / vocoder.function
        m13 = _make_cfm_manifest()
        m13["pipeline"]["cfm"]["function"] = "step_{B}"
        with self.assertRaises(ContractValidationError):
            validate_manifest(m13)

        m14 = _make_vits_manifest()
        m14["pipeline"]["vocoder"]["function"] = "voc_{B}"
        with self.assertRaises(ContractValidationError):
            validate_manifest(m14)

    def test_l4_output_path_firewall(self) -> None:
        """Exporter output inside any git worktree must be refused."""
        with self.assertRaises(OutputPathFirewallError):
            ensure_output_outside_git_worktree(REPO_ROOT / "outputs" / "MyVoice.gsvbundle")

        with tempfile.TemporaryDirectory(prefix="gsv_l4_ok_") as tmp:
            other_repo = pathlib.Path(tmp) / "other_git_repo"
            (other_repo / ".git").mkdir(parents=True)
            with self.assertRaises(OutputPathFirewallError):
                ensure_output_outside_git_worktree(other_repo / "sub" / "MyVoice.gsvbundle")

            safe = ensure_output_outside_git_worktree(pathlib.Path(tmp) / "MyVoice.gsvbundle")
            self.assertTrue(safe.name == "MyVoice.gsvbundle")

    def test_plugin_registry_protocol_checks(self) -> None:
        """`PluginRegistry` accepts conforming plugins and rejects non-conforming ones."""
        class DummyFrontend:
            frontend_id = "ja-test"
            symbol_set = "sym-v1"

            def text_to_segments(self, text: str, language: str | None = None) -> Sequence[FrontendSegment]:
                return (FrontendSegment(text=text, phone_ids=(1, 2), language=language or "ja"),)

            def verify_assets(self, assets_dir: pathlib.Path | None = None) -> bool:
                return True

        class DummyBackend:
            backend_id = "mock"
            capabilities = BackendCapabilities(
                stateful_kv=True,
                multifunction=True,
                output_backings=True,
                zero_copy_outputs=False,
                supported_formats=("mlmodelc",),
                min_ios_version="18.0",
            )

            def capture_and_compile(
                self, stage_spec: StageExportSpec, work_dir: pathlib.Path, output_dir: pathlib.Path
            ) -> Mapping[str, Any]:
                return {}

            def run_prediction(
                self, artifact_path: pathlib.Path, function_name: str, inputs: Mapping[str, Any], compute_units: str
            ) -> Mapping[str, Any]:
                return {}

            def verify_compiled_artifact(self, artifact_path: pathlib.Path) -> Mapping[str, Any]:
                return {"negative_axes": 0}

        class DummyFamily:
            family_id = "gsv-test"
            supported_variants = ("v1",)
            config_version = 1
            upstream_commit = "0123456"

            def inspect_checkpoints(self, checkpoint_paths: Mapping[str, pathlib.Path]) -> FamilyInspectionResult:
                return FamilyInspectionResult("gsv-test", "v1", 32000, 640, 11, {})

            def compute_receptive_field_frames(self, model_config: Mapping[str, Any]) -> int:
                return 11

            def compute_bucket_key(self, segment_stats: Mapping[str, int]) -> int:
                return max(segment_stats.values())

            def build_export_wrappers(
                self, checkpoint_paths: Mapping[str, pathlib.Path], work_dir: pathlib.Path, policy: Mapping[str, Any]
            ) -> Sequence[StageExportSpec]:
                return ()

            def extract_voice_prompt(
                self,
                checkpoint_paths: Mapping[str, pathlib.Path],
                ref_audio_path: pathlib.Path,
                ref_text: str,
                frontend: LanguageFrontendPlugin,
                output_bin_path: pathlib.Path,
            ) -> Mapping[str, Any]:
                return {}

            def make_tiny_model(
                self, seed: int, output_dir: pathlib.Path, variant: str | None = None
            ) -> Mapping[str, pathlib.Path]:
                return {}

        reg = PluginRegistry()
        reg.register_frontend(DummyFrontend())
        reg.register_backend(DummyBackend())
        reg.register_family(DummyFamily())

        self.assertEqual(reg.list_frontends(), ("ja-test",))
        self.assertEqual(reg.list_backends(), ("mock",))
        self.assertEqual(reg.list_families(), ("gsv-test",))

        with self.assertRaises(TypeError):
            reg.register_backend(object())  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

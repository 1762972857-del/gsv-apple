from __future__ import annotations

import math
import os
import re
import tempfile
import wave
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from gsv_apple.core.contract import ensure_output_outside_git_worktree
from gsv_apple.core.interfaces import (
    FamilyInspectionResult,
    LanguageFrontendPlugin,
    StageExportSpec,
)
from gsv_apple.core.planners import (
    Conv1dSpec,
    ConvTranspose1dSpec,
    MRFBlockSpec,
    MemoryEstimator,
    VocoderLayerSpec,
    VocoderWindowPlanner,
)
from gsv_apple.core.process_runner import SubprocessStageRunner
from gsv_apple.plugins.family_vits.real_adapter import (
    export_real_vits_wrappers,
    extract_real_voice_prompt,
)
from gsv_apple.plugins.family_vits.tiny_model import (
    load_tiny_vits_models,
    make_tiny_vits_checkpoints,
)
from gsv_apple.plugins.family_vits.upstream import (
    DEFAULT_UPSTREAM_COMMIT,
    SOVITS_HEADER_TAG_TO_VARIANT,
    detect_sovits_header_tag,
    load_sovits_checkpoint,
    sha256_file,
)
from gsv_apple.plugins.family_vits.wrappers import (
    GPTPrefillWrapper,
    GPTStepWrapper,
    MaskedVocoderWrapper,
    ReferenceConditionWrapper,
    VITSFlowWrapper,
    VITSPriorWrapper,
    build_prefill_pack,
)


_COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
_LANG_RE = re.compile(r"^[a-z]{2,3}$")


def _normalize_variant(raw: str | None) -> str:
    if not raw:
        return "v2ProPlus"
    key = raw.strip().lower().replace("_", "").replace("-", "")
    mapping = {
        "v2proplus": "v2ProPlus",
        "v2pp": "v2ProPlus",
        "v2pro": "v2Pro",
        "v2": "v2",
        "v1": "v1",
    }
    if key in mapping:
        return mapping[key]
    raise ValueError(f"Unsupported gsv-vits variant: {raw!r}")


def _extract_model_config(
    gpt_ckpt: Mapping[str, Any],
    sovits_ckpt: Mapping[str, Any],
    header_tag: bytes | None,
) -> tuple[str, int, dict[str, Any]]:
    s_cfg = sovits_ckpt.get("config", {})
    s_model = s_cfg.get("model", s_cfg)
    s_data = s_cfg.get("data", {})
    s_weight = sovits_ckpt.get("weight", {})

    g_cfg = gpt_ckpt.get("config", {})
    g_model = g_cfg.get("model", g_cfg)
    g_weight = gpt_ckpt.get("weight", {})

    raw_variant: str | None = None
    if header_tag is not None and header_tag in SOVITS_HEADER_TAG_TO_VARIANT:
        raw_variant = SOVITS_HEADER_TAG_TO_VARIANT[header_tag]
    elif isinstance(s_model, Mapping) and s_model.get("version"):
        raw_variant = str(s_model["version"])
    elif "sv_emb.weight" in s_weight and "ge_to512.weight" in s_weight:
        raw_variant = "v2ProPlus"
    elif "sv_emb.weight" in s_weight:
        raw_variant = "v2Pro"
    else:
        raw_variant = "v2"
    variant = _normalize_variant(raw_variant)

    sample_rate = int(s_data.get("sampling_rate", s_model.get("sampling_rate", 32000)))
    upsample_rates = [int(v) for v in s_model.get("upsample_rates", [10, 8, 2, 2, 2])]
    upsample_kernels = [
        int(v) for v in s_model.get("upsample_kernel_sizes", [u * 2 for u in upsample_rates])
    ]
    resblock_kernels = [int(v) for v in s_model.get("resblock_kernel_sizes", [3, 7, 11])]
    resblock_dilations = [
        [int(d) for d in ds]
        for ds in s_model.get("resblock_dilation_sizes", [[1, 3, 5], [1, 3, 5], [1, 3, 5]])
    ]

    inter_channels = int(s_model.get("inter_channels", 192))
    gin_channels = int(s_model.get("gin_channels", 1024))
    ge_text_default = (
        int(s_weight["ge_to512.weight"].shape[0]) if "ge_to512.weight" in s_weight else 512
    )
    ge_text_channels = int(s_model.get("ge_text_channels", ge_text_default))
    latent_frames_per_code = int(s_model.get("latent_frames_per_code", 2))
    codebook_size = int(s_model.get("codebook_size", 1024))
    ref_spec_default = (
        int(s_weight["ref_enc.spectral.0.fc.weight"].shape[1])
        if "ref_enc.spectral.0.fc.weight" in s_weight
        else 704
    )
    ref_spec_channels = int(s_model.get("ref_spec_channels", ref_spec_default))
    sv_dim_default = (
        int(s_weight["sv_emb.weight"].shape[1]) if "sv_emb.weight" in s_weight else 20480
    )
    sv_dim = int(s_model.get("sv_dim", sv_dim_default))

    num_layers = int(g_model.get("num_layers", g_model.get("n_layer", 24)))
    num_head = int(g_model.get("num_head", g_model.get("head", 16)))
    model_dim = int(g_model.get("model_dim", g_model.get("embedding_dim", 512)))
    vocab_size = int(g_model.get("vocab_size", 1025))
    eos_token = int(g_model.get("eos_token", g_model.get("EOS", vocab_size - 1)))
    phoneme_vocab_size = int(
        g_model.get("phoneme_vocab_size", s_model.get("phoneme_vocab_size", 732))
    )
    max_pe_len = int(g_model.get("max_pe_len", 1024))
    kv_capacity = int(g_model.get("kv_capacity", max_pe_len))

    for key in ("ar_predict_layer.weight", "model.ar_predict_layer.weight"):
        if key in g_weight:
            w_shape = tuple(g_weight[key].shape)
            vocab_size, model_dim = int(w_shape[0]), int(w_shape[1])
            break

    model_config: dict[str, Any] = {
        "synthetic": bool(g_cfg.get("synthetic") and s_cfg.get("synthetic")),
        "version": variant,
        "sample_rate": sample_rate,
        "upsample_rates": upsample_rates,
        "upsample_kernel_sizes": upsample_kernels,
        "resblock_kernel_sizes": resblock_kernels,
        "resblock_dilation_sizes": resblock_dilations,
        "conv_pre_kernel_size": int(s_model.get("conv_pre_kernel_size", 7)),
        "conv_post_kernel_size": int(s_model.get("conv_post_kernel_size", 7)),
        "inter_channels": inter_channels,
        "gin_channels": gin_channels,
        "ge_text_channels": ge_text_channels,
        "latent_frames_per_code": latent_frames_per_code,
        "codebook_size": codebook_size,
        "ref_spec_channels": ref_spec_channels,
        "sv_dim": sv_dim,
        "gpt": {
            "num_layers": num_layers,
            "num_head": num_head,
            "model_dim": model_dim,
            "head_dim": model_dim // num_head,
            "vocab_size": vocab_size,
            "eos_token": eos_token,
            "phoneme_vocab_size": phoneme_vocab_size,
            "max_pe_len": max_pe_len,
            "kv_capacity": kv_capacity,
        },
    }
    return variant, sample_rate, model_config


def _build_vocoder_layer_specs(model_config: Mapping[str, Any]) -> list[VocoderLayerSpec]:
    upsample_rates = [int(v) for v in model_config["upsample_rates"]]
    upsample_kernels = [int(v) for v in model_config["upsample_kernel_sizes"]]
    resblock_kernels = [int(v) for v in model_config["resblock_kernel_sizes"]]
    resblock_dilations = [
        [int(d) for d in ds] for ds in model_config["resblock_dilation_sizes"]
    ]
    k_pre = int(model_config.get("conv_pre_kernel_size", 7))
    k_post = int(model_config.get("conv_post_kernel_size", 7))

    layers: list[VocoderLayerSpec] = [Conv1dSpec(kernel_size=k_pre, dilation=1)]
    for u, k in zip(upsample_rates, upsample_kernels):
        layers.append(ConvTranspose1dSpec(kernel_size=k, stride=u))
        branches = []
        for rk, dilations in zip(resblock_kernels, resblock_dilations):
            # HiFi-GAN ResBlock1 alternates (dilated conv1, d=1 conv2) for each dilation.
            branch_convs: list[Conv1dSpec] = []
            for d in dilations:
                branch_convs.append(Conv1dSpec(kernel_size=rk, dilation=d))
                branch_convs.append(Conv1dSpec(kernel_size=rk, dilation=1))
            branches.append(tuple(branch_convs))
        layers.append(MRFBlockSpec(branches=tuple(branches)))
    layers.append(Conv1dSpec(kernel_size=k_post, dilation=1))
    return layers


def _resolve_bucket_list(
    policy_buckets: Mapping[str, Any],
    key: str,
    default_list: list[int],
) -> list[int]:
    raw = policy_buckets.get(key, default_list)
    if isinstance(raw, list) and raw:
        vals = [int(x) for x in raw]
        if any(vals[i] >= vals[i + 1] for i in range(len(vals) - 1)):
            raise ValueError(f"Buckets for {key!r} must be strictly ascending, got {vals!r}")
        return vals
    return list(default_list)


def _trace_and_save(
    module: torch.nn.Module,
    sample_inputs: tuple[torch.Tensor, ...],
    output_path: Path,
) -> None:
    module.eval()
    with torch.no_grad():
        traced = torch.jit.trace(module, sample_inputs, strict=False, check_trace=False).eval()
        frozen = torch.jit.freeze(traced)
        # Clear any mutated trace state buffers so exported checkpoints start zeroed.
        if hasattr(frozen, "k_cache"):
            frozen.k_cache.zero_()
        if hasattr(frozen, "v_cache"):
            frozen.v_cache.zero_()
        torch.jit.save(frozen, str(output_path))


def _export_wrappers_worker(payload: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    verified_work = ensure_output_outside_git_worktree(work_dir)
    ckpt_paths = {k: Path(v) for k, v in payload["checkpoint_paths"].items()}
    policy = payload["policy"]
    upstream_commit = str(payload.get("upstream_commit", DEFAULT_UPSTREAM_COMMIT))
    strict_upstream = bool(
        payload.get("strict_upstream", policy.get("strict_upstream", False))
    )

    gpt_ckpt = torch.load(ckpt_paths["gpt"], map_location="cpu", weights_only=False)
    sovits_ckpt = load_sovits_checkpoint(ckpt_paths["sovits"])
    header_tag = detect_sovits_header_tag(ckpt_paths["sovits"])
    _variant, _sr, model_config = _extract_model_config(gpt_ckpt, sovits_ckpt, header_tag)

    if not model_config["synthetic"]:
        return export_real_vits_wrappers(
            ckpt_paths,
            verified_work,
            policy,
            upstream_commit=upstream_commit,
            strict_upstream=strict_upstream,
        )

    bundle = load_tiny_vits_models(ckpt_paths)
    gpt_mod = bundle.gpt.eval()
    sovits_mod = bundle.sovits.eval()
    if hasattr(sovits_mod.dec, "remove_weight_norm"):
        sovits_mod.dec.remove_weight_norm()

    gpt_cfg = model_config["gpt"]
    num_layers = int(gpt_cfg["num_layers"])
    num_head = int(gpt_cfg["num_head"])
    head_dim = int(gpt_cfg["head_dim"])
    max_pe_len = int(gpt_cfg["max_pe_len"])
    inter_channels = int(model_config["inter_channels"])
    gin_channels = int(model_config["gin_channels"])
    ge_text_channels = int(model_config["ge_text_channels"])
    frames_per_code = int(model_config["latent_frames_per_code"])
    hop_samples = math.prod(int(v) for v in model_config["upsample_rates"])
    rf = VocoderWindowPlanner.compute_receptive_field_frames(
        _build_vocoder_layer_specs(model_config)
    )

    p_buckets = policy.get("buckets", {})
    default_prefill = [32, 64] if int(gpt_cfg["kv_capacity"]) <= 128 else [256, 384, 512, 640]
    default_acoustic = [16, 32] if int(gpt_cfg["kv_capacity"]) <= 128 else [96, 128, 192, 256]
    prefill_buckets = _resolve_bucket_list(p_buckets, "semantic_prefill", default_prefill)
    acoustic_buckets = _resolve_bucket_list(p_buckets, "acoustic", default_acoustic)

    kv_capacity = max(int(gpt_cfg["kv_capacity"]), max(prefill_buckets))
    if kv_capacity > max_pe_len:
        raise ValueError(f"kv_capacity ({kv_capacity}) exceeds max_pe_len ({max_pe_len})")

    win_cfg = policy.get("vocoder_window", {})
    win_plan = VocoderWindowPlanner.plan_window(
        core_frames=int(win_cfg.get("core_frames", 128)),
        receptive_field_frames=rf,
        halo_frames=win_cfg.get("halo_frames", "auto"),
        safety_margin_frames=int(win_cfg.get("safety_margin_frames", 4)),
    )

    prec_cfg = policy.get("precision", {})
    cu_cfg = policy.get("compute_units", {})
    quant_cfg = policy.get("quantization", {})

    stages: list[dict[str, Any]] = []

    # 1. Semantic stage (stateful multifunction: prefill_{B} + step)
    sem_dir = verified_work / "semantic"
    sem_dir.mkdir(parents=True, exist_ok=True)
    state_shape = [num_layers, num_head, kv_capacity, head_dim]
    state_specs = [
        {"name": "k_cache", "shape": state_shape, "dtype": "float16"},
        {"name": "v_cache", "shape": state_shape, "dtype": "float16"},
    ]
    sem_input_specs: dict[str, Any] = {}
    sem_functions: list[str] = []

    for b in prefill_buckets:
        fn_name = f"prefill_{b}"
        sem_functions.append(fn_name)
        t_len = max(1, min(8, b // 2))
        p_len = max(1, min(8, b - t_len))
        pack = build_prefill_pack(
            np.ones((1, t_len), dtype=np.int32),
            np.ones((1, p_len), dtype=np.int32),
            bucket=b,
        )
        prefill_wrapper = GPTPrefillWrapper(gpt_mod, bucket=b, kv_capacity=kv_capacity)
        _trace_and_save(
            prefill_wrapper,
            (
                torch.from_numpy(pack["token_ids"]),
                torch.from_numpy(pack["pos_ids"]),
                torch.from_numpy(pack["is_audio"]),
                torch.from_numpy(pack["attention_bias"]),
                torch.from_numpy(pack["logit_pos"]),
            ),
            sem_dir / f"{fn_name}.pt",
        )
        sem_input_specs[fn_name] = {
            "wrapper_file": f"{fn_name}.pt",
            "inputs": [
                {"name": "token_ids", "shape": [1, b], "dtype": "int32"},
                {"name": "pos_ids", "shape": [1, b], "dtype": "int32"},
                {"name": "is_audio", "shape": [1, b], "dtype": "float32"},
                {"name": "attention_bias", "shape": [1, 1, b, b], "dtype": "float32"},
                {"name": "logit_pos", "shape": [1], "dtype": "int32"},
            ],
            "outputs": [{"name": "logits", "dtype": "float32"}],
            "states": state_specs,
        }

    sem_functions.append("step")
    step_wrapper = GPTStepWrapper(gpt_mod, kv_capacity=kv_capacity)
    _trace_and_save(
        step_wrapper,
        (
            torch.ones((1, 1), dtype=torch.int32),
            torch.tensor([1], dtype=torch.int32),
            torch.tensor([2], dtype=torch.int32),
        ),
        sem_dir / "step.pt",
    )
    sem_input_specs["step"] = {
        "wrapper_file": "step.pt",
        "inputs": [
            {"name": "token", "shape": [1, 1], "dtype": "int32"},
            {"name": "audio_pos", "shape": [1], "dtype": "int32"},
            {"name": "cache_pos", "shape": [1], "dtype": "int32"},
        ],
        "outputs": [{"name": "logits", "dtype": "float32"}],
        "states": state_specs,
    }

    kv_bytes = MemoryEstimator.estimate_kv_cache_bytes(
        num_layers=num_layers,
        num_kv_heads=num_head,
        head_dim=head_dim,
        kv_capacity=kv_capacity,
        dtype="fp16",
    )
    sem_prec = str(prec_cfg.get("semantic", "fp16"))
    sem_meta: dict[str, Any] = {
        "functions": sem_functions,
        "default_function": "step",
        "multifunction": True,
        "deployment_target": "iOS18",
        "format": "mlmodelc",
        "state": {"kv_capacity": kv_capacity, "dtype": "fp16", "bytes": kv_bytes},
    }
    if sem_prec in ("w8", "w4", "mixed") and isinstance(quant_cfg.get("semantic"), Mapping):
        sem_meta["quantization"] = dict(quant_cfg["semantic"])
    stages.append(
        {
            "stage_name": "semantic",
            "wrapper_path": str(sem_dir),
            "input_specs": sem_input_specs,
            "compute_units": str(cu_cfg.get("semantic", "cpu_and_gpu")),
            "precision": sem_prec,
            "metadata": sem_meta,
        }
    )

    # 2. Acoustic stage (stateless multifunction: prior_{B} + flow_{B})
    aco_dir = verified_work / "acoustic"
    aco_dir.mkdir(parents=True, exist_ok=True)
    aco_input_specs: dict[str, Any] = {}
    aco_functions: list[str] = []
    prior_wrapper = VITSPriorWrapper(sovits_mod)
    flow_wrapper = VITSFlowWrapper(sovits_mod)

    for b in acoustic_buckets:
        frames_2b = frames_per_code * b
        prior_fn = f"prior_{b}"
        flow_fn = f"flow_{b}"
        aco_functions.extend((prior_fn, flow_fn))

        sample_codes = torch.zeros((1, 1, b), dtype=torch.int32)
        sample_phones = torch.ones((1, b), dtype=torch.int32)
        sample_ge_text = torch.zeros((1, ge_text_channels, 1), dtype=torch.float32)
        sample_code_len = torch.tensor([max(1, b // 2)], dtype=torch.int32)
        sample_phone_len = torch.tensor([max(1, b // 2)], dtype=torch.int32)
        _trace_and_save(
            prior_wrapper,
            (sample_codes, sample_phones, sample_ge_text, sample_code_len, sample_phone_len),
            aco_dir / f"{prior_fn}.pt",
        )
        aco_input_specs[prior_fn] = {
            "wrapper_file": f"{prior_fn}.pt",
            "inputs": [
                {"name": "codes", "shape": [1, 1, b], "dtype": "int32"},
                {"name": "phones", "shape": [1, b], "dtype": "int32"},
                {"name": "ge_text", "shape": [1, ge_text_channels, 1], "dtype": "float32"},
                {"name": "code_lengths", "shape": [1], "dtype": "int32"},
                {"name": "phone_lengths", "shape": [1], "dtype": "int32"},
            ],
            "outputs": [
                {"name": "mean", "dtype": "float32"},
                {"name": "log_scale", "dtype": "float32"},
                {"name": "mask", "dtype": "float32"},
            ],
            "states": [],
        }

        sample_mean = torch.zeros((1, inter_channels, frames_2b), dtype=torch.float32)
        sample_log_scale = torch.zeros((1, inter_channels, frames_2b), dtype=torch.float32)
        sample_noise = torch.zeros((1, inter_channels, frames_2b), dtype=torch.float32)
        sample_mask = torch.ones((1, 1, frames_2b), dtype=torch.float32)
        sample_ge = torch.zeros((1, gin_channels, 1), dtype=torch.float32)
        _trace_and_save(
            flow_wrapper,
            (sample_mean, sample_log_scale, sample_noise, sample_mask, sample_ge),
            aco_dir / f"{flow_fn}.pt",
        )
        aco_input_specs[flow_fn] = {
            "wrapper_file": f"{flow_fn}.pt",
            "inputs": [
                {"name": "mean", "shape": [1, inter_channels, frames_2b], "dtype": "float32"},
                {"name": "log_scale", "shape": [1, inter_channels, frames_2b], "dtype": "float32"},
                {"name": "noise", "shape": [1, inter_channels, frames_2b], "dtype": "float32"},
                {"name": "mask", "shape": [1, 1, frames_2b], "dtype": "float32"},
                {"name": "ge", "shape": [1, gin_channels, 1], "dtype": "float32"},
            ],
            "outputs": [{"name": "latent", "dtype": "float32"}],
            "states": [],
        }

    aco_prec = str(prec_cfg.get("acoustic", "fp16"))
    aco_meta: dict[str, Any] = {
        "functions": aco_functions,
        "default_function": f"prior_{acoustic_buckets[0]}",
        "multifunction": True,
        "deployment_target": "iOS18",
        "format": "mlmodelc",
    }
    if aco_prec in ("w8", "w4", "mixed") and isinstance(quant_cfg.get("acoustic"), Mapping):
        aco_meta["quantization"] = dict(quant_cfg["acoustic"])
    stages.append(
        {
            "stage_name": "acoustic",
            "wrapper_path": str(aco_dir),
            "input_specs": aco_input_specs,
            "compute_units": str(cu_cfg.get("acoustic", "cpu_and_gpu")),
            "precision": aco_prec,
            "metadata": aco_meta,
        }
    )

    # 3. Vocoder stage (single-function fixed-window masked HiFi-GAN)
    voc_dir = verified_work / "vocoder"
    voc_dir.mkdir(parents=True, exist_ok=True)
    voc_wrapper = MaskedVocoderWrapper(sovits_mod)
    w_frames = win_plan.frames
    _trace_and_save(
        voc_wrapper,
        (
            torch.zeros((1, inter_channels, w_frames), dtype=torch.float32),
            torch.ones((1, 1, w_frames), dtype=torch.float32),
            torch.zeros((1, gin_channels, 1), dtype=torch.float32),
        ),
        voc_dir / "main.pt",
    )
    voc_prec = str(prec_cfg.get("vocoder", "fp16"))
    voc_meta: dict[str, Any] = {
        "functions": ["main"],
        "default_function": "main",
        "multifunction": False,
        "deployment_target": "iOS18",
        "format": "mlmodelc",
        "window": {"frames": win_plan.frames, "core": win_plan.core, "halo": win_plan.halo},
        "hop_samples": hop_samples,
        "receptive_field_frames": rf,
    }
    if voc_prec in ("w8", "w4", "mixed") and isinstance(quant_cfg.get("vocoder"), Mapping):
        voc_meta["quantization"] = dict(quant_cfg["vocoder"])
    stages.append(
        {
            "stage_name": "vocoder",
            "wrapper_path": str(voc_dir),
            "input_specs": {
                "main": {
                    "wrapper_file": "main.pt",
                    "inputs": [
                        {"name": "latent", "shape": [1, inter_channels, w_frames], "dtype": "float32"},
                        {"name": "mask", "shape": [1, 1, w_frames], "dtype": "float32"},
                        {"name": "ge", "shape": [1, gin_channels, 1], "dtype": "float32"},
                    ],
                    "outputs": [{"name": "waveform", "dtype": "float32"}],
                    "states": [],
                }
            },
            "compute_units": str(cu_cfg.get("vocoder", "all")),
            "precision": voc_prec,
            "metadata": voc_meta,
        }
    )

    return {"stages": stages}


def _extract_real_voice_worker(payload: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    from gsv_apple.core.interfaces import FrontendSegment

    ckpt_paths = {k: Path(v) for k, v in payload["checkpoint_paths"].items()}
    pre_ids = payload.get("pre_phone_ids")
    pre_lang = payload.get("pre_language")

    class _PrecomputedFrontend:
        @property
        def frontend_id(self) -> str:
            return "precomputed"

        @property
        def symbol_set(self) -> str:
            return "gsv-symbols-v2"

        def text_to_segments(self, text: str, language: str | None = None) -> Sequence[FrontendSegment]:
            del language
            return (
                FrontendSegment(
                    text=text,
                    phone_ids=tuple(int(x) for x in pre_ids),
                    language=str(pre_lang or "ja"),
                ),
            )

        def verify_assets(self, assets_dir: Path | None = None) -> bool:
            del assets_dir
            return True

    frontend_arg: LanguageFrontendPlugin | None = (
        _PrecomputedFrontend() if pre_ids is not None else None
    )
    return extract_real_voice_prompt(
        ckpt_paths,
        Path(payload["ref_audio_path"]),
        str(payload["ref_text"]),
        frontend_arg,
        Path(payload["output_bin_path"]),
        work_dir=work_dir,
        upstream_commit=str(payload.get("upstream_commit", DEFAULT_UPSTREAM_COMMIT)),
        strict_upstream=bool(payload.get("strict_upstream", False)),
    )


def _read_wav_mono_float32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sampwidth == 2:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 4:
        pcm = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")
    if n_channels > 1:
        pcm = pcm.reshape(-1, n_channels).mean(axis=1)
    return pcm, sr


def _pack_voice_prompt_bin(
    tensors: Mapping[str, np.ndarray],
    output_bin_path: Path,
) -> tuple[int, str, dict[str, dict[str, Any]]]:
    dest = ensure_output_outside_git_worktree(output_bin_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    parts: list[bytes] = []
    meta: dict[str, dict[str, Any]] = {}
    offset = 0
    for name, arr in tensors.items():
        if arr.dtype == np.int32:
            dtype_str = "int32"
            le_arr = np.ascontiguousarray(arr, dtype="<i4")
        elif arr.dtype == np.float32:
            dtype_str = "float32"
            le_arr = np.ascontiguousarray(arr, dtype="<f4")
        elif arr.dtype == np.float16:
            dtype_str = "float16"
            le_arr = np.ascontiguousarray(arr, dtype="<f2")
        elif arr.dtype == np.int64:
            dtype_str = "int64"
            le_arr = np.ascontiguousarray(arr, dtype="<i8")
        else:
            raise TypeError(f"Unsupported voice prompt tensor dtype for {name!r}: {arr.dtype}")
        raw = le_arr.tobytes()
        parts.append(raw)
        meta[name] = {
            "dtype": dtype_str,
            "shape": [int(d) for d in le_arr.shape],
            "offset": offset,
            "byte_length": len(raw),
        }
        offset += len(raw)
    dest.write_bytes(b"".join(parts))
    return offset, sha256_file(dest), meta


class VITSFamilyPlugin:
    def __init__(
        self,
        *,
        upstream_commit: str = DEFAULT_UPSTREAM_COMMIT,
        use_subprocess: bool = True,
        strict_upstream: bool = False,
    ) -> None:
        if _COMMIT_RE.match(upstream_commit) is None:
            raise ValueError(f"Invalid upstream_commit SHA: {upstream_commit!r}")
        self._upstream_commit = upstream_commit
        self._use_subprocess = bool(use_subprocess)
        self._strict_upstream = bool(strict_upstream)

    @property
    def family_id(self) -> str:
        return "gsv-vits"

    @property
    def supported_variants(self) -> tuple[str, ...]:
        return ("v2ProPlus", "v2Pro", "v2", "v1")

    @property
    def config_version(self) -> int:
        return 1

    @property
    def upstream_commit(self) -> str:
        return self._upstream_commit

    def inspect_checkpoints(
        self,
        checkpoint_paths: Mapping[str, Path],
    ) -> FamilyInspectionResult:
        if "gpt" not in checkpoint_paths or "sovits" not in checkpoint_paths:
            raise KeyError("checkpoint_paths must include both 'gpt' and 'sovits'")

        # Hash regular checkpoint files; skip optional directory entries like upstream_dir/hubert.
        digests = {
            role: sha256_file(Path(p))
            for role, p in checkpoint_paths.items()
            if p is not None and Path(p).is_file()
        }
        gpt_ckpt = torch.load(checkpoint_paths["gpt"], map_location="cpu", weights_only=False)
        sovits_ckpt = load_sovits_checkpoint(checkpoint_paths["sovits"])
        header_tag = detect_sovits_header_tag(Path(checkpoint_paths["sovits"]))

        variant, sample_rate, model_config = _extract_model_config(
            gpt_ckpt, sovits_ckpt, header_tag
        )
        hop_samples = math.prod(int(v) for v in model_config["upsample_rates"])
        rf = self.compute_receptive_field_frames(model_config)
        return FamilyInspectionResult(
            family_id=self.family_id,
            variant=variant,
            sample_rate=sample_rate,
            hop_samples=hop_samples,
            receptive_field_frames=rf,
            source_sha256=digests,
            model_config=model_config,
        )

    def compute_receptive_field_frames(self, model_config: Mapping[str, Any]) -> int:
        return VocoderWindowPlanner.compute_receptive_field_frames(
            _build_vocoder_layer_specs(model_config)
        )

    def compute_bucket_key(self, segment_stats: Mapping[str, int]) -> int:
        codes = int(segment_stats.get("codes", 0))
        phones = int(segment_stats.get("phones", 0))
        key = max(codes, phones)
        if key < 1:
            raise ValueError(f"Invalid segment_stats for gsv-vits bucket key: {dict(segment_stats)!r}")
        return key

    def build_export_wrappers(
        self,
        checkpoint_paths: Mapping[str, Path],
        work_dir: Path,
        policy: Mapping[str, Any],
    ) -> Sequence[StageExportSpec]:
        verified_work = ensure_output_outside_git_worktree(work_dir)
        strict_flag = bool(policy.get("strict_upstream", self._strict_upstream))
        payload = {
            "checkpoint_paths": {
                k: str(Path(v).resolve())
                for k, v in checkpoint_paths.items()
                if v is not None
            },
            "policy": dict(policy),
            "upstream_commit": self._upstream_commit,
            "strict_upstream": strict_flag,
        }
        # Avoid nesting subprocesses when already inside a dedicated pytorch worker.
        if self._use_subprocess and os.environ.get("GSV_STAGE_ROLE") != "pytorch":
            result = SubprocessStageRunner(default_timeout_s=600.0).run_stage(
                "pytorch",
                "gsv_apple.plugins.family_vits.plugin:_export_wrappers_worker",
                payload,
                work_dir=verified_work,
            )
            stage_dicts = result.payload["stages"]
        else:
            stage_dicts = _export_wrappers_worker(payload, verified_work)["stages"]

        return tuple(
            StageExportSpec(
                stage_name=str(item["stage_name"]),
                wrapper_path=Path(item["wrapper_path"]),
                input_specs=dict(item["input_specs"]),
                compute_units=str(item["compute_units"]),
                precision=str(item["precision"]),
                metadata=dict(item["metadata"]),
            )
            for item in stage_dicts
        )

    def extract_voice_prompt(
        self,
        checkpoint_paths: Mapping[str, Path],
        ref_audio_path: Path,
        ref_text: str,
        frontend: LanguageFrontendPlugin | None,
        output_bin_path: Path,
    ) -> Mapping[str, Any]:
        dest = ensure_output_outside_git_worktree(output_bin_path)
        sovits_ckpt = load_sovits_checkpoint(checkpoint_paths["sovits"])
        if not sovits_ckpt.get("config", {}).get("synthetic"):
            pre_ids: list[int] | None = None
            pre_lang: str | None = None
            if frontend is not None:
                segs = list(frontend.text_to_segments(ref_text))
                pre_ids = [int(pid) for seg in segs for pid in seg.phone_ids]
                if segs and _LANG_RE.match(segs[0].language):
                    pre_lang = segs[0].language
            if self._use_subprocess and os.environ.get("GSV_STAGE_ROLE") != "pytorch":
                payload = {
                    "checkpoint_paths": {
                        k: str(Path(v).resolve())
                        for k, v in checkpoint_paths.items()
                        if v is not None
                    },
                    "ref_audio_path": str(Path(ref_audio_path).resolve()),
                    "ref_text": ref_text,
                    "output_bin_path": str(dest),
                    "pre_phone_ids": pre_ids,
                    "pre_language": pre_lang,
                    "upstream_commit": self._upstream_commit,
                    "strict_upstream": self._strict_upstream,
                }
                result = SubprocessStageRunner(default_timeout_s=300.0).run_stage(
                    "pytorch",
                    "gsv_apple.plugins.family_vits.plugin:_extract_real_voice_worker",
                    payload,
                )
                return dict(result.payload)
            with tempfile.TemporaryDirectory(prefix="gsv_real_voice_") as td:
                return extract_real_voice_prompt(
                    checkpoint_paths,
                    Path(ref_audio_path),
                    ref_text,
                    frontend,
                    dest,
                    work_dir=Path(td),
                    upstream_commit=self._upstream_commit,
                    strict_upstream=self._strict_upstream,
                )

        if frontend is None:
            raise ValueError("Synthetic voice prompt extraction requires a frontend plugin")
        segments = list(frontend.text_to_segments(ref_text))
        phone_ids_list = [int(pid) for seg in segments for pid in seg.phone_ids]
        if not phone_ids_list:
            raise ValueError("Frontend produced zero phoneme IDs for ref_text")
        prompt_phone_ids = np.asarray(phone_ids_list, dtype=np.int32)

        pcm, sr = _read_wav_mono_float32(Path(ref_audio_path))
        if pcm.size == 0:
            raise ValueError(f"Reference audio is empty: {ref_audio_path}")

        bundle = load_tiny_vits_models(checkpoint_paths)
        sovits = bundle.sovits.eval()
        m_cfg = bundle.sovits_config["model"]
        codebook_size = int(m_cfg["codebook_size"])
        ref_spec_ch = int(m_cfg["ref_spec_channels"])
        sv_dim = int(m_cfg["sv_dim"])

        # Derive deterministic 25 Hz codes, spectrogram, and SV vector directly from PCM.
        n_codes = max(4, min(256, int(round((pcm.size / float(sr)) * 25.0))))
        frames = np.array_split(pcm, n_codes)
        energies = np.asarray(
            [float(np.sqrt(np.mean(f * f) + 1e-12)) for f in frames], dtype=np.float32
        )
        codes_1d = np.floor(np.clip(energies, 0.0, 0.9999) * codebook_size).astype(np.int32)
        prompt_codes = codes_1d.reshape(1, n_codes)

        t_ref = max(4, min(64, n_codes))
        spec_frames = np.array_split(pcm, t_ref)
        fft_bins = ref_spec_ch
        spec = np.zeros((1, ref_spec_ch, t_ref), dtype=np.float32)
        for idx, chunk in enumerate(spec_frames):
            mag = np.abs(np.fft.rfft(chunk, n=max(2 * fft_bins, chunk.size)))[:fft_bins]
            spec[0, :, idx] = np.log1p(mag).astype(np.float32)
        sv_vec = np.mean(spec[0], axis=-1)
        if sv_vec.size >= sv_dim:
            speaker = sv_vec[:sv_dim].reshape(1, sv_dim).astype(np.float32)
        else:
            speaker = np.pad(sv_vec, (0, sv_dim - sv_vec.size)).reshape(1, sv_dim).astype(np.float32)

        ref_cond = ReferenceConditionWrapper(sovits, ref_spec_channels=ref_spec_ch).eval()
        with torch.no_grad():
            ge_t, ge_text_t = ref_cond(torch.from_numpy(spec), torch.from_numpy(speaker))
        ge = ge_t.detach().cpu().numpy().astype(np.float32)
        ge_text = ge_text_t.detach().cpu().numpy().astype(np.float32)

        total_bytes, digest, tensor_meta = _pack_voice_prompt_bin(
            {
                "prompt_phone_ids": prompt_phone_ids,
                "prompt_codes": prompt_codes,
                "ge": ge,
                "ge_text": ge_text,
            },
            dest,
        )
        descriptor: dict[str, Any] = {
            "path": f"voices/{dest.name}",
            "sha256": digest,
            "bytes": total_bytes,
            "tensors": tensor_meta,
        }
        if segments and _LANG_RE.match(segments[0].language):
            descriptor["language"] = segments[0].language
        return descriptor

    def make_tiny_model(
        self,
        seed: int,
        output_dir: Path,
        variant: str | None = None,
    ) -> Mapping[str, Path]:
        resolved_variant = _normalize_variant(variant) if variant is not None else "v2ProPlus"
        return make_tiny_vits_checkpoints(seed=seed, output_dir=output_dir, variant=resolved_variant)

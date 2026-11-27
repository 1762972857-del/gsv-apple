from __future__ import annotations

import contextlib
import math
import re
import sys
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
import torch
from torch import nn

from gsv_apple.core.contract import ensure_output_outside_git_worktree
from gsv_apple.core.interfaces import LanguageFrontendPlugin
from gsv_apple.core.planners import (
    Conv1dSpec,
    ConvTranspose1dSpec,
    MRFBlockSpec,
    MemoryEstimator,
    VocoderLayerSpec,
    VocoderWindowPlanner,
)
from gsv_apple.plugins.family_vits.upstream import (
    DEFAULT_UPSTREAM_COMMIT,
    SOVITS_HEADER_TAG_TO_VARIANT,
    UpstreamSourceManager,
    UpstreamWorkspace,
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
    run_sliding_window_vocoder,
)


RealGPTPrefillWrapper = GPTPrefillWrapper
RealGPTStepWrapper = GPTStepWrapper
RealVITSPriorWrapper = VITSPriorWrapper
RealVITSFlowWrapper = VITSFlowWrapper
RealMaskedVocoderWrapper = MaskedVocoderWrapper

_LANG_RE = re.compile(r"^[a-z]{2,3}$")
_JA_SPLITS: frozenset[str] = frozenset({"，", "。", "？", "！", ",", ".", "?", "!", "~", ":", "：", "—", "…"})


@contextlib.contextmanager
def _upstream_import_scope(workspace_root: Path) -> Iterator[None]:
    prev_bytecode = sys.dont_write_bytecode
    prev_path = list(sys.path)
    sys.dont_write_bytecode = True
    gsv_root = workspace_root / "GPT_SoVITS"
    eres_root = gsv_root / "eres2net"
    for entry in (str(eres_root), str(gsv_root), str(workspace_root)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    try:
        yield
    finally:
        sys.path[:] = prev_path
        sys.dont_write_bytecode = prev_bytecode


def _prepare_upstream(
    work_dir: Path,
    checkpoint_paths: Mapping[str, Any],
    *,
    commit: str = DEFAULT_UPSTREAM_COMMIT,
    strict_upstream: bool = False,
) -> UpstreamWorkspace:
    raw_local = checkpoint_paths.get("upstream_dir")
    local_source = Path(raw_local) if raw_local is not None else None
    mgr = UpstreamSourceManager(commit=commit)
    return mgr.prepare_workspace(
        work_dir,
        local_source=local_source,
        strict_upstream=strict_upstream,
        subdir_name="_upstream_ws",
    )


def load_real_gpt_decoder(
    gpt_ckpt_path: Path,
    workspace_root: Path,
) -> tuple[nn.Module, dict[str, Any]]:
    ckpt = torch.load(gpt_ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    with _upstream_import_scope(workspace_root):
        from AR.models.t2s_model import Text2SemanticDecoder

    decoder = Text2SemanticDecoder(cfg, norm_first=False)
    raw_weight = ckpt["weight"]
    state_dict = {
        (k[6:] if k.startswith("model.") else k): v for k, v in raw_weight.items()
    }
    decoder.load_state_dict(state_dict, strict=True)
    decoder = decoder.float().eval()
    return decoder, cfg


def load_real_sovits_model(
    sovits_ckpt_path: Path,
    workspace_root: Path,
) -> tuple[nn.Module, dict[str, Any]]:
    ckpt = load_sovits_checkpoint(sovits_ckpt_path)
    header_tag = detect_sovits_header_tag(sovits_ckpt_path)
    hps = ckpt["config"]
    model_kwargs = dict(hps["model"])
    model_kwargs["semantic_frame_rate"] = "25hz"
    if header_tag is not None and header_tag in SOVITS_HEADER_TAG_TO_VARIANT:
        model_kwargs["version"] = SOVITS_HEADER_TAG_TO_VARIANT[header_tag]
    elif "version" not in model_kwargs:
        model_kwargs["version"] = "v2ProPlus"

    with _upstream_import_scope(workspace_root):
        from module.models import SynthesizerTrn

    data_cfg = hps["data"]
    train_cfg = hps.get("train", {})
    filter_length = int(data_cfg["filter_length"])
    hop_length = int(data_cfg["hop_length"])
    segment_size = int(train_cfg.get("segment_size", 20480))
    n_speakers = int(data_cfg.get("n_speakers", 300))

    model = SynthesizerTrn(
        filter_length // 2 + 1,
        segment_size // hop_length,
        n_speakers=n_speakers,
        **model_kwargs,
    )
    missing, unexpected = model.load_state_dict(ckpt["weight"], strict=False)
    # Exported inference checkpoints intentionally omit training-only posterior encoder enc_q.
    bad_missing = [k for k in missing if not k.startswith("enc_q.")]
    if bad_missing or unexpected:
        raise ValueError(
            f"SoVITS weight mismatch: unexpected={unexpected[:8]}, missing_non_enc_q={bad_missing[:8]}"
        )
    model = model.float().eval()
    if hasattr(model.dec, "remove_weight_norm"):
        model.dec.remove_weight_norm()
    return model, hps


def _build_vocoder_layers(model_cfg: Mapping[str, Any]) -> list[VocoderLayerSpec]:
    upsample_rates = [int(v) for v in model_cfg["upsample_rates"]]
    upsample_kernels = [int(v) for v in model_cfg["upsample_kernel_sizes"]]
    resblock_kernels = [int(v) for v in model_cfg["resblock_kernel_sizes"]]
    resblock_dilations = [[int(d) for d in ds] for ds in model_cfg["resblock_dilation_sizes"]]
    k_pre = int(model_cfg.get("conv_pre_kernel_size", 7))
    k_post = int(model_cfg.get("conv_post_kernel_size", 7))

    layers: list[VocoderLayerSpec] = [Conv1dSpec(kernel_size=k_pre, dilation=1)]
    for u, k in zip(upsample_rates, upsample_kernels):
        layers.append(ConvTranspose1dSpec(kernel_size=k, stride=u))
        branches = []
        for rk, dilations in zip(resblock_kernels, resblock_dilations):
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
    module: nn.Module,
    sample_inputs: tuple[torch.Tensor, ...],
    output_path: Path,
) -> None:
    module.eval()
    with torch.no_grad():
        traced = torch.jit.trace(module, sample_inputs, strict=False, check_trace=False).eval()
        frozen = torch.jit.freeze(traced)
        if hasattr(frozen, "k_cache"):
            frozen.k_cache.zero_()
        if hasattr(frozen, "v_cache"):
            frozen.v_cache.zero_()
        torch.jit.save(frozen, str(output_path))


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
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in voice prompt tensor {name!r}")
        if arr.dtype == np.int32:
            dtype_str, le_arr = "int32", np.ascontiguousarray(arr, dtype="<i4")
        elif arr.dtype == np.float32:
            dtype_str, le_arr = "float32", np.ascontiguousarray(arr, dtype="<f4")
        elif arr.dtype == np.float16:
            dtype_str, le_arr = "float16", np.ascontiguousarray(arr, dtype="<f2")
        elif arr.dtype == np.int64:
            dtype_str, le_arr = "int64", np.ascontiguousarray(arr, dtype="<i8")
        else:
            raise TypeError(f"Unsupported voice prompt dtype for {name!r}: {arr.dtype}")
        raw = le_arr.tobytes(order="C")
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


def _unpack_voice_prompt_bin(
    bin_path: Path,
    tensor_meta: Mapping[str, Mapping[str, Any]],
) -> dict[str, np.ndarray]:
    raw = bin_path.read_bytes()
    dtype_map = {"int32": "<i4", "int64": "<i8", "float16": "<f2", "float32": "<f4"}
    out: dict[str, np.ndarray] = {}
    for name, desc in tensor_meta.items():
        off = int(desc["offset"])
        nbytes = int(desc["byte_length"])
        arr = np.frombuffer(raw[off : off + nbytes], dtype=dtype_map[str(desc["dtype"])])
        out[name] = arr.reshape(tuple(int(d) for d in desc["shape"])).copy()
    return out


def extract_real_voice_prompt(
    checkpoint_paths: Mapping[str, Path],
    ref_audio_path: Path,
    ref_text: str,
    frontend: LanguageFrontendPlugin | None,
    output_bin_path: Path,
    *,
    work_dir: Path,
    upstream_commit: str = DEFAULT_UPSTREAM_COMMIT,
    strict_upstream: bool = False,
) -> dict[str, Any]:
    import librosa
    import torchaudio
    from transformers import HubertModel

    dest = ensure_output_outside_git_worktree(output_bin_path)
    ws = _prepare_upstream(
        work_dir,
        checkpoint_paths,
        commit=upstream_commit,
        strict_upstream=strict_upstream,
    )

    hubert_path = (
        Path(checkpoint_paths["hubert"]).expanduser().resolve()
        if "hubert" in checkpoint_paths and checkpoint_paths["hubert"] is not None
        else ws.discovered_pretrained.get("hubert")
    )
    sv_path = (
        Path(checkpoint_paths["sv"]).expanduser().resolve()
        if "sv" in checkpoint_paths and checkpoint_paths["sv"] is not None
        else ws.discovered_pretrained.get("sv")
    )
    if hubert_path is None or not hubert_path.is_dir():
        raise FileNotFoundError(
            "CNHuBERT directory not found; pass checkpoint_paths['hubert'] or place "
            "chinese-hubert-base under upstream pretrained_models/."
        )
    if sv_path is None or not sv_path.is_file():
        raise FileNotFoundError(
            "ERes2NetV2 SV checkpoint not found; pass checkpoint_paths['sv'] or place "
            "sv/pretrained_eres2netv2w24s4ep4.ckpt under upstream pretrained_models/."
        )

    sovits_model, hps = load_real_sovits_model(Path(checkpoint_paths["sovits"]), ws.root)
    data_cfg = hps["data"]
    sample_rate = int(data_cfg["sampling_rate"])
    filter_length = int(data_cfg["filter_length"])
    hop_length = int(data_cfg["hop_length"])
    win_length = int(data_cfg["win_length"])

    with _upstream_import_scope(ws.root):
        from ERes2NetV2 import ERes2NetV2
        import kaldi as Kaldi
        from module.mel_processing import spectrogram_torch

        language_tag: str | None = None
        if frontend is not None:
            segments = list(frontend.text_to_segments(ref_text))
            phone_ids_list = [int(pid) for seg in segments for pid in seg.phone_ids]
            if segments and _LANG_RE.match(segments[0].language):
                language_tag = segments[0].language
        else:
            from text import cleaned_text_to_sequence
            from text.cleaner import clean_text

            norm_text = ref_text.strip("\n")
            if norm_text and norm_text[-1] not in _JA_SPLITS:
                norm_text += "。"
            phones, _, _ = clean_text(norm_text, "ja", "v2")
            phone_ids_list = [int(pid) for pid in cleaned_text_to_sequence(phones, "v2")]
            language_tag = "ja"

        if not phone_ids_list:
            raise ValueError("Zero phoneme IDs extracted for ref_text")
        prompt_phone_ids = np.asarray(phone_ids_list, dtype=np.int32)

        # Load ERes2NetV2 directly from explicit sv_path without os.chdir.
        sv_state = torch.load(sv_path, map_location="cpu", weights_only=False)
        sv_model = ERes2NetV2(baseWidth=24, scale=4, expansion=4)
        sv_model.load_state_dict(sv_state)
        sv_model.float().eval()

        hubert_model = HubertModel.from_pretrained(str(hubert_path), local_files_only=True)
        hubert_model.float().eval()

        raw_audio, raw_sr = torchaudio.load(str(ref_audio_path))
        audio = raw_audio.float()
        if audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)
        if int(raw_sr) != sample_rate:
            audio = torchaudio.transforms.Resample(int(raw_sr), sample_rate)(audio)
        maxx = float(audio.abs().max().item())
        if maxx > 1.0:
            audio = audio / min(2.0, maxx)

        with torch.no_grad():
            refer = spectrogram_torch(
                audio, filter_length, sample_rate, hop_length, win_length, center=False
            )
            sv_audio = torchaudio.transforms.Resample(sample_rate, 16000)(audio)
            sv_feat = torch.stack(
                [
                    Kaldi.fbank(wav0.unsqueeze(0), num_mel_bins=80, sample_frequency=16000, dither=0)
                    for wav0 in sv_audio
                ]
            )
            speaker = sv_model.forward3(sv_feat)
            ref_cond = ReferenceConditionWrapper(sovits_model, ref_spec_channels=704).eval()
            ge_t, ge_text_t = ref_cond(refer, speaker)

            wav16k_np, _ = librosa.load(str(ref_audio_path), sr=16000, mono=True)
            zero_pad = np.zeros(int(sample_rate * 0.3), dtype=np.float32)
            wav16k_t = torch.from_numpy(
                np.concatenate([wav16k_np.astype(np.float32, copy=False), zero_pad])
            )
            hubert_feat = hubert_model(wav16k_t.unsqueeze(0))["last_hidden_state"].transpose(1, 2)
            codes_t = sovits_model.extract_latent(hubert_feat)

    prompt_codes = codes_t[0, 0].detach().cpu().numpy().astype(np.int32).reshape(1, -1)
    ge = ge_t.detach().cpu().numpy().astype(np.float32, copy=True)
    ge_text = ge_text_t.detach().cpu().numpy().astype(np.float32, copy=True)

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
    if language_tag is not None:
        descriptor["language"] = language_tag
    return descriptor


def export_real_vits_wrappers(
    checkpoint_paths: Mapping[str, Path],
    work_dir: Path,
    policy: Mapping[str, Any],
    *,
    upstream_commit: str = DEFAULT_UPSTREAM_COMMIT,
    strict_upstream: bool = False,
) -> dict[str, Any]:
    verified_work = ensure_output_outside_git_worktree(work_dir)
    ws = _prepare_upstream(
        verified_work,
        checkpoint_paths,
        commit=upstream_commit,
        strict_upstream=strict_upstream,
    )

    gpt_mod, gpt_cfg = load_real_gpt_decoder(Path(checkpoint_paths["gpt"]), ws.root)
    sovits_mod, hps = load_real_sovits_model(Path(checkpoint_paths["sovits"]), ws.root)

    g_m = gpt_cfg["model"]
    s_m = hps["model"]
    num_layers = int(g_m["n_layer"])
    num_head = int(g_m["head"])
    model_dim = int(g_m["hidden_dim"])
    head_dim = model_dim // num_head
    inter_channels = int(s_m["inter_channels"])
    gin_channels = int(s_m["gin_channels"])
    ge_text_channels = int(sovits_mod.ge_to512.out_features)
    frames_per_code = 2
    hop_samples = math.prod(int(v) for v in s_m["upsample_rates"])
    rf = VocoderWindowPlanner.compute_receptive_field_frames(_build_vocoder_layers(s_m))

    p_buckets = policy.get("buckets", {})
    prefill_buckets = _resolve_bucket_list(p_buckets, "semantic_prefill", [256, 384])
    acoustic_buckets = _resolve_bucket_list(p_buckets, "acoustic", [96, 128])
    kv_capacity = max(1024, max(prefill_buckets))

    # Ensure upstream SinePositionalEmbedding tables cover kv_capacity before wrapping.
    gpt_mod.ar_text_position.extend_pe(torch.zeros(1, kv_capacity, model_dim))
    gpt_mod.ar_audio_position.extend_pe(torch.zeros(1, kv_capacity, model_dim))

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
        t_len = max(16, min(b // 2, 64))
        p_len = max(16, min(b - t_len, 64))
        pack = build_prefill_pack(
            np.ones((1, t_len), dtype=np.int32),
            np.ones((1, p_len), dtype=np.int32),
            bucket=b,
        )
        prefill_wrapper = RealGPTPrefillWrapper(gpt_mod, bucket=b, kv_capacity=kv_capacity)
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
    step_wrapper = RealGPTStepWrapper(gpt_mod, kv_capacity=kv_capacity)
    _trace_and_save(
        step_wrapper,
        (
            torch.ones((1, 1), dtype=torch.int32),
            torch.tensor([16], dtype=torch.int32),
            torch.tensor([32], dtype=torch.int32),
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
        "upstream_source_mode": ws.source_mode,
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
    prior_wrapper = RealVITSPriorWrapper(sovits_mod).eval()
    flow_wrapper = RealVITSFlowWrapper(sovits_mod).eval()

    for b in acoustic_buckets:
        frames_2b = frames_per_code * b
        prior_fn = f"prior_{b}"
        flow_fn = f"flow_{b}"
        aco_functions.extend((prior_fn, flow_fn))

        # Trace with non-trivial valid lengths strictly inside the bucket so no length collapses.
        trace_t = max(16, min(b - 1, (b * 3) // 4))
        trace_p = max(16, min(b - 1, (b * 2) // 3))
        sample_codes = torch.ones((1, 1, b), dtype=torch.int32)
        sample_phones = torch.ones((1, b), dtype=torch.int32)
        sample_ge_text = torch.zeros((1, ge_text_channels, 1), dtype=torch.float32)
        sample_code_len = torch.tensor([trace_t], dtype=torch.int32)
        sample_phone_len = torch.tensor([trace_p], dtype=torch.int32)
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
        sample_mask = torch.zeros((1, 1, frames_2b), dtype=torch.float32)
        sample_mask[:, :, : frames_per_code * trace_t] = 1.0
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

    # 3. Vocoder stage (fixed-window masked HiFi-GAN)
    voc_dir = verified_work / "vocoder"
    voc_dir.mkdir(parents=True, exist_ok=True)
    voc_wrapper = RealMaskedVocoderWrapper(sovits_mod).eval()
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

    return {
        "stages": stages,
        "upstream_source_mode": ws.source_mode,
        "upstream_warnings": list(ws.warnings),
    }


def run_real_pytorch_reference(payload: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    import os

    verified_work = ensure_output_outside_git_worktree(work_dir)
    ckpt_paths = {k: Path(v) for k, v in payload["checkpoint_paths"].items()}
    ws = _prepare_upstream(
        verified_work,
        ckpt_paths,
        commit=str(payload.get("upstream_commit", DEFAULT_UPSTREAM_COMMIT)),
        strict_upstream=bool(payload.get("strict_upstream", False)),
    )

    gpt_mod, gpt_cfg = load_real_gpt_decoder(ckpt_paths["gpt"], ws.root)
    sovits_mod, hps = load_real_sovits_model(ckpt_paths["sovits"], ws.root)

    voice_bin_path = Path(payload["voice_bin_path"])
    voice_tensors = _unpack_voice_prompt_bin(voice_bin_path, payload["voice_tensor_meta"])
    prompt_phones = voice_tensors["prompt_phone_ids"].reshape(1, -1)
    prompt_codes = voice_tensors["prompt_codes"].reshape(1, -1)
    ge_np = voice_tensors["ge"]
    ge_text_np = voice_tensors["ge_text"]

    prefill_bucket = int(payload.get("prefill_bucket", 256))
    kv_capacity = int(payload.get("kv_capacity", 1024))
    decode_steps = int(payload.get("decode_steps", 8))
    aco_b1, aco_b2 = (int(x) for x in payload.get("acoustic_buckets", [96, 128]))
    core_frames = int(payload.get("vocoder_core_frames", 128))
    halo_frames = int(payload.get("vocoder_halo_frames", 16))
    hop_samples = math.prod(int(v) for v in hps["model"]["upsample_rates"])
    inter_channels = int(hps["model"]["inter_channels"])

    # Build combined text phones (prompt + short target slice) fitting comfortably in prefill_bucket.
    target_phones = prompt_phones[:, : min(24, prompt_phones.shape[1])].copy()
    max_text_plus_prompt = prefill_bucket - 8
    text_phones = np.concatenate([prompt_phones, target_phones], axis=1)
    if text_phones.shape[1] + prompt_codes.shape[1] > max_text_plus_prompt:
        keep_prompt_codes = max(16, max_text_plus_prompt - text_phones.shape[1])
        prompt_codes_gpt = prompt_codes[:, :keep_prompt_codes]
    else:
        prompt_codes_gpt = prompt_codes

    text_len = int(text_phones.shape[1])
    prompt_len = int(prompt_codes_gpt.shape[1])
    l0 = text_len + prompt_len
    pack = build_prefill_pack(text_phones, prompt_codes_gpt, bucket=prefill_bucket)

    gpt_mod.ar_text_position.extend_pe(torch.zeros(1, kv_capacity, int(gpt_cfg["model"]["hidden_dim"])))
    gpt_mod.ar_audio_position.extend_pe(torch.zeros(1, kv_capacity, int(gpt_cfg["model"]["hidden_dim"])))
    prefill_w = RealGPTPrefillWrapper(gpt_mod, bucket=prefill_bucket, kv_capacity=kv_capacity).eval()
    step_w = RealGPTStepWrapper(gpt_mod, kv_capacity=kv_capacity).eval()

    with torch.no_grad():
        prefill_logits = prefill_w(
            torch.from_numpy(pack["token_ids"]),
            torch.from_numpy(pack["pos_ids"]),
            torch.from_numpy(pack["is_audio"]),
            torch.from_numpy(pack["attention_bias"]),
            torch.from_numpy(pack["logit_pos"]),
        ).numpy()
        step_w.k_cache.copy_(prefill_w.k_cache)
        step_w.v_cache.copy_(prefill_w.v_cache)

        step_tokens = np.zeros((decode_steps,), dtype=np.int32)
        step_audio_pos = np.zeros((decode_steps,), dtype=np.int32)
        step_cache_pos = np.zeros((decode_steps,), dtype=np.int32)
        step_logits_list: list[np.ndarray] = []

        # Teacher-force valid non-EOS tokens from greedy argmax (clamped below EOS=1024).
        cur_tok = int(np.argmax(prefill_logits[0, :1024]))
        for s in range(decode_steps):
            step_tokens[s] = cur_tok
            step_audio_pos[s] = prompt_len + s
            step_cache_pos[s] = l0 + s
            s_logits = step_w(
                torch.tensor([[cur_tok]], dtype=torch.int32),
                torch.tensor([prompt_len + s], dtype=torch.int32),
                torch.tensor([l0 + s], dtype=torch.int32),
            ).numpy()
            step_logits_list.append(s_logits)
            cur_tok = int(np.argmax(s_logits[0, :1024]))

    step_logits = np.stack(step_logits_list, axis=0)

    # Acoustic two-bucket adversarial padding invariance + reference latent.
    rng = np.random.default_rng(20261125)
    valid_code_len = min(72, aco_b1 - 8, int(prompt_codes.shape[1]))
    valid_phone_len = min(64, aco_b1 - 8, int(prompt_phones.shape[1]))
    valid_codes = prompt_codes[:, :valid_code_len].reshape(1, 1, valid_code_len).astype(np.int32)
    valid_phones = prompt_phones[:, :valid_phone_len].reshape(1, valid_phone_len).astype(np.int32)
    valid_noise = rng.standard_normal((1, inter_channels, 2 * valid_code_len)).astype(np.float32)

    prior_w = RealVITSPriorWrapper(sovits_mod).eval()
    flow_w = RealVITSFlowWrapper(sovits_mod).eval()
    ge_t = torch.from_numpy(ge_np)
    ge_text_t = torch.from_numpy(ge_text_np)

    arrays: dict[str, np.ndarray] = {
        "gpt_token_ids": pack["token_ids"],
        "gpt_pos_ids": pack["pos_ids"],
        "gpt_is_audio": pack["is_audio"],
        "gpt_attention_bias": pack["attention_bias"],
        "gpt_logit_pos": pack["logit_pos"],
        "gpt_prefill_logits": prefill_logits.astype(np.float32),
        "gpt_step_tokens": step_tokens,
        "gpt_step_audio_pos": step_audio_pos,
        "gpt_step_cache_pos": step_cache_pos,
        "gpt_step_logits": step_logits.astype(np.float32),
        "ge": ge_np.astype(np.float32),
        "ge_text": ge_text_np.astype(np.float32),
        "aco_valid_code_len": np.asarray([valid_code_len], dtype=np.int32),
        "aco_valid_phone_len": np.asarray([valid_phone_len], dtype=np.int32),
    }

    for tag, bucket in (("b1", aco_b1), ("b2", aco_b2)):
        codes = np.zeros((1, 1, bucket), dtype=np.int32)
        codes[:, :, :valid_code_len] = valid_codes
        codes[:, :, valid_code_len:] = rng.integers(
            0, 1024, size=(1, 1, bucket - valid_code_len), dtype=np.int32
        )
        phones = np.zeros((1, bucket), dtype=np.int32)
        phones[:, :valid_phone_len] = valid_phones
        phones[:, valid_phone_len:] = rng.integers(
            1, 320, size=(1, bucket - valid_phone_len), dtype=np.int32
        )
        noise = np.zeros((1, inter_channels, 2 * bucket), dtype=np.float32)
        noise[:, :, : 2 * valid_code_len] = valid_noise
        noise[:, :, 2 * valid_code_len :] = (
            rng.standard_normal((1, inter_channels, 2 * (bucket - valid_code_len))) * 10.0
        ).astype(np.float32)

        with torch.no_grad():
            mean_t, log_scale_t, mask_t = prior_w(
                torch.from_numpy(codes),
                torch.from_numpy(phones),
                ge_text_t,
                torch.tensor([valid_code_len], dtype=torch.int32),
                torch.tensor([valid_phone_len], dtype=torch.int32),
            )
            latent_t = flow_w(mean_t, log_scale_t, torch.from_numpy(noise), mask_t, ge_t)

        arrays[f"aco_{tag}_codes"] = codes
        arrays[f"aco_{tag}_phones"] = phones
        arrays[f"aco_{tag}_noise"] = noise
        arrays[f"aco_{tag}_mean"] = mean_t.numpy().astype(np.float32)
        arrays[f"aco_{tag}_log_scale"] = log_scale_t.numpy().astype(np.float32)
        arrays[f"aco_{tag}_mask"] = mask_t.numpy().astype(np.float32)
        arrays[f"aco_{tag}_latent"] = latent_t.numpy().astype(np.float32)

    # Vocoder full-utterance vs sliding-window (multi-chunk: ensure > core_frames latent frames).
    valid_latent = arrays["aco_b1_latent"][:, :, : 2 * valid_code_len]
    if valid_latent.shape[-1] <= core_frames + 16:
        # Tile to exceed core_frames so sliding-window exercises at least one internal seam.
        reps = (core_frames + 32 + valid_latent.shape[-1] - 1) // valid_latent.shape[-1]
        voc_latent = np.tile(valid_latent, (1, 1, reps))[:, :, : core_frames + 32].astype(np.float32)
    else:
        voc_latent = valid_latent.astype(np.float32, copy=True)

    voc_w = RealMaskedVocoderWrapper(sovits_mod).eval()
    with torch.no_grad():
        full_wav = voc_w(
            torch.from_numpy(voc_latent),
            torch.ones((1, 1, voc_latent.shape[-1]), dtype=torch.float32),
            ge_t,
        ).numpy().astype(np.float32)
    windowed_wav = run_sliding_window_vocoder(
        voc_w,
        voc_latent,
        ge_np,
        core_frames=core_frames,
        halo_frames=halo_frames,
        hop_samples=hop_samples,
        adversarial_oob_rng=np.random.default_rng(777),
    ).astype(np.float32)

    arrays["voc_latent"] = voc_latent
    arrays["voc_full_wav"] = full_wav
    arrays["voc_windowed_wav"] = windowed_wav

    ref_npz = verified_work / "real_pytorch_reference.npz"
    np.savez(ref_npz, **arrays)
    return {
        "reference_npz": str(ref_npz),
        "pid": os.getpid(),
        "stage_role": os.environ.get("GSV_STAGE_ROLE", ""),
        "valid_code_len": valid_code_len,
        "valid_phone_len": valid_phone_len,
        "voc_total_frames": int(voc_latent.shape[-1]),
        "hop_samples": hop_samples,
        "sample_rate": int(hps["data"]["sampling_rate"]),
    }

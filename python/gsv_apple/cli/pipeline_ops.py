from __future__ import annotations

import copy
import datetime
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from gsv_apple import __version__
from gsv_apple.cli.policy_ops import (
    apply_policy_overrides,
    load_policy,
    policy_to_memory_policy,
    resolve_policy,
)
from gsv_apple.core.contract import (
    ContractValidationError,
    ensure_output_outside_git_worktree,
    validate_manifest,
    validate_manifest_file,
)
from gsv_apple.core.interfaces import FrontendSegment, StageExportSpec
from gsv_apple.core.metrics import (
    NonFiniteError,
    NumericRuler,
    NumericThresholds,
    QualityGate,
)
from gsv_apple.core.process_runner import StageExecutionError, SubprocessStageRunner
from gsv_apple.plugins.frontend_ja_openjtalk import (
    DICT_DIR_NAME,
    JapaneseOpenJTalkFrontendPlugin,
    discover_default_dict_dir,
    verify_dict_dir,
)


_BUNDLE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}\Z")
_IDENTIFIER_RE = re.compile(r"^[a-z][a-z0-9_]{0,47}\Z")
_LANG_RE = re.compile(r"^[a-z]{2,3}\Z")
_VERSION_VAL_RE = re.compile(r"^[A-Za-z0-9_.+-]+\Z")

DEFAULT_MAX_TOKENS_PER_PHONE: float = 2.5
MIN_SAFE_TARGET_PHONES: int = 16
WARN_SAFE_TARGET_PHONES: int = 48


class VoicePromptTooLongError(ValueError):
    def __init__(
        self,
        *,
        voice_name: str,
        prompt_phones: int,
        prompt_codes: int,
        safe_max_target_phones: int,
        min_safe_target_phones: int = MIN_SAFE_TARGET_PHONES,
    ) -> None:
        ref_total = max(0, int(prompt_phones)) + max(0, int(prompt_codes))
        self.voice_name = voice_name
        self.prompt_phones = int(prompt_phones)
        self.prompt_codes = int(prompt_codes)
        self.ref_total = ref_total
        self.safe_max_target_phones = int(safe_max_target_phones)
        self.min_safe_target_phones = int(min_safe_target_phones)
        super().__init__(
            f"Voice {voice_name!r} reference prompt exceeds safe bucket headroom: "
            f"R={ref_total} ({self.prompt_phones} phones + {self.prompt_codes} codes) yields "
            f"safe_max_target_phones={self.safe_max_target_phones} < {self.min_safe_target_phones}. "
            "Trim the reference audio to 3-10s or increase prefill/acoustic bucket limits."
        )


def compute_safe_max_target_phones(
    *,
    prompt_phone_count: int,
    prompt_code_count: int,
    max_prefill: int,
    kv_capacity: int,
    max_acoustic: int,
    max_new_tokens: int,
    max_tokens_per_phone: float = DEFAULT_MAX_TOKENS_PER_PHONE,
) -> int:
    if max_tokens_per_phone <= 0.0:
        return 0
    ref_total = max(0, int(prompt_phone_count)) + max(0, int(prompt_code_count))
    wall_prefill = int(max_prefill) - ref_total
    wall_kv = math.floor((int(kv_capacity) - ref_total) / (1.0 + max_tokens_per_phone))
    wall_acoustic = math.floor(int(max_acoustic) / max_tokens_per_phone)
    wall_max_new = math.floor(int(max_new_tokens) / max_tokens_per_phone)
    return max(0, min(wall_prefill, wall_kv, wall_acoustic, wall_max_new))


def _prompt_token_counts(prompt_desc: Mapping[str, Any]) -> tuple[int, int]:
    tensors = prompt_desc["tensors"]
    prompt_phones = int(math.prod(int(d) for d in tensors["prompt_phone_ids"]["shape"]))
    prompt_codes = int(math.prod(int(d) for d in tensors["prompt_codes"]["shape"]))
    return prompt_phones, prompt_codes


def evaluate_voice_headroom(
    *,
    prompts: Mapping[str, Mapping[str, Any]],
    max_prefill: int,
    kv_capacity: int,
    max_acoustic: int,
    max_new_tokens: int,
    max_tokens_per_phone: float = DEFAULT_MAX_TOKENS_PER_PHONE,
    min_safe_target_phones: int = MIN_SAFE_TARGET_PHONES,
    warn_safe_target_phones: int = WARN_SAFE_TARGET_PHONES,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    per_voice: dict[str, dict[str, int]] = {}
    warnings: list[dict[str, Any]] = []
    min_safe: int | None = None

    for v_name in sorted(prompts.keys()):
        prompt_phones, prompt_codes = _prompt_token_counts(prompts[v_name])
        ref_total = max(0, prompt_phones) + max(0, prompt_codes)
        safe_phones = compute_safe_max_target_phones(
            prompt_phone_count=prompt_phones,
            prompt_code_count=prompt_codes,
            max_prefill=max_prefill,
            kv_capacity=kv_capacity,
            max_acoustic=max_acoustic,
            max_new_tokens=max_new_tokens,
            max_tokens_per_phone=max_tokens_per_phone,
        )
        if safe_phones < min_safe_target_phones:
            raise VoicePromptTooLongError(
                voice_name=v_name,
                prompt_phones=prompt_phones,
                prompt_codes=prompt_codes,
                safe_max_target_phones=safe_phones,
                min_safe_target_phones=min_safe_target_phones,
            )
        if safe_phones < warn_safe_target_phones:
            warnings.append(
                {
                    "code": "voice_prompt_low_headroom",
                    "voice": v_name,
                    "ref_total": ref_total,
                    "prompt_phones": prompt_phones,
                    "prompt_codes": prompt_codes,
                    "safe_max_target_phones": safe_phones,
                    "recommended_min_target_phones": warn_safe_target_phones,
                    "message": (
                        f"Voice {v_name!r} has low target-phone headroom: "
                        f"safe_max_target_phones={safe_phones} (< {warn_safe_target_phones}, "
                        f"R={ref_total} = {prompt_phones} phones + {prompt_codes} codes). "
                        "Consider trimming the reference audio to 3-10s."
                    ),
                }
            )
        per_voice[v_name] = {
            "ref_total": ref_total,
            "prompt_phones": prompt_phones,
            "prompt_codes": prompt_codes,
            "safe_max_target_phones": safe_phones,
        }
        min_safe = safe_phones if min_safe is None else min(min_safe, safe_phones)

    summary: dict[str, Any] = {
        "min_safe_target_phones": min_safe if min_safe is not None else 0,
        "voices": per_voice,
    }
    return summary, warnings


def evaluate_manifest_voice_headroom(
    manifest: Mapping[str, Any],
    *,
    max_tokens_per_phone: float = DEFAULT_MAX_TOKENS_PER_PHONE,
    min_safe_target_phones: int = MIN_SAFE_TARGET_PHONES,
    warn_safe_target_phones: int = WARN_SAFE_TARGET_PHONES,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pipeline = manifest["pipeline"]
    sem_cfg = pipeline["semantic"]
    sem_art = manifest["artifacts"][sem_cfg["artifact"]]
    max_prefill = max(int(b) for b in sem_cfg["prefill_buckets"])
    kv_capacity = int(sem_art.get("state", {}).get("kv_capacity", max(1024, max_prefill)))
    max_new_tokens = int(sem_cfg["max_new_tokens"])
    if "acoustic" in pipeline:
        max_acoustic = max(int(b) for b in pipeline["acoustic"]["buckets"])
    else:
        max_acoustic = max_new_tokens
    return evaluate_voice_headroom(
        prompts=manifest["voices"]["prompts"],
        max_prefill=max_prefill,
        kv_capacity=kv_capacity,
        max_acoustic=max_acoustic,
        max_new_tokens=max_new_tokens,
        max_tokens_per_phone=max_tokens_per_phone,
        min_safe_target_phones=min_safe_target_phones,
        warn_safe_target_phones=warn_safe_target_phones,
    )


def default_output_root() -> Path:
    raw = os.environ.get("GSV_OUTPUT_ROOT") or os.environ.get("GSV_CACHE_DIR")
    if raw:
        return Path(raw).expanduser()
    return Path.home() / "Library" / "Application Support" / "gsv-apple"


def _utc_now_rfc3339() -> str:
    return (
        datetime.datetime.now(datetime.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_directory_digest_and_size(root: Path) -> tuple[str, int]:
    entries: list[tuple[str, str]] = []
    total_bytes = 0
    for item in root.rglob("*"):
        if not item.is_file() or item.name == ".DS_Store":
            continue
        rel = item.relative_to(root).as_posix()
        entries.append((rel, _sha256_file(item)))
        total_bytes += item.stat().st_size
    entries.sort(key=lambda pair: pair[0])
    listing = "\n".join(f"{rel}\t{digest}" for rel, digest in entries).encode("utf-8")
    return hashlib.sha256(listing).hexdigest(), total_bytes


def _directory_total_bytes(root: Path) -> int:
    total = 0
    for item in root.rglob("*"):
        if item.is_file() and item.name != ".DS_Store":
            total += item.stat().st_size
    return total


def _make_sibling_staging_dir(dst: Path) -> Path:
    parent = ensure_output_outside_git_worktree(dst.parent)
    parent.mkdir(parents=True, exist_ok=True)
    staging = ensure_output_outside_git_worktree(
        parent / f".{dst.name}.staging_{uuid.uuid4().hex}"
    )
    staging.mkdir(parents=True, exist_ok=False)
    return staging


def _commit_staged_dir(staging: Path, dst: Path) -> None:
    if not dst.exists():
        staging.rename(dst)
        return
    backup = ensure_output_outside_git_worktree(
        dst.parent / f".{dst.name}.backup_{uuid.uuid4().hex}"
    )
    dst.rename(backup)
    try:
        staging.rename(dst)
    except Exception:
        if not dst.exists() and backup.exists():
            backup.rename(dst)
        raise
    else:
        shutil.rmtree(backup, ignore_errors=True)


def _package_version_safe(pkg_name: str) -> str | None:
    try:
        ver = importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return None
    return ver if _VERSION_VAL_RE.match(ver) else None


def _build_checkpoint_map(
    gpt_path: Path,
    sovits_path: Path,
    *,
    upstream_dir: Path | None = None,
    hubert_path: Path | None = None,
    sv_path: Path | None = None,
) -> dict[str, str]:
    gpt = Path(gpt_path).expanduser().resolve()
    sovits = Path(sovits_path).expanduser().resolve()
    if not gpt.is_file():
        raise FileNotFoundError(f"GPT checkpoint not found: {gpt}")
    if not sovits.is_file():
        raise FileNotFoundError(f"SoVITS checkpoint not found: {sovits}")

    ckpts: dict[str, str] = {"gpt": str(gpt), "sovits": str(sovits)}
    if upstream_dir is not None:
        up = Path(upstream_dir).expanduser().resolve()
        if not up.is_dir():
            raise FileNotFoundError(f"Upstream directory not found: {up}")
        ckpts["upstream_dir"] = str(up)
    if hubert_path is not None:
        hb = Path(hubert_path).expanduser().resolve()
        if not hb.is_dir():
            raise FileNotFoundError(f"CNHuBERT directory not found: {hb}")
        ckpts["hubert"] = str(hb)
    if sv_path is not None:
        sv = Path(sv_path).expanduser().resolve()
        if not sv.is_file():
            raise FileNotFoundError(f"ERes2NetV2 SV checkpoint not found: {sv}")
        ckpts["sv"] = str(sv)
    return ckpts


def parse_voice_specs(
    *,
    ref_audio: Path | None = None,
    ref_text: str | None = None,
    voice_name: str = "default",
    ref_lang: str = "ja",
    voice_args: Sequence[str] = (),
    voices_json: Path | None = None,
    default_voice: str | None = None,
    allow_empty: bool = False,
) -> tuple[list[dict[str, str]], str | None]:
    specs: list[dict[str, str]] = []
    seen_names: set[str] = set()
    json_default_voice: str | None = None

    def _add(name: str, audio_raw: str | Path, text: str, lang: str) -> None:
        clean_name = name.strip()
        if not _IDENTIFIER_RE.match(clean_name):
            raise ValueError(
                f"Invalid voice name {clean_name!r}: must match ^[a-z][a-z0-9_]{{0,47}}$"
            )
        if clean_name in seen_names:
            raise ValueError(f"Duplicate voice name: {clean_name!r}")
        audio_path = Path(audio_raw).expanduser().resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(f"Reference audio for voice {clean_name!r} not found: {audio_path}")
        clean_text = text.strip()
        if not clean_text:
            raise ValueError(f"Reference text for voice {clean_name!r} must be non-empty")
        clean_lang = lang.strip().lower()
        if not _LANG_RE.match(clean_lang):
            raise ValueError(f"Invalid language tag {lang!r} for voice {clean_name!r}")
        seen_names.add(clean_name)
        specs.append(
            {
                "name": clean_name,
                "ref_audio": str(audio_path),
                "ref_text": clean_text,
                "language": clean_lang,
            }
        )

    if ref_audio is not None or ref_text is not None:
        if ref_audio is None or ref_text is None:
            raise ValueError("Both --ref-audio and --ref-text must be provided together")
        _add(voice_name, ref_audio, ref_text, ref_lang)

    for raw in voice_args:
        if "=" not in raw:
            raise ValueError(
                f"Invalid --voice spec {raw!r}: expected 'name=audio_path::ref_text[::lang]'"
            )
        v_name, rhs = raw.split("=", 1)
        parts = rhs.split("::")
        if len(parts) not in (2, 3):
            raise ValueError(
                f"Invalid --voice spec {raw!r}: expected 'name=audio_path::ref_text[::lang]'"
            )
        v_audio = parts[0].strip()
        v_text = parts[1].strip()
        v_lang = parts[2].strip() if len(parts) == 3 and parts[2].strip() else "ja"
        _add(v_name, v_audio, v_text, v_lang)

    if voices_json is not None:
        vj_path = Path(voices_json).expanduser().resolve()
        if not vj_path.is_file():
            raise FileNotFoundError(f"Voices JSON file not found: {vj_path}")
        raw_doc = json.loads(vj_path.read_text(encoding="utf-8"))
        entries: list[dict[str, Any]] = []
        if isinstance(raw_doc, list):
            entries = list(raw_doc)
        elif isinstance(raw_doc, dict):
            if "voices" in raw_doc and isinstance(raw_doc["voices"], list):
                entries = list(raw_doc["voices"])
                if isinstance(raw_doc.get("default_voice"), str):
                    json_default_voice = raw_doc["default_voice"]
            else:
                for k, v in raw_doc.items():
                    if not isinstance(v, Mapping):
                        raise ValueError(f"Invalid voice entry {k!r} in {vj_path}")
                    item = dict(v)
                    item.setdefault("name", k)
                    entries.append(item)
        else:
            raise ValueError(f"Voices JSON {vj_path} must be a list or object")

        for item in entries:
            if not isinstance(item, Mapping):
                raise ValueError(f"Invalid voice entry in {vj_path}: expected object")
            v_name = str(item.get("name", ""))
            v_audio_raw = item.get("ref_audio") or item.get("audio")
            v_text = str(item.get("ref_text") or item.get("text") or "")
            v_lang = str(item.get("language") or item.get("lang") or "ja")
            if not v_audio_raw:
                raise ValueError(f"Voice entry {v_name!r} in {vj_path} missing 'ref_audio'")
            audio_candidate = Path(str(v_audio_raw)).expanduser()
            if not audio_candidate.is_absolute():
                rel_to_json = (vj_path.parent / audio_candidate).resolve()
                if rel_to_json.is_file():
                    audio_candidate = rel_to_json
            _add(v_name, audio_candidate, v_text, v_lang)

    if not specs:
        if allow_empty:
            return [], None
        raise ValueError(
            "At least one voice must be provided via --ref-audio/--ref-text, --voice, or --voices-json"
        )

    resolved_default = default_voice or json_default_voice
    if resolved_default is None:
        resolved_default = "default" if "default" in seen_names else specs[0]["name"]
    elif resolved_default not in seen_names:
        raise ValueError(
            f"--default-voice {resolved_default!r} not found in voices {sorted(seen_names)}"
        )

    return specs, resolved_default


def _resolve_dict_and_user_dict(
    *,
    dict_dir: Path | None,
    no_dict: bool,
    require_dict: bool,
    user_dict: Path | None,
) -> tuple[Path | None, Path | None]:
    resolved_user_dict: Path | None = None
    if user_dict is not None:
        ud = Path(user_dict).expanduser().resolve()
        if not ud.is_file():
            raise FileNotFoundError(f"User dictionary file not found: {ud}")
        resolved_user_dict = ud

    if no_dict:
        if require_dict:
            raise ValueError("Cannot combine --no-dict with --require-dict")
        return None, resolved_user_dict

    if dict_dir is not None:
        candidate = Path(dict_dir).expanduser().resolve()
        if (candidate / DICT_DIR_NAME).is_dir() and not (candidate / "sys.dic").is_file():
            candidate = candidate / DICT_DIR_NAME
        ok, errs = verify_dict_dir(candidate)
        if not ok:
            raise ValueError(f"Invalid OpenJTalk dictionary at {candidate}: {'; '.join(errs)}")
        return candidate, resolved_user_dict

    discovered = discover_default_dict_dir()
    if discovered is not None:
        ok, errs = verify_dict_dir(discovered)
        if ok:
            return discovered, resolved_user_dict
        if require_dict:
            raise ValueError(
                f"Default OpenJTalk dictionary at {discovered} failed verification: {'; '.join(errs)}"
            )
        return None, resolved_user_dict

    if require_dict:
        raise FileNotFoundError(
            "OpenJTalk dictionary not found; pass --dict-dir or run tools/build_openjtalk.sh --fetch-dict"
        )
    return None, resolved_user_dict


def _bundle_frontend_assets(
    bundle_dir: Path,
    *,
    dict_dir: Path | None,
    user_dict: Path | None,
) -> list[dict[str, Any]]:
    fe_root = bundle_dir / "frontend"
    assets: list[dict[str, Any]] = []

    if dict_dir is not None:
        dst_dic = fe_root / DICT_DIR_NAME
        if dst_dic.exists():
            shutil.rmtree(dst_dic)
        dst_dic.mkdir(parents=True, exist_ok=True)
        for src in sorted(dict_dir.rglob("*")):
            if not src.is_file() or src.name == ".DS_Store":
                continue
            rel_in_dic = src.relative_to(dict_dir)
            dst_file = dst_dic / rel_in_dic
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst_file)

    if user_dict is not None:
        fe_root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(user_dict, fe_root / "user.dict")

    if fe_root.is_dir():
        for item in sorted(fe_root.rglob("*")):
            if not item.is_file() or item.name == ".DS_Store":
                continue
            rel = item.relative_to(bundle_dir).as_posix()
            assets.append(
                {
                    "path": rel,
                    "sha256": _sha256_file(item),
                    "bytes": item.stat().st_size,
                }
            )
    assets.sort(key=lambda entry: entry["path"])
    return assets


class _VocabClampedFrontend:
    """Clamps phoneme IDs into a synthetic tiny model's smaller embedding table."""

    def __init__(self, inner: JapaneseOpenJTalkFrontendPlugin, vocab_size: int) -> None:
        self._inner = inner
        self._vocab_size = max(2, int(vocab_size))

    @property
    def frontend_id(self) -> str:
        return self._inner.frontend_id

    @property
    def symbol_set(self) -> str:
        return self._inner.symbol_set

    def text_to_segments(
        self,
        text: str,
        language: str | None = None,
    ) -> tuple[FrontendSegment, ...]:
        try:
            segs = self._inner.text_to_segments(text, language=language)
        except RuntimeError:
            # Deterministic fallback for synthetic checkpoints when pyopenjtalk is absent.
            ids = tuple(1 + (ord(ch) % (self._vocab_size - 1)) for ch in text if ch.strip()) or (1, 2, 3, 4)
            return (FrontendSegment(text=text, phone_ids=ids, language=(language or "ja")),)

        clamped: list[FrontendSegment] = []
        for seg in segs:
            new_ids = tuple(
                pid if 0 <= pid < self._vocab_size else (1 + (pid % (self._vocab_size - 1)))
                for pid in seg.phone_ids
            )
            clamped.append(
                FrontendSegment(text=seg.text, phone_ids=new_ids, language=seg.language)
            )
        return tuple(clamped)

    def verify_assets(self, assets_dir: Path | None = None) -> bool:
        return self._inner.verify_assets(assets_dir)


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


# ---------------------------------------------------------------------------
# Isolated `role="pytorch"` subprocess workers (NEVER called in main CLI proc)
# ---------------------------------------------------------------------------

def _worker_inspect_checkpoints(payload: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    del work_dir
    import torch

    from gsv_apple.plugins.family_vits import VITSFamilyPlugin
    from gsv_apple.plugins.family_vits.upstream import (
        discover_pretrained_assets,
        probe_upstream_layout,
    )

    ckpt_paths = {k: Path(v) for k, v in payload["checkpoint_paths"].items()}
    strict_upstream = bool(payload.get("strict_upstream", False))
    family = VITSFamilyPlugin(use_subprocess=False, strict_upstream=strict_upstream)
    insp = family.inspect_checkpoints(ckpt_paths)

    pretrained_info: dict[str, Any] = {
        "upstream_dir_provided": "upstream_dir" in ckpt_paths,
        "hubert_found": "hubert" in ckpt_paths,
        "sv_found": "sv" in ckpt_paths,
        "upstream_missing_files": [],
    }
    if "upstream_dir" in ckpt_paths:
        up = ckpt_paths["upstream_dir"]
        pretrained_info["upstream_missing_files"] = probe_upstream_layout(up)
        discovered = discover_pretrained_assets(up)
        if "hubert" in discovered:
            pretrained_info["hubert_found"] = True
        if "sv" in discovered:
            pretrained_info["sv_found"] = True

    return {
        "inspection": {
            "family_id": insp.family_id,
            "variant": insp.variant,
            "sample_rate": insp.sample_rate,
            "hop_samples": insp.hop_samples,
            "receptive_field_frames": insp.receptive_field_frames,
            "source_sha256": dict(insp.source_sha256),
            "model_config": dict(insp.model_config),
        },
        "upstream_commit": family.upstream_commit,
        "pretrained_assets": pretrained_info,
        "torch_version": str(torch.__version__),
        "pytorch_pid": os.getpid(),
    }


def _generate_synthetic_pytorch_reference(
    *,
    ckpt_paths: Mapping[str, Path],
    voice_bin_path: Path,
    voice_tensor_meta: Mapping[str, Mapping[str, Any]],
    prefill_bucket: int,
    kv_capacity: int,
    decode_steps: int,
    acoustic_buckets: Sequence[int],
    core_frames: int,
    halo_frames: int,
    hop_samples: int,
    model_config: Mapping[str, Any],
    work_dir: Path,
) -> dict[str, Any]:
    import torch

    from gsv_apple.plugins.family_vits.tiny_model import load_tiny_vits_models
    from gsv_apple.plugins.family_vits.wrappers import (
        GPTPrefillWrapper,
        GPTStepWrapper,
        MaskedVocoderWrapper,
        VITSFlowWrapper,
        VITSPriorWrapper,
        build_prefill_pack,
        run_sliding_window_vocoder,
    )

    models = load_tiny_vits_models(ckpt_paths)
    gpt = models.gpt.eval()
    sovits = models.sovits.eval()
    if hasattr(sovits.dec, "remove_weight_norm"):
        sovits.dec.remove_weight_norm()

    gpt_cfg = model_config["gpt"]
    inter_ch = int(model_config["inter_channels"])
    codebook_size = int(model_config["codebook_size"])
    phone_vocab = int(gpt_cfg["phoneme_vocab_size"])
    eos_tok = int(gpt_cfg["eos_token"])

    voice_tensors = _unpack_voice_prompt_bin(voice_bin_path, voice_tensor_meta)
    prompt_phones = voice_tensors["prompt_phone_ids"].reshape(1, -1).astype(np.int32)
    prompt_codes = voice_tensors["prompt_codes"].reshape(1, -1).astype(np.int32)
    ge_np = voice_tensors["ge"].astype(np.float32)
    ge_text_np = voice_tensors["ge_text"].astype(np.float32)

    rng = np.random.default_rng(20261128)
    max_text_plus_prompt = max(4, prefill_bucket - 4)
    target_len = max(2, min(8, max_text_plus_prompt // 3))
    target_phones = rng.integers(1, phone_vocab, size=(1, target_len), dtype=np.int32)
    keep_prompt_phones = max(2, min(prompt_phones.shape[1], max_text_plus_prompt - target_len - 2))
    text_phones = np.concatenate([prompt_phones[:, :keep_prompt_phones], target_phones], axis=1)
    keep_prompt_codes = max(2, min(prompt_codes.shape[1], max_text_plus_prompt - text_phones.shape[1]))
    prompt_codes_gpt = prompt_codes[:, :keep_prompt_codes]

    l0 = int(text_phones.shape[1] + prompt_codes_gpt.shape[1])
    prompt_len = int(prompt_codes_gpt.shape[1])
    pack = build_prefill_pack(text_phones, prompt_codes_gpt, bucket=prefill_bucket)

    prefill_w = GPTPrefillWrapper(gpt, bucket=prefill_bucket, kv_capacity=kv_capacity).eval()
    step_w = GPTStepWrapper(gpt, kv_capacity=kv_capacity).eval()
    effective_steps = max(1, min(int(decode_steps), max(1, kv_capacity - l0)))

    with torch.no_grad():
        prefill_w.k_cache.zero_()
        prefill_w.v_cache.zero_()
        prefill_logits = prefill_w(
            torch.from_numpy(pack["token_ids"]),
            torch.from_numpy(pack["pos_ids"]),
            torch.from_numpy(pack["is_audio"]),
            torch.from_numpy(pack["attention_bias"]),
            torch.from_numpy(pack["logit_pos"]),
        ).numpy().astype(np.float32)
        step_w.k_cache.copy_(prefill_w.k_cache)
        step_w.v_cache.copy_(prefill_w.v_cache)

        step_tokens = np.zeros((effective_steps,), dtype=np.int32)
        step_audio_pos = np.zeros((effective_steps,), dtype=np.int32)
        step_cache_pos = np.zeros((effective_steps,), dtype=np.int32)
        step_logits_list: list[np.ndarray] = []

        cur_tok = int(np.argmax(prefill_logits[0, :eos_tok]))
        for s in range(effective_steps):
            step_tokens[s] = cur_tok
            step_audio_pos[s] = prompt_len + s
            step_cache_pos[s] = l0 + s
            s_logits = step_w(
                torch.tensor([[cur_tok]], dtype=torch.int32),
                torch.tensor([prompt_len + s], dtype=torch.int32),
                torch.tensor([l0 + s], dtype=torch.int32),
            ).numpy().astype(np.float32)
            step_logits_list.append(s_logits)
            cur_tok = int(np.argmax(s_logits[0, :eos_tok]))

    step_logits = np.stack(step_logits_list, axis=0)

    aco_b1 = int(acoustic_buckets[0])
    aco_b2 = int(acoustic_buckets[1]) if len(acoustic_buckets) >= 2 else aco_b1
    valid_code_len = max(4, min(aco_b1 - 2, max(4, aco_b1 // 2)))
    valid_phone_len = max(4, min(aco_b1 - 2, max(4, aco_b1 // 2)))
    valid_codes = rng.integers(0, codebook_size, size=(1, 1, valid_code_len), dtype=np.int32)
    valid_phones = rng.integers(1, phone_vocab, size=(1, valid_phone_len), dtype=np.int32)
    valid_noise = rng.standard_normal((1, inter_ch, 2 * valid_code_len)).astype(np.float32)

    prior_w = VITSPriorWrapper(sovits).eval()
    flow_w = VITSFlowWrapper(sovits).eval()
    ge_t = torch.from_numpy(ge_np)
    ge_text_t = torch.from_numpy(ge_text_np)

    arrays: dict[str, np.ndarray] = {
        "gpt_token_ids": pack["token_ids"],
        "gpt_pos_ids": pack["pos_ids"],
        "gpt_is_audio": pack["is_audio"],
        "gpt_attention_bias": pack["attention_bias"],
        "gpt_logit_pos": pack["logit_pos"],
        "gpt_prefill_logits": prefill_logits,
        "gpt_step_tokens": step_tokens,
        "gpt_step_audio_pos": step_audio_pos,
        "gpt_step_cache_pos": step_cache_pos,
        "gpt_step_logits": step_logits,
        "ge": ge_np,
        "ge_text": ge_text_np,
        "aco_valid_code_len": np.asarray([valid_code_len], dtype=np.int32),
        "aco_valid_phone_len": np.asarray([valid_phone_len], dtype=np.int32),
        "aco_buckets": np.asarray([aco_b1, aco_b2], dtype=np.int32),
        "prefill_bucket": np.asarray([prefill_bucket], dtype=np.int32),
    }

    for tag, bucket in (("b1", aco_b1), ("b2", aco_b2)):
        codes = np.zeros((1, 1, bucket), dtype=np.int32)
        codes[:, :, :valid_code_len] = valid_codes
        codes[:, :, valid_code_len:] = rng.integers(
            0, codebook_size, size=(1, 1, bucket - valid_code_len), dtype=np.int32
        )
        phones = np.zeros((1, bucket), dtype=np.int32)
        phones[:, :valid_phone_len] = valid_phones
        phones[:, valid_phone_len:] = rng.integers(
            1, phone_vocab, size=(1, bucket - valid_phone_len), dtype=np.int32
        )
        noise = np.zeros((1, inter_ch, 2 * bucket), dtype=np.float32)
        noise[:, :, : 2 * valid_code_len] = valid_noise
        noise[:, :, 2 * valid_code_len :] = (
            rng.standard_normal((1, inter_ch, 2 * (bucket - valid_code_len))) * 7.0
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

    # Ensure vocoder latent exceeds core_frames to exercise sliding-window seam parity.
    total_voc_frames = max(core_frames + 16, 2 * valid_code_len)
    voc_latent = (rng.standard_normal((1, inter_ch, total_voc_frames)) * 2.0).astype(np.float32)
    voc_w = MaskedVocoderWrapper(sovits).eval()
    with torch.no_grad():
        full_wav = voc_w(
            torch.from_numpy(voc_latent),
            torch.ones((1, 1, total_voc_frames), dtype=torch.float32),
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

    ref_dir = ensure_output_outside_git_worktree(work_dir)
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_npz = ref_dir / "pytorch_reference.npz"
    np.savez(ref_npz, **arrays)
    return {
        "reference_npz": str(ref_npz),
        "pid": os.getpid(),
        "valid_code_len": valid_code_len,
        "valid_phone_len": valid_phone_len,
        "voc_total_frames": total_voc_frames,
        "hop_samples": hop_samples,
        "sample_rate": int(model_config["sample_rate"]),
        "prefill_bucket": prefill_bucket,
        "acoustic_buckets": [aco_b1, aco_b2],
    }


def _worker_export_prepare(payload: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    import torch

    from gsv_apple.plugins.family_vits import VITSFamilyPlugin, run_real_pytorch_reference

    verified_work = ensure_output_outside_git_worktree(work_dir)
    ckpt_paths = {k: Path(v) for k, v in payload["checkpoint_paths"].items()}
    bundle_dir = ensure_output_outside_git_worktree(Path(payload["bundle_dir"]))
    strict_upstream = bool(payload.get("strict_upstream", False))
    policy_raw = dict(payload["policy"])
    corpus_path = Path(payload["corpus_path"]) if payload.get("corpus_path") else None
    dict_dir = Path(payload["dict_dir"]) if payload.get("dict_dir") else None
    user_dict = Path(payload["user_dict"]) if payload.get("user_dict") else None
    skip_verify = bool(payload.get("skip_verify", False))
    voice_specs: list[dict[str, str]] = list(payload["voice_specs"])
    default_voice = str(payload["default_voice"])

    family = VITSFamilyPlugin(use_subprocess=False, strict_upstream=strict_upstream)
    insp = family.inspect_checkpoints(ckpt_paths)
    model_config = dict(insp.model_config)
    synthetic = bool(model_config.get("synthetic", False))

    fe_prompt = JapaneseOpenJTalkFrontendPlugin(
        dict_dir=dict_dir,
        user_dict=user_dict,
        mode="prompt",
    )
    fe_corpus = JapaneseOpenJTalkFrontendPlugin(
        dict_dir=dict_dir,
        user_dict=user_dict,
        mode="target_cut0",
    )

    plan = resolve_policy(
        policy_raw,
        receptive_field_frames=insp.receptive_field_frames,
        family_id=insp.family_id,
        model_config=model_config,
        corpus_path=corpus_path,
        frontend=fe_corpus,
    )
    effective_policy = dict(plan["effective_policy"])

    wrappers_dir = verified_work / "wrappers"
    stage_specs = family.build_export_wrappers(ckpt_paths, wrappers_dir, effective_policy)

    voices_dir = bundle_dir / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    voice_frontend: Any = (
        _VocabClampedFrontend(fe_prompt, int(model_config["gpt"]["phoneme_vocab_size"]))
        if synthetic
        else fe_prompt
    )
    voice_prompts: dict[str, dict[str, Any]] = {}
    for v in voice_specs:
        v_name = v["name"]
        out_bin = voices_dir / f"{v_name}.bin"
        prompt_desc = dict(
            family.extract_voice_prompt(
                checkpoint_paths=ckpt_paths,
                ref_audio_path=Path(v["ref_audio"]),
                ref_text=v["ref_text"],
                frontend=voice_frontend,
                output_bin_path=out_bin,
            )
        )
        prompt_desc["language"] = v["language"]
        voice_prompts[v_name] = prompt_desc

    reference_info: dict[str, Any] | None = None
    if not skip_verify:
        sem_spec = next(s for s in stage_specs if s.stage_name == "semantic")
        voc_spec = next(s for s in stage_specs if s.stage_name == "vocoder")
        prefill_bucket = int(effective_policy["buckets"]["semantic_prefill"][0])
        aco_list = [int(b) for b in effective_policy["buckets"]["acoustic"]]
        aco_pair = [aco_list[0], aco_list[1] if len(aco_list) >= 2 else aco_list[0]]
        kv_capacity = int(sem_spec.metadata["state"]["kv_capacity"])
        core_frames = int(voc_spec.metadata["window"]["core"])
        halo_frames = int(voc_spec.metadata["window"]["halo"])
        default_prompt = voice_prompts[default_voice]
        default_bin_path = bundle_dir / str(default_prompt["path"])

        if synthetic:
            reference_info = _generate_synthetic_pytorch_reference(
                ckpt_paths=ckpt_paths,
                voice_bin_path=default_bin_path,
                voice_tensor_meta=default_prompt["tensors"],
                prefill_bucket=prefill_bucket,
                kv_capacity=kv_capacity,
                decode_steps=4,
                acoustic_buckets=aco_pair,
                core_frames=core_frames,
                halo_frames=halo_frames,
                hop_samples=insp.hop_samples,
                model_config=model_config,
                work_dir=verified_work / "reference",
            )
        else:
            ref_res = run_real_pytorch_reference(
                {
                    "checkpoint_paths": {k: str(v) for k, v in ckpt_paths.items()},
                    "voice_bin_path": str(default_bin_path),
                    "voice_tensor_meta": default_prompt["tensors"],
                    "prefill_bucket": prefill_bucket,
                    "kv_capacity": kv_capacity,
                    "decode_steps": 8,
                    "acoustic_buckets": aco_pair,
                    "vocoder_core_frames": core_frames,
                    "vocoder_halo_frames": halo_frames,
                    "upstream_commit": family.upstream_commit,
                    "strict_upstream": strict_upstream,
                },
                verified_work / "reference",
            )
            ref_res["prefill_bucket"] = prefill_bucket
            ref_res["acoustic_buckets"] = aco_pair
            reference_info = ref_res

    return {
        "inspection": {
            "family_id": insp.family_id,
            "variant": insp.variant,
            "sample_rate": insp.sample_rate,
            "hop_samples": insp.hop_samples,
            "receptive_field_frames": insp.receptive_field_frames,
            "source_sha256": dict(insp.source_sha256),
            "model_config": model_config,
        },
        "plan": plan,
        "upstream_commit": family.upstream_commit,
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
        "voice_prompts": voice_prompts,
        "reference": reference_info,
        "torch_version": str(torch.__version__),
        "pytorch_pid": os.getpid(),
    }


def _worker_extract_voices(payload: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    del work_dir
    from gsv_apple.plugins.family_vits import VITSFamilyPlugin

    ckpt_paths = {k: Path(v) for k, v in payload["checkpoint_paths"].items()}
    dest_dir = ensure_output_outside_git_worktree(Path(payload["dest_dir"]))
    strict_upstream = bool(payload.get("strict_upstream", False))
    dict_dir = Path(payload["dict_dir"]) if payload.get("dict_dir") else None
    user_dict = Path(payload["user_dict"]) if payload.get("user_dict") else None
    voice_specs: list[dict[str, str]] = list(payload["voice_specs"])

    family = VITSFamilyPlugin(use_subprocess=False, strict_upstream=strict_upstream)
    insp = family.inspect_checkpoints(ckpt_paths)
    model_config = dict(insp.model_config)
    synthetic = bool(model_config.get("synthetic", False))

    fe_prompt = JapaneseOpenJTalkFrontendPlugin(
        dict_dir=dict_dir,
        user_dict=user_dict,
        mode="prompt",
    )
    voice_frontend: Any = (
        _VocabClampedFrontend(fe_prompt, int(model_config["gpt"]["phoneme_vocab_size"]))
        if synthetic
        else fe_prompt
    )

    voices_dir = dest_dir / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    voice_prompts: dict[str, dict[str, Any]] = {}
    for v in voice_specs:
        v_name = v["name"]
        out_bin = voices_dir / f"{v_name}.bin"
        prompt_desc = dict(
            family.extract_voice_prompt(
                checkpoint_paths=ckpt_paths,
                ref_audio_path=Path(v["ref_audio"]),
                ref_text=v["ref_text"],
                frontend=voice_frontend,
                output_bin_path=out_bin,
            )
        )
        prompt_desc["language"] = v["language"]
        voice_prompts[v_name] = prompt_desc

    return {
        "voice_prompts": voice_prompts,
        "source_sha256": dict(insp.source_sha256),
        "pytorch_pid": os.getpid(),
    }


def _worker_generate_reference(payload: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    from gsv_apple.plugins.family_vits import VITSFamilyPlugin, run_real_pytorch_reference

    verified_work = ensure_output_outside_git_worktree(work_dir)
    ckpt_paths = {k: Path(v) for k, v in payload["checkpoint_paths"].items()}
    strict_upstream = bool(payload.get("strict_upstream", False))
    manifest = payload["manifest"]
    bundle_dir = Path(payload["bundle_dir"])

    family = VITSFamilyPlugin(use_subprocess=False, strict_upstream=strict_upstream)
    insp = family.inspect_checkpoints(ckpt_paths)
    model_config = dict(insp.model_config)
    synthetic = bool(model_config.get("synthetic", False))

    pipe = manifest["pipeline"]
    prefill_bucket = int(pipe["semantic"]["prefill_buckets"][0])
    sem_art = manifest["artifacts"][pipe["semantic"]["artifact"]]
    kv_capacity = int(
        sem_art.get("state", {}).get("kv_capacity", max(1024, prefill_bucket))
    )
    aco_list = [int(b) for b in pipe["acoustic"]["buckets"]]
    aco_pair = [aco_list[0], aco_list[1] if len(aco_list) >= 2 else aco_list[0]]
    voc_win = pipe["vocoder"]["window"]
    core_frames = int(voc_win["core"])
    halo_frames = int(voc_win["halo"])

    default_voice = str(manifest["voices"]["default_voice"])
    default_prompt = manifest["voices"]["prompts"][default_voice]
    default_bin_path = bundle_dir / str(default_prompt["path"])

    if synthetic:
        ref_res = _generate_synthetic_pytorch_reference(
            ckpt_paths=ckpt_paths,
            voice_bin_path=default_bin_path,
            voice_tensor_meta=default_prompt["tensors"],
            prefill_bucket=prefill_bucket,
            kv_capacity=kv_capacity,
            decode_steps=4,
            acoustic_buckets=aco_pair,
            core_frames=core_frames,
            halo_frames=halo_frames,
            hop_samples=insp.hop_samples,
            model_config=model_config,
            work_dir=verified_work / "reference",
        )
    else:
        ref_res = run_real_pytorch_reference(
            {
                "checkpoint_paths": {k: str(v) for k, v in ckpt_paths.items()},
                "voice_bin_path": str(default_bin_path),
                "voice_tensor_meta": default_prompt["tensors"],
                "prefill_bucket": prefill_bucket,
                "kv_capacity": kv_capacity,
                "decode_steps": 8,
                "acoustic_buckets": aco_pair,
                "vocoder_core_frames": core_frames,
                "vocoder_halo_frames": halo_frames,
                "upstream_commit": family.upstream_commit,
                "strict_upstream": strict_upstream,
            },
            verified_work / "reference",
        )
        ref_res["prefill_bucket"] = prefill_bucket
        ref_res["acoustic_buckets"] = aco_pair

    return {
        "reference": ref_res,
        "synthetic": synthetic,
        "pytorch_pid": os.getpid(),
    }


# ---------------------------------------------------------------------------
# Dual-process Core ML numeric verification (runs Core ML in apple_runtime)
# ---------------------------------------------------------------------------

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
        win_lat = (oob_rng.standard_normal((1, channels, w_frames)) * 8.0).astype(np.float32)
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


def _worker_compile_coreml_stages(payload: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    from gsv_apple.plugins.backend_coreml import CoreMLBackendPlugin

    verified_work = ensure_output_outside_git_worktree(work_dir)
    models_dir = ensure_output_outside_git_worktree(Path(payload["models_dir"]))
    timeout_s = float(payload.get("timeout_s", 900.0))
    backend = CoreMLBackendPlugin(timeout_s=timeout_s)

    compiled_artifacts: dict[str, dict[str, Any]] = {}
    mil_reports: dict[str, dict[str, Any]] = {}
    stage_timings_ms: dict[str, float] = {}

    for raw_spec in payload["stage_specs"]:
        stage_name = str(raw_spec["stage_name"])
        meta = dict(raw_spec["metadata"])
        meta["path_prefix"] = "models"
        spec = StageExportSpec(
            stage_name=stage_name,
            wrapper_path=Path(raw_spec["wrapper_path"]),
            input_specs=dict(raw_spec["input_specs"]),
            compute_units=str(raw_spec["compute_units"]),
            precision=str(raw_spec["precision"]),
            metadata=meta,
        )
        tc0 = time.perf_counter()
        art = dict(
            backend.capture_and_compile(
                spec,
                work_dir=verified_work / f"compile_{stage_name}",
                output_dir=models_dir,
            )
        )
        stage_timings_ms[f"compile_{stage_name}"] = round((time.perf_counter() - tc0) * 1000.0, 2)
        compiled_artifacts[stage_name] = art
        if backend.last_compile_report and "verification" in backend.last_compile_report:
            mil_reports[stage_name] = dict(backend.last_compile_report["verification"])

    return {
        "backend_id": backend.backend_id,
        "compiled_artifacts": compiled_artifacts,
        "mil_reports": mil_reports,
        "stage_timings_ms": stage_timings_ms,
        "apple_runtime_pid": os.getpid(),
    }


def _worker_verify_mil(payload: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    del work_dir
    from gsv_apple.plugins.backend_coreml.mil_passes import verify_compiled_artifact

    reports: dict[str, dict[str, Any]] = {}
    for art_name, raw_path in payload["artifact_paths"].items():
        try:
            reports[str(art_name)] = dict(verify_compiled_artifact(Path(raw_path)))
        except (FileNotFoundError, OSError, ValueError, RuntimeError) as exc:
            reports[str(art_name)] = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
    return {"reports": reports, "apple_runtime_pid": os.getpid()}


def _worker_coreml_parity(payload: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    del work_dir
    gate, numeric_doc = _run_coreml_parity_verification(
        bundle_dir=Path(payload["bundle_dir"]),
        manifest=payload["manifest"],
        reference_npz_path=Path(payload["reference_npz_path"]),
        synthetic=bool(payload["synthetic"]),
        pytorch_pid=payload.get("pytorch_pid"),
        coordinator_pid=int(payload["coordinator_pid"]),
        timeout_s=float(payload.get("timeout_s", 600.0)),
    )
    return {"gate": gate, "numeric_doc": numeric_doc}


def _run_coreml_parity_verification(
    *,
    bundle_dir: Path,
    manifest: Mapping[str, Any],
    reference_npz_path: Path,
    synthetic: bool,
    pytorch_pid: int | None = None,
    coordinator_pid: int | None = None,
    timeout_s: float = 600.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from gsv_apple.plugins.backend_coreml import CoreMLBackendPlugin

    backend = CoreMLBackendPlugin(timeout_s=timeout_s)
    artifacts = manifest["artifacts"]
    pipe = manifest["pipeline"]

    sem_art_name = str(pipe["semantic"]["artifact"])
    aco_art_name = str(pipe["acoustic"]["artifact"])
    voc_art_name = str(pipe["vocoder"]["artifact"])
    sem_path = bundle_dir / str(artifacts[sem_art_name]["path"])
    aco_path = bundle_dir / str(artifacts[aco_art_name]["path"])
    voc_path = bundle_dir / str(artifacts[voc_art_name]["path"])

    sem_cu = str(artifacts[sem_art_name]["compute_units"])
    aco_cu = str(artifacts[aco_art_name]["compute_units"])
    voc_declared_cu = str(artifacts[voc_art_name]["compute_units"])
    sample_rate = int(manifest["audio"]["sample_rate"])
    hop_samples = int(pipe["vocoder"]["hop_samples"])
    core_frames = int(pipe["vocoder"]["window"]["core"])
    halo_frames = int(pipe["vocoder"]["window"]["halo"])

    prefill_bucket = int(pipe["semantic"]["prefill_buckets"][0])
    aco_buckets = [int(b) for b in pipe["acoustic"]["buckets"]]
    aco_b1 = aco_buckets[0]
    aco_b2 = aco_buckets[1] if len(aco_buckets) >= 2 else aco_b1

    apple_pids: set[int] = set()
    stage_failures: list[str] = []

    with np.load(reference_npz_path, allow_pickle=False) as ref_npz:
        # 1) Stateful GPT parity
        prefill_fn = str(pipe["semantic"]["functions"]["prefill"]).replace("{B}", str(prefill_bucket))
        step_fn = str(pipe["semantic"]["functions"]["step"])
        gpt_calls: list[tuple[str, dict[str, np.ndarray]]] = [
            (
                prefill_fn,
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
        for i in range(int(step_tokens.shape[0])):
            gpt_calls.append(
                (
                    step_fn,
                    {
                        "token": np.asarray([[int(step_tokens[i])]], dtype=np.int32),
                        "audio_pos": np.asarray([int(step_apos[i])], dtype=np.int32),
                        "cache_pos": np.asarray([int(step_cpos[i])], dtype=np.int32),
                    },
                )
            )

        gpt_outs = backend.run_stateful_sequence(sem_path, calls=gpt_calls, compute_units=sem_cu)
        assert backend.last_stage_result is not None
        apple_pids.add(backend.last_stage_result.pid)

        prefill_rep = NumericRuler.compare_logits(ref_npz["gpt_prefill_logits"], gpt_outs[0]["logits"])
        step_kls: list[float] = []
        step_top1s: list[float] = []
        step_max_abs: list[float] = []
        step_snrs: list[float] = []
        for i in range(int(step_tokens.shape[0])):
            rep = NumericRuler.compare_logits(ref_npz["gpt_step_logits"][i], gpt_outs[i + 1]["logits"])
            step_kls.append(float(rep.kl_divergence or 0.0))
            step_top1s.append(float(rep.top1_agreement or 0.0))
            step_max_abs.append(float(rep.max_abs))
            step_snrs.append(float(rep.snr_db))

        if (prefill_rep.kl_divergence or 0.0) > 0.1 or (prefill_rep.top1_agreement or 0.0) < 0.99:
            stage_failures.append("semantic prefill parity below threshold")
        if step_kls and (max(step_kls) > 0.15 or float(np.mean(step_top1s)) < 0.85):
            stage_failures.append("semantic step parity below threshold")

        # 2) Acoustic parity + bucket padding invariance
        valid_code_len = int(ref_npz["aco_valid_code_len"][0])
        valid_phone_len = int(ref_npz["aco_valid_phone_len"][0])
        frames_per_code = int(pipe["acoustic"]["latent_frames_per_code"])
        valid_frames = frames_per_code * valid_code_len

        pt_aco_bucket_diff = (
            float(
                NumericRuler.max_abs_error(
                    ref_npz["aco_b1_latent"][:, :, :valid_frames],
                    ref_npz["aco_b2_latent"][:, :, :valid_frames],
                )
            )
            if aco_b1 != aco_b2
            else 0.0
        )

        cml_latents: dict[str, np.ndarray] = {}
        aco_parity: dict[str, dict[str, float]] = {}
        tags_and_buckets = [("b1", aco_b1)] if aco_b1 == aco_b2 else [("b1", aco_b1), ("b2", aco_b2)]
        for tag, bucket in tags_and_buckets:
            prior_fn = str(pipe["acoustic"]["functions"]["prior"]).replace("{B}", str(bucket))
            flow_fn = str(pipe["acoustic"]["functions"]["flow"]).replace("{B}", str(bucket))
            p_out = backend.run_prediction(
                aco_path,
                function_name=prior_fn,
                inputs={
                    "codes": ref_npz[f"aco_{tag}_codes"],
                    "phones": ref_npz[f"aco_{tag}_phones"],
                    "ge_text": ref_npz["ge_text"],
                    "code_lengths": np.asarray([valid_code_len], dtype=np.int32),
                    "phone_lengths": np.asarray([valid_phone_len], dtype=np.int32),
                },
                compute_units=aco_cu,
            )
            assert backend.last_stage_result is not None
            apple_pids.add(backend.last_stage_result.pid)

            f_out = backend.run_prediction(
                aco_path,
                function_name=flow_fn,
                inputs={
                    "mean": p_out["mean"],
                    "log_scale": p_out["log_scale"],
                    "noise": ref_npz[f"aco_{tag}_noise"],
                    "mask": p_out["mask"],
                    "ge": ref_npz["ge"],
                },
                compute_units=aco_cu,
            )
            assert backend.last_stage_result is not None
            apple_pids.add(backend.last_stage_result.pid)

            cml_latents[tag] = f_out["latent"]
            lat_snr = NumericRuler.snr_db(
                ref_npz[f"aco_{tag}_latent"][:, :, :valid_frames],
                f_out["latent"][:, :, :valid_frames],
            )
            lat_max = NumericRuler.max_abs_error(
                ref_npz[f"aco_{tag}_latent"][:, :, :valid_frames],
                f_out["latent"][:, :, :valid_frames],
            )
            tail = f_out["latent"][:, :, valid_frames:]
            tail_max = float(np.max(np.abs(tail))) if tail.size > 0 else 0.0
            aco_parity[str(bucket)] = {
                "latent_snr_db": float(lat_snr),
                "latent_max_abs": float(lat_max),
                "padded_tail_max_abs": tail_max,
            }
            if lat_snr < 25.0 or tail_max > 1e-2:
                stage_failures.append(f"acoustic bucket {bucket} parity below threshold")

        cml_aco_bucket_diff = (
            float(
                NumericRuler.max_abs_error(
                    cml_latents["b1"][:, :, :valid_frames],
                    cml_latents["b2"][:, :, :valid_frames],
                )
            )
            if "b1" in cml_latents and "b2" in cml_latents
            else 0.0
        )

        # 3) Vocoder sliding-window parity (primary on cpu_and_gpu when compute_units=='all')
        voc_latent = ref_npz["voc_latent"]
        ref_full_wav = ref_npz["voc_full_wav"].reshape(-1)
        ref_win_wav = ref_npz["voc_windowed_wav"].reshape(-1)
        pt_voc_seam_diff = float(NumericRuler.max_abs_error(ref_full_wav, ref_win_wav))
        total_frames = int(voc_latent.shape[-1])
        voc_fn = str(pipe["vocoder"].get("function", "main"))

        def _run_cml_vocoder(cu: str, oob_seed: int | None) -> np.ndarray:
            oob_rng = np.random.default_rng(oob_seed) if oob_seed is not None else None
            chunks: list[np.ndarray] = []
            for idx in range(math.ceil(total_frames / core_frames)):
                w_lat, w_mask, valid_core = _extract_vocoder_window_np(
                    voc_latent,
                    idx * core_frames,
                    core_frames=core_frames,
                    halo_frames=halo_frames,
                    oob_rng=oob_rng,
                )
                v_out = backend.run_prediction(
                    voc_path,
                    function_name=voc_fn,
                    inputs={
                        "latent": w_lat,
                        "mask": w_mask,
                        "ge": ref_npz["ge"],
                    },
                    compute_units=cu,
                )
                assert backend.last_stage_result is not None
                apple_pids.add(backend.last_stage_result.pid)
                s0 = halo_frames * hop_samples
                s1 = (halo_frames + valid_core) * hop_samples
                chunks.append(v_out["waveform"][:, :, s0:s1])
            return np.concatenate(chunks, axis=-1).reshape(-1)

        primary_voc_cu = "cpu_and_gpu" if voc_declared_cu == "all" else voc_declared_cu
        cml_wav = _run_cml_vocoder(primary_voc_cu, oob_seed=777)
        wav_report = NumericRuler.compare_waveforms(
            ref_full_wav, cml_wav, sample_rate=sample_rate
        )
        mid_high_lsd = NumericRuler.high_band_lsd_db(
            ref_full_wav,
            cml_wav,
            sample_rate=sample_rate,
            f_low_hz=4000.0,
            f_high_hz=12000.0,
        )
        seam_center = core_frames * hop_samples
        seam_lo = max(0, seam_center - hop_samples)
        seam_hi = min(ref_full_wav.shape[0], seam_center + hop_samples)
        cml_seam_max_abs = float(
            NumericRuler.max_abs_error(ref_full_wav[seam_lo:seam_hi], cml_wav[seam_lo:seam_hi])
        )

        ane_smoke: dict[str, Any] | None = None
        if voc_declared_cu == "all":
            ane_wav_oob = _run_cml_vocoder("all", oob_seed=777)
            ane_wav_zero = _run_cml_vocoder("all", oob_seed=None)
            all_finite = bool(np.all(np.isfinite(ane_wav_oob)) and np.all(np.isfinite(ane_wav_zero)))
            if not all_finite:
                stage_failures.append("vocoder ANE smoke check produced non-finite values")
                ane_smoke = {"all_finite": False}
            else:
                ane_oob_diff = float(NumericRuler.max_abs_error(ane_wav_zero, ane_wav_oob))
                ane_corr = float(np.corrcoef(ref_full_wav, ane_wav_oob)[0, 1])
                ane_rep = NumericRuler.compare_waveforms(
                    ref_full_wav, ane_wav_oob, sample_rate=sample_rate
                )
                ane_smoke = {
                    "all_finite": True,
                    "oob_diff": ane_oob_diff,
                    "corr": ane_corr,
                    "max_abs": float(ane_rep.max_abs),
                    "snr_db": float(ane_rep.snr_db),
                    "high_band_lsd_db": float(ane_rep.high_band_lsd_db or 0.0),
                }
                if ane_oob_diff > 1e-2 or (not math.isnan(ane_corr) and ane_corr < 0.95):
                    stage_failures.append("vocoder ANE smoke check failed OOB or correlation gate")

    thresholds = (
        NumericThresholds(max_abs_max=1e-2, min_snr_db=30.0, max_high_band_lsd_db=2.0)
        if synthetic
        else NumericThresholds(max_abs_max=5e-2, min_snr_db=30.0, max_high_band_lsd_db=3.5)
    )
    gate = QualityGate.evaluate(
        wav_report,
        thresholds=thresholds,
        metrics_file="metrics/numeric.json",
    )
    if stage_failures:
        gate["numeric"]["status"] = "fail"
    # Two-ruler invariant: automated parity NEVER transitions ear_review away from pending.
    gate["ear_review"] = "pending"

    coord_pid = coordinator_pid if coordinator_pid is not None else os.getpid()
    disjoint_pids = (
        coord_pid not in apple_pids
        and (pytorch_pid is None or (pytorch_pid != coord_pid and pytorch_pid not in apple_pids))
    )
    numeric_doc: dict[str, Any] = {
        "gpt_prefill": {
            "top1_agreement": float(prefill_rep.top1_agreement or 0.0),
            "kl_divergence": float(prefill_rep.kl_divergence or 0.0),
            "max_abs": float(prefill_rep.max_abs),
            "snr_db": float(prefill_rep.snr_db),
        },
        "gpt_steps": {
            "count": len(step_kls),
            "mean_top1_agreement": float(np.mean(step_top1s)) if step_top1s else 0.0,
            "max_kl_divergence": float(max(step_kls)) if step_kls else 0.0,
            "max_abs": float(max(step_max_abs)) if step_max_abs else 0.0,
            "min_snr_db": float(min(step_snrs)) if step_snrs else 0.0,
        },
        "acoustic": {
            "pt_bucket_diff_max_abs": pt_aco_bucket_diff,
            "cml_bucket_diff_max_abs": cml_aco_bucket_diff,
            "buckets": aco_parity,
        },
        "vocoder": {
            "declared_compute_units": voc_declared_cu,
            "primary_compute_units": primary_voc_cu,
            "pt_seam_max_abs": pt_voc_seam_diff,
            "primary": {
                "seam_max_abs": cml_seam_max_abs,
                "max_abs": float(wav_report.max_abs),
                "snr_db": float(wav_report.snr_db),
                "lsd_4_12khz_db": float(mid_high_lsd),
                "high_band_lsd_db": float(wav_report.high_band_lsd_db or 0.0),
            },
            "ane_smoke": ane_smoke,
        },
        "stage_failures": stage_failures,
        "process_isolation": {
            "coordinator_pid": coord_pid,
            "pytorch_pid": pytorch_pid,
            "apple_runtime_pids": sorted(apple_pids),
            "disjoint": disjoint_pids,
        },
        "quality_gate": gate,
    }
    return gate, numeric_doc


# ---------------------------------------------------------------------------
# Public CLI pipeline operations
# ---------------------------------------------------------------------------

def run_inspect(
    *,
    gpt_path: Path,
    sovits_path: Path,
    upstream_dir: Path | None = None,
    hubert_path: Path | None = None,
    sv_path: Path | None = None,
    strict_upstream: bool = False,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    ckpt_paths = _build_checkpoint_map(
        gpt_path,
        sovits_path,
        upstream_dir=upstream_dir,
        hubert_path=hubert_path,
        sv_path=sv_path,
    )
    runner = SubprocessStageRunner(default_timeout_s=timeout_s)
    res = runner.run_stage(
        role="pytorch",
        entrypoint="gsv_apple.cli.pipeline_ops:_worker_inspect_checkpoints",
        payload={
            "checkpoint_paths": ckpt_paths,
            "strict_upstream": bool(strict_upstream),
        },
    )
    data = dict(res.payload)
    data["duration_ms"] = round(res.duration_ms, 2)
    return data


def run_plan(
    *,
    policy_ref: str | Path = "balanced_dialogue",
    overrides: Sequence[str] = (),
    gpt_path: Path | None = None,
    sovits_path: Path | None = None,
    upstream_dir: Path | None = None,
    strict_upstream: bool = False,
    corpus_path: Path | None = None,
    out_path: Path | None = None,
    dict_dir: Path | None = None,
) -> dict[str, Any]:
    if out_path is not None:
        ensure_output_outside_git_worktree(out_path)

    raw_policy, policy_path = load_policy(policy_ref)
    policy = apply_policy_overrides(raw_policy, overrides)

    insp_data: dict[str, Any] | None = None
    rf = 12
    family_id = "gsv-vits"
    model_config: Mapping[str, Any] | None = None

    if gpt_path is not None or sovits_path is not None:
        if gpt_path is None or sovits_path is None:
            raise ValueError("Both --gpt and --sovits must be provided together for checkpoint-aware planning")
        insp_data = run_inspect(
            gpt_path=gpt_path,
            sovits_path=sovits_path,
            upstream_dir=upstream_dir,
            strict_upstream=strict_upstream,
        )
        insp = insp_data["inspection"]
        rf = int(insp["receptive_field_frames"])
        family_id = str(insp["family_id"])
        model_config = insp["model_config"]

    fe = JapaneseOpenJTalkFrontendPlugin(dict_dir=dict_dir, mode="target_cut0")
    plan = resolve_policy(
        policy,
        receptive_field_frames=rf,
        family_id=family_id,
        model_config=model_config,
        corpus_path=corpus_path,
        frontend=fe,
    )

    result: dict[str, Any] = {
        "policy_source": policy_path.name,
        "checkpoint_inspected": insp_data is not None,
        "family_id": family_id,
        "receptive_field_frames": rf,
        **plan,
    }
    if insp_data is not None:
        result["inspection"] = insp_data["inspection"]

    if out_path is not None:
        verified_out = ensure_output_outside_git_worktree(out_path)
        verified_out.parent.mkdir(parents=True, exist_ok=True)
        verified_out.write_text(json.dumps(plan["resolved_policy"], indent=2), encoding="utf-8")
        result["written_resolved_policy"] = str(verified_out)

    return result


def run_export(
    *,
    gpt_path: Path,
    sovits_path: Path,
    bundle_id: str,
    display_name: str | None = None,
    policy_ref: str | Path = "balanced_dialogue",
    overrides: Sequence[str] = (),
    out_dir: Path | None = None,
    work_dir: Path | None = None,
    report_out: Path | None = None,
    corpus_path: Path | None = None,
    upstream_dir: Path | None = None,
    hubert_path: Path | None = None,
    sv_path: Path | None = None,
    strict_upstream: bool = False,
    ref_audio: Path | None = None,
    ref_text: str | None = None,
    voice_name: str = "default",
    ref_lang: str = "ja",
    voice_args: Sequence[str] = (),
    voices_json: Path | None = None,
    default_voice: str | None = None,
    dict_dir: Path | None = None,
    no_dict: bool = False,
    require_dict: bool = False,
    user_dict: Path | None = None,
    skip_verify: bool = False,
    timeout_s: float = 900.0,
) -> dict[str, Any]:
    if not _BUNDLE_ID_RE.match(bundle_id):
        raise ValueError(
            f"Invalid --bundle-id {bundle_id!r}: must match ^[a-z0-9][a-z0-9._-]{{0,63}}$"
        )

    # L4 zero-weight firewall: check EVERY output path before creating anything.
    raw_bundle_dir = (
        Path(out_dir)
        if out_dir is not None
        else default_output_root() / "bundles" / f"{bundle_id}.gsvbundle"
    )
    bundle_dir = ensure_output_outside_git_worktree(raw_bundle_dir)
    verified_work_dir = (
        ensure_output_outside_git_worktree(work_dir) if work_dir is not None else None
    )
    verified_report_out = (
        ensure_output_outside_git_worktree(report_out)
        if report_out is not None
        else ensure_output_outside_git_worktree(bundle_dir / "run_report.json")
    )

    ckpt_paths = _build_checkpoint_map(
        gpt_path,
        sovits_path,
        upstream_dir=upstream_dir,
        hubert_path=hubert_path,
        sv_path=sv_path,
    )
    voice_specs, resolved_default_voice = parse_voice_specs(
        ref_audio=ref_audio,
        ref_text=ref_text,
        voice_name=voice_name,
        ref_lang=ref_lang,
        voice_args=voice_args,
        voices_json=voices_json,
        default_voice=default_voice,
    )
    assert resolved_default_voice is not None

    resolved_dict_dir, resolved_user_dict = _resolve_dict_and_user_dict(
        dict_dir=dict_dir,
        no_dict=no_dict,
        require_dict=require_dict,
        user_dict=user_dict,
    )

    raw_policy, _ = load_policy(policy_ref)
    policy = apply_policy_overrides(raw_policy, overrides)

    t_total_start = time.perf_counter()
    stage_timings_ms: dict[str, float] = {}
    runner = SubprocessStageRunner(default_timeout_s=timeout_s)

    def _execute(active_work: Path) -> dict[str, Any]:
        staging_dir = _make_sibling_staging_dir(bundle_dir)
        try:
            models_dir = staging_dir / "models"
            models_dir.mkdir(parents=True, exist_ok=True)

            # Stage 1: PyTorch worker (inspect, resolve policy, wrappers, voice prompts, optional reference)
            t0 = time.perf_counter()
            pt_res = runner.run_stage(
                role="pytorch",
                entrypoint="gsv_apple.cli.pipeline_ops:_worker_export_prepare",
                payload={
                    "checkpoint_paths": ckpt_paths,
                    "bundle_dir": str(staging_dir),
                    "policy": policy,
                    "corpus_path": str(Path(corpus_path).expanduser().resolve()) if corpus_path else None,
                    "dict_dir": str(resolved_dict_dir) if resolved_dict_dir else None,
                    "user_dict": str(resolved_user_dict) if resolved_user_dict else None,
                    "strict_upstream": bool(strict_upstream),
                    "skip_verify": bool(skip_verify),
                    "voice_specs": voice_specs,
                    "default_voice": resolved_default_voice,
                },
                work_dir=active_work / "pytorch_work",
            )
            stage_timings_ms["pytorch_prepare"] = round((time.perf_counter() - t0) * 1000.0, 2)

            pt_payload = pt_res.payload
            insp = pt_payload["inspection"]
            plan = pt_payload["plan"]
            effective_policy = plan["effective_policy"]
            cfg = insp["model_config"]
            gpt_cfg = cfg["gpt"]
            synthetic = bool(cfg.get("synthetic", False))
            max_new_tokens = 64 if synthetic else 1000

            # Enforce four-wall safe target-phone headroom before expensive Core ML compilation.
            sem_spec = next(s for s in pt_payload["stage_specs"] if s["stage_name"] == "semantic")
            prefill_buckets = [int(b) for b in effective_policy["buckets"]["semantic_prefill"]]
            acoustic_buckets = [int(b) for b in effective_policy["buckets"]["acoustic"]]
            max_prefill = max(prefill_buckets)
            max_acoustic = max(acoustic_buckets) if acoustic_buckets else max_new_tokens
            kv_capacity = int(
                sem_spec["metadata"].get("state", {}).get("kv_capacity", max(1024, max_prefill))
            )
            voice_headroom, warnings = evaluate_voice_headroom(
                prompts=pt_payload["voice_prompts"],
                max_prefill=max_prefill,
                kv_capacity=kv_capacity,
                max_acoustic=max_acoustic,
                max_new_tokens=max_new_tokens,
            )

            # Stage 2: Core ML conversion & compilation inside isolated apple_runtime orchestrator
            # so the main CLI process never imports coremltools or torch.
            compile_res = runner.run_stage(
                role="apple_runtime",
                entrypoint="gsv_apple.cli.pipeline_ops:_worker_compile_coreml_stages",
                payload={
                    "stage_specs": pt_payload["stage_specs"],
                    "models_dir": str(models_dir),
                    "timeout_s": timeout_s,
                },
                work_dir=active_work / "coreml_compile",
            )
            backend_id = str(compile_res.payload["backend_id"])
            compiled_artifacts: dict[str, dict[str, Any]] = dict(compile_res.payload["compiled_artifacts"])
            mil_reports: dict[str, dict[str, Any]] = dict(compile_res.payload["mil_reports"])
            stage_timings_ms.update(compile_res.payload["stage_timings_ms"])

            # Stage 3: Bundle frontend assets (OpenJTalk dict + optional user.dict)
            tf0 = time.perf_counter()
            frontend_assets = _bundle_frontend_assets(
                staging_dir,
                dict_dir=resolved_dict_dir,
                user_dict=resolved_user_dict,
            )
            stage_timings_ms["bundle_frontend"] = round((time.perf_counter() - tf0) * 1000.0, 2)

            frontend_block: dict[str, Any] = {
                "id": "ja-openjtalk",
                "symbol_set": "gsv-symbols-v2",
            }
            if frontend_assets:
                frontend_block["assets"] = frontend_assets

            win_meta = plan["vocoder_window"]
            converter_versions: dict[str, str] = {}
            torch_ver = pt_payload.get("torch_version")
            if isinstance(torch_ver, str) and _VERSION_VAL_RE.match(torch_ver):
                converter_versions["torch"] = torch_ver
            cml_ver = _package_version_safe("coremltools")
            if cml_ver is not None:
                converter_versions["coremltools"] = cml_ver

            provenance_block: dict[str, Any] = {
                "tool_version": f"gsv-apple {__version__}",
                "created_at": _utc_now_rfc3339(),
                "upstream_commit": str(pt_payload["upstream_commit"]),
                "source_sha256": dict(insp["source_sha256"]),
            }
            if converter_versions:
                provenance_block["converter_versions"] = converter_versions

            manifest: dict[str, Any] = {
                "schema": "gsv-voicebundle/1.0",
                "requires_runtime": "0.1",
                "bundle_id": bundle_id,
                "family": {
                    "id": str(insp["family_id"]),
                    "variant": str(insp["variant"]),
                    "config_version": 1,
                },
                "audio": {
                    "sample_rate": int(insp["sample_rate"]),
                    "channels": 1,
                    "sample_format": "float32",
                },
                "frontend": frontend_block,
                "backend": {
                    "id": backend_id,
                    "min_os": {"iOS": "18.0", "macOS": "15.0"},
                    "required_capabilities": ["stateful_kv", "multifunction"],
                },
                "artifacts": compiled_artifacts,
                "pipeline": {
                    "semantic": {
                        "artifact": "semantic",
                        "prefill_buckets": [int(b) for b in effective_policy["buckets"]["semantic_prefill"]],
                        "functions": {"prefill": "prefill_{B}", "step": "step"},
                        "vocab_size": int(gpt_cfg["vocab_size"]),
                        "eos_token": int(gpt_cfg["eos_token"]),
                        "max_new_tokens": max_new_tokens,
                        "sampler_defaults": {
                            "top_k": 15,
                            "top_p": 1.0,
                            "temperature": 1.0,
                        },
                    },
                    "acoustic": {
                        "artifact": "acoustic",
                        "buckets": [int(b) for b in effective_policy["buckets"]["acoustic"]],
                        "functions": {"prior": "prior_{B}", "flow": "flow_{B}"},
                        "bucket_key": "max_codes_phones",
                        "latent_frames_per_code": int(cfg["latent_frames_per_code"]),
                    },
                    "vocoder": {
                        "artifact": "vocoder",
                        "input": "latent",
                        "hop_samples": int(insp["hop_samples"]),
                        "receptive_field_frames": int(insp["receptive_field_frames"]),
                        "window": {
                            "frames": int(win_meta["frames"]),
                            "core": int(win_meta["core"]),
                            "halo": int(win_meta["halo"]),
                        },
                    },
                },
                "voices": {
                    "default_voice": resolved_default_voice,
                    "tensor_schema": {
                        "prompt_phone_ids": "int32[P]",
                        "prompt_codes": "int32[1,T]",
                        "ge": f"float32[1,{int(cfg['gin_channels'])},1]",
                        "ge_text": f"float32[1,{int(cfg['ge_text_channels'])},1]",
                    },
                    "prompts": dict(pt_payload["voice_prompts"]),
                },
                "memory_policy": dict(plan["memory_policy"]),
                "resolved_policy": dict(plan["resolved_policy"]),
                "quality_gate": {
                    "numeric": {"status": "not_run"},
                    "ear_review": "pending",
                },
                "provenance": provenance_block,
            }
            if display_name:
                manifest["display_name"] = display_name

            # Stage 4: Dual-process numerical verification (default on unless --skip-verify)
            numeric_doc: dict[str, Any] | None = None
            if not skip_verify and pt_payload.get("reference"):
                tv0 = time.perf_counter()
                parity_res = runner.run_stage(
                    role="apple_runtime",
                    entrypoint="gsv_apple.cli.pipeline_ops:_worker_coreml_parity",
                    payload={
                        "bundle_dir": str(staging_dir),
                        "manifest": manifest,
                        "reference_npz_path": str(pt_payload["reference"]["reference_npz"]),
                        "synthetic": synthetic,
                        "pytorch_pid": int(pt_res.pid),
                        "coordinator_pid": os.getpid(),
                        "timeout_s": timeout_s,
                    },
                    work_dir=active_work / "coreml_parity",
                )
                gate = dict(parity_res.payload["gate"])
                numeric_doc = dict(parity_res.payload["numeric_doc"])
                stage_timings_ms["numeric_verify"] = round((time.perf_counter() - tv0) * 1000.0, 2)
                numeric_doc["mil_reports"] = mil_reports
                metrics_path = staging_dir / "metrics" / "numeric.json"
                metrics_path.parent.mkdir(parents=True, exist_ok=True)
                metrics_path.write_text(json.dumps(numeric_doc, indent=2), encoding="utf-8")
                manifest["quality_gate"] = gate

            # Always guarantee ear_review == "pending" on export.
            manifest["quality_gate"]["ear_review"] = "pending"

            staged_manifest_path = staging_dir / "bundle_manifest.json"
            validate_manifest(manifest, bundle_dir=staging_dir, verify_files=True)
            staged_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            validate_manifest_file(staged_manifest_path, verify_files=True)

            stage_timings_ms["total"] = round((time.perf_counter() - t_total_start) * 1000.0, 2)
            bundle_bytes = _directory_total_bytes(staging_dir)

            run_report: dict[str, Any] = {
                "tool_version": f"gsv-apple {__version__}",
                "created_at": provenance_block["created_at"],
                "host": {
                    "system": platform.system(),
                    "release": platform.release(),
                    "machine": platform.machine(),
                    "python_version": platform.python_version(),
                },
                "bundle_id": bundle_id,
                "bundle_dir": str(bundle_dir),
                "family": manifest["family"],
                "policy_sha256": plan["policy_sha256"],
                "source_sha256": provenance_block["source_sha256"],
                "stage_timings_ms": stage_timings_ms,
                "bundle_bytes": bundle_bytes,
                "artifact_bytes": {k: int(v["bytes"]) for k, v in compiled_artifacts.items()},
                "voices": sorted(manifest["voices"]["prompts"].keys()),
                "voice_headroom": voice_headroom,
                "warnings": warnings,
                "frontend_assets_count": len(frontend_assets),
                "numeric_status": manifest["quality_gate"]["numeric"]["status"],
                "numeric_summary": manifest["quality_gate"]["numeric"].get("summary"),
                "ear_review": "pending",
                "process_isolation": (
                    numeric_doc["process_isolation"]
                    if numeric_doc is not None
                    else {
                        "coordinator_pid": os.getpid(),
                        "pytorch_pid": int(pt_res.pid),
                        "apple_runtime_pids": [],
                        "disjoint": int(pt_res.pid) != os.getpid(),
                    }
                ),
            }

            report_inside_bundle = verified_report_out.is_relative_to(bundle_dir)
            if report_inside_bundle:
                staged_report = staging_dir / verified_report_out.relative_to(bundle_dir)
                staged_report.parent.mkdir(parents=True, exist_ok=True)
                staged_report.write_text(json.dumps(run_report, indent=2), encoding="utf-8")

            _commit_staged_dir(staging_dir, bundle_dir)

            if not report_inside_bundle:
                verified_report_out.parent.mkdir(parents=True, exist_ok=True)
                verified_report_out.write_text(json.dumps(run_report, indent=2), encoding="utf-8")

            manifest_path = bundle_dir / "bundle_manifest.json"
            return {
                "ok": manifest["quality_gate"]["numeric"]["status"] != "fail",
                "bundle_id": bundle_id,
                "bundle_dir": str(bundle_dir),
                "manifest_path": str(manifest_path),
                "report_path": str(verified_report_out),
                "voice_headroom": voice_headroom,
                "warnings": warnings,
                "quality_gate": manifest["quality_gate"],
                "run_report": run_report,
            }
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

    if verified_work_dir is not None:
        verified_work_dir.mkdir(parents=True, exist_ok=True)
        return _execute(verified_work_dir)
    with runner.external_workspace(prefix="gsv_export_") as tmp_work:
        return _execute(tmp_work)


def run_verify(
    *,
    bundle_dir: Path,
    gpt_path: Path | None = None,
    sovits_path: Path | None = None,
    reference_npz: Path | None = None,
    upstream_dir: Path | None = None,
    hubert_path: Path | None = None,
    sv_path: Path | None = None,
    strict_upstream: bool = False,
    work_dir: Path | None = None,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    root = Path(bundle_dir).expanduser().resolve()
    manifest_path = root / "bundle_manifest.json"
    errors: list[str] = []
    checks: dict[str, Any] = {
        "manifest": False,
        "artifacts": {},
        "voices": {},
        "frontend_assets": {},
    }

    if not manifest_path.is_file():
        return {
            "ok": False,
            "bundle_dir": str(root),
            "checks": checks,
            "errors": [f"Missing bundle_manifest.json in {root}"],
        }

    try:
        manifest = validate_manifest_file(manifest_path, verify_files=True)
        checks["manifest"] = True
    except (ContractValidationError, json.JSONDecodeError, OSError) as exc:
        return {
            "ok": False,
            "bundle_dir": str(root),
            "checks": checks,
            "errors": [f"Manifest validation failed: {exc}"],
        }

    runner = SubprocessStageRunner(default_timeout_s=timeout_s)

    # 1) Verify every artifact digest, byte size, and MIL invariants (reading artifact.path dynamically).
    mlmodelc_to_verify: dict[str, str] = {}
    for art_name, art in manifest["artifacts"].items():
        art_rel = str(art["path"])
        art_path = (root / art_rel).resolve()
        art_check: dict[str, Any] = {"path": art_rel, "ok": True}
        if not art_path.is_relative_to(root):
            art_check["ok"] = False
            errors.append(f"Artifact {art_name!r} path escapes bundle root: {art_rel!r}")
        elif not art_path.exists():
            art_check["ok"] = False
            errors.append(f"Artifact {art_name!r} missing at {art_rel!r}")
        else:
            if art_path.is_dir():
                actual_sha, actual_bytes = _compute_directory_digest_and_size(art_path)
            else:
                actual_sha, actual_bytes = _sha256_file(art_path), art_path.stat().st_size
            art_check["actual_sha256"] = actual_sha
            art_check["actual_bytes"] = actual_bytes
            if actual_sha != art["sha256"]:
                art_check["ok"] = False
                errors.append(
                    f"Artifact {art_name!r} SHA-256 mismatch: expected {art['sha256']}, got {actual_sha}"
                )
            if actual_bytes != int(art["bytes"]):
                art_check["ok"] = False
                errors.append(
                    f"Artifact {art_name!r} size mismatch: expected {art['bytes']}, got {actual_bytes}"
                )
            if art["format"] == "mlmodelc":
                mlmodelc_to_verify[art_name] = str(art_path)
        checks["artifacts"][art_name] = art_check

    if mlmodelc_to_verify:
        try:
            mil_res = runner.run_stage(
                role="apple_runtime",
                entrypoint="gsv_apple.cli.pipeline_ops:_worker_verify_mil",
                payload={"artifact_paths": mlmodelc_to_verify},
            )
        except StageExecutionError as exc:
            for art_name in mlmodelc_to_verify:
                checks["artifacts"][art_name]["mil"] = {"ok": False, "error": str(exc)}
                checks["artifacts"][art_name]["ok"] = False
            errors.append(f"MIL verification stage failed: {exc}")
        else:
            for art_name, mil_rep in mil_res.payload["reports"].items():
                checks["artifacts"][art_name]["mil"] = mil_rep
                if not mil_rep.get("ok"):
                    checks["artifacts"][art_name]["ok"] = False
                    errors.append(f"Artifact {art_name!r} MIL verification failed: {mil_rep}")

    # 2) Verify every voice prompt `.bin` SHA-256 and byte size.
    for v_name, prompt in manifest["voices"]["prompts"].items():
        v_rel = str(prompt["path"])
        v_path = (root / v_rel).resolve()
        v_check: dict[str, Any] = {"path": v_rel, "ok": True}
        if not v_path.is_relative_to(root) or not v_path.is_file():
            v_check["ok"] = False
            errors.append(f"Voice prompt {v_name!r} missing at {v_rel!r}")
        else:
            actual_sha = _sha256_file(v_path)
            actual_bytes = v_path.stat().st_size
            if actual_sha != prompt["sha256"]:
                v_check["ok"] = False
                errors.append(
                    f"Voice prompt {v_name!r} SHA-256 mismatch: expected {prompt['sha256']}, got {actual_sha}"
                )
            if actual_bytes != int(prompt["bytes"]):
                v_check["ok"] = False
                errors.append(
                    f"Voice prompt {v_name!r} size mismatch: expected {prompt['bytes']}, got {actual_bytes}"
                )
        checks["voices"][v_name] = v_check

    # 3) Verify every frontend asset fileRef SHA-256 and byte size.
    for ref in manifest["frontend"].get("assets", ()):
        a_rel = str(ref["path"])
        a_path = (root / a_rel).resolve()
        a_check: dict[str, Any] = {"path": a_rel, "ok": True}
        if not a_path.is_relative_to(root) or not a_path.is_file():
            a_check["ok"] = False
            errors.append(f"Frontend asset missing at {a_rel!r}")
        else:
            actual_sha = _sha256_file(a_path)
            actual_bytes = a_path.stat().st_size
            if actual_sha != ref["sha256"]:
                a_check["ok"] = False
                errors.append(
                    f"Frontend asset {a_rel!r} SHA-256 mismatch: expected {ref['sha256']}, got {actual_sha}"
                )
            if actual_bytes != int(ref["bytes"]):
                a_check["ok"] = False
                errors.append(
                    f"Frontend asset {a_rel!r} size mismatch: expected {ref['bytes']}, got {actual_bytes}"
                )
        checks["frontend_assets"][a_rel] = a_check

    # 4) Verify declared metrics_file exists if specified.
    metrics_rel = manifest["quality_gate"]["numeric"].get("metrics_file")
    if metrics_rel:
        m_path = (root / str(metrics_rel)).resolve()
        if not m_path.is_relative_to(root) or not m_path.is_file():
            errors.append(f"Declared metrics_file missing at {metrics_rel!r}")
        else:
            try:
                json.loads(m_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                errors.append(f"Declared metrics_file {metrics_rel!r} is invalid JSON: {exc}")

    # 5) Optional dual-process numerical parity check.
    numeric_doc: dict[str, Any] | None = None
    quality_gate: dict[str, Any] | None = None

    if reference_npz is not None or gpt_path is not None or sovits_path is not None:
        if reference_npz is not None:
            ref_path = Path(reference_npz).expanduser().resolve()
            if not ref_path.is_file():
                raise FileNotFoundError(f"Reference NPZ not found: {ref_path}")
            # Infer synthetic heuristic from tiny max_new_tokens when checkpoints aren't supplied.
            is_synth = int(manifest["pipeline"]["semantic"]["max_new_tokens"]) <= 128
            try:
                parity_res = runner.run_stage(
                    role="apple_runtime",
                    entrypoint="gsv_apple.cli.pipeline_ops:_worker_coreml_parity",
                    payload={
                        "bundle_dir": str(root),
                        "manifest": manifest,
                        "reference_npz_path": str(ref_path),
                        "synthetic": is_synth,
                        "pytorch_pid": None,
                        "coordinator_pid": os.getpid(),
                        "timeout_s": timeout_s,
                    },
                )
                quality_gate = dict(parity_res.payload["gate"])
                numeric_doc = dict(parity_res.payload["numeric_doc"])
            except (NonFiniteError, ValueError, RuntimeError, StageExecutionError) as exc:
                errors.append(f"Numeric parity check failed: {exc}")
        else:
            if gpt_path is None or sovits_path is None:
                raise ValueError("Both --gpt and --sovits must be provided for PyTorch parity verification")
            ckpt_paths = _build_checkpoint_map(
                gpt_path,
                sovits_path,
                upstream_dir=upstream_dir,
                hubert_path=hubert_path,
                sv_path=sv_path,
            )
            verified_work = (
                ensure_output_outside_git_worktree(work_dir) if work_dir is not None else None
            )

            def _run_dual(active_work: Path) -> None:
                nonlocal quality_gate, numeric_doc
                pt_res = runner.run_stage(
                    role="pytorch",
                    entrypoint="gsv_apple.cli.pipeline_ops:_worker_generate_reference",
                    payload={
                        "checkpoint_paths": ckpt_paths,
                        "manifest": manifest,
                        "bundle_dir": str(root),
                        "strict_upstream": bool(strict_upstream),
                    },
                    work_dir=active_work / "pytorch_ref",
                )
                ref_path = Path(pt_res.payload["reference"]["reference_npz"])
                is_synth = bool(pt_res.payload["synthetic"])
                parity_res = runner.run_stage(
                    role="apple_runtime",
                    entrypoint="gsv_apple.cli.pipeline_ops:_worker_coreml_parity",
                    payload={
                        "bundle_dir": str(root),
                        "manifest": manifest,
                        "reference_npz_path": str(ref_path),
                        "synthetic": is_synth,
                        "pytorch_pid": int(pt_res.pid),
                        "coordinator_pid": os.getpid(),
                        "timeout_s": timeout_s,
                    },
                    work_dir=active_work / "coreml_parity",
                )
                quality_gate = dict(parity_res.payload["gate"])
                numeric_doc = dict(parity_res.payload["numeric_doc"])

            try:
                if verified_work is not None:
                    verified_work.mkdir(parents=True, exist_ok=True)
                    _run_dual(verified_work)
                else:
                    with runner.external_workspace(prefix="gsv_verify_") as tmp_work:
                        _run_dual(tmp_work)
            except (NonFiniteError, ValueError, RuntimeError, StageExecutionError) as exc:
                errors.append(f"Dual-process numeric parity failed: {exc}")

        if quality_gate is not None and quality_gate["numeric"]["status"] != "pass":
            errors.append(
                f"Numeric quality gate failed: {quality_gate['numeric']}"
            )

    result: dict[str, Any] = {
        "ok": len(errors) == 0,
        "bundle_id": manifest["bundle_id"],
        "bundle_dir": str(root),
        "checks": checks,
        "errors": errors,
        "ear_review": "pending" if quality_gate is not None else manifest["quality_gate"]["ear_review"],
    }
    if quality_gate is not None:
        result["quality_gate"] = quality_gate
    if numeric_doc is not None:
        result["numeric"] = numeric_doc
    return result


def run_bundle(
    *,
    source_dir: Path,
    out_dir: Path,
    bundle_id: str | None = None,
    display_name: str | None = None,
    gpt_path: Path | None = None,
    sovits_path: Path | None = None,
    upstream_dir: Path | None = None,
    hubert_path: Path | None = None,
    sv_path: Path | None = None,
    strict_upstream: bool = False,
    ref_audio: Path | None = None,
    ref_text: str | None = None,
    voice_name: str = "default",
    ref_lang: str = "ja",
    voice_args: Sequence[str] = (),
    voices_json: Path | None = None,
    default_voice: str | None = None,
    replace_voices: bool = False,
    dict_dir: Path | None = None,
    no_dict: bool = False,
    user_dict: Path | None = None,
    memory_policy_ref: str | Path | None = None,
    overrides: Sequence[str] = (),
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    src = Path(source_dir).expanduser().resolve()
    dst = ensure_output_outside_git_worktree(out_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Source bundle directory not found: {src}")
    if dst == src:
        raise ValueError("Refusing to repackage bundle in-place; choose a distinct --out directory")

    src_manifest_path = src / "bundle_manifest.json"
    if not src_manifest_path.is_file():
        raise FileNotFoundError(
            f"Source directory {src} does not contain bundle_manifest.json"
        )
    manifest = copy.deepcopy(validate_manifest_file(src_manifest_path, verify_files=True))

    if bundle_id is not None:
        if not _BUNDLE_ID_RE.match(bundle_id):
            raise ValueError(
                f"Invalid --bundle-id {bundle_id!r}: must match ^[a-z0-9][a-z0-9._-]{{0,63}}$"
            )
        manifest["bundle_id"] = bundle_id
    if display_name is not None:
        manifest["display_name"] = display_name

    # Parse any new voices to add/replace.
    new_voice_specs, requested_default = parse_voice_specs(
        ref_audio=ref_audio,
        ref_text=ref_text,
        voice_name=voice_name,
        ref_lang=ref_lang,
        voice_args=voice_args,
        voices_json=voices_json,
        default_voice=default_voice if replace_voices else None,
        allow_empty=True,
    )
    if new_voice_specs and (gpt_path is None or sovits_path is None):
        raise ValueError(
            "Adding new voices during `bundle` requires --gpt and --sovits checkpoints"
        )

    # Validate resulting voice set and explicit default_voice before touching destination.
    candidate_voice_names: set[str] = set()
    if not replace_voices:
        candidate_voice_names.update(manifest["voices"]["prompts"].keys())
    candidate_voice_names.update(v["name"] for v in new_voice_specs)
    if not candidate_voice_names:
        raise ValueError("Repackaged bundle must contain at least one voice prompt")

    if default_voice is not None and default_voice not in candidate_voice_names:
        raise ValueError(
            f"--default-voice {default_voice!r} not found in voices {sorted(candidate_voice_names)}"
        )
    if requested_default is not None and requested_default not in candidate_voice_names:
        raise ValueError(
            f"Requested default voice {requested_default!r} not found in voices {sorted(candidate_voice_names)}"
        )

    # Validate dictionary / user-dict inputs before touching destination.
    resolved_dict_dir: Path | None = None
    resolved_user_dict: Path | None = None
    if dict_dir is not None or user_dict is not None or no_dict:
        resolved_dict_dir, resolved_user_dict = _resolve_dict_and_user_dict(
            dict_dir=dict_dir,
            no_dict=no_dict,
            require_dict=False,
            user_dict=user_dict,
        )

    # Validate memory policy update if provided.
    new_memory_policy: dict[str, Any] | None = None
    if memory_policy_ref is not None:
        raw_pol, _ = load_policy(memory_policy_ref)
        pol = apply_policy_overrides(raw_pol, overrides)
        if "memory" not in pol:
            raise ValueError(f"Policy {memory_policy_ref!r} missing 'memory' section")
        new_memory_policy = policy_to_memory_policy(pol["memory"])
    elif overrides:
        raise ValueError("--set overrides in `bundle` require --memory-policy <preset_or_yaml>")

    staging = _make_sibling_staging_dir(dst)
    try:
        # 1) Copy compiled artifacts WITHOUT recompiling and recompute digests/sizes.
        for art_name, art in manifest["artifacts"].items():
            art_rel = str(art["path"])
            src_art = (src / art_rel).resolve()
            dst_art = staging / art_rel
            dst_art.parent.mkdir(parents=True, exist_ok=True)
            if src_art.is_dir():
                shutil.copytree(src_art, dst_art)
                sha, size = _compute_directory_digest_and_size(dst_art)
            else:
                shutil.copy2(src_art, dst_art)
                sha, size = _sha256_file(dst_art), dst_art.stat().st_size
            art["sha256"] = sha
            art["bytes"] = size

        # 2) Copy existing voices (unless --replace-voices) and extract any new voices.
        prompts_out: dict[str, dict[str, Any]] = {}
        if not replace_voices:
            for v_name, prompt in manifest["voices"]["prompts"].items():
                src_bin = (src / str(prompt["path"])).resolve()
                dst_bin = staging / str(prompt["path"])
                dst_bin.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_bin, dst_bin)
                copied = copy.deepcopy(prompt)
                copied["sha256"] = _sha256_file(dst_bin)
                copied["bytes"] = dst_bin.stat().st_size
                prompts_out[v_name] = copied

        if new_voice_specs:
            assert gpt_path is not None and sovits_path is not None
            ckpt_paths = _build_checkpoint_map(
                gpt_path,
                sovits_path,
                upstream_dir=upstream_dir,
                hubert_path=hubert_path,
                sv_path=sv_path,
            )
            runner = SubprocessStageRunner(default_timeout_s=timeout_s)
            res = runner.run_stage(
                role="pytorch",
                entrypoint="gsv_apple.cli.pipeline_ops:_worker_extract_voices",
                payload={
                    "checkpoint_paths": ckpt_paths,
                    "dest_dir": str(staging),
                    "strict_upstream": bool(strict_upstream),
                    "dict_dir": str(resolved_dict_dir) if resolved_dict_dir else None,
                    "user_dict": str(resolved_user_dict) if resolved_user_dict else None,
                    "voice_specs": new_voice_specs,
                },
            )
            for v_name, desc in res.payload["voice_prompts"].items():
                prompts_out[v_name] = dict(desc)

        if not prompts_out:
            raise ValueError("Repackaged bundle must contain at least one voice prompt")

        if default_voice is not None:
            final_default_voice = default_voice
        elif requested_default is not None:
            final_default_voice = requested_default
        elif manifest["voices"]["default_voice"] in prompts_out:
            final_default_voice = str(manifest["voices"]["default_voice"])
        else:
            final_default_voice = next(iter(prompts_out))
        if final_default_voice not in prompts_out:
            raise ValueError(
                f"Default voice {final_default_voice!r} not found in voices {sorted(prompts_out)}"
            )
        manifest["voices"]["default_voice"] = final_default_voice
        manifest["voices"]["prompts"] = prompts_out
        voice_headroom, warnings = evaluate_manifest_voice_headroom(manifest)

        # 3) Copy or update frontend assets (dictionary / user.dict).
        src_frontend_dir = src / "frontend"
        dst_frontend_dir = staging / "frontend"
        if no_dict:
            if resolved_user_dict is not None:
                dst_frontend_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(resolved_user_dict, dst_frontend_dir / "user.dict")
        else:
            if src_frontend_dir.is_dir():
                shutil.copytree(src_frontend_dir, dst_frontend_dir)
            if resolved_dict_dir is not None or resolved_user_dict is not None:
                _bundle_frontend_assets(
                    staging,
                    dict_dir=resolved_dict_dir,
                    user_dict=resolved_user_dict,
                )

        frontend_assets: list[dict[str, Any]] = []
        if dst_frontend_dir.is_dir():
            for item in sorted(dst_frontend_dir.rglob("*")):
                if not item.is_file() or item.name == ".DS_Store":
                    continue
                frontend_assets.append(
                    {
                        "path": item.relative_to(staging).as_posix(),
                        "sha256": _sha256_file(item),
                        "bytes": item.stat().st_size,
                    }
                )
        frontend_assets.sort(key=lambda entry: entry["path"])
        if frontend_assets:
            manifest["frontend"]["assets"] = frontend_assets
        else:
            manifest["frontend"].pop("assets", None)

        # 4) Copy metrics file if present in source bundle.
        metrics_rel = manifest["quality_gate"]["numeric"].get("metrics_file")
        if metrics_rel:
            src_metrics = (src / str(metrics_rel)).resolve()
            if src_metrics.is_file():
                dst_metrics = staging / str(metrics_rel)
                dst_metrics.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_metrics, dst_metrics)

        # 5) Apply memory policy update if requested.
        if new_memory_policy is not None:
            manifest["memory_policy"] = new_memory_policy

        # 6) Two-ruler separation: always reset ear_review to "pending" on repackage.
        manifest["quality_gate"]["ear_review"] = "pending"
        manifest["quality_gate"].pop("reviewed_at", None)

        manifest["provenance"]["tool_version"] = f"gsv-apple {__version__}"
        manifest["provenance"]["created_at"] = _utc_now_rfc3339()

        staged_manifest_path = staging / "bundle_manifest.json"
        validate_manifest(manifest, bundle_dir=staging, verify_files=True)
        staged_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        validate_manifest_file(staged_manifest_path, verify_files=True)

        _commit_staged_dir(staging, dst)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    manifest_path = dst / "bundle_manifest.json"
    return {
        "ok": True,
        "bundle_id": manifest["bundle_id"],
        "bundle_dir": str(dst),
        "manifest_path": str(manifest_path),
        "voices": sorted(prompts_out.keys()),
        "default_voice": final_default_voice,
        "voice_headroom": voice_headroom,
        "warnings": warnings,
        "frontend_assets_count": len(frontend_assets),
        "memory_policy": manifest["memory_policy"],
        "ear_review": manifest["quality_gate"]["ear_review"],
        "bundle_bytes": _directory_total_bytes(dst),
    }

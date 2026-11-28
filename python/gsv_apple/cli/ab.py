from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import struct
from typing import Any, Mapping, Sequence
import uuid

import numpy as np

from gsv_apple import __version__
from gsv_apple.cli.pipeline_ops import (
    DEFAULT_MAX_TOKENS_PER_PHONE,
    compute_safe_max_target_phones,
)
from gsv_apple.core.contract import (
    ensure_output_outside_git_worktree,
    validate_manifest_file,
)
from gsv_apple.core.metrics import QualityGate
from gsv_apple.core.process_runner import StageExecutionError, SubprocessStageRunner


_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_VALID_PREFERENCES = frozenset({"A", "B", "tie"})
_DEVICE_STANDARD_FIELDS = (
    "device",
    "os_version",
    "ttfa_ms",
    "rtf",
    "peak_rss_mb",
    "phys_footprint_mb",
)

DEFAULT_AB_CASES: tuple[dict[str, str], ...] = (
    {
        "case_id": "T1",
        "tag": "short_ttfa",
        "language": "ja",
        "text": "こんにちは。音声合成のテストを開始します。",
    },
    {
        "case_id": "T2",
        "tag": "medium_dialogue",
        "language": "ja",
        "text": "今日は朝からよく晴れていて、午後も穏やかな風が続きます。散歩に出かけるにはちょうど良い天気です。",
    },
    {
        "case_id": "T3",
        "tag": "numbers_units",
        "language": "ja",
        "text": "サンプリング周波数は32000Hz、音声品質スコアは98.5パーセント、処理時間はおよそ0.42秒です。",
    },
    {
        "case_id": "T4",
        "tag": "prosody_question",
        "language": "ja",
        "text": "えっ、本当に端末の中だけで動いているんですか？ネットワークなしでも、はっきり聞こえてすごいですね！",
    },
    {
        "case_id": "T5",
        "tag": "long_multi_window",
        "language": "ja",
        "text": "このテスト文章は、長い発話で複数のスライドウィンドウが途切れなく接続されるかを確認するためのものです。端末上のニューラルエンジンとGPUが協調して波形を生成し、継ぎ目のない自然な音声出力と安定したメモリ使用量を維持できるか検証します。",
    },
)


def _utc_now_rfc3339() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    verified = ensure_output_outside_git_worktree(path)
    verified.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = verified.parent / f".{verified.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, verified)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{label} at {path} must be a JSON object")
    return data


def _validate_slug(value: str, label: str) -> str:
    if _SLUG_RE.match(value) is None:
        raise ValueError(
            f"Invalid {label} {value!r}; expected 1-64 characters matching [A-Za-z0-9._-]"
        )
    return value


def _default_session_root() -> Path:
    env_root = os.environ.get("GSV_OUTPUT_ROOT") or os.environ.get("GSV_CACHE_DIR")
    if env_root:
        return Path(env_root).expanduser() / "ab-sessions"
    return Path.home() / "Library" / "Application Support" / "gsv-apple" / "ab-sessions"


def _resolve_bundle_dir(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if resolved.is_file() and resolved.name == "bundle_manifest.json":
        return resolved.parent
    return resolved


def _dir_total_bytes(root: Path) -> int:
    total = 0
    for item in root.rglob("*"):
        if item.is_file() and item.name != ".DS_Store":
            total += item.stat().st_size
    return total


def _load_cases(cases_path: Path | None) -> list[dict[str, Any]]:
    if cases_path is None:
        return [dict(item) for item in DEFAULT_AB_CASES]

    resolved = cases_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Cases file not found: {resolved}")

    cases: list[dict[str, Any]] = []
    if resolved.suffix.lower() == ".json":
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        items = raw.get("cases") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            raise ValueError("JSON cases file must be a list or an object with a 'cases' list")
        for idx, entry in enumerate(items, start=1):
            if isinstance(entry, str):
                text = entry.strip()
                if not text:
                    continue
                cases.append({"case_id": f"C{idx:02d}", "text": text, "language": "ja"})
            elif isinstance(entry, dict):
                raw_id = entry.get("case_id") or entry.get("id") or f"C{idx:02d}"
                cid = _validate_slug(str(raw_id), "case_id")
                text = str(entry.get("text", "")).strip()
                if not text and "phone_ids" not in entry and "segments" not in entry:
                    raise ValueError(f"Case {cid!r} must provide 'text', 'phone_ids', or 'segments'")
                item: dict[str, Any] = {
                    "case_id": cid,
                    "text": text,
                    "language": str(entry.get("language", "ja")),
                }
                if entry.get("tag"):
                    item["tag"] = str(entry["tag"])
                if "phone_ids" in entry and entry["phone_ids"] is not None:
                    item["phone_ids"] = [int(x) for x in entry["phone_ids"]]
                if "segments" in entry and entry["segments"] is not None:
                    item["segments"] = [[int(x) for x in seg] for seg in entry["segments"]]
                cases.append(item)
            else:
                raise ValueError(f"Unsupported case entry type at index {idx - 1}: {type(entry).__name__}")
    else:
        for line in resolved.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            cases.append(
                {
                    "case_id": f"C{len(cases) + 1:02d}",
                    "text": stripped,
                    "language": "ja",
                }
            )

    if not cases:
        raise ValueError(f"No usable cases found in {resolved}")

    seen_ids: set[str] = set()
    for case in cases:
        cid = _validate_slug(str(case["case_id"]), "case_id")
        if cid in seen_ids:
            raise ValueError(f"Duplicate case_id {cid!r} in cases list")
        seen_ids.add(cid)
    return cases


def _validate_wav_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing WAV file: {path}")
    raw = path.read_bytes()
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Invalid RIFF/WAVE header in {path.name}")

    fmt_info: tuple[int, int, int, int] | None = None
    data_payload: bytes | None = None
    pos = 12
    while pos + 8 <= len(raw):
        chunk_id = raw[pos : pos + 4]
        (chunk_size,) = struct.unpack("<I", raw[pos + 4 : pos + 8])
        chunk_start = pos + 8
        chunk_end = chunk_start + chunk_size
        if chunk_end > len(raw):
            raise ValueError(f"Truncated WAV chunk {chunk_id!r} in {path.name}")
        if chunk_id == b"fmt ":
            if chunk_size < 16:
                raise ValueError(f"Malformed WAV fmt chunk in {path.name}")
            audio_fmt, channels, sample_rate, _byte_rate, _block_align, bits = struct.unpack(
                "<HHIIHH", raw[chunk_start : chunk_start + 16]
            )
            fmt_info = (int(audio_fmt), int(channels), int(sample_rate), int(bits))
        elif chunk_id == b"data":
            data_payload = raw[chunk_start:chunk_end]
        # RIFF chunks are 2-byte aligned.
        pos = chunk_end + (chunk_size & 1)

    if fmt_info is None or data_payload is None:
        raise ValueError(f"WAV file {path.name} missing fmt or data chunk")

    audio_fmt, channels, sample_rate, bits = fmt_info
    if channels < 1 or sample_rate <= 0 or bits not in (8, 16, 24, 32, 64):
        raise ValueError(
            f"Unsupported WAV format in {path.name}: fmt={audio_fmt}, ch={channels}, sr={sample_rate}, bits={bits}"
        )
    bytes_per_sample = bits // 8
    frame_bytes = channels * bytes_per_sample
    if len(data_payload) == 0 or (len(data_payload) % frame_bytes) != 0:
        raise ValueError(
            f"Empty or misaligned WAV audio data in {path.name} ({len(data_payload)} bytes)"
        )
    num_frames = len(data_payload) // frame_bytes

    if audio_fmt == 1:
        if bits not in (8, 16, 24, 32):
            raise ValueError(f"Unsupported PCM bit depth {bits} in {path.name}")
        all_finite = True
    elif audio_fmt == 3:
        if bits == 32:
            samples = np.frombuffer(data_payload, dtype="<f4")
        elif bits == 64:
            samples = np.frombuffer(data_payload, dtype="<f8")
        else:
            raise ValueError(f"Unsupported IEEE float bit depth {bits} in {path.name}")
        all_finite = bool(samples.size > 0 and np.all(np.isfinite(samples)))
        if not all_finite:
            raise ValueError(f"Non-finite audio samples (NaN/Inf) in {path.name}")
    else:
        raise ValueError(f"Unsupported WAV compression format {audio_fmt} in {path.name}")

    return {
        "sample_rate": sample_rate,
        "channels": channels,
        "bits_per_sample": bits,
        "num_samples": num_frames,
        "audio_duration_s": round(float(num_frames) / float(sample_rate), 4),
        "all_finite": all_finite,
        "sha256": _sha256_file(path),
        "bytes": len(raw),
    }


def _normalize_device_metrics(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {
            "status": "unmeasured",
            **{field: "unmeasured" for field in _DEVICE_STANDARD_FIELDS},
        }
    resolved = path.expanduser().resolve()
    raw = _read_json_object(resolved, "device metrics JSON")
    out: dict[str, Any] = {"status": "measured"}
    for field in _DEVICE_STANDARD_FIELDS:
        out[field] = raw[field] if field in raw and raw[field] is not None else "unmeasured"
    for k, v in raw.items():
        if k not in out:
            out[k] = v
    return out


def _extract_six_dimensions(manifest: Mapping[str, Any]) -> dict[str, Any]:
    rp = manifest["resolved_policy"]
    pipe = manifest["pipeline"]
    artifacts = manifest["artifacts"]

    buckets_dim: dict[str, Any] = {
        "resolved_policy": rp["buckets"],
        "semantic_prefill": pipe["semantic"]["prefill_buckets"],
    }
    if "acoustic" in pipe:
        buckets_dim["acoustic"] = pipe["acoustic"]["buckets"]
    if "encoder" in pipe:
        buckets_dim["encoder"] = pipe["encoder"]["buckets"]

    voc_dim = {
        "resolved_policy": rp["vocoder_window"],
        "pipeline": pipe["vocoder"]["window"],
        "receptive_field_frames": pipe["vocoder"]["receptive_field_frames"],
    }

    prec_dim = {
        "resolved_policy": rp["precision"],
        "artifacts": {
            k: {
                "precision": v["precision"],
                "quantization": v.get("quantization"),
            }
            for k, v in sorted(artifacts.items())
        },
    }

    cu_dim = {
        "resolved_policy": rp["compute_units"],
        "artifacts": {k: v["compute_units"] for k, v in sorted(artifacts.items())},
    }

    cfm_dim = {
        "family": manifest["family"],
        "backend": manifest["backend"],
        "resolved_policy": rp.get("cfm"),
        "pipeline": pipe.get("cfm"),
    }

    return {
        "buckets": buckets_dim,
        "vocoder_window": voc_dim,
        "precision": prec_dim,
        "compute_units": cu_dim,
        "memory_policy": manifest["memory_policy"],
        "cfm": cfm_dim,
    }


def _build_config_diff(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    base_dims = _extract_six_dimensions(baseline)
    cand_dims = _extract_six_dimensions(candidate)
    dimensions: dict[str, Any] = {}
    changed: list[str] = []
    for dim_name in ("buckets", "vocoder_window", "precision", "compute_units", "memory_policy", "cfm"):
        is_changed = base_dims[dim_name] != cand_dims[dim_name]
        if is_changed:
            changed.append(dim_name)
        dimensions[dim_name] = {
            "changed": is_changed,
            "baseline": base_dims[dim_name],
            "candidate": cand_dims[dim_name],
        }
    return {
        "changed_dimensions": changed,
        "dimensions": dimensions,
    }


def _build_size_comparison(
    baseline_dir: Path,
    baseline_manifest: Mapping[str, Any],
    candidate_dir: Path,
    candidate_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    base_total = _dir_total_bytes(baseline_dir)
    cand_total = _dir_total_bytes(candidate_dir)
    delta = cand_total - base_total
    delta_pct = round((delta / base_total) * 100.0, 2) if base_total > 0 else 0.0

    all_art_names = sorted(
        set(baseline_manifest["artifacts"].keys()) | set(candidate_manifest["artifacts"].keys())
    )
    by_artifact: dict[str, Any] = {}
    for name in all_art_names:
        b_bytes = int(baseline_manifest["artifacts"].get(name, {}).get("bytes", 0))
        c_bytes = int(candidate_manifest["artifacts"].get(name, {}).get("bytes", 0))
        by_artifact[name] = {
            "baseline_bytes": b_bytes,
            "candidate_bytes": c_bytes,
            "delta_bytes": c_bytes - b_bytes,
        }

    return {
        "baseline_bytes": base_total,
        "candidate_bytes": cand_total,
        "delta_bytes": delta,
        "delta_pct": delta_pct,
        "by_artifact": by_artifact,
    }


def _compute_max_target_phones(
    manifest: Mapping[str, Any],
    voice_name: str,
    *,
    max_tokens_per_phone: float = DEFAULT_MAX_TOKENS_PER_PHONE,
) -> int:
    pipeline = manifest["pipeline"]
    sem_cfg = pipeline["semantic"]
    artifacts = manifest["artifacts"]
    sem_art = artifacts[sem_cfg["artifact"]]
    max_prefill = max(int(b) for b in sem_cfg["prefill_buckets"])
    kv_capacity = int(sem_art.get("state", {}).get("kv_capacity", max(1024, max_prefill)))
    max_new_tokens = int(sem_cfg["max_new_tokens"])
    if "acoustic" in pipeline:
        max_acoustic = max(int(b) for b in pipeline["acoustic"]["buckets"])
    else:
        max_acoustic = max_new_tokens

    prompt_tensors = manifest["voices"]["prompts"][voice_name]["tensors"]
    prompt_phone_count = int(math.prod(int(d) for d in prompt_tensors["prompt_phone_ids"]["shape"]))
    prompt_code_count = int(math.prod(int(d) for d in prompt_tensors["prompt_codes"]["shape"]))
    ref_total = max(0, prompt_phone_count) + max(0, prompt_code_count)

    budget = compute_safe_max_target_phones(
        prompt_phone_count=prompt_phone_count,
        prompt_code_count=prompt_code_count,
        max_prefill=max_prefill,
        kv_capacity=kv_capacity,
        max_acoustic=max_acoustic,
        max_new_tokens=max_new_tokens,
        max_tokens_per_phone=max_tokens_per_phone,
    )
    if budget <= 0:
        raise ValueError(
            f"Bundle {manifest['bundle_id']!r} voice {voice_name!r} has non-positive "
            f"safe_max_target_phones={budget} (max_acoustic={max_acoustic}, "
            f"max_prefill={max_prefill}, kv_capacity={kv_capacity}, "
            f"max_new_tokens={max_new_tokens}, ref_total={ref_total}, "
            f"max_tokens_per_phone={max_tokens_per_phone})"
        )
    return int(budget)


def _discover_bundle_frontend_assets(bundle_dir: Path) -> tuple[Path | None, Path | None]:
    fe_dir = bundle_dir / "frontend"
    dict_candidate = fe_dir / "open_jtalk_dic_utf_8-1.11"
    dict_dir = dict_candidate.resolve() if (dict_candidate / "sys.dic").is_file() else None
    user_dict_candidate = fe_dir / "user.dict"
    user_dict = user_dict_candidate.resolve() if user_dict_candidate.is_file() else None
    return dict_dir, user_dict


def _resolve_case_segments_for_bundle(
    cases: Sequence[Mapping[str, Any]],
    *,
    bundle_dir: Path,
    manifest: Mapping[str, Any],
    voice_name: str,
) -> tuple[list[list[list[int]]], dict[str, Any]]:
    needs_frontend = any(
        ("segments" not in c or c["segments"] is None)
        and ("phone_ids" not in c or c["phone_ids"] is None)
        for c in cases
    )
    frontend = None
    max_target_phones: int | None = None
    dict_dir: Path | None = None
    user_dict: Path | None = None
    if needs_frontend:
        max_target_phones = _compute_max_target_phones(manifest, voice_name)
        dict_dir, user_dict = _discover_bundle_frontend_assets(bundle_dir)
        try:
            from gsv_apple.plugins.frontend_ja_openjtalk import JapaneseOpenJTalkFrontendPlugin

            frontend = JapaneseOpenJTalkFrontendPlugin(
                dict_dir=dict_dir,
                user_dict=user_dict,
                max_target_phones=max_target_phones,
            )
        except Exception as exc:
            raise RuntimeError(
                "Text cases without precomputed 'phone_ids'/'segments' require "
                f"gsv_apple.plugins.frontend_ja_openjtalk (pyopenjtalk): {exc}"
            ) from exc

    resolved: list[list[list[int]]] = []
    for case in cases:
        if "segments" in case and case["segments"] is not None:
            segs = [[int(x) for x in seg] for seg in case["segments"] if seg]
        elif "phone_ids" in case and case["phone_ids"] is not None:
            segs = [[int(x) for x in case["phone_ids"]]]
        else:
            assert frontend is not None
            fe_segs = frontend.text_to_segments(
                str(case["text"]),
                language=str(case.get("language", "ja")),
            )
            segs = [[int(x) for x in seg.phone_ids] for seg in fe_segs if seg.phone_ids]
        if not segs or any(len(s) == 0 for s in segs):
            raise ValueError(f"Case {case['case_id']!r} produced empty phoneme sequence")
        resolved.append(segs)

    fe_meta = {
        "used_frontend": needs_frontend,
        "max_target_phones": max_target_phones,
        "bundle_dict_used": dict_dir is not None,
        "bundle_user_dict_used": user_dict is not None,
    }
    return resolved, fe_meta


def _summarize_synth_side(
    stage_pid: int,
    stage_duration_ms: float,
    worker_payload: Mapping[str, Any],
    session_dir: Path,
) -> dict[str, Any]:
    raw_cases = list(worker_payload.get("cases", []))
    sanitized_cases: list[dict[str, Any]] = []
    warm_ttfa: list[float] = []
    warm_rtf: list[float] = []
    for item in raw_cases:
        wav_abs = Path(item["wav_path"]).resolve()
        try:
            rel_wav = wav_abs.relative_to(session_dir).as_posix()
        except ValueError:
            rel_wav = wav_abs.name
        entry = {k: v for k, v in item.items() if k != "wav_path"}
        entry["wav_relpath"] = rel_wav
        sanitized_cases.append(entry)
        if item.get("warm_state") == "warm":
            if item.get("ttfa_ms") is not None:
                warm_ttfa.append(float(item["ttfa_ms"]))
            if item.get("rtf") is not None:
                warm_rtf.append(float(item["rtf"]))

    cold_case = sanitized_cases[0] if sanitized_cases else None
    warm_summary: dict[str, Any] = {
        "count": len(warm_ttfa),
        "mean_ttfa_ms": round(sum(warm_ttfa) / len(warm_ttfa), 3) if warm_ttfa else "unmeasured",
        "mean_rtf": round(sum(warm_rtf) / len(warm_rtf), 4) if warm_rtf else "unmeasured",
    }
    return {
        "worker_pid": int(stage_pid),
        "stage_duration_ms": round(float(stage_duration_ms), 3),
        "peak_rss_mb": worker_payload.get("peak_rss_mb", "unmeasured"),
        "cold_case": cold_case,
        "warm_summary": warm_summary,
        "cases": sanitized_cases,
    }


def _record_failed_session(
    *,
    session_dir: Path,
    session_id: str,
    created_at: str,
    seed: int,
    cases: Sequence[Mapping[str, Any]],
    baseline_usable: bool,
    failures: Sequence[Mapping[str, Any]],
    reason: str,
) -> None:
    session_doc = {
        "schema": "gsv-ab-session/1.0",
        "session_id": session_id,
        "created_at": created_at,
        "updated_at": _utc_now_rfc3339(),
        "seed": int(seed),
        "status": "failed",
        "case_ids": [str(c["case_id"]) for c in cases],
        "labels": {},
        "revealed": False,
        "revealed_at": None,
        "decision": None,
        "baseline_usable": bool(baseline_usable),
        "failure_reason": reason,
        "failures": list(failures),
    }
    _write_json_atomic(session_dir / "session.json", session_doc)


def _select_voice(
    manifest: Mapping[str, Any],
    requested_voice: str | None,
    side_label: str,
) -> str:
    prompts = manifest["voices"]["prompts"]
    if requested_voice is not None:
        if requested_voice not in prompts:
            raise ValueError(
                f"Voice {requested_voice!r} not found in {side_label} bundle "
                f"(available: {sorted(prompts.keys())})"
            )
        return requested_voice
    return str(manifest["voices"]["default_voice"])


def _handle_create(args: argparse.Namespace) -> dict[str, Any]:
    baseline_dir = _resolve_bundle_dir(Path(args.baseline))
    candidate_dir = _resolve_bundle_dir(Path(args.candidate))
    seed = int(args.seed)
    created_at = _utc_now_rfc3339()

    if args.session_id:
        session_id = _validate_slug(str(args.session_id), "session_id")
    else:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        session_id = f"ab-{stamp}-{uuid.uuid4().hex[:6]}"

    raw_out = Path(args.out) if args.out else (_default_session_root() / session_id)
    session_dir = ensure_output_outside_git_worktree(raw_out)
    if (session_dir / "session.json").exists():
        raise ValueError(f"A/B session already exists at {session_dir}; choose a fresh --out or --session-id")

    use_synth = bool(args.synthesize)
    has_audio_dirs = bool(args.baseline_audio_dir or args.candidate_audio_dir)
    if use_synth == has_audio_dirs:
        raise ValueError(
            "Specify either --synthesize OR both --baseline-audio-dir and --candidate-audio-dir"
        )
    if has_audio_dirs and (not args.baseline_audio_dir or not args.candidate_audio_dir):
        raise ValueError("Both --baseline-audio-dir and --candidate-audio-dir are required together")

    baseline_manifest_path = baseline_dir / "bundle_manifest.json"
    candidate_manifest_path = candidate_dir / "bundle_manifest.json"
    baseline_manifest = validate_manifest_file(baseline_manifest_path)
    candidate_manifest = validate_manifest_file(candidate_manifest_path)

    base_voice = _select_voice(baseline_manifest, args.voice, "baseline")
    cand_voice = _select_voice(candidate_manifest, args.voice, "candidate")

    cases = _load_cases(Path(args.cases) if args.cases else None)
    device_base = _normalize_device_metrics(
        Path(args.device_metrics_baseline) if args.device_metrics_baseline else None
    )
    device_cand = _normalize_device_metrics(
        Path(args.device_metrics_candidate) if args.device_metrics_candidate else None
    )

    session_dir.mkdir(parents=True, exist_ok=True)
    case_seeds = {str(c["case_id"]): seed + idx for idx, c in enumerate(cases)}

    base_wavs: dict[str, Path] = {}
    cand_wavs: dict[str, Path] = {}
    mac_metrics: dict[str, Any]

    if use_synth:
        try:
            base_segments, base_fe_meta = _resolve_case_segments_for_bundle(
                cases,
                bundle_dir=baseline_dir,
                manifest=baseline_manifest,
                voice_name=base_voice,
            )
        except Exception as exc:
            _record_failed_session(
                session_dir=session_dir,
                session_id=session_id,
                created_at=created_at,
                seed=seed,
                cases=cases,
                baseline_usable=False,
                failures=[{"side": "baseline_frontend", "error": str(exc)}],
                reason=f"Baseline frontend phoneme preparation failed: {exc}",
            )
            raise

        try:
            cand_segments, cand_fe_meta = _resolve_case_segments_for_bundle(
                cases,
                bundle_dir=candidate_dir,
                manifest=candidate_manifest,
                voice_name=cand_voice,
            )
        except Exception as exc:
            _record_failed_session(
                session_dir=session_dir,
                session_id=session_id,
                created_at=created_at,
                seed=seed,
                cases=cases,
                baseline_usable=True,
                failures=[{"side": "candidate_frontend", "error": str(exc)}],
                reason=f"Candidate frontend phoneme preparation failed: {exc}",
            )
            raise

        base_worker_cases = [
            {
                "case_id": str(c["case_id"]),
                "text": str(c["text"]),
                "segments": segs,
                "seed": case_seeds[str(c["case_id"])],
            }
            for c, segs in zip(cases, base_segments)
        ]
        cand_worker_cases = [
            {
                "case_id": str(c["case_id"]),
                "text": str(c["text"]),
                "segments": segs,
                "seed": case_seeds[str(c["case_id"])],
            }
            for c, segs in zip(cases, cand_segments)
        ]

        runner = SubprocessStageRunner(default_timeout_s=600.0)
        raw_base_dir = ensure_output_outside_git_worktree(session_dir / "raw" / "baseline")
        raw_cand_dir = ensure_output_outside_git_worktree(session_dir / "raw" / "candidate")
        worker_tmp = ensure_output_outside_git_worktree(session_dir / ".worker_tmp")
        worker_tmp.mkdir(parents=True, exist_ok=True)

        sampler_overrides: dict[str, Any] = {}
        for opt_key in ("top_k", "top_p", "temperature", "repetition_penalty", "max_new_tokens", "min_tokens"):
            val = getattr(args, opt_key, None)
            if val is not None:
                sampler_overrides[opt_key] = val

        failures: list[dict[str, Any]] = []
        base_stage = None
        cand_stage = None

        try:
            try:
                base_stage = runner.run_stage(
                    role="apple_runtime",
                    entrypoint="gsv_apple.cli.synth_worker:synthesize_bundle_cases",
                    payload={
                        "bundle_dir": str(baseline_dir),
                        "output_dir": str(raw_base_dir),
                        "voice": base_voice,
                        "cases": base_worker_cases,
                        **sampler_overrides,
                    },
                    work_dir=worker_tmp,
                )
            except (StageExecutionError, Exception) as exc:
                failures.append({"side": "baseline", "error": str(exc)})

            try:
                cand_stage = runner.run_stage(
                    role="apple_runtime",
                    entrypoint="gsv_apple.cli.synth_worker:synthesize_bundle_cases",
                    payload={
                        "bundle_dir": str(candidate_dir),
                        "output_dir": str(raw_cand_dir),
                        "voice": cand_voice,
                        "cases": cand_worker_cases,
                        **sampler_overrides,
                    },
                    work_dir=worker_tmp,
                )
            except (StageExecutionError, Exception) as exc:
                failures.append({"side": "candidate", "error": str(exc)})
        finally:
            shutil.rmtree(worker_tmp, ignore_errors=True)

        if failures or base_stage is None or cand_stage is None:
            reason = "; ".join(f"{f['side']}: {f['error']}" for f in failures)
            _record_failed_session(
                session_dir=session_dir,
                session_id=session_id,
                created_at=created_at,
                seed=seed,
                cases=cases,
                baseline_usable=(base_stage is not None),
                failures=failures,
                reason=f"Mac audition synthesis failed: {reason}",
            )
            raise RuntimeError(f"Mac audition synthesis failed: {reason}")

        for item in base_stage.payload["cases"]:
            base_wavs[str(item["case_id"])] = Path(item["wav_path"])
        for item in cand_stage.payload["cases"]:
            cand_wavs[str(item["case_id"])] = Path(item["wav_path"])

        base_summary = _summarize_synth_side(
            base_stage.pid, base_stage.duration_ms, base_stage.payload, session_dir
        )
        base_summary["frontend"] = base_fe_meta
        cand_summary = _summarize_synth_side(
            cand_stage.pid, cand_stage.duration_ms, cand_stage.payload, session_dir
        )
        cand_summary["frontend"] = cand_fe_meta

        mac_metrics = {
            "mode": "synthesized",
            "baseline": base_summary,
            "candidate": cand_summary,
        }
    else:
        base_audio_dir = Path(args.baseline_audio_dir).expanduser().resolve()
        cand_audio_dir = Path(args.candidate_audio_dir).expanduser().resolve()
        failures = []
        base_case_stats: list[dict[str, Any]] = []
        cand_case_stats: list[dict[str, Any]] = []
        baseline_all_ok = True

        for case in cases:
            cid = str(case["case_id"])
            b_path = base_audio_dir / f"{cid}.wav"
            c_path = cand_audio_dir / f"{cid}.wav"
            try:
                b_info = _validate_wav_file(b_path)
                base_wavs[cid] = b_path
                base_case_stats.append({"case_id": cid, **b_info})
            except Exception as exc:
                baseline_all_ok = False
                failures.append({"side": "baseline", "case_id": cid, "error": str(exc)})

            try:
                c_info = _validate_wav_file(c_path)
                cand_wavs[cid] = c_path
                cand_case_stats.append({"case_id": cid, **c_info})
            except Exception as exc:
                failures.append({"side": "candidate", "case_id": cid, "error": str(exc)})

        if failures:
            reason = "; ".join(
                f"{f['side']}[{f.get('case_id', '?')}]: {f['error']}" for f in failures
            )
            _record_failed_session(
                session_dir=session_dir,
                session_id=session_id,
                created_at=created_at,
                seed=seed,
                cases=cases,
                baseline_usable=baseline_all_ok,
                failures=failures,
                reason=f"Audio pair validation failed: {reason}",
            )
            raise ValueError(f"Audio pair validation failed: {reason}")

        mac_metrics = {
            "mode": "imported_wav",
            "baseline": {
                "warm_state": "unmeasured",
                "ttfa_ms": "unmeasured",
                "rtf": "unmeasured",
                "peak_rss_mb": "unmeasured",
                "cases": base_case_stats,
            },
            "candidate": {
                "warm_state": "unmeasured",
                "ttfa_ms": "unmeasured",
                "rtf": "unmeasured",
                "peak_rss_mb": "unmeasured",
                "cases": cand_case_stats,
            },
        }

    # Deterministic per-case A/B randomization independent of synthesis mode.
    rng = np.random.default_rng(seed)
    blind_dir = ensure_output_outside_git_worktree(session_dir / "blind")
    blind_dir.mkdir(parents=True, exist_ok=True)

    assignment: dict[str, dict[str, str]] = {}
    blind_cases: list[dict[str, Any]] = []
    for case in cases:
        cid = str(case["case_id"])
        flip = int(rng.integers(0, 2))
        if flip == 0:
            side_map = {"A": "baseline", "B": "candidate"}
            src_a, src_b = base_wavs[cid], cand_wavs[cid]
        else:
            side_map = {"A": "candidate", "B": "baseline"}
            src_a, src_b = cand_wavs[cid], base_wavs[cid]
        assignment[cid] = side_map

        dst_a = ensure_output_outside_git_worktree(blind_dir / f"{cid}_A.wav")
        dst_b = ensure_output_outside_git_worktree(blind_dir / f"{cid}_B.wav")
        shutil.copy2(src_a, dst_a)
        shutil.copy2(src_b, dst_b)

        blind_entry: dict[str, Any] = {
            "case_id": cid,
            "text": str(case["text"]),
            "audio_a": f"blind/{cid}_A.wav",
            "audio_b": f"blind/{cid}_B.wav",
        }
        if case.get("tag"):
            blind_entry["tag"] = str(case["tag"])
        blind_cases.append(blind_entry)

    # blind_manifest.json intentionally omits side mappings, bundle IDs, and config diffs.
    blind_manifest = {
        "schema": "gsv-ab-blind/1.0",
        "session_id": session_id,
        "created_at": created_at,
        "seed": seed,
        "cases": blind_cases,
    }
    _write_json_atomic(session_dir / "blind_manifest.json", blind_manifest)

    config_diff = _build_config_diff(baseline_manifest, candidate_manifest)
    size_cmp = _build_size_comparison(
        baseline_dir, baseline_manifest, candidate_dir, candidate_manifest
    )

    sealed_key = {
        "schema": "gsv-ab-sealed/1.0",
        "session_id": session_id,
        "created_at": created_at,
        "seed": seed,
        "tool_version": f"gsv-apple {__version__}",
        "host": {
            "platform": platform.system(),
            "macos_version": platform.mac_ver()[0] or platform.release(),
            "arch": platform.machine(),
            "python": platform.python_version(),
        },
        "baseline": {
            "bundle_id": baseline_manifest["bundle_id"],
            "bundle_dir": str(baseline_dir),
            "manifest_sha256": _sha256_file(baseline_manifest_path),
            "policy_sha256": baseline_manifest["resolved_policy"]["policy_sha256"],
            "source_sha256": baseline_manifest["provenance"]["source_sha256"],
            "voice": base_voice,
            "quality_gate": baseline_manifest["quality_gate"],
            "total_bytes": size_cmp["baseline_bytes"],
        },
        "candidate": {
            "bundle_id": candidate_manifest["bundle_id"],
            "bundle_dir": str(candidate_dir),
            "manifest_sha256": _sha256_file(candidate_manifest_path),
            "policy_sha256": candidate_manifest["resolved_policy"]["policy_sha256"],
            "source_sha256": candidate_manifest["provenance"]["source_sha256"],
            "voice": cand_voice,
            "quality_gate": candidate_manifest["quality_gate"],
            "total_bytes": size_cmp["candidate_bytes"],
        },
        "assignment": assignment,
        "case_seeds": case_seeds,
        "config_diff": config_diff,
        "bundle_size_comparison": size_cmp,
        "numeric_gate_comparison": {
            "baseline": baseline_manifest["quality_gate"],
            "candidate": candidate_manifest["quality_gate"],
        },
        "mac_audition_metrics": mac_metrics,
        "device_metrics": {
            "baseline": device_base,
            "candidate": device_cand,
        },
    }
    _write_json_atomic(session_dir / "sealed_key.json", sealed_key)

    session_doc = {
        "schema": "gsv-ab-session/1.0",
        "session_id": session_id,
        "created_at": created_at,
        "updated_at": created_at,
        "seed": seed,
        "status": "blind_pending",
        "case_ids": [str(c["case_id"]) for c in cases],
        "labels": {},
        "revealed": False,
        "revealed_at": None,
        "decision": None,
        "failures": [],
    }
    _write_json_atomic(session_dir / "session.json", session_doc)

    # Never expose side mapping or config diff in create output.
    return {
        "session_id": session_id,
        "session_dir": str(session_dir),
        "status": "blind_pending",
        "seed": seed,
        "case_count": len(blind_cases),
        "blind_manifest": str(session_dir / "blind_manifest.json"),
        "cases": blind_cases,
    }


def _parse_labels_json(path: Path) -> list[tuple[str, str, str]]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Labels JSON file not found: {resolved}")
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    entries: list[tuple[str, str, str]] = []
    if isinstance(raw, dict):
        if "labels" in raw and isinstance(raw["labels"], (dict, list)):
            raw = raw["labels"]
    if isinstance(raw, dict):
        for cid, val in raw.items():
            if isinstance(val, str):
                entries.append((str(cid), val, ""))
            elif isinstance(val, dict):
                entries.append((str(cid), str(val.get("preference", "")), str(val.get("notes", ""))))
            else:
                raise ValueError(f"Invalid label entry for case {cid!r}")
    elif isinstance(raw, list):
        for idx, item in enumerate(raw):
            if not isinstance(item, dict):
                raise ValueError(f"Invalid label entry at index {idx}")
            cid = str(item.get("case_id") or item.get("id") or "")
            entries.append((cid, str(item.get("preference", "")), str(item.get("notes", ""))))
    else:
        raise ValueError("Labels JSON must be an object or list")
    if not entries:
        raise ValueError("Labels JSON contains no entries")
    return entries


def _handle_label(args: argparse.Namespace) -> dict[str, Any]:
    session_dir = ensure_output_outside_git_worktree(Path(args.session))
    session_path = session_dir / "session.json"
    session = _read_json_object(session_path, "session.json")

    if session.get("status") == "failed":
        raise ValueError(
            f"Cannot label failed A/B session: {session.get('failure_reason', 'unknown error')}"
        )
    if session.get("revealed"):
        raise ValueError("Cannot modify blind labels after session has been revealed")

    has_single = bool(args.case or args.preference)
    has_batch = bool(args.labels_json)
    if has_single == has_batch:
        raise ValueError("Specify either (--case and --preference) OR --labels-json")
    if has_single and (not args.case or not args.preference):
        raise ValueError("Both --case and --preference are required for single-case labeling")

    incoming: list[tuple[str, str, str]]
    if has_batch:
        incoming = _parse_labels_json(Path(args.labels_json))
    else:
        incoming = [(str(args.case), str(args.preference), str(args.notes or ""))]

    valid_cases = set(session.get("case_ids", []))
    now = _utc_now_rfc3339()
    labels: dict[str, Any] = dict(session.get("labels", {}))

    for cid, pref, notes in incoming:
        if cid not in valid_cases:
            raise ValueError(
                f"Unknown case_id {cid!r}; valid cases: {sorted(valid_cases)}"
            )
        if pref not in _VALID_PREFERENCES:
            raise ValueError(
                f"Invalid preference {pref!r} for case {cid!r}; expected one of 'A', 'B', 'tie'"
            )
        labels[cid] = {
            "preference": pref,
            "notes": notes,
            "labeled_at": now,
        }

    session["labels"] = labels
    session["updated_at"] = now
    remaining = [cid for cid in session["case_ids"] if cid not in labels]
    if not remaining:
        session["status"] = "labeled"
    _write_json_atomic(session_path, session)

    return {
        "session_id": session["session_id"],
        "session_dir": str(session_dir),
        "status": session["status"],
        "labeled_count": len(labels),
        "total_cases": len(session["case_ids"]),
        "remaining_cases": remaining,
        "labels": labels,
    }


def _handle_reveal(args: argparse.Namespace) -> dict[str, Any]:
    session_dir = ensure_output_outside_git_worktree(Path(args.session))
    session_path = session_dir / "session.json"
    session = _read_json_object(session_path, "session.json")

    if session.get("status") == "failed":
        raise ValueError(
            f"Cannot reveal failed A/B session: {session.get('failure_reason', 'unknown error')}"
        )

    case_ids = list(session.get("case_ids", []))
    labels = dict(session.get("labels", {}))
    missing = [cid for cid in case_ids if cid not in labels]
    if missing and not bool(args.allow_partial):
        raise ValueError(
            f"Blind labeling incomplete ({len(missing)} unlabeled case(s): {missing}); "
            "label all cases before reveal or pass --allow-partial"
        )

    sealed = _read_json_object(session_dir / "sealed_key.json", "sealed_key.json")
    assignment = sealed["assignment"]

    baseline_wins = 0
    candidate_wins = 0
    ties = 0
    unlabeled = 0
    unblinded_cases: list[dict[str, Any]] = []

    for cid in case_ids:
        side_map = assignment[cid]
        label_entry = labels.get(cid)
        if label_entry is None:
            unlabeled += 1
            unblinded_cases.append(
                {
                    "case_id": cid,
                    "blind_preference": None,
                    "winner": "unlabeled",
                    "mapping": side_map,
                    "notes": "",
                    "labeled_at": None,
                }
            )
            continue

        pref = str(label_entry["preference"])
        if pref == "tie":
            winner = "tie"
            ties += 1
        else:
            winner = str(side_map[pref])
            if winner == "baseline":
                baseline_wins += 1
            elif winner == "candidate":
                candidate_wins += 1

        unblinded_cases.append(
            {
                "case_id": cid,
                "blind_preference": pref,
                "winner": winner,
                "mapping": side_map,
                "notes": str(label_entry.get("notes", "")),
                "labeled_at": label_entry.get("labeled_at"),
            }
        )

    now = _utc_now_rfc3339()
    revealed_at = str(session.get("revealed_at") or now)
    reveal_report: dict[str, Any] = {
        "schema": "gsv-ab-reveal/1.0",
        "session_id": session["session_id"],
        "revealed_at": revealed_at,
        "partial": bool(missing),
        "summary": {
            "total_cases": len(case_ids),
            "labeled_cases": len(case_ids) - unlabeled,
            "baseline_wins": baseline_wins,
            "candidate_wins": candidate_wins,
            "ties": ties,
            "unlabeled": unlabeled,
        },
        "cases": unblinded_cases,
        "config_diff": sealed["config_diff"],
        "bundle_size_comparison": sealed["bundle_size_comparison"],
        "numeric_gate_comparison": sealed["numeric_gate_comparison"],
        "mac_audition_metrics": sealed["mac_audition_metrics"],
        "device_metrics": sealed["device_metrics"],
        "baseline": sealed["baseline"],
        "candidate": sealed["candidate"],
        "provenance": {
            "tool_version": sealed["tool_version"],
            "host": sealed["host"],
            "seed": sealed["seed"],
        },
    }

    _write_json_atomic(session_dir / "reveal_report.json", reveal_report)

    session["revealed"] = True
    session["revealed_at"] = revealed_at
    session["updated_at"] = now
    if session.get("status") != "decided":
        session["status"] = "revealed"
    _write_json_atomic(session_path, session)

    return reveal_report


def _handle_decide(args: argparse.Namespace) -> dict[str, Any]:
    session_dir = ensure_output_outside_git_worktree(Path(args.session))
    session_path = session_dir / "session.json"
    session = _read_json_object(session_path, "session.json")

    if session.get("status") == "failed":
        raise ValueError(
            f"Cannot decide failed A/B session: {session.get('failure_reason', 'unknown error')}"
        )

    if not bool(args.confirm):
        raise PermissionError(
            "Explicit --confirm is required to record an ear_review decision"
        )

    if not bool(session.get("revealed")):
        raise ValueError(
            "Session must be revealed via 'ab reveal' before recording a decision"
        )

    decision = str(args.decision)
    if decision not in ("approve", "reject"):
        raise ValueError(f"Invalid decision {decision!r}; expected 'approve' or 'reject'")
    ear_status = "approved" if decision == "approve" else "rejected"

    sealed = _read_json_object(session_dir / "sealed_key.json", "sealed_key.json")
    cand_bundle_dir = Path(sealed["candidate"]["bundle_dir"])
    cand_manifest_path = cand_bundle_dir / "bundle_manifest.json"

    sealed_num_status = str(
        sealed["numeric_gate_comparison"]["candidate"]["numeric"]["status"]
    )
    live_manifest: dict[str, Any] | None = None
    if cand_manifest_path.is_file():
        live_manifest = validate_manifest_file(cand_manifest_path)
        live_num_status = str(live_manifest["quality_gate"]["numeric"]["status"])
    else:
        live_num_status = sealed_num_status

    if decision == "approve":
        if sealed_num_status != "pass" or live_num_status != "pass":
            raise ValueError(
                "Cannot approve candidate: quality_gate.numeric.status must be 'pass' "
                f"(sealed={sealed_num_status!r}, current={live_num_status!r})"
            )

    decided_at = _utc_now_rfc3339()
    updated_manifest_path: str | None = None

    if bool(args.update_candidate_manifest):
        verified_manifest_path = ensure_output_outside_git_worktree(cand_manifest_path)
        manifest = validate_manifest_file(verified_manifest_path)
        if decision == "approve" and manifest["quality_gate"]["numeric"]["status"] != "pass":
            raise ValueError(
                "Cannot approve candidate manifest: quality_gate.numeric.status is "
                f"{manifest['quality_gate']['numeric']['status']!r}"
            )
        manifest["quality_gate"] = QualityGate.record_ear_review(
            manifest["quality_gate"],
            ear_status,
            reviewed_at=decided_at,
            user_confirmed=True,
        )
        _write_json_atomic(verified_manifest_path, manifest)
        validate_manifest_file(verified_manifest_path)
        updated_manifest_path = str(verified_manifest_path)

    session["decision"] = {
        "decision": decision,
        "ear_review": ear_status,
        "confirmed": True,
        "decided_at": decided_at,
        "notes": str(args.notes or ""),
        "candidate_manifest_updated": bool(args.update_candidate_manifest),
    }
    session["status"] = "decided"
    session["updated_at"] = decided_at
    _write_json_atomic(session_path, session)

    result: dict[str, Any] = {
        "session_id": session["session_id"],
        "session_dir": str(session_dir),
        "status": "decided",
        "decision": decision,
        "ear_review": ear_status,
        "decided_at": decided_at,
        "notes": str(args.notes or ""),
        "candidate_manifest_updated": bool(args.update_candidate_manifest),
    }
    if updated_manifest_path is not None:
        result["candidate_manifest_path"] = updated_manifest_path
    return result


def handle_ab_command(args: argparse.Namespace) -> dict[str, Any]:
    action = getattr(args, "ab_action", None)
    if action == "create":
        return _handle_create(args)
    if action == "label":
        return _handle_label(args)
    if action == "reveal":
        return _handle_reveal(args)
    if action == "decide":
        return _handle_decide(args)
    raise ValueError(f"Unknown ab subcommand: {action!r}")


def register_ab_subparser(subparsers: argparse._SubParsersAction[Any]) -> None:
    ab_parser = subparsers.add_parser(
        "ab",
        help="Reproducible blind A/B listening experiment workflow",
    )
    ab_sub = ab_parser.add_subparsers(dest="ab_action", required=True)

    p_create = ab_sub.add_parser("create", help="Create a blind A/B session")
    p_create.add_argument("--baseline", required=True, help="Baseline VoiceBundle directory")
    p_create.add_argument("--candidate", required=True, help="Candidate VoiceBundle directory")
    p_create.add_argument("--seed", type=int, default=42, help="Master RNG seed (default: 42)")
    p_create.add_argument("--out", default=None, help="External output session directory")
    p_create.add_argument("--session-id", default=None, help="Explicit session slug")
    p_create.add_argument("--voice", default=None, help="Voice prompt name (default: manifest default_voice)")
    p_create.add_argument("--cases", default=None, help="Optional .json or .txt test cases file")
    p_create.add_argument(
        "--synthesize",
        action="store_true",
        default=False,
        help="Synthesize Mac audition WAV pairs via isolated apple_runtime subprocess",
    )
    p_create.add_argument("--baseline-audio-dir", default=None, help="Directory of pre-rendered baseline <case_id>.wav files")
    p_create.add_argument("--candidate-audio-dir", default=None, help="Directory of pre-rendered candidate <case_id>.wav files")
    p_create.add_argument("--device-metrics-baseline", default=None, help="Optional baseline iPhone telemetry JSON")
    p_create.add_argument("--device-metrics-candidate", default=None, help="Optional candidate iPhone telemetry JSON")
    p_create.add_argument("--top-k", type=int, default=None, help="Optional sampler top_k override")
    p_create.add_argument("--top-p", type=float, default=None, help="Optional sampler top_p override")
    p_create.add_argument("--temperature", type=float, default=None, help="Optional sampler temperature override")
    p_create.add_argument("--repetition-penalty", type=float, default=None, help="Optional sampler repetition_penalty override")
    p_create.add_argument("--max-new-tokens", type=int, default=None, help="Optional semantic max_new_tokens override")
    p_create.add_argument("--min-tokens", type=int, default=None, help="Optional EOS suppression min_tokens override")
    p_create.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit JSON output")
    p_create.set_defaults(func=handle_ab_command, ab_action="create")

    p_label = ab_sub.add_parser("label", help="Record blind preference labels (A, B, or tie)")
    p_label.add_argument("--session", required=True, help="A/B session directory")
    p_label.add_argument("--case", default=None, help="Case ID to label")
    p_label.add_argument("--preference", choices=("A", "B", "tie"), default=None, help="Blind preference")
    p_label.add_argument("--notes", default="", help="Optional listening notes (sibilance, pauses, seams)")
    p_label.add_argument("--labels-json", default=None, help="Batch labels JSON file")
    p_label.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit JSON output")
    p_label.set_defaults(func=handle_ab_command, ab_action="label")

    p_reveal = ab_sub.add_parser("reveal", help="Reveal A/B mapping, config diff, and telemetry")
    p_reveal.add_argument("--session", required=True, help="A/B session directory")
    p_reveal.add_argument(
        "--allow-partial",
        action="store_true",
        default=False,
        help="Allow reveal before all cases are labeled",
    )
    p_reveal.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit JSON output")
    p_reveal.set_defaults(func=handle_ab_command, ab_action="reveal")

    p_decide = ab_sub.add_parser("decide", help="Record final approve/reject decision after reveal")
    p_decide.add_argument("--session", required=True, help="A/B session directory")
    p_decide.add_argument("--decision", required=True, choices=("approve", "reject"), help="Final ear review decision")
    p_decide.add_argument(
        "--confirm",
        action="store_true",
        default=False,
        help="Explicit user confirmation required to transition ear_review",
    )
    p_decide.add_argument("--notes", default="", help="Optional decision rationale")
    p_decide.add_argument(
        "--update-candidate-manifest",
        action="store_true",
        default=False,
        help="Write approved/rejected ear_review into candidate bundle_manifest.json",
    )
    p_decide.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit JSON output")
    p_decide.set_defaults(func=handle_ab_command, ab_action="decide")

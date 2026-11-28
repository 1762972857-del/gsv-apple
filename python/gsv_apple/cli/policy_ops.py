from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import yaml

from gsv_apple.core.contract import validate_policy
from gsv_apple.core.interfaces import LanguageFrontendPlugin
from gsv_apple.core.planners import (
    BucketPlan,
    BucketPlanner,
    MemoryEstimator,
    VocoderWindowPlanner,
)


_STAGE_NAMES: frozenset[str] = frozenset({"semantic", "acoustic", "encoder", "cfm", "vocoder"})
_VITS_STAGES: tuple[str, ...] = ("semantic", "acoustic", "vocoder")
_CFM_STAGES: tuple[str, ...] = ("semantic", "encoder", "cfm", "vocoder")

_BUCKET_LIST_FIELDS: frozenset[str] = frozenset({"semantic_prefill", "acoustic", "encoder"})
_PRESSURE_LEVELS: frozenset[str] = frozenset({"warning", "critical", "background"})


def default_presets_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "policies" / "presets"


def list_presets() -> list[str]:
    presets_dir = default_presets_dir()
    if not presets_dir.is_dir():
        return []
    return sorted(p.stem for p in presets_dir.glob("*.yaml") if p.is_file())


def resolve_policy_path(policy_ref: str | Path) -> Path:
    raw = str(policy_ref).strip()
    if not raw:
        raise ValueError("Policy name or path must be non-empty")

    direct = Path(raw).expanduser()
    if direct.is_file():
        return direct.resolve()

    presets_dir = default_presets_dir()
    stem = raw[:-5] if raw.endswith(".yaml") else raw
    preset_path = presets_dir / f"{stem}.yaml"
    if preset_path.is_file():
        return preset_path.resolve()

    available = ", ".join(list_presets()) or "<none>"
    raise FileNotFoundError(
        f"Policy {policy_ref!r} not found as a file or preset (available presets: {available})"
    )


def load_policy(policy_ref: str | Path) -> tuple[dict[str, Any], Path]:
    path = resolve_policy_path(policy_ref)
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Policy at {path} must be a YAML mapping")
    return data, path


def _parse_bool(raw: str, key: str) -> bool:
    low = raw.strip().lower()
    if low in ("true", "1", "yes", "on"):
        return True
    if low in ("false", "0", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value for {key!r}: {raw!r}")


def _parse_int(raw: str, key: str) -> int:
    text = raw.strip()
    if not text or text.lower() in ("true", "false"):
        raise ValueError(f"Invalid integer value for {key!r}: {raw!r}")
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"Invalid integer value for {key!r}: {raw!r}") from exc


def _parse_int_list_or_auto(raw: str, key: str) -> str | list[int]:
    text = raw.strip()
    if text.lower() == "auto":
        return "auto"
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    if not text:
        raise ValueError(f"Bucket list for {key!r} must be non-empty or 'auto'")
    items = [part.strip() for part in text.split(",") if part.strip()]
    if not items:
        raise ValueError(f"Bucket list for {key!r} must be non-empty or 'auto'")
    return [_parse_int(item, key) for item in items]


def _parse_str_list(raw: str, key: str) -> list[str]:
    text = raw.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    if not text:
        return []
    items = [part.strip() for part in text.split(",") if part.strip()]
    if not items:
        raise ValueError(f"List value for {key!r} contains only empty elements")
    return items


def apply_policy_overrides(
    policy: Mapping[str, Any],
    overrides: Sequence[str],
) -> dict[str, Any]:
    updated = copy.deepcopy(dict(policy))

    for raw_expr in overrides:
        if "=" not in raw_expr:
            raise ValueError(f"Invalid --set override {raw_expr!r}: expected 'key.subkey=value'")
        key_path, raw_val = raw_expr.split("=", 1)
        key_path = key_path.strip()
        raw_val = raw_val.strip()
        if not key_path:
            raise ValueError(f"Invalid --set override {raw_expr!r}: empty key")
        parts = key_path.split(".")

        if len(parts) == 1:
            top = parts[0]
            if top in ("backend", "profile", "description", "coreai_distribution"):
                updated[top] = raw_val
            else:
                raise ValueError(f"Unknown or non-overridable policy key: {key_path!r}")
            continue

        section = parts[0]

        if section == "buckets" and len(parts) == 2:
            sub = parts[1]
            buckets = updated.setdefault("buckets", {})
            if sub in ("strategy", "coverage"):
                buckets[sub] = raw_val
            elif sub == "max_buckets_per_stage":
                buckets[sub] = _parse_int(raw_val, key_path)
            elif sub in _BUCKET_LIST_FIELDS:
                buckets[sub] = _parse_int_list_or_auto(raw_val, key_path)
            else:
                raise ValueError(f"Unknown buckets key: {key_path!r}")

        elif section == "vocoder_window" and len(parts) == 2:
            sub = parts[1]
            vw = updated.setdefault("vocoder_window", {})
            if sub in ("core_frames", "safety_margin_frames"):
                vw[sub] = _parse_int(raw_val, key_path)
            elif sub == "halo_frames":
                vw[sub] = "auto" if raw_val.lower() == "auto" else _parse_int(raw_val, key_path)
            else:
                raise ValueError(f"Unknown vocoder_window key: {key_path!r}")

        elif section == "precision" and len(parts) == 2:
            stage = parts[1]
            if stage not in _STAGE_NAMES:
                raise ValueError(f"Unknown stage in {key_path!r}; expected one of {sorted(_STAGE_NAMES)}")
            updated.setdefault("precision", {})[stage] = raw_val

        elif section == "quantization" and len(parts) == 3:
            stage, field = parts[1], parts[2]
            if stage not in _STAGE_NAMES:
                raise ValueError(f"Unknown stage in {key_path!r}; expected one of {sorted(_STAGE_NAMES)}")
            q_stage = updated.setdefault("quantization", {}).setdefault(stage, {})
            if field in ("method", "granularity"):
                q_stage[field] = raw_val
            elif field == "block_size":
                q_stage[field] = _parse_int(raw_val, key_path)
            elif field == "fp32_ops":
                q_stage[field] = _parse_str_list(raw_val, key_path)
            else:
                raise ValueError(f"Unknown quantization field: {key_path!r}")

        elif section == "compute_units" and len(parts) == 2:
            stage = parts[1]
            if stage not in _STAGE_NAMES:
                raise ValueError(f"Unknown stage in {key_path!r}; expected one of {sorted(_STAGE_NAMES)}")
            updated.setdefault("compute_units", {})[stage] = raw_val

        elif section == "cfm" and len(parts) == 2:
            sub = parts[1]
            cfm = updated.setdefault("cfm", {})
            if sub == "steps":
                cfm[sub] = _parse_int(raw_val, key_path)
            elif sub == "loop":
                cfm[sub] = raw_val
            else:
                raise ValueError(f"Unknown cfm key: {key_path!r}")

        elif section == "memory":
            mem = updated.setdefault("memory", {})
            if len(parts) == 2:
                sub = parts[1]
                if sub in ("max_resident_buckets", "prewarm_min_available_mb", "scratch_pool_max_mb"):
                    mem[sub] = _parse_int(raw_val, key_path)
                elif sub in ("prewarm", "retain_kv_state"):
                    mem[sub] = _parse_bool(raw_val, key_path)
                else:
                    raise ValueError(f"Unknown memory key: {key_path!r}")
            elif len(parts) == 3 and parts[1] == "pressure_response" and parts[2] in _PRESSURE_LEVELS:
                pr = mem.setdefault("pressure_response", {})
                pr[parts[2]] = _parse_str_list(raw_val, key_path)
            else:
                raise ValueError(f"Unknown memory key: {key_path!r}")

        else:
            raise ValueError(f"Unknown or malformed policy override key: {key_path!r}")

    return updated


def compute_policy_sha256(policy: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        policy,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _text_to_length(text: str, frontend: LanguageFrontendPlugin | None) -> int:
    if frontend is not None:
        try:
            segs = frontend.text_to_segments(text, language="ja")
            total = sum(len(seg.phone_ids) for seg in segs)
            if total > 0:
                return total
        except RuntimeError:
            pass
    # Deterministic fallback when pyopenjtalk is unavailable in minimal environments.
    return max(1, int(round(len(text.strip()) * 1.8)))


def load_corpus_lengths(
    corpus_path: Path,
    *,
    frontend: LanguageFrontendPlugin | None = None,
) -> tuple[list[int], int]:
    path = Path(corpus_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Corpus file not found: {path}")

    lengths: list[int] = []
    raw_lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    is_jsonl = path.suffix.lower() == ".jsonl"

    for idx, line in enumerate(raw_lines, start=1):
        if is_jsonl:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{idx}: {exc}") from exc
            if isinstance(obj, int) and not isinstance(obj, bool):
                val = obj
            elif isinstance(obj, str):
                val = _text_to_length(obj, frontend)
            elif isinstance(obj, Mapping):
                if "length" in obj and isinstance(obj["length"], int):
                    val = int(obj["length"])
                elif "phones" in obj and isinstance(obj["phones"], int):
                    val = int(obj["phones"])
                elif "phone_ids" in obj and isinstance(obj["phone_ids"], list):
                    val = len(obj["phone_ids"])
                elif "codes" in obj and isinstance(obj["codes"], int):
                    val = int(obj["codes"])
                elif "text" in obj and isinstance(obj["text"], str):
                    val = _text_to_length(obj["text"], frontend)
                else:
                    raise ValueError(
                        f"JSONL entry at {path}:{idx} must contain 'length', 'phones', 'phone_ids', 'codes', or 'text'"
                    )
            else:
                raise ValueError(f"Unsupported JSONL entry type at {path}:{idx}: {type(obj).__name__}")
        else:
            val = _text_to_length(line, frontend)

        if val <= 0:
            raise ValueError(f"Corpus entry at {path}:{idx} resolved to non-positive length {val}")
        lengths.append(int(val))

    if not lengths:
        raise ValueError(f"Corpus file {path} contains no non-empty utterances")
    return lengths, len(raw_lines)


def policy_to_memory_policy(policy_memory: Mapping[str, Any]) -> dict[str, Any]:
    prewarm_enabled = bool(policy_memory["prewarm"])
    prewarm_block: dict[str, Any] = {
        "enabled": prewarm_enabled,
        "strategy": "predicted_bucket" if prewarm_enabled else "none",
    }
    if "prewarm_min_available_mb" in policy_memory and policy_memory["prewarm_min_available_mb"] is not None:
        prewarm_block["min_available_mb"] = int(policy_memory["prewarm_min_available_mb"])

    pr_raw = policy_memory["pressure_response"]
    pressure_response: dict[str, list[str]] = {
        "warning": [str(a) for a in pr_raw["warning"]],
        "critical": [str(a) for a in pr_raw["critical"]],
    }
    if "background" in pr_raw and pr_raw["background"] is not None:
        pressure_response["background"] = [str(a) for a in pr_raw["background"]]

    result: dict[str, Any] = {
        "max_resident_buckets": int(policy_memory["max_resident_buckets"]),
        "prewarm": prewarm_block,
        "kv_state": {"retain_between_utterances": bool(policy_memory["retain_kv_state"])},
        "pressure_response": pressure_response,
    }
    if "scratch_pool_max_mb" in policy_memory and policy_memory["scratch_pool_max_mb"] is not None:
        result["scratch_pool_max_mb"] = int(policy_memory["scratch_pool_max_mb"])
    return result


def _estimate_vits_memory(
    *,
    effective_policy: Mapping[str, Any],
    window_frames: int,
    model_config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    cfg = dict(model_config or {})
    gpt_cfg = dict(cfg.get("gpt", {}))
    synthetic = bool(cfg.get("synthetic", False))

    num_layers = int(gpt_cfg.get("num_layers", 24))
    num_head = int(gpt_cfg.get("num_head", 16))
    model_dim = int(gpt_cfg.get("model_dim", 512))
    head_dim = int(gpt_cfg.get("head_dim", max(1, model_dim // max(1, num_head))))
    prefill_buckets = effective_policy["buckets"]["semantic_prefill"]
    max_prefill = max(prefill_buckets) if isinstance(prefill_buckets, list) and prefill_buckets else 640
    kv_capacity = max(int(gpt_cfg.get("kv_capacity", 1024)), int(max_prefill))

    inter_channels = int(cfg.get("inter_channels", 192))
    upsample_rates = [int(v) for v in cfg.get("upsample_rates", [10, 8, 2, 2, 2])]

    if synthetic:
        sem_params = max(100_000, num_layers * 12 * model_dim * model_dim)
        aco_params = max(50_000, inter_channels * inter_channels * 256)
        voc_params = max(50_000, inter_channels * inter_channels * 192)
    else:
        sem_params = 78_000_000
        aco_params = 20_000_000
        voc_params = 14_000_000

    prec_cfg = effective_policy["precision"]
    sem_prec: Literal["fp32", "fp16", "w8", "w4", "mixed"] = prec_cfg.get("semantic", "fp16")
    aco_prec: Literal["fp32", "fp16", "w8", "w4", "mixed"] = prec_cfg.get("acoustic", "fp16")
    voc_prec: Literal["fp32", "fp16", "w8", "w4", "mixed"] = prec_cfg.get("vocoder", "fp16")

    aco_buckets = effective_policy["buckets"]["acoustic"]
    max_aco_bucket = max(aco_buckets) if isinstance(aco_buckets, list) and aco_buckets else 512

    sem_est = MemoryEstimator.estimate_stage_memory(
        num_params=sem_params,
        precision=sem_prec,
        window_frames=max_prefill,
        initial_channels=model_dim,
        kv_layers=num_layers,
        kv_heads=num_head,
        kv_head_dim=head_dim,
        kv_capacity=kv_capacity,
        kv_dtype="fp16",
    )
    aco_est = MemoryEstimator.estimate_stage_memory(
        num_params=aco_params,
        precision=aco_prec,
        window_frames=max_aco_bucket * int(cfg.get("latent_frames_per_code", 2)),
        initial_channels=inter_channels,
    )
    voc_est = MemoryEstimator.estimate_stage_memory(
        num_params=voc_params,
        precision=voc_prec,
        window_frames=window_frames,
        initial_channels=inter_channels,
        upsample_rates=upsample_rates,
    )

    total_bytes = sem_est.total_bytes + aco_est.total_bytes + voc_est.total_bytes
    total_weight_bytes = sem_est.weight_bytes + aco_est.weight_bytes + voc_est.weight_bytes

    def _to_dict(est: Any) -> dict[str, Any]:
        return {
            "precision": est.precision,
            "weight_bytes": est.weight_bytes,
            "kv_cache_bytes": est.kv_cache_bytes,
            "peak_activation_bytes": est.peak_activation_bytes,
            "total_bytes": est.total_bytes,
            "total_mb": round(est.total_mb, 3),
        }

    return {
        "stages": {
            "semantic": _to_dict(sem_est),
            "acoustic": _to_dict(aco_est),
            "vocoder": _to_dict(voc_est),
        },
        "total_weight_bytes": total_weight_bytes,
        "total_weight_mb": round(total_weight_bytes / (1024.0 * 1024.0), 3),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 3),
    }


def _bucket_plan_to_dict(plan: BucketPlan) -> dict[str, Any]:
    return {
        "buckets": list(plan.buckets),
        "quantiles": dict(plan.quantiles),
        "expected_padding_waste": float(plan.expected_padding_waste),
        "overflow_rate": float(plan.overflow_rate),
        "multifunction_cost": float(plan.multifunction_cost),
        "total_cost": float(plan.total_cost),
    }


def resolve_policy(
    policy: Mapping[str, Any],
    *,
    receptive_field_frames: int,
    family_id: str = "gsv-vits",
    model_config: Mapping[str, Any] | None = None,
    corpus_path: Path | None = None,
    frontend: LanguageFrontendPlugin | None = None,
) -> dict[str, Any]:
    effective = copy.deepcopy(dict(policy))
    # When switching a preset to strategy='from_corpus', stale fixed lists from the
    # base preset are replaced by corpus planning so max_buckets_per_stage validates cleanly.
    if isinstance(effective.get("buckets"), dict) and effective["buckets"].get("strategy") == "from_corpus":
        for b_field in _BUCKET_LIST_FIELDS:
            if b_field in effective["buckets"]:
                effective["buckets"][b_field] = "auto"

    validate_policy(effective, receptive_field_frames=receptive_field_frames)

    vw_raw = effective["vocoder_window"]
    safety_margin = int(vw_raw.get("safety_margin_frames", 0))
    win_plan = VocoderWindowPlanner.plan_window(
        core_frames=int(vw_raw["core_frames"]),
        receptive_field_frames=int(receptive_field_frames),
        halo_frames=vw_raw["halo_frames"],
        safety_margin_frames=safety_margin,
    )
    effective["vocoder_window"] = {
        "core_frames": win_plan.core,
        "halo_frames": win_plan.halo,
        "safety_margin_frames": win_plan.safety_margin_frames,
    }

    buckets_raw = effective["buckets"]
    strategy = str(buckets_raw["strategy"])
    coverage = str(buckets_raw.get("coverage", "p99"))
    max_buckets = int(buckets_raw.get("max_buckets_per_stage", 6))

    corpus_lengths: list[int] | None = None
    corpus_line_count = 0
    if corpus_path is not None:
        corpus_lengths, corpus_line_count = load_corpus_lengths(corpus_path, frontend=frontend)

    stage_bucket_keys = (
        ("semantic_prefill", "acoustic")
        if family_id == "gsv-vits"
        else ("semantic_prefill", "encoder")
    )

    synthetic = bool((model_config or {}).get("synthetic", False))
    fallback_defaults = {
        "semantic_prefill": [32, 64] if synthetic else [256, 384, 512, 640],
        "acoustic": [16, 32] if synthetic else [96, 128, 192, 256, 384, 512],
        "encoder": [64, 128, 256, 512],
    }

    bucket_evaluation: dict[str, dict[str, Any]] = {}
    resolved_buckets_block: dict[str, Any] = {"strategy": strategy}
    if "coverage" in buckets_raw:
        resolved_buckets_block["coverage"] = coverage

    for b_key in stage_bucket_keys:
        raw_val = buckets_raw.get(b_key, "auto")
        if strategy == "from_corpus" or raw_val == "auto":
            if corpus_lengths is not None:
                # Prefill bucket covers prompt + target phones + prompt codes; offset slightly for prefill.
                stage_lens = (
                    [length + 64 for length in corpus_lengths]
                    if b_key == "semantic_prefill" and not synthetic
                    else corpus_lengths
                )
                plan = BucketPlanner.plan_buckets(
                    stage_lens,
                    max_buckets=max_buckets,
                    coverage=coverage,  # type: ignore[arg-type]
                    align=16,
                    min_bucket=16,
                )
                resolved_list = list(plan.buckets)
                bucket_evaluation[b_key] = _bucket_plan_to_dict(plan)
            elif strategy == "from_corpus":
                raise ValueError(
                    f"Policy buckets.strategy='from_corpus' requires --corpus to derive {b_key!r}"
                )
            else:
                resolved_list = list(fallback_defaults[b_key])
        else:
            resolved_list = [int(x) for x in raw_val]
            if corpus_lengths is not None:
                stage_lens = (
                    [length + 64 for length in corpus_lengths]
                    if b_key == "semantic_prefill" and not synthetic
                    else corpus_lengths
                )
                plan = BucketPlanner.evaluate_buckets(stage_lens, resolved_list)
                bucket_evaluation[b_key] = _bucket_plan_to_dict(plan)

        effective["buckets"][b_key] = resolved_list
        resolved_buckets_block[b_key] = resolved_list

    if corpus_lengths is not None:
        primary_eval = bucket_evaluation.get("acoustic") or bucket_evaluation.get("encoder") or bucket_evaluation.get("semantic_prefill")
        if primary_eval is not None:
            q = primary_eval["quantiles"]
            resolved_buckets_block["corpus_stats"] = {
                "lines": int(corpus_line_count),
                "p50": float(q["p50"]),
                "p95": float(q["p95"]),
                "p99": float(q["p99"]),
                "expected_padding_waste": float(primary_eval["expected_padding_waste"]),
            }

    # Re-validate effective policy after resolving auto/corpus values.
    validate_policy(effective, receptive_field_frames=receptive_field_frames)
    policy_sha = compute_policy_sha256(effective)

    relevant_stages = _VITS_STAGES if family_id == "gsv-vits" else _CFM_STAGES
    resolved_precision = {
        stage: str(effective["precision"][stage])
        for stage in relevant_stages
        if stage in effective["precision"]
    }
    resolved_cu = {
        stage: str(effective["compute_units"][stage])
        for stage in relevant_stages
        if stage in effective["compute_units"]
    }

    resolved_policy_manifest: dict[str, Any] = {
        "policy_version": int(effective["policy_version"]),
        "profile": str(effective["profile"]),
        "policy_sha256": policy_sha,
        "buckets": resolved_buckets_block,
        "vocoder_window": {
            "core_frames": win_plan.core,
            "halo_frames": win_plan.halo,
            "safety_margin_frames": win_plan.safety_margin_frames,
        },
        "precision": resolved_precision,
        "compute_units": resolved_cu,
    }
    if family_id == "gsv-cfm" and isinstance(effective.get("cfm"), Mapping):
        resolved_policy_manifest["cfm"] = dict(effective["cfm"])

    memory_policy_manifest = policy_to_memory_policy(effective["memory"])
    memory_estimate = _estimate_vits_memory(
        effective_policy=effective,
        window_frames=win_plan.frames,
        model_config=model_config,
    )

    return {
        "policy_sha256": policy_sha,
        "effective_policy": effective,
        "resolved_policy": resolved_policy_manifest,
        "memory_policy": memory_policy_manifest,
        "vocoder_window": {
            "frames": win_plan.frames,
            "core": win_plan.core,
            "halo": win_plan.halo,
            "receptive_field_frames": win_plan.receptive_field_frames,
            "safety_margin_frames": win_plan.safety_margin_frames,
            "halo_overhead_ratio": round(win_plan.halo_overhead_ratio, 6),
        },
        "bucket_evaluation": bucket_evaluation,
        "memory_estimate": memory_estimate,
    }

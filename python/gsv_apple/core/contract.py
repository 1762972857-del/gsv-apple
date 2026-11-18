"""Contract validation (JSON Schema Draft 2020-12 + semantic checks + L4 firewall).

Validates `bundle_manifest.json` against `schemas/voicebundle-1.schema.json` and
`export_policy` against `schemas/export-policy-1.schema.json`, enforces cross-field
semantic invariants that JSON Schema alone cannot express, and implements the L4
zero-weight firewall refusing output paths inside any git worktree.
"""

from __future__ import annotations

import datetime
import json
import math
import pathlib
import re
import subprocess
from typing import Any, Mapping, Sequence

import yaml


DTYPE_BYTE_SIZES: dict[str, int] = {
    "int32": 4,
    "int64": 8,
    "float16": 2,
    "float32": 4,
}

_TENSOR_SPEC_RE = re.compile(
    r"^(int32|int64|float16|float32)\[([0-9]+|[A-Z][A-Za-z0-9]*)(?:,([0-9]+|[A-Z][A-Za-z0-9]*))*\]\Z"
)
_RFC3339_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[Zz]|[+-]\d{2}:\d{2})\Z"
)


def _compile_ecma_pattern(pattern: str) -> re.Pattern[str]:
    """Translate JSON Schema ECMA-262 `$` anchors to Python `\\Z` end-of-string anchors.

    In Python `re`, `$` matches before a trailing `\\n`, whereas ECMA-262 `$`
    matches strictly at the end of the string (matching Python `\\Z`).
    """
    out: list[str] = []
    in_escape = False
    in_char_class = False
    for ch in pattern:
        if in_escape:
            out.append(ch)
            in_escape = False
            continue
        if ch == "\\":
            out.append(ch)
            in_escape = True
            continue
        if ch == "[" and not in_char_class:
            in_char_class = True
            out.append(ch)
            continue
        if ch == "]" and in_char_class:
            in_char_class = False
            out.append(ch)
            continue
        if ch == "$" and not in_char_class:
            out.append(r"\Z")
            continue
        out.append(ch)
    return re.compile("".join(out))


class ContractValidationError(ValueError):
    """Raised when a manifest or export policy fails schema or semantic validation."""

    def __init__(self, errors: Sequence[str]) -> None:
        """Initialize with a non-empty sequence of human-readable error strings."""
        self.errors: tuple[str, ...] = tuple(errors)
        joined = "; ".join(self.errors)
        super().__init__(f"Contract validation failed ({len(self.errors)} error(s)): {joined}")


class OutputPathFirewallError(ContractValidationError):
    """Raised when an exporter output path falls inside a git worktree (L4 firewall)."""


def default_schemas_dir() -> pathlib.Path:
    """Return the repository `schemas/` directory relative to `gsv_apple/core/`.

    Returns:
        Resolved `Path` to `schemas/`.
    """
    return pathlib.Path(__file__).resolve().parents[3] / "schemas"


def _load_schema(schema_path: pathlib.Path) -> dict[str, Any]:
    """Load a JSON Schema file from disk."""
    with schema_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Schema at {schema_path} must be a JSON object")
    return data


def _resolve_json_pointer(root_schema: Mapping[str, Any], ref: str) -> Mapping[str, Any]:
    """Resolve an internal JSON Pointer (`#/$defs/...`) within `root_schema`."""
    if not ref.startswith("#/"):
        raise ValueError(f"Unsupported external or relative $ref: {ref!r}")
    node: Any = root_schema
    for raw_part in ref[2:].split("/"):
        # RFC 6901 unescaping: `~1` -> `/`, `~0` -> `~`.
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or part not in node:
            raise ValueError(f"Unresolvable JSON pointer {ref!r}")
        node = node[part]
    if not isinstance(node, Mapping):
        raise ValueError(f"Pointer {ref!r} did not resolve to a schema object")
    return node


def _is_int(value: Any) -> bool:
    """Return True if `value` is a JSON integer (excluding Python `bool`)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    """Return True if `value` is a finite JSON number (excluding Python `bool`)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _canonical_json_key(value: Any) -> str:
    """Produce a type-preserving canonical key for Draft 2020-12 `uniqueItems`."""
    # Prefix booleans so `True` and `1` are never conflated in sets.
    if isinstance(value, bool):
        return f"bool:{value}"
    if isinstance(value, (int, float)):
        return f"num:{float(value)!r}"
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _validate_datetime(value: str) -> bool:
    """Return True if `value` is a valid RFC 3339 date-time string."""
    if _RFC3339_DATETIME_RE.match(value) is None:
        return False
    normalized = value[:-1] + "+00:00" if value[-1] in ("Z", "z") else value
    try:
        datetime.datetime.fromisoformat(normalized)
    except ValueError:
        return False
    return True


def _matches_type(value: Any, expected_type: str) -> bool:
    """Check one JSON Schema primitive `type` name against `value`."""
    if expected_type == "object":
        return isinstance(value, Mapping)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return _is_int(value)
    if expected_type == "number":
        return _is_number(value)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "null":
        return value is None
    raise ValueError(f"Unsupported JSON Schema type: {expected_type!r}")


def _validate_node(
    instance: Any,
    schema: Mapping[str, Any],
    root_schema: Mapping[str, Any],
    path: str,
    errors: list[str],
) -> None:
    """Recursively validate `instance` against a JSON Schema Draft 2020-12 node."""
    if "$ref" in schema:
        target = _resolve_json_pointer(root_schema, str(schema["$ref"]))
        _validate_node(instance, target, root_schema, path, errors)

    if "type" in schema:
        raw_types = schema["type"]
        allowed = [raw_types] if isinstance(raw_types, str) else list(raw_types)
        if not any(_matches_type(instance, t) for t in allowed):
            errors.append(f"{path}: expected type {raw_types!r}, got {type(instance).__name__}")
            return

    if "const" in schema:
        const_val = schema["const"]
        if type(instance) is not type(const_val) and not (
            _is_number(instance) and _is_number(const_val) and float(instance) == float(const_val)
        ):
            errors.append(f"{path}: expected const {const_val!r}, got {instance!r}")
        elif instance != const_val:
            errors.append(f"{path}: expected const {const_val!r}, got {instance!r}")

    if "enum" in schema:
        matched = False
        for candidate in schema["enum"]:
            if isinstance(candidate, bool) or isinstance(instance, bool):
                if type(candidate) is type(instance) and candidate == instance:
                    matched = True
                    break
            elif _is_number(candidate) and _is_number(instance):
                if float(candidate) == float(instance):
                    matched = True
                    break
            elif candidate == instance:
                matched = True
                break
        if not matched:
            errors.append(f"{path}: value {instance!r} not in enum {schema['enum']!r}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < int(schema["minLength"]):
            errors.append(f"{path}: string length {len(instance)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > int(schema["maxLength"]):
            errors.append(f"{path}: string length {len(instance)} > maxLength {schema['maxLength']}")
        if "pattern" in schema and _compile_ecma_pattern(str(schema["pattern"])).search(instance) is None:
            errors.append(f"{path}: string {instance!r} does not match pattern {schema['pattern']!r}")
        if schema.get("format") == "date-time" and not _validate_datetime(instance):
            errors.append(f"{path}: string {instance!r} is not a valid RFC 3339 date-time")

    if _is_number(instance):
        num = float(instance)
        if "minimum" in schema and num < float(schema["minimum"]):
            errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and num > float(schema["maximum"]):
            errors.append(f"{path}: {instance} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and num <= float(schema["exclusiveMinimum"]):
            errors.append(f"{path}: {instance} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and num >= float(schema["exclusiveMaximum"]):
            errors.append(f"{path}: {instance} >= exclusiveMaximum {schema['exclusiveMaximum']}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < int(schema["minItems"]):
            errors.append(f"{path}: array length {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > int(schema["maxItems"]):
            errors.append(f"{path}: array length {len(instance)} > maxItems {schema['maxItems']}")
        if schema.get("uniqueItems"):
            seen: set[str] = set()
            for idx, item in enumerate(instance):
                key = _canonical_json_key(item)
                if key in seen:
                    errors.append(f"{path}[{idx}]: duplicate item violates uniqueItems")
                    break
                seen.add(key)
        if "items" in schema and isinstance(schema["items"], Mapping):
            item_schema = schema["items"]
            for idx, item in enumerate(instance):
                _validate_node(item, item_schema, root_schema, f"{path}[{idx}]", errors)

    if isinstance(instance, Mapping):
        if "minProperties" in schema and len(instance) < int(schema["minProperties"]):
            errors.append(
                f"{path}: object has {len(instance)} properties < minProperties {schema['minProperties']}"
            )
        for req_key in schema.get("required", ()):
            if req_key not in instance:
                errors.append(f"{path}: missing required property {req_key!r}")

        if "propertyNames" in schema and isinstance(schema["propertyNames"], Mapping):
            name_schema = schema["propertyNames"]
            for key in instance:
                _validate_node(key, name_schema, root_schema, f"{path}.<key:{key}>", errors)

        props = schema.get("properties", {})
        pat_props = schema.get("patternProperties", {})
        add_props = schema.get("additionalProperties", True)

        for key, value in instance.items():
            key_path = f"{path}.{key}"
            matched_known = False
            if key in props:
                matched_known = True
                _validate_node(value, props[key], root_schema, key_path, errors)
            for pat, pat_schema in pat_props.items():
                if _compile_ecma_pattern(pat).search(key) is not None:
                    matched_known = True
                    _validate_node(value, pat_schema, root_schema, key_path, errors)
            if not matched_known:
                if add_props is False:
                    errors.append(f"{path}: unexpected additional property {key!r}")
                elif isinstance(add_props, Mapping):
                    _validate_node(value, add_props, root_schema, key_path, errors)

    if "allOf" in schema:
        for sub_schema in schema["allOf"]:
            _validate_node(instance, sub_schema, root_schema, path, errors)

    if "oneOf" in schema:
        passing = 0
        for sub_schema in schema["oneOf"]:
            sub_errors: list[str] = []
            _validate_node(instance, sub_schema, root_schema, path, sub_errors)
            if not sub_errors:
                passing += 1
        if passing != 1:
            errors.append(f"{path}: expected exactly 1 oneOf branch to match, matched {passing}")

    if "if" in schema:
        cond_errors: list[str] = []
        _validate_node(instance, schema["if"], root_schema, path, cond_errors)
        if not cond_errors:
            if "then" in schema:
                _validate_node(instance, schema["then"], root_schema, path, errors)
        elif "else" in schema:
            _validate_node(instance, schema["else"], root_schema, path, errors)


def validate_against_schema(instance: Any, schema: Mapping[str, Any]) -> list[str]:
    """Validate an in-memory object against a Draft 2020-12 JSON Schema mapping.

    Args:
        instance: Decoded JSON/YAML Python object.
        schema: Loaded JSON Schema dictionary.

    Returns:
        List of validation error strings (empty when valid).
    """
    errors: list[str] = []
    _validate_node(instance, schema, schema, "$", errors)
    return errors


def _check_strictly_ascending(values: Sequence[int], label: str, errors: list[str]) -> None:
    """Append an error if `values` is not strictly ascending."""
    for idx in range(len(values) - 1):
        if values[idx] >= values[idx + 1]:
            errors.append(
                f"{label}: bucket list must be strictly ascending, got {list(values)!r}"
            )
            return


def _resolve_template(template: str, bucket: int | None = None) -> str:
    """Expand a `{B}` function template string when a bucket capacity is given."""
    if "{B}" in template:
        if bucket is None:
            return template
        return template.replace("{B}", str(bucket))
    return template


def _check_artifact_functions(
    artifacts: Mapping[str, Any],
    artifact_name: str,
    expected_functions: Sequence[str],
    stage_label: str,
    errors: list[str],
) -> None:
    """Verify resolved function names exist when the target artifact lists `functions`."""
    artifact = artifacts.get(artifact_name)
    if not isinstance(artifact, Mapping):
        return
    declared = artifact.get("functions")
    if declared is None:
        return
    declared_set = set(declared)
    for fn_name in expected_functions:
        if fn_name not in declared_set:
            errors.append(
                f"{stage_label}: function {fn_name!r} not declared in artifacts.{artifact_name}.functions"
            )


def _validate_voice_prompts(
    manifest: Mapping[str, Any],
    bundle_dir: pathlib.Path | None,
    verify_files: bool,
    errors: list[str],
) -> None:
    """Enforce VoicePrompt tensor schema, byte-offset bounds, and non-overlap rules."""
    voices = manifest["voices"]
    prompts = voices["prompts"]
    tensor_schema = voices["tensor_schema"]
    default_voice = voices["default_voice"]

    if default_voice not in prompts:
        errors.append(
            f"$.voices.default_voice: {default_voice!r} is missing from voices.prompts"
        )

    parsed_schema: dict[str, tuple[str, list[str]]] = {}
    for t_name, spec in tensor_schema.items():
        match = _TENSOR_SPEC_RE.match(spec)
        if match is None:
            errors.append(f"$.voices.tensor_schema.{t_name}: invalid tensorSpec {spec!r}")
            continue
        dtype_part, dims_part = spec[:-1].split("[", 1)
        parsed_schema[t_name] = (dtype_part, dims_part.split(","))

    for voice_name, prompt in prompts.items():
        p_path = f"$.voices.prompts.{voice_name}"
        file_bytes = int(prompt["bytes"])
        tensors = prompt["tensors"]

        for required_tensor in tensor_schema:
            if required_tensor not in tensors:
                errors.append(
                    f"{p_path}.tensors: missing required tensor {required_tensor!r} from tensor_schema"
                )

        intervals: list[tuple[int, int, str]] = []
        for t_name, t_desc in tensors.items():
            t_path = f"{p_path}.tensors.{t_name}"
            dtype = t_desc["dtype"]
            shape = t_desc["shape"]
            offset = int(t_desc["offset"])
            byte_length = int(t_desc["byte_length"])

            expected_bytes = math.prod(shape) * DTYPE_BYTE_SIZES[dtype]
            if byte_length != expected_bytes:
                errors.append(
                    f"{t_path}: byte_length {byte_length} != prod(shape)*dtype_size ({expected_bytes})"
                )
            if offset + byte_length > file_bytes:
                errors.append(
                    f"{t_path}: slice [{offset}, {offset + byte_length}) exceeds prompt bytes {file_bytes}"
                )
            if byte_length > 0:
                intervals.append((offset, offset + byte_length, t_name))

            if t_name in parsed_schema:
                exp_dtype, exp_dims = parsed_schema[t_name]
                if dtype != exp_dtype:
                    errors.append(f"{t_path}.dtype: expected {exp_dtype!r}, got {dtype!r}")
                if len(shape) != len(exp_dims):
                    errors.append(
                        f"{t_path}.shape: rank {len(shape)} != schema rank {len(exp_dims)}"
                    )
                else:
                    for dim_idx, (actual_dim, spec_dim) in enumerate(zip(shape, exp_dims)):
                        if spec_dim.isdigit() and actual_dim != int(spec_dim):
                            errors.append(
                                f"{t_path}.shape[{dim_idx}]: expected {spec_dim}, got {actual_dim}"
                            )

        # Sort byte intervals by start offset to detect any overlapping slices.
        intervals.sort(key=lambda item: (item[0], item[1]))
        for idx in range(len(intervals) - 1):
            start_a, end_a, name_a = intervals[idx]
            start_b, _end_b, name_b = intervals[idx + 1]
            if start_b < end_a:
                errors.append(
                    f"{p_path}.tensors: {name_a!r} [{start_a},{end_a}) overlaps {name_b!r} starting at {start_b}"
                )

        if verify_files and bundle_dir is not None:
            bin_path = (bundle_dir / prompt["path"]).resolve()
            if not bin_path.is_file():
                errors.append(f"{p_path}.path: missing file {prompt['path']!r}")
            elif bin_path.stat().st_size != file_bytes:
                errors.append(
                    f"{p_path}.bytes: declared {file_bytes} != actual {bin_path.stat().st_size}"
                )


def validate_manifest_semantics(
    manifest: Mapping[str, Any],
    *,
    bundle_dir: pathlib.Path | None = None,
    verify_files: bool = False,
) -> list[str]:
    """Run cross-field semantic checks on a schema-valid `bundle_manifest.json` dict.

    Args:
        manifest: Parsed VoiceBundle v1 manifest mapping.
        bundle_dir: Optional bundle root used when `verify_files=True`.
        verify_files: If True, check referenced voice `.bin` files on disk.

    Returns:
        List of semantic validation error strings (empty when valid).
    """
    errors: list[str] = []
    artifacts = manifest["artifacts"]
    pipeline = manifest["pipeline"]
    family_id = manifest["family"]["id"]
    backend = manifest["backend"]

    for fe_artifact in manifest["frontend"].get("artifacts", ()):
        if fe_artifact not in artifacts:
            errors.append(
                f"$.frontend.artifacts: unknown artifact {fe_artifact!r}"
            )

    for art_name, art in artifacts.items():
        if art["precision"] == "mixed":
            quant = art.get("quantization")
            if not isinstance(quant, Mapping) or not quant.get("fp32_ops"):
                errors.append(
                    f"$.artifacts.{art_name}: precision='mixed' requires quantization.fp32_ops"
                )
        if "specialization" in art and art["format"] != "aimodelc":
            errors.append(
                f"$.artifacts.{art_name}.specialization: only valid for format='aimodelc'"
            )

    req_caps = set(backend.get("required_capabilities", ()))
    if "multifunction" in req_caps:
        if not any("functions" in art for art in artifacts.values()):
            errors.append(
                "$.backend.required_capabilities: 'multifunction' requested but no artifact declares 'functions'"
            )

    # Validate shared semantic stage.
    sem = pipeline["semantic"]
    sem_art_name = sem["artifact"]
    if sem_art_name not in artifacts:
        errors.append(f"$.pipeline.semantic.artifact: unknown artifact {sem_art_name!r}")
    else:
        _check_strictly_ascending(
            sem["prefill_buckets"], "$.pipeline.semantic.prefill_buckets", errors
        )
        prefill_tmpl = sem["functions"]["prefill"]
        step_tmpl = sem["functions"]["step"]
        expected_sem_fns = [_resolve_template(prefill_tmpl, b) for b in sem["prefill_buckets"]]
        if "{B}" in step_tmpl:
            errors.append("$.pipeline.semantic.functions.step: step function must not take {B}")
        expected_sem_fns.append(step_tmpl)
        _check_artifact_functions(
            artifacts, sem_art_name, expected_sem_fns, "$.pipeline.semantic", errors
        )
        sem_art = artifacts[sem_art_name]
        if "stateful_kv" in req_caps and "state" not in sem_art:
            errors.append(
                f"$.artifacts.{sem_art_name}: backend requires 'stateful_kv' so semantic artifact must declare 'state'"
            )
        if "state" in sem_art and sem["prefill_buckets"]:
            kv_cap = int(sem_art["state"]["kv_capacity"])
            if kv_cap < max(sem["prefill_buckets"]):
                errors.append(
                    f"$.artifacts.{sem_art_name}.state.kv_capacity ({kv_cap}) < max prefill bucket ({max(sem['prefill_buckets'])})"
                )

    # Validate family-specific intermediate stages.
    if family_id == "gsv-vits":
        aco = pipeline["acoustic"]
        aco_art = aco["artifact"]
        if aco_art not in artifacts:
            errors.append(f"$.pipeline.acoustic.artifact: unknown artifact {aco_art!r}")
        else:
            _check_strictly_ascending(aco["buckets"], "$.pipeline.acoustic.buckets", errors)
            expected_aco_fns: list[str] = []
            for b in aco["buckets"]:
                expected_aco_fns.append(_resolve_template(aco["functions"]["prior"], b))
                expected_aco_fns.append(_resolve_template(aco["functions"]["flow"], b))
            _check_artifact_functions(
                artifacts, aco_art, expected_aco_fns, "$.pipeline.acoustic", errors
            )
    elif family_id == "gsv-cfm":
        enc = pipeline["encoder"]
        enc_art = enc["artifact"]
        if enc_art not in artifacts:
            errors.append(f"$.pipeline.encoder.artifact: unknown artifact {enc_art!r}")
        else:
            _check_strictly_ascending(enc["buckets"], "$.pipeline.encoder.buckets", errors)
            expected_enc_fns = [_resolve_template(enc["function"], b) for b in enc["buckets"]]
            _check_artifact_functions(
                artifacts, enc_art, expected_enc_fns, "$.pipeline.encoder", errors
            )

        cfm = pipeline["cfm"]
        cfm_art = cfm["artifact"]
        if "{B}" in cfm["function"]:
            errors.append("$.pipeline.cfm.function: single-function field must not contain {B}")
        if cfm_art not in artifacts:
            errors.append(f"$.pipeline.cfm.artifact: unknown artifact {cfm_art!r}")
        else:
            _check_artifact_functions(
                artifacts, cfm_art, [cfm["function"]], "$.pipeline.cfm", errors
            )
        steps = cfm["steps"]
        if not (steps["min"] <= steps["default"] <= steps["max"]):
            errors.append(
                f"$.pipeline.cfm.steps: must satisfy min ({steps['min']}) <= default ({steps['default']}) <= max ({steps['max']})"
            )
        if cfm["loop"] == "unrolled" and not (steps["min"] == steps["default"] == steps["max"]):
            errors.append(
                "$.pipeline.cfm: loop='unrolled' requires steps.min == steps.default == steps.max"
            )
        if cfm["overlap_frames"] >= cfm["chunk_frames"]:
            errors.append(
                f"$.pipeline.cfm: overlap_frames ({cfm['overlap_frames']}) must be < chunk_frames ({cfm['chunk_frames']})"
            )

    # Validate shared vocoder window invariants.
    voc = pipeline["vocoder"]
    voc_art = voc["artifact"]
    if "function" in voc and "{B}" in voc["function"]:
        errors.append("$.pipeline.vocoder.function: single-function field must not contain {B}")
    if voc_art not in artifacts:
        errors.append(f"$.pipeline.vocoder.artifact: unknown artifact {voc_art!r}")
    elif "function" in voc:
        _check_artifact_functions(
            artifacts, voc_art, [voc["function"]], "$.pipeline.vocoder", errors
        )

    win = voc["window"]
    rf = int(voc["receptive_field_frames"])
    if win["frames"] != win["core"] + 2 * win["halo"]:
        errors.append(
            f"$.pipeline.vocoder.window: frames ({win['frames']}) != core ({win['core']}) + 2*halo ({2 * win['halo']})"
        )
    if win["halo"] < rf:
        errors.append(
            f"$.pipeline.vocoder.window.halo ({win['halo']}) < receptive_field_frames ({rf})"
        )

    # Validate VoicePrompt schema & byte bounds.
    _validate_voice_prompts(manifest, bundle_dir, verify_files, errors)

    # Validate resolved_policy consistency against pipeline & artifacts.
    rp = manifest["resolved_policy"]
    rp_win = rp["vocoder_window"]
    if rp_win["core_frames"] != win["core"]:
        errors.append(
            f"$.resolved_policy.vocoder_window.core_frames ({rp_win['core_frames']}) != pipeline.vocoder.window.core ({win['core']})"
        )
    if rp_win["halo_frames"] != win["halo"]:
        errors.append(
            f"$.resolved_policy.vocoder_window.halo_frames ({rp_win['halo_frames']}) != pipeline.vocoder.window.halo ({win['halo']})"
        )

    rp_buckets = rp["buckets"]
    if "semantic_prefill" in rp_buckets and rp_buckets["semantic_prefill"] != sem["prefill_buckets"]:
        errors.append(
            "$.resolved_policy.buckets.semantic_prefill does not match pipeline.semantic.prefill_buckets"
        )
    if family_id == "gsv-vits" and "acoustic" in rp_buckets:
        if rp_buckets["acoustic"] != pipeline["acoustic"]["buckets"]:
            errors.append(
                "$.resolved_policy.buckets.acoustic does not match pipeline.acoustic.buckets"
            )
    if family_id == "gsv-cfm" and "encoder" in rp_buckets:
        if rp_buckets["encoder"] != pipeline["encoder"]["buckets"]:
            errors.append(
                "$.resolved_policy.buckets.encoder does not match pipeline.encoder.buckets"
            )
    if "corpus_stats" in rp_buckets:
        cs = rp_buckets["corpus_stats"]
        if all(k in cs for k in ("p50", "p95", "p99")):
            if not (cs["p50"] <= cs["p95"] <= cs["p99"]):
                errors.append(
                    f"$.resolved_policy.buckets.corpus_stats: quantiles must satisfy p50 <= p95 <= p99"
                )

    for stage_name, prec in rp["precision"].items():
        if stage_name in artifacts and artifacts[stage_name]["precision"] != prec:
            errors.append(
                f"$.resolved_policy.precision.{stage_name} ({prec!r}) != artifacts.{stage_name}.precision ({artifacts[stage_name]['precision']!r})"
            )

    for stage_name, cu in rp["compute_units"].items():
        if stage_name in artifacts and artifacts[stage_name]["compute_units"] != cu:
            errors.append(
                f"$.resolved_policy.compute_units.{stage_name} ({cu!r}) != artifacts.{stage_name}.compute_units ({artifacts[stage_name]['compute_units']!r})"
            )

    if family_id == "gsv-cfm" and "cfm" in rp:
        rp_cfm = rp["cfm"]
        if "steps" in rp_cfm and rp_cfm["steps"] != pipeline["cfm"]["steps"]["default"]:
            errors.append(
                "$.resolved_policy.cfm.steps does not match pipeline.cfm.steps.default"
            )
        if "loop" in rp_cfm and rp_cfm["loop"] != pipeline["cfm"]["loop"]:
            errors.append(
                "$.resolved_policy.cfm.loop does not match pipeline.cfm.loop"
            )

    return errors


def validate_manifest(
    manifest: Mapping[str, Any],
    *,
    schema_path: pathlib.Path | None = None,
    bundle_dir: pathlib.Path | None = None,
    verify_files: bool = False,
) -> None:
    """Validate a VoiceBundle v1 manifest against JSON Schema and semantic rules.

    Args:
        manifest: Parsed `bundle_manifest.json` dictionary.
        schema_path: Optional override path to `voicebundle-1.schema.json`.
        bundle_dir: Optional bundle root used when `verify_files=True`.
        verify_files: If True, verify voice prompt `.bin` file sizes on disk.

    Raises:
        ContractValidationError: If any schema or semantic rule fails.
    """
    resolved_schema = (
        schema_path
        if schema_path is not None
        else default_schemas_dir() / "voicebundle-1.schema.json"
    )
    schema = _load_schema(resolved_schema)
    schema_errors = validate_against_schema(manifest, schema)
    if schema_errors:
        raise ContractValidationError(schema_errors)

    semantic_errors = validate_manifest_semantics(
        manifest, bundle_dir=bundle_dir, verify_files=verify_files
    )
    if semantic_errors:
        raise ContractValidationError(semantic_errors)


def validate_manifest_file(
    manifest_path: pathlib.Path,
    *,
    schema_path: pathlib.Path | None = None,
    verify_files: bool = False,
) -> dict[str, Any]:
    """Load and validate a `bundle_manifest.json` file from disk.

    Args:
        manifest_path: Path to `bundle_manifest.json`.
        schema_path: Optional override path to `voicebundle-1.schema.json`.
        verify_files: If True, verify referenced voice `.bin` files in the same bundle dir.

    Returns:
        Validated manifest dictionary.

    Raises:
        ContractValidationError: On schema or semantic validation failure.
        OSError: If the file cannot be read.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    with manifest_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    validate_manifest(
        data,
        schema_path=schema_path,
        bundle_dir=manifest_path.parent,
        verify_files=verify_files,
    )
    return data


def validate_policy(
    policy: Mapping[str, Any],
    *,
    schema_path: pathlib.Path | None = None,
    receptive_field_frames: int | None = None,
) -> None:
    """Validate an `ExportPolicy` dictionary against schema and semantic rules.

    Args:
        policy: Parsed YAML/JSON policy dictionary.
        schema_path: Optional override path to `export-policy-1.schema.json`.
        receptive_field_frames: Optional vocoder receptive field; when given and
            `vocoder_window.halo_frames` is an integer, enforces `halo >= rf`.

    Raises:
        ContractValidationError: On schema or semantic validation failure.
    """
    resolved_schema = (
        schema_path
        if schema_path is not None
        else default_schemas_dir() / "export-policy-1.schema.json"
    )
    schema = _load_schema(resolved_schema)
    schema_errors = validate_against_schema(policy, schema)
    if schema_errors:
        raise ContractValidationError(schema_errors)

    errors: list[str] = []
    buckets = policy["buckets"]
    max_buckets = buckets.get("max_buckets_per_stage")
    for field in ("semantic_prefill", "acoustic", "encoder"):
        val = buckets.get(field)
        if isinstance(val, list):
            _check_strictly_ascending(val, f"$.buckets.{field}", errors)
            if max_buckets is not None and len(val) > int(max_buckets):
                errors.append(
                    f"$.buckets.{field}: length {len(val)} exceeds max_buckets_per_stage ({max_buckets})"
                )

    if policy["backend"] == "coreml" and "coreai_distribution" in policy:
        errors.append("$.coreai_distribution: only valid when backend == 'coreai'")

    halo = policy["vocoder_window"]["halo_frames"]
    if receptive_field_frames is not None and isinstance(halo, int) and not isinstance(halo, bool):
        if halo < receptive_field_frames:
            errors.append(
                f"$.vocoder_window.halo_frames ({halo}) < receptive_field_frames ({receptive_field_frames})"
            )

    quant_map = policy.get("quantization", {})
    for stage, prec in policy["precision"].items():
        if prec == "mixed":
            stage_q = quant_map.get(stage)
            if not isinstance(stage_q, Mapping) or not stage_q.get("fp32_ops"):
                errors.append(
                    f"$.precision.{stage}: 'mixed' requires quantization.{stage}.fp32_ops"
                )

    if errors:
        raise ContractValidationError(errors)


def load_and_validate_policy(
    policy_path: pathlib.Path,
    *,
    schema_path: pathlib.Path | None = None,
    receptive_field_frames: int | None = None,
) -> dict[str, Any]:
    """Load a YAML export policy file and validate it against `export-policy-1`.

    Args:
        policy_path: Path to YAML policy preset or custom policy file.
        schema_path: Optional override path to `export-policy-1.schema.json`.
        receptive_field_frames: Optional vocoder receptive field constraint.

    Returns:
        Validated policy dictionary.

    Raises:
        ContractValidationError: On schema or semantic validation failure.
        yaml.YAMLError: If YAML parsing fails.
    """
    with policy_path.open("r", encoding="utf-8") as fh:
        # `yaml.safe_load` parses YAML safely without arbitrary Python object tags.
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ContractValidationError(["Policy root must be a YAML mapping"])
    validate_policy(
        data,
        schema_path=schema_path,
        receptive_field_frames=receptive_field_frames,
    )
    return data


def _find_enclosing_git_roots(path: pathlib.Path) -> list[pathlib.Path]:
    """Find any `.git` worktree roots enclosing `path` via ancestor walk and git CLI."""
    roots: list[pathlib.Path] = []
    resolved = path.resolve()

    for candidate in (resolved, *resolved.parents):
        if (candidate / ".git").exists():
            roots.append(candidate)

    # Also query `git rev-parse --show-toplevel` on the nearest existing ancestor
    # so worktrees/submodules whose `.git` lies elsewhere are still detected.
    probe = resolved
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    if probe.exists():
        proc = subprocess.run(
            ["git", "-C", str(probe), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            toplevel = pathlib.Path(proc.stdout.strip()).resolve()
            if toplevel not in roots:
                roots.append(toplevel)

    return roots


def ensure_output_outside_git_worktree(
    output_path: pathlib.Path | str,
    *,
    repo_root: pathlib.Path | None = None,
) -> pathlib.Path:
    """Enforce Layer 4 firewall: refuse any exporter output inside a git worktree.

    Args:
        output_path: Candidate directory or file path for exporter output.
        repo_root: Optional repository root to additionally guard against.

    Returns:
        Resolved `Path` guaranteed to sit outside all detected git worktrees.

    Raises:
        OutputPathFirewallError: If `output_path` is inside any git worktree.
    """
    resolved_out = pathlib.Path(output_path).expanduser().resolve()
    git_roots = _find_enclosing_git_roots(resolved_out)
    if repo_root is not None:
        resolved_repo = repo_root.resolve()
        if resolved_repo not in git_roots:
            git_roots.append(resolved_repo)

    for root in git_roots:
        if resolved_out == root or resolved_out.is_relative_to(root):
            raise OutputPathFirewallError(
                [
                    f"L4 firewall refused output path {str(resolved_out)!r} because it lies inside git worktree {str(root)!r}"
                ]
            )

    return resolved_out

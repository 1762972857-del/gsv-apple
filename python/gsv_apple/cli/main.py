from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from gsv_apple import __version__
from gsv_apple.cli.ab import register_ab_subparser
from gsv_apple.cli.pipeline_ops import (
    VoicePromptTooLongError,
    run_bundle,
    run_export,
    run_inspect,
    run_plan,
    run_verify,
)
from gsv_apple.core.contract import ContractValidationError, OutputPathFirewallError
from gsv_apple.core.process_runner import StageExecutionError


def _opt_path(raw: str | None) -> Path | None:
    return Path(raw) if raw is not None else None


def _handle_inspect(args: argparse.Namespace) -> dict[str, Any]:
    return run_inspect(
        gpt_path=Path(args.gpt),
        sovits_path=Path(args.sovits),
        upstream_dir=_opt_path(args.upstream_dir),
        hubert_path=_opt_path(args.hubert),
        sv_path=_opt_path(args.sv),
        strict_upstream=bool(args.strict_upstream),
        timeout_s=float(args.timeout),
    )


def _handle_plan(args: argparse.Namespace) -> dict[str, Any]:
    return run_plan(
        policy_ref=args.policy,
        overrides=list(args.overrides or ()),
        gpt_path=_opt_path(args.gpt),
        sovits_path=_opt_path(args.sovits),
        upstream_dir=_opt_path(args.upstream_dir),
        strict_upstream=bool(args.strict_upstream),
        corpus_path=_opt_path(args.corpus),
        out_path=_opt_path(args.out),
        dict_dir=_opt_path(args.dict_dir),
    )


def _handle_export(args: argparse.Namespace) -> dict[str, Any]:
    return run_export(
        gpt_path=Path(args.gpt),
        sovits_path=Path(args.sovits),
        bundle_id=str(args.bundle_id),
        display_name=args.display_name,
        policy_ref=args.policy,
        overrides=list(args.overrides or ()),
        out_dir=_opt_path(args.out),
        work_dir=_opt_path(args.work_dir),
        report_out=_opt_path(args.report_out),
        corpus_path=_opt_path(args.corpus),
        upstream_dir=_opt_path(args.upstream_dir),
        hubert_path=_opt_path(args.hubert),
        sv_path=_opt_path(args.sv),
        strict_upstream=bool(args.strict_upstream),
        ref_audio=_opt_path(args.ref_audio),
        ref_text=args.ref_text,
        voice_name=str(args.voice_name),
        ref_lang=str(args.ref_lang),
        voice_args=list(args.voice or ()),
        voices_json=_opt_path(args.voices_json),
        default_voice=args.default_voice,
        dict_dir=_opt_path(args.dict_dir),
        no_dict=bool(args.no_dict),
        require_dict=bool(args.require_dict),
        user_dict=_opt_path(args.user_dict),
        skip_verify=bool(args.skip_verify),
        timeout_s=float(args.timeout),
    )


def _handle_verify(args: argparse.Namespace) -> dict[str, Any]:
    target = args.bundle_opt or args.bundle_dir
    if not target:
        raise ValueError("verify requires a bundle directory (positional or --bundle)")
    return run_verify(
        bundle_dir=Path(target),
        gpt_path=_opt_path(args.gpt),
        sovits_path=_opt_path(args.sovits),
        reference_npz=_opt_path(args.reference_npz),
        upstream_dir=_opt_path(args.upstream_dir),
        hubert_path=_opt_path(args.hubert),
        sv_path=_opt_path(args.sv),
        strict_upstream=bool(args.strict_upstream),
        work_dir=_opt_path(args.work_dir),
        timeout_s=float(args.timeout),
    )


def _handle_bundle(args: argparse.Namespace) -> dict[str, Any]:
    src = args.source_opt or args.source_dir
    if not src:
        raise ValueError("bundle requires a source bundle directory (positional or --source)")
    return run_bundle(
        source_dir=Path(src),
        out_dir=Path(args.out),
        bundle_id=args.bundle_id,
        display_name=args.display_name,
        gpt_path=_opt_path(args.gpt),
        sovits_path=_opt_path(args.sovits),
        upstream_dir=_opt_path(args.upstream_dir),
        hubert_path=_opt_path(args.hubert),
        sv_path=_opt_path(args.sv),
        strict_upstream=bool(args.strict_upstream),
        ref_audio=_opt_path(args.ref_audio),
        ref_text=args.ref_text,
        voice_name=str(args.voice_name),
        ref_lang=str(args.ref_lang),
        voice_args=list(args.voice or ()),
        voices_json=_opt_path(args.voices_json),
        default_voice=args.default_voice,
        replace_voices=bool(args.replace_voices),
        dict_dir=_opt_path(args.dict_dir),
        no_dict=bool(args.no_dict),
        user_dict=_opt_path(args.user_dict),
        memory_policy_ref=args.memory_policy,
        overrides=list(args.overrides or ()),
        timeout_s=float(args.timeout),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gsv-apple",
        description="Mac export factory and VoiceBundle CLI for GPT-SoVITS on Apple Silicon.",
    )
    parser.add_argument("--version", action="version", version=f"gsv-apple {__version__}")
    parser.add_argument("--json", action="store_true", default=False, help="Emit JSON output")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # inspect
    p_inspect = subparsers.add_parser("inspect", help="Inspect GPT & SoVITS checkpoints read-only")
    p_inspect.add_argument("--gpt", required=True, help="Path to GPT .ckpt file")
    p_inspect.add_argument("--sovits", required=True, help="Path to SoVITS .pth file")
    p_inspect.add_argument("--upstream-dir", default=None, help="Optional local GPT-SoVITS checkout")
    p_inspect.add_argument("--hubert", default=None, help="Optional local chinese-hubert-base directory")
    p_inspect.add_argument("--sv", default=None, help="Optional local ERes2NetV2 checkpoint")
    p_inspect.add_argument("--strict-upstream", action="store_true", default=False)
    p_inspect.add_argument("--timeout", type=float, default=300.0)
    p_inspect.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    p_inspect.set_defaults(func=_handle_inspect)

    # plan
    p_plan = subparsers.add_parser("plan", help="Resolve export policy, buckets, window, and memory estimate")
    p_plan.add_argument("--policy", default="balanced_dialogue", help="Preset name or YAML path")
    p_plan.add_argument("--set", dest="overrides", action="append", default=[], help="Override key.subkey=value")
    p_plan.add_argument("--gpt", default=None, help="Optional GPT checkpoint for exact receptive field")
    p_plan.add_argument("--sovits", default=None, help="Optional SoVITS checkpoint for exact receptive field")
    p_plan.add_argument("--upstream-dir", default=None)
    p_plan.add_argument("--strict-upstream", action="store_true", default=False)
    p_plan.add_argument("--corpus", default=None, help="Optional .txt or .jsonl corpus for bucket evaluation/planning")
    p_plan.add_argument("--dict-dir", default=None, help="Optional OpenJTalk dictionary directory")
    p_plan.add_argument("--out", default=None, help="Optional path outside git worktree to write resolved_policy.json")
    p_plan.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    p_plan.set_defaults(func=_handle_plan)

    # export
    p_export = subparsers.add_parser("export", help="Export and verify a VoiceBundle v1 (.gsvbundle)")
    p_export.add_argument("--gpt", required=True, help="Path to GPT .ckpt file")
    p_export.add_argument("--sovits", required=True, help="Path to SoVITS .pth file")
    p_export.add_argument("--bundle-id", required=True, help="VoiceBundle slug (e.g. my-voice-v1)")
    p_export.add_argument("--display-name", default=None, help="Optional human display name")
    p_export.add_argument("--policy", default="balanced_dialogue", help="Preset name or YAML path")
    p_export.add_argument("--set", dest="overrides", action="append", default=[], help="Override key.subkey=value")
    p_export.add_argument("--out", default=None, help="Output .gsvbundle directory outside git worktree")
    p_export.add_argument("--work-dir", default=None, help="Optional external scratch directory")
    p_export.add_argument("--report-out", default=None, help="Optional external path for run_report.json")
    p_export.add_argument("--corpus", default=None, help="Optional .txt or .jsonl corpus")
    p_export.add_argument("--upstream-dir", default=None, help="Optional local GPT-SoVITS checkout")
    p_export.add_argument("--hubert", default=None, help="Optional local chinese-hubert-base directory")
    p_export.add_argument("--sv", default=None, help="Optional local ERes2NetV2 checkpoint")
    p_export.add_argument("--strict-upstream", action="store_true", default=False)
    p_export.add_argument("--ref-audio", default=None, help="Single-voice reference WAV path")
    p_export.add_argument("--ref-text", default=None, help="Single-voice reference transcript")
    p_export.add_argument("--voice-name", default="default", help="Voice name for --ref-audio/--ref-text")
    p_export.add_argument("--ref-lang", default="ja", help="Language tag for --ref-audio/--ref-text")
    p_export.add_argument(
        "--voice",
        action="append",
        default=[],
        help="Repeatable voice spec: name=audio_path::ref_text[::lang]",
    )
    p_export.add_argument("--voices-json", default=None, help="JSON file describing multiple voices")
    p_export.add_argument("--default-voice", default=None, help="Default voice name")
    p_export.add_argument("--dict-dir", default=None, help="OpenJTalk dictionary directory to bundle")
    p_export.add_argument("--no-dict", action="store_true", default=False, help="Do not bundle OpenJTalk dictionary")
    p_export.add_argument(
        "--require-dict",
        action="store_true",
        default=False,
        help="Fail if verified OpenJTalk dictionary is not available",
    )
    p_export.add_argument("--user-dict", default=None, help="Optional MeCab user.dict file to bundle")
    p_export.add_argument("--skip-verify", action="store_true", default=False, help="Skip numeric parity verification")
    p_export.add_argument("--timeout", type=float, default=900.0)
    p_export.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    p_export.set_defaults(func=_handle_export)

    # verify
    p_verify = subparsers.add_parser("verify", help="Verify VoiceBundle manifest, digests, MIL, and optional parity")
    p_verify.add_argument("bundle_dir", nargs="?", default=None, help="Path to .gsvbundle directory")
    p_verify.add_argument("--bundle", dest="bundle_opt", default=None, help="Path to .gsvbundle directory")
    p_verify.add_argument("--gpt", default=None, help="Optional GPT checkpoint for dual-process parity")
    p_verify.add_argument("--sovits", default=None, help="Optional SoVITS checkpoint for dual-process parity")
    p_verify.add_argument("--reference-npz", default=None, help="Optional precomputed PyTorch reference NPZ")
    p_verify.add_argument("--upstream-dir", default=None)
    p_verify.add_argument("--hubert", default=None)
    p_verify.add_argument("--sv", default=None)
    p_verify.add_argument("--strict-upstream", action="store_true", default=False)
    p_verify.add_argument("--work-dir", default=None)
    p_verify.add_argument("--timeout", type=float, default=600.0)
    p_verify.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    p_verify.set_defaults(func=_handle_verify)

    # bundle
    p_bundle = subparsers.add_parser("bundle", help="Repackage an existing .gsvbundle without recompiling models")
    p_bundle.add_argument("source_dir", nargs="?", default=None, help="Source .gsvbundle directory")
    p_bundle.add_argument("--source", "--from", dest="source_opt", default=None, help="Source .gsvbundle directory")
    p_bundle.add_argument("--out", required=True, help="Output .gsvbundle directory outside git worktree")
    p_bundle.add_argument("--bundle-id", default=None)
    p_bundle.add_argument("--display-name", default=None)
    p_bundle.add_argument("--gpt", default=None, help="GPT checkpoint when adding new voices")
    p_bundle.add_argument("--sovits", default=None, help="SoVITS checkpoint when adding new voices")
    p_bundle.add_argument("--upstream-dir", default=None)
    p_bundle.add_argument("--hubert", default=None)
    p_bundle.add_argument("--sv", default=None)
    p_bundle.add_argument("--strict-upstream", action="store_true", default=False)
    p_bundle.add_argument("--ref-audio", default=None)
    p_bundle.add_argument("--ref-text", default=None)
    p_bundle.add_argument("--voice-name", default="default")
    p_bundle.add_argument("--ref-lang", default="ja")
    p_bundle.add_argument("--voice", action="append", default=[])
    p_bundle.add_argument("--voices-json", default=None)
    p_bundle.add_argument("--default-voice", default=None)
    p_bundle.add_argument("--replace-voices", action="store_true", default=False)
    p_bundle.add_argument("--dict-dir", default=None)
    p_bundle.add_argument("--no-dict", action="store_true", default=False)
    p_bundle.add_argument("--user-dict", default=None)
    p_bundle.add_argument("--memory-policy", default=None, help="Preset name or YAML path to update memory_policy")
    p_bundle.add_argument("--set", dest="overrides", action="append", default=[])
    p_bundle.add_argument("--timeout", type=float, default=600.0)
    p_bundle.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    p_bundle.set_defaults(func=_handle_bundle)

    # ab
    register_ab_subparser(subparsers)

    return parser


def _format_human(command: str, result: Mapping[str, Any]) -> str:
    if command == "inspect":
        insp = result["inspection"]
        return (
            f"family={insp['family_id']} variant={insp['variant']} "
            f"sample_rate={insp['sample_rate']} hop_samples={insp['hop_samples']} "
            f"receptive_field_frames={insp['receptive_field_frames']}"
        )
    if command == "plan":
        vw = result["vocoder_window"]
        mem = result["memory_estimate"]
        return (
            f"profile={result['resolved_policy']['profile']} policy_sha256={result['policy_sha256'][:12]} "
            f"window={vw['core']}+2*{vw['halo']}={vw['frames']} "
            f"est_weights_mb={mem['total_weight_mb']} est_total_mb={mem['total_mb']}"
        )
    if command == "export":
        gate = result["quality_gate"]
        return (
            f"bundle={result['bundle_dir']} numeric={gate['numeric']['status']} "
            f"ear_review={gate['ear_review']} report={result['report_path']}"
        )
    if command == "verify":
        status = "PASS" if result.get("ok") else "FAIL"
        lines = [f"verify={status} bundle={result['bundle_dir']}"]
        for err in result.get("errors", ()):
            lines.append(f"  - {err}")
        return "\n".join(lines)
    if command == "bundle":
        return (
            f"bundle={result['bundle_dir']} voices={','.join(result['voices'])} "
            f"ear_review={result['ear_review']}"
        )
    return json.dumps(result, indent=2, ensure_ascii=False)


def _exit_code_for_error(exc: BaseException) -> int:
    if isinstance(exc, OutputPathFirewallError):
        return 2
    if isinstance(exc, ContractValidationError):
        return 3
    if isinstance(exc, PermissionError):
        return 4
    if isinstance(exc, FileNotFoundError):
        return 5
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    as_json = bool(getattr(args, "json", False))
    command = str(getattr(args, "command", ""))

    try:
        outcome = args.func(args)
    except (
        OutputPathFirewallError,
        ContractValidationError,
        VoicePromptTooLongError,
        PermissionError,
        FileNotFoundError,
        ValueError,
        RuntimeError,
        KeyError,
        StageExecutionError,
    ) as exc:
        code = _exit_code_for_error(exc)
        if as_json:
            print(
                json.dumps(
                    {"ok": False, "error_type": type(exc).__name__, "error": str(exc)},
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )
        else:
            print(f"error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return code

    if isinstance(outcome, int):
        return outcome

    if isinstance(outcome, Mapping):
        if as_json:
            print(json.dumps(outcome, indent=2, ensure_ascii=False))
        else:
            for warn in outcome.get("warnings", ()):
                msg = warn.get("message", str(warn)) if isinstance(warn, Mapping) else str(warn)
                print(f"warning: {msg}", file=sys.stderr)
            print(_format_human(command, outcome))
        if outcome.get("ok") is False:
            return 1
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

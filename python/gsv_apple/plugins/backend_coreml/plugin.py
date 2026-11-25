from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence
import uuid

import numpy as np

from gsv_apple.core.contract import ensure_output_outside_git_worktree
from gsv_apple.core.interfaces import BackendCapabilities, StageExportSpec
from gsv_apple.core.process_runner import StageResult, SubprocessStageRunner
from gsv_apple.plugins.backend_coreml.mil_passes import verify_compiled_artifact


_QUANT_SCHEMA_KEYS = ("method", "nbits", "granularity", "block_size", "fp32_ops")


def compute_directory_digest_and_size(root: Path) -> tuple[str, int]:
    entries: list[tuple[str, str]] = []
    total_bytes = 0
    for item in root.rglob("*"):
        if not item.is_file() or item.name == ".DS_Store":
            continue
        rel = item.relative_to(root).as_posix()
        with item.open("rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
        entries.append((rel, digest))
        total_bytes += item.stat().st_size
    entries.sort(key=lambda pair: pair[0])
    listing = "\n".join(f"{rel}\t{digest}" for rel, digest in entries).encode("utf-8")
    return hashlib.sha256(listing).hexdigest(), total_bytes


def _build_manifest_quantization(
    precision: str,
    raw_quant: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if precision == "w8":
        base: dict[str, Any] = {
            "method": "linear",
            "nbits": 8,
            "granularity": "per_channel",
        }
    elif precision == "w4":
        base = {
            "method": "linear",
            "nbits": 4,
            "granularity": "per_block",
            "block_size": 32,
        }
    elif precision == "mixed":
        base = {}
    else:
        return None

    if raw_quant:
        for key in _QUANT_SCHEMA_KEYS:
            if key in raw_quant and raw_quant[key] is not None:
                base[key] = raw_quant[key]
    return base or None


class CoreMLBackendPlugin:
    def __init__(
        self,
        *,
        python_executable: str | Path | None = None,
        timeout_s: float = 300.0,
    ) -> None:
        self._python_executable = (
            str(python_executable) if python_executable is not None else sys.executable
        )
        self._timeout_s = float(timeout_s)
        self._runner = SubprocessStageRunner(
            python_executable=self._python_executable,
            default_timeout_s=self._timeout_s,
        )
        self.last_stage_result: StageResult | None = None
        self.last_compile_report: dict[str, Any] | None = None

    @property
    def backend_id(self) -> str:
        return "coreml"

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            stateful_kv=True,
            multifunction=True,
            output_backings=True,
            zero_copy_outputs=False,
            supported_formats=("mlmodelc", "mlpackage"),
            min_ios_version="18.0",
        )

    def capture_and_compile(
        self,
        stage_spec: StageExportSpec,
        work_dir: Path,
        output_dir: Path,
    ) -> Mapping[str, Any]:
        verified_work = ensure_output_outside_git_worktree(work_dir)
        verified_out = ensure_output_outside_git_worktree(output_dir)
        verified_work.mkdir(parents=True, exist_ok=True)
        verified_out.mkdir(parents=True, exist_ok=True)

        compile_dir = verified_work / f".compile_{stage_spec.stage_name}_{uuid.uuid4().hex}"
        compile_dir.mkdir(parents=True, exist_ok=True)
        req_path = compile_dir / "request.json"
        resp_path = compile_dir / "response.json"

        metadata = dict(stage_spec.metadata)
        req_doc = {
            "stage_name": stage_spec.stage_name,
            "wrapper_path": str(Path(stage_spec.wrapper_path).resolve()),
            "input_specs": dict(stage_spec.input_specs),
            "compute_units": stage_spec.compute_units,
            "precision": stage_spec.precision,
            "metadata": metadata,
            "work_dir": str(compile_dir),
            "output_dir": str(verified_out),
        }
        req_path.write_text(json.dumps(req_doc), encoding="utf-8")

        python_root = Path(__file__).resolve().parents[3]
        py_paths = [str(python_root)]
        if os.environ.get("PYTHONPATH"):
            py_paths.append(os.environ["PYTHONPATH"])

        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(py_paths)
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        # Converter runs in its own subprocess because ct.convert(..., source="pytorch")
        # imports torch + coremltools together while keeping native Core ML unloaded.
        proc = subprocess.run(
            [
                self._python_executable,
                "-B",
                "-m",
                "gsv_apple.plugins.backend_coreml.converter_worker",
                str(req_path),
                str(resp_path),
            ],
            capture_output=True,
            text=True,
            timeout=self._timeout_s,
            env=env,
            cwd=str(compile_dir),
            check=False,
        )

        resp_data: dict[str, Any] | None = None
        if resp_path.is_file():
            try:
                resp_data = json.loads(resp_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                resp_data = None

        if proc.returncode != 0 or not resp_data or not resp_data.get("ok"):
            detail = (
                f"{resp_data.get('error_type')}: {resp_data.get('error_message')}\n{resp_data.get('traceback', '')}"
                if resp_data and not resp_data.get("ok")
                else (proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}")
            )
            raise RuntimeError(
                f"Core ML conversion failed for stage {stage_spec.stage_name!r}: {detail}"
            )

        if not resp_data.get("skip_model_load_verified"):
            raise RuntimeError("Converter worker did not verify skip_model_load=True")

        artifact_path = Path(resp_data["artifact_path"]).resolve()
        verify_report = self.verify_compiled_artifact(artifact_path)
        if not verify_report["ok"]:
            raise RuntimeError(
                f"Compiled artifact verification failed for {artifact_path.name}: {verify_report}"
            )

        self.last_compile_report = {
            "converter": resp_data,
            "verification": verify_report,
        }

        sha256_hex, total_bytes = compute_directory_digest_and_size(artifact_path)
        path_prefix = metadata.get("path_prefix")
        rel_path = (
            f"{str(path_prefix).strip('/')}/{artifact_path.name}"
            if path_prefix
            else artifact_path.name
        )

        artifact_desc: dict[str, Any] = {
            "path": rel_path,
            "format": str(resp_data["format"]),
            "sha256": sha256_hex,
            "bytes": total_bytes,
            "precision": stage_spec.precision,
            "compute_units": stage_spec.compute_units,
        }
        quant_desc = _build_manifest_quantization(
            stage_spec.precision, metadata.get("quantization")
        )
        if quant_desc is not None:
            artifact_desc["quantization"] = quant_desc
        if resp_data.get("multifunction"):
            artifact_desc["functions"] = list(resp_data["functions"])
        if metadata.get("state") is not None:
            state_meta = metadata["state"]
            artifact_desc["state"] = {
                "kv_capacity": int(state_meta["kv_capacity"]),
                "dtype": str(state_meta["dtype"]),
                "bytes": int(state_meta["bytes"]),
            }
        return artifact_desc

    def run_prediction(
        self,
        artifact_path: Path,
        function_name: str,
        inputs: Mapping[str, Any],
        compute_units: str,
    ) -> Mapping[str, Any]:
        resolved = Path(artifact_path).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Compiled artifact not found: {resolved}")

        with self._runner.external_workspace(prefix="gsv_coreml_pred_") as tmp_dir:
            inputs_npz = tmp_dir / "inputs.npz"
            outputs_npz = tmp_dir / "outputs.npz"
            np.savez(inputs_npz, **{k: np.asarray(v) for k, v in inputs.items()})
            stage_res = self._runner.run_stage(
                role="apple_runtime",
                entrypoint="gsv_apple.plugins.backend_coreml.runtime_worker:predict_entry",
                payload={
                    "artifact_path": str(resolved),
                    "function_name": function_name,
                    "compute_units": compute_units,
                    "inputs_npz": str(inputs_npz),
                    "outputs_npz": str(outputs_npz),
                },
                work_dir=tmp_dir,
            )
            self.last_stage_result = stage_res
            with np.load(outputs_npz, allow_pickle=False) as data:
                return {k: np.asarray(data[k]) for k in data.files}

    def run_stateful_sequence(
        self,
        artifact_path: Path,
        calls: Sequence[tuple[str, Mapping[str, Any]]],
        compute_units: str,
    ) -> list[dict[str, np.ndarray]]:
        resolved = Path(artifact_path).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Compiled artifact not found: {resolved}")
        if not calls:
            raise ValueError("calls must be non-empty")

        with self._runner.external_workspace(prefix="gsv_coreml_stateful_") as tmp_dir:
            call_specs: list[dict[str, Any]] = []
            for idx, (fn_name, inputs) in enumerate(calls):
                in_path = tmp_dir / f"in_{idx:04d}.npz"
                out_path = tmp_dir / f"out_{idx:04d}.npz"
                np.savez(in_path, **{k: np.asarray(v) for k, v in inputs.items()})
                call_specs.append(
                    {
                        "function_name": fn_name,
                        "inputs_npz": str(in_path),
                        "outputs_npz": str(out_path),
                    }
                )

            stage_res = self._runner.run_stage(
                role="apple_runtime",
                entrypoint="gsv_apple.plugins.backend_coreml.runtime_worker:stateful_sequence_entry",
                payload={
                    "artifact_path": str(resolved),
                    "compute_units": compute_units,
                    "calls": call_specs,
                },
                work_dir=tmp_dir,
            )
            self.last_stage_result = stage_res

            outputs_list: list[dict[str, np.ndarray]] = []
            for spec in call_specs:
                with np.load(Path(spec["outputs_npz"]), allow_pickle=False) as data:
                    outputs_list.append({k: np.asarray(data[k]) for k in data.files})
            return outputs_list

    def verify_compiled_artifact(self, artifact_path: Path) -> Mapping[str, Any]:
        return verify_compiled_artifact(artifact_path)

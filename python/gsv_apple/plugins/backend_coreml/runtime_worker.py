from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import coremltools as ct
from coremltools.proto import Model_pb2
import numpy as np


_COMPUTE_UNITS = {
    "cpu_only": ct.ComputeUnit.CPU_ONLY,
    "cpu_and_gpu": ct.ComputeUnit.CPU_AND_GPU,
    "cpu_and_neural_engine": ct.ComputeUnit.CPU_AND_NE,
    "all": ct.ComputeUnit.ALL,
}

_FUNC_HEADER_RE = re.compile(r"^\s*func\s+([A-Za-z0-9_]+)", re.MULTILINE)


def _is_multifunction_artifact(artifact_path: Path) -> bool:
    mil_path = artifact_path / "model.mil"
    if mil_path.is_file():
        funcs = _FUNC_HEADER_RE.findall(mil_path.read_text(encoding="utf-8"))
        return len(funcs) > 1 or (len(funcs) == 1 and funcs[0] != "main")

    meta_path = artifact_path / "metadata.json"
    if meta_path.is_file():
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return bool(data[0].get("functions"))

    mlmodel_path = artifact_path / "Data/com.apple.CoreML/model.mlmodel"
    if mlmodel_path.is_file():
        proto = Model_pb2.Model()
        proto.ParseFromString(mlmodel_path.read_bytes())
        return len(proto.description.functions) > 0

    return False


def _load_model(artifact_path: Path, function_name: str | None, compute_units: str) -> Any:
    if compute_units not in _COMPUTE_UNITS:
        raise ValueError(f"Unsupported compute_units: {compute_units!r}")
    cu = _COMPUTE_UNITS[compute_units]

    fn_arg: str | None
    if not function_name:
        fn_arg = None
    elif function_name == "main" and not _is_multifunction_artifact(artifact_path):
        # Single-function Core ML bundles reject explicit function_name="main".
        fn_arg = None
    else:
        fn_arg = function_name

    if artifact_path.suffix == ".mlmodelc":
        return ct.models.CompiledMLModel(
            str(artifact_path),
            compute_units=cu,
            function_name=fn_arg,
        )
    return ct.models.MLModel(
        str(artifact_path),
        compute_units=cu,
        function_name=fn_arg,
    )


def _load_npz_dict(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {k: np.asarray(data[k]) for k in data.files}


def _save_npz_dict(path: Path, arrays: dict[str, Any]) -> list[str]:
    converted = {k: np.asarray(v) for k, v in arrays.items()}
    np.savez(path, **converted)
    return sorted(converted.keys())


def predict_entry(payload: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    artifact_path = Path(payload["artifact_path"]).resolve()
    function_name = payload.get("function_name")
    compute_units = str(payload["compute_units"])
    inputs_npz = Path(payload["inputs_npz"])
    outputs_npz = Path(payload["outputs_npz"])

    model = _load_model(artifact_path, function_name, compute_units)
    inputs = _load_npz_dict(inputs_npz)
    outputs = model.predict(inputs)
    output_keys = _save_npz_dict(outputs_npz, outputs)
    return {"outputs_npz": str(outputs_npz), "output_keys": output_keys}


def stateful_sequence_entry(payload: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    artifact_path = Path(payload["artifact_path"]).resolve()
    compute_units = str(payload["compute_units"])
    calls: list[dict[str, Any]] = list(payload["calls"])
    if not calls:
        raise ValueError("stateful_sequence_entry requires at least one call")

    loaded: dict[str | None, Any] = {}

    def _get_model(fn_name: str | None) -> Any:
        if fn_name not in loaded:
            loaded[fn_name] = _load_model(artifact_path, fn_name, compute_units)
        return loaded[fn_name]

    first_fn = calls[0].get("function_name")
    state = _get_model(first_fn).make_state()

    result_entries: list[dict[str, Any]] = []
    for call in calls:
        fn_name = call.get("function_name")
        inputs = _load_npz_dict(Path(call["inputs_npz"]))
        outputs = _get_model(fn_name).predict(inputs, state=state)
        out_path = Path(call["outputs_npz"])
        output_keys = _save_npz_dict(out_path, outputs)
        result_entries.append({"outputs_npz": str(out_path), "output_keys": output_keys})

    return {"num_calls": len(result_entries), "results": result_entries}

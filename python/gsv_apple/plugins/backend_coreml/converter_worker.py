from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from typing import Any

import coremltools as ct
import coremltools.optimize as cto
import numpy as np
import torch

from gsv_apple.core.contract import ensure_output_outside_git_worktree
from gsv_apple.plugins.backend_coreml.mil_passes import (
    CLAMPED_FP16_HIGH,
    CLAMPED_FP16_LOW,
    canonicalize_mlpackage_negative_axes,
)


TINY_CONST_GUARD_THRESHOLD = 1e-4

_DTYPE_MAP = {
    "int32": np.int32,
    "float32": np.float32,
    "float16": np.float16,
}


def _resolve_deployment_target(name: str) -> Any:
    target = getattr(ct.target, name, None)
    if target is None:
        raise ValueError(f"Unsupported Core ML deployment target: {name!r}")
    return target


def _make_fp16_op_selector(fp32_ops: frozenset[str]):
    # Keep ops consuming tiny nonzero FP32 scalars (e.g. state_anchor * 1e-20) in FP32
    # so add_fp16_cast never clamps subnormals up to ~6.1e-5.
    def _selector(op: Any) -> bool:
        if op.op_type in fp32_ops:
            return False
        for param_inputs in op.inputs.values():
            var_list = param_inputs if isinstance(param_inputs, (list, tuple)) else [param_inputs]
            for var in var_list:
                if var.op is not None and var.op.op_type == "const" and var.val is not None:
                    arr = np.asarray(var.val)
                    if np.issubdtype(arr.dtype, np.floating) and arr.size <= 16:
                        abs_vals = np.abs(arr.astype(np.float64))
                        nonzero = abs_vals[abs_vals > 0.0]
                        if nonzero.size > 0 and float(nonzero.min()) < TINY_CONST_GUARD_THRESHOLD:
                            return False
        return True

    return _selector


def _build_compute_precision(precision: str, quantization: dict[str, Any] | None) -> Any:
    if precision == "fp32":
        return ct.precision.FLOAT32
    if precision in ("fp16", "w8", "w4", "mixed"):
        fp32_ops = frozenset(str(x) for x in (quantization or {}).get("fp32_ops", ()))
        return ct.transform.FP16ComputePrecision(op_selector=_make_fp16_op_selector(fp32_ops))
    raise ValueError(f"Unsupported precision: {precision!r}")


def _build_quant_config(
    precision: str,
    quantization: dict[str, Any] | None,
) -> cto.coreml.OptimizationConfig | None:
    q = quantization or {}
    weight_threshold = int(q.get("weight_threshold", 2048))

    if precision == "w8":
        int8_per_channel = cto.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            granularity=str(q.get("granularity", "per_channel")),
            weight_threshold=weight_threshold,
        )
        return cto.coreml.OptimizationConfig(global_config=int8_per_channel)

    if precision == "w4":
        block_size = int(q.get("block_size", 32))
        int8_per_channel = cto.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            granularity="per_channel",
            weight_threshold=weight_threshold,
        )
        int4_per_block = cto.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int4",
            granularity=str(q.get("granularity", "per_block")),
            block_size=block_size,
            weight_threshold=weight_threshold,
        )
        # Keep gather embedding tables in int8 per_channel so odd vocab rows remain safe.
        return cto.coreml.OptimizationConfig(
            global_config=int4_per_block,
            op_type_configs={"gather": int8_per_channel},
        )

    if precision == "mixed" and q.get("nbits") in (4, 8):
        nbits = int(q["nbits"])
        return _build_quant_config("w8" if nbits == 8 else "w4", q)

    return None


def _check_mil_clamped_consts(mlmodel: ct.models.MLModel) -> list[float]:
    clamped: list[float] = []
    prog = getattr(mlmodel, "_mil_program", None)
    if prog is None:
        return clamped
    for block in prog.functions.values():
        for op in block.operations:
            if op.op_type == "const" and op.val is not None:
                arr = np.asarray(op.val)
                if arr.dtype == np.float16 and arr.size == 1:
                    scalar_val = abs(float(arr.reshape(-1)[0]))
                    if CLAMPED_FP16_LOW <= scalar_val <= CLAMPED_FP16_HIGH:
                        clamped.append(scalar_val)
    return clamped


def _run_cmd(cmd: list[str]) -> str:
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n{proc.stdout}")
    return proc.stdout


def convert_and_compile(request: dict[str, Any]) -> dict[str, Any]:
    stage_name = str(request["stage_name"])
    wrapper_dir = Path(request["wrapper_path"]).resolve()
    work_dir = ensure_output_outside_git_worktree(Path(request["work_dir"]))
    output_dir = ensure_output_outside_git_worktree(Path(request["output_dir"]))
    precision = str(request["precision"])
    input_specs: dict[str, Any] = request["input_specs"]
    metadata: dict[str, Any] = dict(request.get("metadata") or {})

    functions = list(metadata.get("functions") or list(input_specs.keys()))
    if not functions:
        raise ValueError(f"Stage {stage_name!r} has no functions to convert")
    multifunction = bool(metadata.get("multifunction", len(functions) > 1))
    default_function = str(metadata.get("default_function") or functions[0])
    deployment_target = _resolve_deployment_target(str(metadata.get("deployment_target", "iOS18")))
    artifact_format = str(metadata.get("format", "mlmodelc"))
    if artifact_format not in ("mlmodelc", "mlpackage"):
        raise ValueError(f"Unsupported Core ML artifact format: {artifact_format!r}")

    quantization = metadata.get("quantization")
    compute_precision = _build_compute_precision(precision, quantization)
    quant_cfg = _build_quant_config(precision, quantization)

    staging_dir = work_dir / f"stage_{stage_name}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    fn_packages: list[tuple[str, Path]] = []
    clamped_by_fn: dict[str, list[float]] = {}

    for fn_name in functions:
        if fn_name not in input_specs:
            raise KeyError(f"Function {fn_name!r} missing from input_specs for stage {stage_name!r}")
        fn_spec = input_specs[fn_name]
        wrapper_file = wrapper_dir / str(fn_spec["wrapper_file"])
        if not wrapper_file.is_file():
            raise FileNotFoundError(f"Missing TorchScript wrapper: {wrapper_file}")

        ts_model = torch.jit.load(str(wrapper_file), map_location="cpu").eval()
        inputs = [
            ct.TensorType(
                name=str(spec["name"]),
                shape=tuple(int(d) for d in spec["shape"]),
                dtype=_DTYPE_MAP[str(spec["dtype"])],
            )
            for spec in fn_spec.get("inputs", ())
        ]
        outputs = [
            ct.TensorType(
                name=str(spec["name"]),
                dtype=_DTYPE_MAP[str(spec["dtype"])],
            )
            for spec in fn_spec.get("outputs", ())
        ]
        states_spec = fn_spec.get("states") or []
        convert_kwargs: dict[str, Any] = {
            "source": "pytorch",
            "inputs": inputs,
            "outputs": outputs,
            "convert_to": "mlprogram",
            "minimum_deployment_target": deployment_target,
            "compute_precision": compute_precision,
            # Keep native Core ML runtime uninitialized inside the PyTorch converter process.
            "skip_model_load": True,
        }
        if states_spec:
            convert_kwargs["states"] = [
                ct.StateType(
                    wrapped_type=ct.TensorType(
                        shape=tuple(int(d) for d in s["shape"]),
                        dtype=_DTYPE_MAP[str(s.get("dtype", "float16"))],
                    ),
                    name=str(s["name"]),
                )
                for s in states_spec
            ]

        mlmodel = ct.convert(ts_model, **convert_kwargs)
        if mlmodel.__proxy__ is not None:
            raise RuntimeError(
                f"GIL safety violation: converted MLModel for {stage_name}/{fn_name} initialized native proxy"
            )

        if quant_cfg is not None:
            # linear_quantize_weights does not support multifunction packages; run per function first.
            mlmodel = cto.coreml.linear_quantize_weights(mlmodel, config=quant_cfg)
            if mlmodel.__proxy__ is not None:
                raise RuntimeError(
                    f"GIL safety violation: quantized MLModel for {stage_name}/{fn_name} initialized native proxy"
                )

        clamped = _check_mil_clamped_consts(mlmodel)
        if clamped:
            clamped_by_fn[fn_name] = clamped

        fn_pkg = staging_dir / f"{fn_name}.mlpackage"
        mlmodel.save(str(fn_pkg))
        fn_packages.append((fn_name, fn_pkg))

    if clamped_by_fn:
        raise RuntimeError(
            f"FP16 underflow clamp leakage detected in {stage_name}: {clamped_by_fn}"
        )

    staged_pkg = staging_dir / f"{stage_name}.mlpackage"
    if multifunction:
        desc = ct.utils.MultiFunctionDescriptor()
        for fn_name, src_pkg in fn_packages:
            desc.add_function(
                str(src_pkg),
                src_function_name="main",
                target_function_name=fn_name,
            )
        desc.default_function_name = default_function
        ct.utils.save_multifunction(desc, str(staged_pkg))
    else:
        if len(fn_packages) != 1:
            raise ValueError(f"Single-function stage {stage_name!r} received {len(fn_packages)} functions")
        shutil.copytree(fn_packages[0][1], staged_pkg)

    canon_counts = canonicalize_mlpackage_negative_axes(staged_pkg)

    if artifact_format == "mlmodelc":
        target_path = output_dir / f"{stage_name}.mlmodelc"
        if target_path.exists():
            shutil.rmtree(target_path)
        compiler = _run_cmd(["xcrun", "--find", "coremlcompiler"]).strip()
        _run_cmd([compiler, "compile", str(staged_pkg), str(output_dir)])
        if not target_path.is_dir():
            raise RuntimeError(f"coremlcompiler did not create {target_path}")
    else:
        target_path = output_dir / f"{stage_name}.mlpackage"
        if target_path.exists():
            shutil.rmtree(target_path)
        shutil.copytree(staged_pkg, target_path)

    return {
        "ok": True,
        "artifact_path": str(target_path),
        "format": artifact_format,
        "functions": functions,
        "multifunction": multifunction,
        "canonicalized_mil_ops": canon_counts,
        "skip_model_load_verified": True,
    }


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        raise SystemExit("Usage: python -m gsv_apple.plugins.backend_coreml.converter_worker <request.json> <response.json>")
    req_path = Path(args[0])
    resp_path = Path(args[1])
    try:
        request = json.loads(req_path.read_text(encoding="utf-8"))
        response = convert_and_compile(request)
        resp_path.write_text(json.dumps(response), encoding="utf-8")
        return 0
    except Exception as exc:
        error_doc = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": traceback.format_exc(),
        }
        resp_path.write_text(json.dumps(error_doc), encoding="utf-8")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

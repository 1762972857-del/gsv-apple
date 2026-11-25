from __future__ import annotations

from collections import defaultdict
import copy
from pathlib import Path
import re
from typing import Any

from coremltools.proto import MIL_pb2, Model_pb2
import numpy as np


AXIS_OP_INPUT_PARAM = {
    "transpose": "perm",
    "layer_norm": "axes",
    "reverse": "axes",
    "squeeze": "axes",
    "expand_dims": "axes",
    "concat": "axis",
    "split": "axis",
    "gather": "axis",
    "gather_along_axis": "axis",
    "softmax": "axis",
}

PRESERVED_NEG_OPS = frozenset({"const", "reshape", "slice_by_index"})
CLAMPED_FP16_LOW = 5e-5
CLAMPED_FP16_HIGH = 7e-5

_FUNC_HEADER_RE = re.compile(r"^\s*func\s+([A-Za-z0-9_]+)")
_INT32_CONST_RE = re.compile(
    r"(?:tensor<int32,\s*\[[^\]]*\]>|int32)\s+([A-Za-z0-9_]+)\s*=\s*const\(\)\[[^\n]*?\bval\s*=\s*"
    r"(?:tensor<int32,\s*\[[^\]]*\]>\(\[([^\]]*)\]\)|int32\(([^)]+)\))\s*\];"
)
_FP16_SCALAR_CONST_RE = re.compile(
    r"(?:tensor<fp16,\s*\[1\]>|fp16)\s+([A-Za-z0-9_]+)\s*=\s*const\(\)\[[^\n]*?\bval\s*=\s*"
    r"(?:tensor<fp16,\s*\[1\]>\(\[([^\],]+)\]\)|fp16\(([^)]+)\))\s*\];"
)
_AXIS_OP_RE = re.compile(
    r"\b(transpose|layer_norm|reverse|expand_dims|concat|split|softmax|squeeze|"
    r"gather|gather_along_axis|reduce_[a-z0-9_]+)\(([^)]*)\)"
)


def _axis_param_for_op(op_type: str) -> str | None:
    if op_type in AXIS_OP_INPUT_PARAM:
        return AXIS_OP_INPUT_PARAM[op_type]
    if op_type.startswith("reduce_"):
        return "axes"
    return None


def _extract_tensor_rank(value_type: MIL_pb2.ValueType) -> int | None:
    if value_type.WhichOneof("type") != "tensorType":
        return None
    return len(value_type.tensorType.dimensions)


def _collect_nested_block_consumers(
    block: MIL_pb2.Block,
    outer_op_idx: int,
    all_consumers: dict[str, list[tuple[int, str]]],
) -> None:
    for op in block.operations:
        for param_name, arg in op.inputs.items():
            for binding in arg.arguments:
                if binding.name:
                    all_consumers[binding.name].append((outer_op_idx, f"nested:{param_name}"))
        for sub_block in op.blocks:
            _collect_nested_block_consumers(sub_block, outer_op_idx, all_consumers)


def _canonicalize_block_negative_axes(
    block: MIL_pb2.Block,
    initial_ranks: dict[str, int],
    counters: dict[str, int],
    unique_suffix_seed: list[int],
    outer_int32_consts: dict[str, tuple[MIL_pb2.Operation, list[int]]] | None = None,
) -> None:
    ranks = dict(initial_ranks)
    for block_input in block.inputs:
        in_rank = _extract_tensor_rank(block_input.type)
        if in_rank is not None:
            ranks[block_input.name] = in_rank

    outer_consts = dict(outer_int32_consts) if outer_int32_consts else {}
    local_consts: dict[str, tuple[int, list[int]]] = {}
    all_consumers: dict[str, list[tuple[int, str]]] = defaultdict(list)
    block_output_names = set(block.outputs)

    for op_idx, op in enumerate(block.operations):
        for out in op.outputs:
            out_rank = _extract_tensor_rank(out.type)
            if out_rank is not None:
                ranks[out.name] = out_rank

        if op.blocks:
            visible_consts = dict(outer_consts)
            for cname, (cidx, cvals) in local_consts.items():
                visible_consts[cname] = (block.operations[cidx], cvals)
            for sub_block in op.blocks:
                _canonicalize_block_negative_axes(
                    block=sub_block,
                    initial_ranks=ranks,
                    counters=counters,
                    unique_suffix_seed=unique_suffix_seed,
                    outer_int32_consts=visible_consts,
                )
                _collect_nested_block_consumers(sub_block, op_idx, all_consumers)

        if op.type == "const":
            val_attr = op.attributes.get("val")
            if (
                val_attr is not None
                and val_attr.type.WhichOneof("type") == "tensorType"
                and val_attr.type.tensorType.dataType == MIL_pb2.INT32
                and val_attr.WhichOneof("value") == "immediateValue"
                and val_attr.immediateValue.WhichOneof("value") == "tensor"
                and len(op.outputs) == 1
            ):
                vals = list(val_attr.immediateValue.tensor.ints.values)
                local_consts[op.outputs[0].name] = (op_idx, vals)
            continue

        for param_name, arg in op.inputs.items():
            for binding in arg.arguments:
                if binding.name:
                    all_consumers[binding.name].append((op_idx, param_name))

    pending_rewrites: list[tuple[int, str, str, list[int]]] = []

    for op_idx, op in enumerate(block.operations):
        if op.type in PRESERVED_NEG_OPS:
            continue

        axis_param = _axis_param_for_op(op.type)
        if axis_param is None or axis_param not in op.inputs:
            continue

        axis_args = op.inputs[axis_param].arguments
        if len(axis_args) != 1 or not axis_args[0].name:
            continue
        const_var_name = axis_args[0].name
        if const_var_name in local_consts:
            _, orig_vals = local_consts[const_var_name]
        elif const_var_name in outer_consts:
            _, orig_vals = outer_consts[const_var_name]
        else:
            continue

        if not any(v < 0 for v in orig_vals):
            continue

        if op.type == "transpose":
            rank = len(orig_vals)
            x_args = op.inputs["x"].arguments if "x" in op.inputs else []
            if x_args and x_args[0].name in ranks and ranks[x_args[0].name] != rank:
                raise RuntimeError(
                    f"transpose perm length {rank} mismatches input rank {ranks[x_args[0].name]}"
                )
            new_vals = [v + rank if v < 0 else v for v in orig_vals]
            if sorted(new_vals) != list(range(rank)):
                raise RuntimeError(
                    f"Canonicalized transpose perm {orig_vals} -> {new_vals} is not a permutation of 0..{rank - 1}"
                )
        elif op.type == "expand_dims":
            x_name = op.inputs["x"].arguments[0].name
            if x_name not in ranks:
                raise RuntimeError(f"Missing input rank for expand_dims input '{x_name}'")
            out_rank = ranks[x_name] + len(orig_vals)
            if op.outputs and op.outputs[0].name in ranks and ranks[op.outputs[0].name] != out_rank:
                raise RuntimeError(
                    f"expand_dims output rank {ranks[op.outputs[0].name]} != {out_rank}"
                )
            new_vals = [v + out_rank if v < 0 else v for v in orig_vals]
            if any(v < 0 or v >= out_rank for v in new_vals):
                raise RuntimeError(
                    f"Canonicalized expand_dims axes {orig_vals} -> {new_vals} out of range for rank {out_rank}"
                )
        elif op.type == "concat":
            val_ranks = {
                ranks[binding.name]
                for binding in op.inputs["values"].arguments
                if binding.name in ranks
            }
            if len(val_ranks) != 1:
                raise RuntimeError(f"Unable to infer uniform input rank for concat: {val_ranks}")
            rank = next(iter(val_ranks))
            new_vals = [v + rank if v < 0 else v for v in orig_vals]
            if any(v < 0 or v >= rank for v in new_vals):
                raise RuntimeError(
                    f"Canonicalized concat axis {orig_vals} -> {new_vals} out of range for rank {rank}"
                )
        else:
            x_name = op.inputs["x"].arguments[0].name
            if x_name not in ranks:
                raise RuntimeError(f"Missing input rank for {op.type} input '{x_name}'")
            rank = ranks[x_name]
            new_vals = [v + rank if v < 0 else v for v in orig_vals]
            if any(v < 0 or v >= rank for v in new_vals):
                raise RuntimeError(
                    f"Canonicalized {op.type} {axis_param} {orig_vals} -> {new_vals} out of range for rank {rank}"
                )

        pending_rewrites.append((op_idx, axis_param, const_var_name, new_vals))
        counters[op.type] = counters.get(op.type, 0) + 1

    if not pending_rewrites:
        return

    rewrites_by_const: dict[str, list[tuple[int, str, list[int]]]] = defaultdict(list)
    for op_idx, param_name, const_var_name, new_vals in pending_rewrites:
        rewrites_by_const[const_var_name].append((op_idx, param_name, new_vals))

    clone_insertions: dict[int, list[tuple[str, str, list[int]]]] = defaultdict(list)

    for const_var_name, consumer_updates in rewrites_by_const.items():
        if const_var_name not in local_consts:
            # Outer-scope consts are never mutated from a nested sub-block.
            for op_idx, param_name, target_vals in consumer_updates:
                clone_insertions[op_idx].append((param_name, const_var_name, target_vals))
            continue

        const_op_idx, _ = local_consts[const_var_name]
        distinct_targets = {tuple(vals) for _, _, vals in consumer_updates}
        total_consumers = all_consumers.get(const_var_name, [])
        all_consumers_updated = len(consumer_updates) == len(total_consumers)

        if (
            const_var_name not in block_output_names
            and len(distinct_targets) == 1
            and all_consumers_updated
        ):
            target_vals = consumer_updates[0][2]
            const_op = block.operations[const_op_idx]
            ints_msg = const_op.attributes["val"].immediateValue.tensor.ints
            del ints_msg.values[:]
            ints_msg.values.extend(target_vals)
        else:
            for op_idx, param_name, target_vals in consumer_updates:
                clone_insertions[op_idx].append((param_name, const_var_name, target_vals))

    if clone_insertions:
        rebuilt_ops: list[MIL_pb2.Operation] = []
        for op_idx, op in enumerate(block.operations):
            if op_idx in clone_insertions:
                for param_name, orig_const_name, target_vals in clone_insertions[op_idx]:
                    if orig_const_name in local_consts:
                        orig_op = block.operations[local_consts[orig_const_name][0]]
                    else:
                        orig_op = outer_consts[orig_const_name][0]
                    cloned_const = copy.deepcopy(orig_op)
                    unique_suffix_seed[0] += 1
                    new_const_name = f"{orig_const_name}__canon_{unique_suffix_seed[0]}"
                    cloned_const.outputs[0].name = new_const_name
                    if "name" in cloned_const.attributes:
                        str_vals = cloned_const.attributes["name"].immediateValue.tensor.strings
                        del str_vals.values[:]
                        str_vals.values.append(new_const_name)
                    ints_msg = cloned_const.attributes["val"].immediateValue.tensor.ints
                    del ints_msg.values[:]
                    ints_msg.values.extend(target_vals)
                    rebuilt_ops.append(cloned_const)
                    op.inputs[param_name].arguments[0].name = new_const_name
            rebuilt_ops.append(op)
        del block.operations[:]
        block.operations.extend(rebuilt_ops)


def canonicalize_mlpackage_negative_axes(mlpackage_path: Path) -> dict[str, int]:
    # Mutate MIL protobuf in place so weights/weight.bin deduplication stays intact
    # and iOS 26 MPSGraph MLIR negative-axis fusion bugs are avoided.
    mlmodel_path = Path(mlpackage_path) / "Data/com.apple.CoreML/model.mlmodel"
    if not mlmodel_path.is_file():
        raise FileNotFoundError(f"Missing model.mlmodel inside staged package: {mlmodel_path}")

    model = Model_pb2.Model()
    model.ParseFromString(mlmodel_path.read_bytes())
    if model.WhichOneof("Type") != "mlProgram":
        raise RuntimeError(f"Expected mlProgram inside {mlmodel_path}, got {model.WhichOneof('Type')}")

    counters: dict[str, int] = {}
    unique_suffix_seed = [0]
    for func in model.mlProgram.functions.values():
        func_ranks: dict[str, int] = {}
        for func_input in func.inputs:
            in_rank = _extract_tensor_rank(func_input.type)
            if in_rank is not None:
                func_ranks[func_input.name] = in_rank
        for block in func.block_specializations.values():
            _canonicalize_block_negative_axes(
                block=block,
                initial_ranks=func_ranks,
                counters=counters,
                unique_suffix_seed=unique_suffix_seed,
            )

    if counters:
        mlmodel_path.write_bytes(model.SerializeToString())
    return dict(sorted(counters.items()))


def scan_mil_text(mil_text: str, source_label: str = "model.mil") -> dict[str, Any]:
    neg_const_names: set[str] = set()
    func_names: list[str] = []
    parsed_int32_consts = 0
    transpose_ops = 0
    layer_norm_ops = 0
    offending_lines: list[str] = []
    clamped_fp16_consts: list[dict[str, Any]] = []
    current_func = "main"

    for line in mil_text.splitlines():
        func_match = _FUNC_HEADER_RE.match(line)
        if func_match:
            # Reset SSA const table per function to avoid cross-function name collisions.
            current_func = func_match.group(1)
            func_names.append(current_func)
            neg_const_names = set()
            continue

        int_match = _INT32_CONST_RE.search(line)
        if int_match:
            parsed_int32_consts += 1
            var_name = int_match.group(1)
            val_str = int_match.group(2) if int_match.group(2) is not None else int_match.group(3)
            if "-" in val_str:
                neg_const_names.add(var_name)
            continue

        fp16_match = _FP16_SCALAR_CONST_RE.search(line)
        if fp16_match:
            var_name = fp16_match.group(1)
            raw_val = fp16_match.group(2) if fp16_match.group(2) is not None else fp16_match.group(3)
            try:
                scalar_val = abs(float(raw_val.strip()))
            except ValueError:
                scalar_val = -1.0
            if CLAMPED_FP16_LOW <= scalar_val <= CLAMPED_FP16_HIGH:
                clamped_fp16_consts.append(
                    {"function": current_func, "name": var_name, "value": scalar_val}
                )
            continue

        op_match = _AXIS_OP_RE.search(line)
        if not op_match:
            continue
        op_name = op_match.group(1)
        args_str = op_match.group(2)
        if op_name == "transpose":
            transpose_ops += 1
        elif op_name == "layer_norm":
            layer_norm_ops += 1

        param_name = _axis_param_for_op(op_name)
        if param_name is None:
            continue
        param_match = re.search(rf"\b{param_name}\s*=\s*([A-Za-z0-9_]+)", args_str)
        if param_match and param_match.group(1) in neg_const_names:
            offending_lines.append(f"{current_func}: {line.strip()}")

    ok = (
        parsed_int32_consts > 0
        and len(offending_lines) == 0
        and len(clamped_fp16_consts) == 0
    )
    return {
        "source": source_label,
        "ok": ok,
        "functions": func_names,
        "parsed_int32_consts": parsed_int32_consts,
        "transpose_ops": transpose_ops,
        "layer_norm_ops": layer_norm_ops,
        "negative_axis_ops": len(offending_lines),
        "offending_axis_lines": offending_lines[:10],
        "clamped_fp16_const_count": len(clamped_fp16_consts),
        "clamped_fp16_consts": clamped_fp16_consts[:10],
    }


def _scan_mil_proto(mlpackage_path: Path) -> dict[str, Any]:
    mlmodel_path = mlpackage_path / "Data/com.apple.CoreML/model.mlmodel"
    if not mlmodel_path.is_file():
        raise FileNotFoundError(f"Missing model.mlmodel inside {mlpackage_path}")

    model = Model_pb2.Model()
    model.ParseFromString(mlmodel_path.read_bytes())
    if model.WhichOneof("Type") != "mlProgram":
        raise RuntimeError(f"Expected mlProgram inside {mlmodel_path}")

    parsed_int32_consts = 0
    transpose_ops = 0
    layer_norm_ops = 0
    offending_lines: list[str] = []
    clamped_fp16_consts: list[dict[str, Any]] = []
    func_names = sorted(model.mlProgram.functions.keys())

    def _walk_block(fn_name: str, block: MIL_pb2.Block, outer_neg: set[str]) -> None:
        nonlocal parsed_int32_consts, transpose_ops, layer_norm_ops
        neg_vars = set(outer_neg)
        for op in block.operations:
            if op.type == "const":
                val_attr = op.attributes.get("val")
                if (
                    val_attr is not None
                    and val_attr.type.WhichOneof("type") == "tensorType"
                    and val_attr.WhichOneof("value") == "immediateValue"
                    and val_attr.immediateValue.WhichOneof("value") == "tensor"
                    and len(op.outputs) == 1
                ):
                    dtype = val_attr.type.tensorType.dataType
                    if dtype == MIL_pb2.INT32:
                        parsed_int32_consts += 1
                        vals = list(val_attr.immediateValue.tensor.ints.values)
                        if any(v < 0 for v in vals):
                            neg_vars.add(op.outputs[0].name)
                    elif dtype == MIL_pb2.FLOAT16:
                        raw = val_attr.immediateValue.tensor.bytes.values
                        if len(raw) == 2:
                            scalar_val = abs(float(np.frombuffer(raw, dtype="<f2")[0]))
                            if CLAMPED_FP16_LOW <= scalar_val <= CLAMPED_FP16_HIGH:
                                clamped_fp16_consts.append(
                                    {
                                        "function": fn_name,
                                        "name": op.outputs[0].name,
                                        "value": scalar_val,
                                    }
                                )
                continue

            if op.type == "transpose":
                transpose_ops += 1
            elif op.type == "layer_norm":
                layer_norm_ops += 1

            axis_param = _axis_param_for_op(op.type)
            if axis_param and axis_param in op.inputs:
                args = op.inputs[axis_param].arguments
                if len(args) == 1 and args[0].name in neg_vars:
                    offending_lines.append(f"{fn_name}: {op.type}({axis_param}={args[0].name})")

            for sub_block in op.blocks:
                _walk_block(fn_name, sub_block, neg_vars)

    for fn_name in func_names:
        func = model.mlProgram.functions[fn_name]
        for block in func.block_specializations.values():
            _walk_block(fn_name, block, set())

    ok = (
        parsed_int32_consts > 0
        and len(offending_lines) == 0
        and len(clamped_fp16_consts) == 0
    )
    return {
        "source": str(mlmodel_path),
        "ok": ok,
        "functions": func_names,
        "parsed_int32_consts": parsed_int32_consts,
        "transpose_ops": transpose_ops,
        "layer_norm_ops": layer_norm_ops,
        "negative_axis_ops": len(offending_lines),
        "offending_axis_lines": offending_lines[:10],
        "clamped_fp16_const_count": len(clamped_fp16_consts),
        "clamped_fp16_consts": clamped_fp16_consts[:10],
    }


def verify_compiled_artifact(artifact_path: Path) -> dict[str, Any]:
    path = Path(artifact_path)
    mil_path = path / "model.mil"
    if mil_path.is_file():
        return scan_mil_text(mil_path.read_text(encoding="utf-8"), source_label=str(mil_path))
    if (path / "Data/com.apple.CoreML/model.mlmodel").is_file():
        return _scan_mil_proto(path)
    raise FileNotFoundError(
        f"Expected compiled model.mil or Data/com.apple.CoreML/model.mlmodel inside {path}"
    )

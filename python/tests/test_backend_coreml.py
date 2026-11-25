from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gsv_apple.core.contract import OutputPathFirewallError
from gsv_apple.core.interfaces import AppleBackendPlugin, PluginRegistry, StageExportSpec
from gsv_apple.core.metrics import NumericRuler
from gsv_apple.core.process_runner import SubprocessStageRunner


REPO_ROOT = Path(__file__).resolve().parents[2]


# Subprocess entrypoints for the `pytorch` role (strictly zero coremltools imports at module level).
def _export_axis_graph_pytorch(payload: dict, work_dir: Path) -> dict:
    import torch
    from torch import nn

    torch.manual_seed(int(payload["seed"]))

    class TinyAxisNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(16)
            self.proj = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = x.permute(0, 2, 1)
            y = self.ln(y)
            y = self.proj(y)
            flat = y.reshape(1, -1)
            return flat.reshape(1, 8, 16)

    model = TinyAxisNet().eval()
    x = torch.randn(1, 16, 8, dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.freeze(torch.jit.trace(model, (x,), strict=False).eval())
        ref = model(x).numpy()

    stage_dir = work_dir / "axis_wrappers"
    stage_dir.mkdir(parents=True, exist_ok=True)
    torch.jit.save(traced, str(stage_dir / "main.pt"))
    np.savez(work_dir / "axis_io.npz", x=x.numpy(), ref=ref)
    return {"stage_dir": str(stage_dir), "io_npz": str(work_dir / "axis_io.npz")}


def _export_stateful_w8_pytorch(payload: dict, work_dir: Path) -> dict:
    import torch
    from torch import nn

    torch.manual_seed(int(payload["seed"]))
    dim = 64
    vocab = 35
    t_max = 16
    bucket = 4

    embed = nn.Embedding(vocab, dim)
    proj = nn.Linear(dim, dim)
    head = nn.Linear(dim, vocab, bias=False)

    class TinyPrefill(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = embed
            self.proj = proj
            self.head = head
            self.register_buffer("k_cache", torch.zeros((1, 1, t_max, dim), dtype=torch.float16))

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            h = self.proj(self.embed(tokens.long()))
            # Read anchor prevents Metal GPU from pruning write-only prefill MLState.
            anchor = self.k_cache[0, 0, 0, 0].to(torch.float32) * 1e-20
            self.k_cache[:, :, :bucket, :] = h.unsqueeze(1).to(torch.float16)
            return self.head(h[:, -1, :]) + anchor

    class TinyStep(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = embed
            self.proj = proj
            self.head = head
            self.register_buffer("k_cache", torch.zeros((1, 1, t_max, dim), dtype=torch.float16))

        def forward(self, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
            h = self.proj(self.embed(token.long()))
            prev_mean = self.k_cache[:, :, :bucket, :].to(torch.float32).mean(dim=2).squeeze(1)
            pos_idx = pos[0]
            self.k_cache[:, :, pos_idx : pos_idx + 1, :] = h.unsqueeze(1).to(torch.float16)
            return self.head(h[:, 0, :] + prev_mean)

    prefill_m = TinyPrefill().eval()
    step_m = TinyStep().eval()

    tok_prefill = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
    tok_step1 = torch.tensor([[5]], dtype=torch.int32)
    pos_step1 = torch.tensor([4], dtype=torch.int32)
    tok_step2 = torch.tensor([[6]], dtype=torch.int32)
    pos_step2 = torch.tensor([5], dtype=torch.int32)

    with torch.no_grad():
        traced_prefill = torch.jit.freeze(
            torch.jit.trace(prefill_m, (tok_prefill,), strict=False).eval()
        )
        traced_step = torch.jit.freeze(
            torch.jit.trace(step_m, (tok_step1, pos_step1), strict=False).eval()
        )

        prefill_m.k_cache.zero_()
        ref_p = prefill_m(tok_prefill).numpy()
        step_m.k_cache.copy_(prefill_m.k_cache)
        ref_s1 = step_m(tok_step1, pos_step1).numpy()
        ref_s2 = step_m(tok_step2, pos_step2).numpy()

    stage_dir = work_dir / "stateful_wrappers"
    stage_dir.mkdir(parents=True, exist_ok=True)
    torch.jit.save(traced_prefill, str(stage_dir / "prefill.pt"))
    torch.jit.save(traced_step, str(stage_dir / "step.pt"))
    np.savez(
        work_dir / "stateful_io.npz",
        tok_prefill=tok_prefill.numpy(),
        tok_step1=tok_step1.numpy(),
        pos_step1=pos_step1.numpy(),
        tok_step2=tok_step2.numpy(),
        pos_step2=pos_step2.numpy(),
        ref_p=ref_p,
        ref_s1=ref_s1,
        ref_s2=ref_s2,
    )
    return {"stage_dir": str(stage_dir), "io_npz": str(work_dir / "stateful_io.npz")}


def _build_synthetic_shared_const_mlpackage(pkg_dir: Path) -> Path:
    from coremltools.proto import MIL_pb2, Model_pb2

    def _make_int32_const(name: str, values: list[int]) -> MIL_pb2.Operation:
        op = MIL_pb2.Operation()
        op.type = "const"
        out = op.outputs.add()
        out.name = name
        out.type.tensorType.dataType = MIL_pb2.INT32
        out.type.tensorType.dimensions.add().constant.size = len(values)

        val_attr = op.attributes["val"]
        val_attr.type.tensorType.dataType = MIL_pb2.INT32
        val_attr.type.tensorType.dimensions.add().constant.size = len(values)
        val_attr.immediateValue.tensor.ints.values.extend(values)

        name_attr = op.attributes["name"]
        name_attr.type.tensorType.dataType = MIL_pb2.STRING
        name_attr.immediateValue.tensor.strings.values.append(name)
        return op

    def _add_tensor_io(named_type: MIL_pb2.NamedValueType, name: str, dims: list[int]) -> None:
        named_type.name = name
        named_type.type.tensorType.dataType = MIL_pb2.FLOAT32
        for size in dims:
            named_type.type.tensorType.dimensions.add().constant.size = size

    model = Model_pb2.Model()
    model.specificationVersion = 9
    fn = model.mlProgram.functions["main"]
    fn.opset = "CoreML8"
    _add_tensor_io(fn.inputs.add(), "x", [1, 4, 8])

    block = fn.block_specializations["CoreML8"]
    # Const shared by reshape (preserve -1) and layer_norm (clone to [2]).
    block.operations.append(_make_int32_const("shared_neg", [-1]))
    # Const exclusively used by transpose (mutate in place to [0, 2, 1]).
    block.operations.append(_make_int32_const("perm_neg", [0, -1, 1]))
    # Const exposed as block output and used by expand_dims (clone to [3]).
    block.operations.append(_make_int32_const("out_neg", [-1]))

    op_tr = block.operations.add()
    op_tr.type = "transpose"
    op_tr.inputs["x"].arguments.add().name = "x"
    op_tr.inputs["perm"].arguments.add().name = "perm_neg"
    _add_tensor_io(op_tr.outputs.add(), "y_tr", [1, 8, 4])

    op_rs = block.operations.add()
    op_rs.type = "reshape"
    op_rs.inputs["x"].arguments.add().name = "x"
    op_rs.inputs["shape"].arguments.add().name = "shared_neg"
    _add_tensor_io(op_rs.outputs.add(), "y_rs", [32])

    op_ln = block.operations.add()
    op_ln.type = "layer_norm"
    op_ln.inputs["x"].arguments.add().name = "x"
    op_ln.inputs["axes"].arguments.add().name = "shared_neg"
    _add_tensor_io(op_ln.outputs.add(), "y_ln", [1, 4, 8])

    op_ed = block.operations.add()
    op_ed.type = "expand_dims"
    op_ed.inputs["x"].arguments.add().name = "y_ln"
    op_ed.inputs["axes"].arguments.add().name = "out_neg"
    _add_tensor_io(op_ed.outputs.add(), "y_ed", [1, 4, 8, 1])

    block.outputs.extend(["y_tr", "y_rs", "y_ed", "out_neg"])

    mlmodel_path = pkg_dir / "Data/com.apple.CoreML/model.mlmodel"
    mlmodel_path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel_path.write_bytes(model.SerializeToString())
    return mlmodel_path


class CoreMLBackendUnitTests(unittest.TestCase):
    def test_protocol_and_registry(self) -> None:
        from gsv_apple.plugins.backend_coreml import CoreMLBackendPlugin

        plugin = CoreMLBackendPlugin()
        self.assertIsInstance(plugin, AppleBackendPlugin)
        self.assertEqual(plugin.backend_id, "coreml")
        self.assertTrue(plugin.capabilities.stateful_kv)
        self.assertTrue(plugin.capabilities.multifunction)
        self.assertIn("mlmodelc", plugin.capabilities.supported_formats)

        registry = PluginRegistry()
        registry.register_backend(plugin)
        self.assertIs(registry.get_backend("coreml"), plugin)

    def test_refuses_output_inside_git_repo(self) -> None:
        from gsv_apple.plugins.backend_coreml import CoreMLBackendPlugin

        plugin = CoreMLBackendPlugin()
        with tempfile.TemporaryDirectory(prefix="gsv_coreml_fw_") as raw:
            ext = Path(raw)
            spec = StageExportSpec(
                stage_name="vocoder",
                wrapper_path=ext,
                input_specs={},
                compute_units="all",
                precision="fp16",
            )
            with self.assertRaises(OutputPathFirewallError):
                plugin.capture_and_compile(spec, work_dir=ext, output_dir=REPO_ROOT / "tmp_bad")
            with self.assertRaises(OutputPathFirewallError):
                plugin.capture_and_compile(spec, work_dir=REPO_ROOT / "tmp_bad", output_dir=ext)

    def test_mil_shared_const_canonicalization(self) -> None:
        from coremltools.proto import Model_pb2
        from gsv_apple.plugins.backend_coreml import (
            canonicalize_mlpackage_negative_axes,
            verify_compiled_artifact,
        )

        with tempfile.TemporaryDirectory(prefix="gsv_mil_pass_") as raw:
            pkg_dir = Path(raw) / "toy.mlpackage"
            mlmodel_path = _build_synthetic_shared_const_mlpackage(pkg_dir)

            before = verify_compiled_artifact(pkg_dir)
            self.assertFalse(before["ok"])
            self.assertEqual(before["negative_axis_ops"], 3)

            counts = canonicalize_mlpackage_negative_axes(pkg_dir)
            self.assertEqual(counts, {"expand_dims": 1, "layer_norm": 1, "transpose": 1})

            after = verify_compiled_artifact(pkg_dir)
            self.assertTrue(after["ok"])
            self.assertEqual(after["negative_axis_ops"], 0)

            proto = Model_pb2.Model()
            proto.ParseFromString(mlmodel_path.read_bytes())
            ops = {
                op.outputs[0].name: op
                for op in proto.mlProgram.functions["main"].block_specializations["CoreML8"].operations
            }
            self.assertEqual(
                list(ops["perm_neg"].attributes["val"].immediateValue.tensor.ints.values),
                [0, 2, 1],
            )
            self.assertEqual(
                list(ops["shared_neg"].attributes["val"].immediateValue.tensor.ints.values),
                [-1],
            )
            ln_axis_var = ops["y_ln"].inputs["axes"].arguments[0].name
            self.assertTrue(ln_axis_var.startswith("shared_neg__canon_"))
            self.assertEqual(
                list(ops[ln_axis_var].attributes["val"].immediateValue.tensor.ints.values),
                [2],
            )
            self.assertEqual(
                list(ops["out_neg"].attributes["val"].immediateValue.tensor.ints.values),
                [-1],
            )
            ed_axis_var = ops["y_ed"].inputs["axes"].arguments[0].name
            self.assertTrue(ed_axis_var.startswith("out_neg__canon_"))
            self.assertEqual(
                list(ops[ed_axis_var].attributes["val"].immediateValue.tensor.ints.values),
                [3],
            )

    def test_scan_mil_text_detects_neg_axis_and_fp16_clamp(self) -> None:
        from gsv_apple.plugins.backend_coreml import scan_mil_text

        bad_mil = """
        program(1.3) {
          func main<ios18>(tensor<fp32, [1, 4, 8]> x) {
            tensor<int32, [1]> ax = const()[name = string("ax"), val = tensor<int32, [1]>([-1])];
            fp16 anchor = const()[name = string("anchor"), val = fp16(6.1035156e-05)];
            tensor<fp32, [1, 4, 8]> y = layer_norm(axes = ax, x = x);
          } -> (y);
        }
        """
        report = scan_mil_text(bad_mil, source_label="synthetic.mil")
        self.assertFalse(report["ok"])
        self.assertEqual(report["parsed_int32_consts"], 1)
        self.assertEqual(report["negative_axis_ops"], 1)
        self.assertEqual(report["clamped_fp16_const_count"], 1)

        empty_mil = "program(1.3) { func main<ios18>() {} -> (); }"
        empty_report = scan_mil_text(empty_mil, source_label="empty.mil")
        self.assertFalse(empty_report["ok"])
        self.assertEqual(empty_report["parsed_int32_consts"], 0)

    def test_axis_graph_compile_and_dual_process_parity(self) -> None:
        from gsv_apple.plugins.backend_coreml import (
            CoreMLBackendPlugin,
            compute_directory_digest_and_size,
        )

        runner = SubprocessStageRunner()
        plugin = CoreMLBackendPlugin()

        with runner.external_workspace(prefix="gsv_backend_axis_") as tmp_dir:
            pt_res = runner.run_stage(
                role="pytorch",
                entrypoint="tests.test_backend_coreml:_export_axis_graph_pytorch",
                payload={"seed": 42},
                work_dir=tmp_dir,
            )
            stage_dir = Path(pt_res.payload["stage_dir"])
            io_data = np.load(pt_res.payload["io_npz"])

            spec = StageExportSpec(
                stage_name="vocoder",
                wrapper_path=stage_dir,
                input_specs={
                    "main": {
                        "wrapper_file": "main.pt",
                        "inputs": [{"name": "x", "shape": [1, 16, 8], "dtype": "float32"}],
                        "outputs": [{"name": "y", "dtype": "float32"}],
                        "states": [],
                    }
                },
                compute_units="all",
                precision="fp16",
                metadata={
                    "functions": ["main"],
                    "default_function": "main",
                    "multifunction": False,
                    "deployment_target": "iOS18",
                    "format": "mlmodelc",
                },
            )

            out_dir = tmp_dir / "models"
            artifact = plugin.capture_and_compile(spec, work_dir=tmp_dir / "work", output_dir=out_dir)
            self.assertEqual(artifact["format"], "mlmodelc")
            self.assertEqual(artifact["path"], "vocoder.mlmodelc")
            self.assertEqual(artifact["precision"], "fp16")
            self.assertEqual(artifact["compute_units"], "all")
            self.assertNotIn("functions", artifact)
            self.assertEqual(len(artifact["sha256"]), 64)
            self.assertGreater(artifact["bytes"], 0)

            compiled_path = out_dir / artifact["path"]
            digest2, size2 = compute_directory_digest_and_size(compiled_path)
            self.assertEqual(artifact["sha256"], digest2)
            self.assertEqual(artifact["bytes"], size2)

            v_report = plugin.verify_compiled_artifact(compiled_path)
            self.assertTrue(v_report["ok"])
            self.assertGreater(v_report["parsed_int32_consts"], 0)
            self.assertEqual(v_report["negative_axis_ops"], 0)
            self.assertEqual(v_report["clamped_fp16_const_count"], 0)

            preds = plugin.run_prediction(
                compiled_path,
                function_name="main",
                inputs={"x": io_data["x"]},
                compute_units="cpu_and_gpu",
            )
            self.assertIsNotNone(plugin.last_stage_result)
            self.assertEqual(plugin.last_stage_result.role, "apple_runtime")
            self.assertNotEqual(plugin.last_stage_result.pid, pt_res.pid)
            self.assertNotEqual(plugin.last_stage_result.pid, os.getpid())

            max_abs = NumericRuler.max_abs_error(io_data["ref"], preds["y"])
            snr = NumericRuler.snr_db(io_data["ref"], preds["y"])
            self.assertLess(max_abs, 1e-2)
            self.assertGreater(snr, 40.0)

    def test_stateful_w8_and_w4_multifunction_and_fp16_underflow_guard(self) -> None:
        from gsv_apple.plugins.backend_coreml import CoreMLBackendPlugin

        runner = SubprocessStageRunner()
        plugin = CoreMLBackendPlugin()

        with runner.external_workspace(prefix="gsv_backend_stateful_") as tmp_dir:
            pt_res = runner.run_stage(
                role="pytorch",
                entrypoint="tests.test_backend_coreml:_export_stateful_w8_pytorch",
                payload={"seed": 7},
                work_dir=tmp_dir,
            )
            stage_dir = Path(pt_res.payload["stage_dir"])
            io_data = np.load(pt_res.payload["io_npz"])

            state_spec = [{"name": "k_cache", "shape": [1, 1, 16, 64], "dtype": "float16"}]
            for prec, expected_q in (
                ("w8", {"method": "linear", "nbits": 8, "granularity": "per_channel"}),
                ("w4", {"method": "linear", "nbits": 4, "granularity": "per_block", "block_size": 32}),
            ):
                spec = StageExportSpec(
                    stage_name="semantic",
                    wrapper_path=stage_dir,
                    input_specs={
                        "prefill": {
                            "wrapper_file": "prefill.pt",
                            "inputs": [{"name": "tokens", "shape": [1, 4], "dtype": "int32"}],
                            "outputs": [{"name": "logits", "dtype": "float32"}],
                            "states": state_spec,
                        },
                        "step": {
                            "wrapper_file": "step.pt",
                            "inputs": [
                                {"name": "token", "shape": [1, 1], "dtype": "int32"},
                                {"name": "pos", "shape": [1], "dtype": "int32"},
                            ],
                            "outputs": [{"name": "logits", "dtype": "float32"}],
                            "states": state_spec,
                        },
                    },
                    compute_units="cpu_and_gpu",
                    precision=prec,
                    metadata={
                        "functions": ["prefill", "step"],
                        "default_function": "step",
                        "multifunction": True,
                        "deployment_target": "iOS18",
                        "format": "mlmodelc",
                        "state": {"kv_capacity": 16, "dtype": "fp16", "bytes": 16 * 64 * 2},
                    },
                )

                out_dir = tmp_dir / f"models_{prec}"
                artifact = plugin.capture_and_compile(
                    spec, work_dir=tmp_dir / f"work_{prec}", output_dir=out_dir
                )
                self.assertEqual(artifact["functions"], ["prefill", "step"])
                self.assertEqual(artifact["quantization"], expected_q)
                self.assertEqual(artifact["state"]["kv_capacity"], 16)

                compiled_path = out_dir / artifact["path"]
                v_report = plugin.verify_compiled_artifact(compiled_path)
                self.assertTrue(v_report["ok"])
                self.assertEqual(v_report["negative_axis_ops"], 0)
                self.assertEqual(v_report["clamped_fp16_const_count"], 0)

                seq_out = plugin.run_stateful_sequence(
                    compiled_path,
                    calls=[
                        ("prefill", {"tokens": io_data["tok_prefill"]}),
                        ("step", {"token": io_data["tok_step1"], "pos": io_data["pos_step1"]}),
                        ("step", {"token": io_data["tok_step2"], "pos": io_data["pos_step2"]}),
                    ],
                    compute_units="cpu_and_gpu",
                )
                self.assertEqual(plugin.last_stage_result.role, "apple_runtime")
                self.assertNotEqual(plugin.last_stage_result.pid, pt_res.pid)

                for idx, ref_key in enumerate(("ref_p", "ref_s1", "ref_s2")):
                    rep = NumericRuler.compare_logits(io_data[ref_key], seq_out[idx]["logits"])
                    self.assertEqual(rep.top1_agreement, 1.0)
                    self.assertLess(rep.kl_divergence, 0.05)

    def test_fp32_and_mixed_precision_and_mlpackage_format(self) -> None:
        from gsv_apple.plugins.backend_coreml import CoreMLBackendPlugin

        runner = SubprocessStageRunner()
        plugin = CoreMLBackendPlugin()

        with runner.external_workspace(prefix="gsv_backend_modes_") as tmp_dir:
            pt_res = runner.run_stage(
                role="pytorch",
                entrypoint="tests.test_backend_coreml:_export_axis_graph_pytorch",
                payload={"seed": 99},
                work_dir=tmp_dir,
            )
            stage_dir = Path(pt_res.payload["stage_dir"])
            io_data = np.load(pt_res.payload["io_npz"])

            for prec, fmt, extra_meta in (
                ("fp32", "mlpackage", {}),
                ("mixed", "mlmodelc", {"quantization": {"fp32_ops": ["layer_norm"]}}),
            ):
                spec = StageExportSpec(
                    stage_name="vocoder",
                    wrapper_path=stage_dir,
                    input_specs={
                        "main": {
                            "wrapper_file": "main.pt",
                            "inputs": [{"name": "x", "shape": [1, 16, 8], "dtype": "float32"}],
                            "outputs": [{"name": "y", "dtype": "float32"}],
                            "states": [],
                        }
                    },
                    compute_units="cpu_and_gpu",
                    precision=prec,
                    metadata={
                        "functions": ["main"],
                        "default_function": "main",
                        "multifunction": False,
                        "deployment_target": "iOS18",
                        "format": fmt,
                        **extra_meta,
                    },
                )
                out_dir = tmp_dir / f"out_{prec}"
                artifact = plugin.capture_and_compile(
                    spec, work_dir=tmp_dir / f"work_{prec}", output_dir=out_dir
                )
                self.assertEqual(artifact["format"], fmt)
                self.assertEqual(artifact["precision"], prec)
                if prec == "mixed":
                    self.assertEqual(artifact["quantization"], {"fp32_ops": ["layer_norm"]})
                else:
                    self.assertNotIn("quantization", artifact)

                compiled_path = out_dir / artifact["path"]
                v_report = plugin.verify_compiled_artifact(compiled_path)
                self.assertTrue(v_report["ok"])
                self.assertEqual(v_report["negative_axis_ops"], 0)
                self.assertEqual(v_report["clamped_fp16_const_count"], 0)

                preds = plugin.run_prediction(
                    compiled_path,
                    function_name="main",
                    inputs={"x": io_data["x"]},
                    compute_units="cpu_and_gpu",
                )
                tol = 1e-4 if prec == "fp32" else 1e-2
                self.assertLess(NumericRuler.max_abs_error(io_data["ref"], preds["y"]), tol)


if __name__ == "__main__":
    unittest.main()

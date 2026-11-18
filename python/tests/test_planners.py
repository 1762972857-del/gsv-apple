"""Tests for `gsv_apple.core.planners` (buckets, vocoder window, memory)."""

from __future__ import annotations

import unittest

import numpy as np

from gsv_apple.core.planners import (
    BucketPlanner,
    Conv1dSpec,
    ConvTranspose1dSpec,
    MemoryEstimator,
    MRFBlockSpec,
    VocoderWindowPlanner,
)


def _numpy_conv1d_same(x: np.ndarray, kernel: np.ndarray, dilation: int) -> np.ndarray:
    """Centered 1D convolution `[C_in, T] -> [C_out, T]` in pure NumPy."""
    c_out, c_in, k = kernel.shape
    pad = ((k - 1) * dilation) // 2
    x_pad = np.pad(x, ((0, 0), (pad, pad)))  # [C_in, T + 2*pad]
    t_len = x.shape[1]
    out = np.zeros((c_out, t_len), dtype=np.float64)
    for idx in range(k):
        start = idx * dilation
        out += kernel[:, :, idx] @ x_pad[:, start : start + t_len]
    return out


def _numpy_conv_transpose1d(x: np.ndarray, kernel: np.ndarray, stride: int) -> np.ndarray:
    """1D transposed conv `[C_in, T] -> [C_out, T * stride]` matching PyTorch centered upsampling."""
    c_in, c_out, k = kernel.shape
    pad = (k - stride) // 2
    t_in = x.shape[1]
    raw_len = (t_in - 1) * stride + k
    raw = np.zeros((c_out, raw_len), dtype=np.float64)
    for t in range(t_in):
        pos = t * stride
        raw[:, pos : pos + k] += np.einsum("i,iok->ok", x[:, t], kernel)
    return raw[:, pad : pad + t_in * stride]


class PlannersTest(unittest.TestCase):
    """Verify BucketPlanner, VocoderWindowPlanner, and MemoryEstimator."""

    def test_bucket_planner_quantiles_and_waste_tradeoff(self) -> None:
        """Adding buckets lowers expected padding waste while remaining strictly ascending."""
        rng = np.random.default_rng(42)
        lengths = np.concatenate(
            [
                rng.integers(24, 96, size=400),
                rng.integers(96, 256, size=150),
                rng.integers(256, 512, size=50),
            ]
        )
        qs = BucketPlanner.compute_corpus_quantiles(lengths)
        self.assertLessEqual(qs["min"], qs["p50"])
        self.assertLessEqual(qs["p50"], qs["p90"])
        self.assertLessEqual(qs["p90"], qs["p95"])
        self.assertLessEqual(qs["p95"], qs["p99"])
        self.assertLessEqual(qs["p99"], qs["max"])

        plan_1 = BucketPlanner.plan_buckets(lengths, max_buckets=1, coverage="p99", align=16)
        plan_4 = BucketPlanner.plan_buckets(
            lengths, max_buckets=4, coverage="p99", bucket_cost_weight=0.005, align=16
        )
        self.assertEqual(len(plan_1.buckets), 1)
        self.assertGreater(len(plan_4.buckets), 1)
        self.assertLessEqual(len(plan_4.buckets), 4)
        self.assertLess(plan_4.expected_padding_waste, plan_1.expected_padding_waste)
        for idx in range(len(plan_4.buckets) - 1):
            self.assertLess(plan_4.buckets[idx], plan_4.buckets[idx + 1])

    def test_vocoder_receptive_field_and_seam_equivalence(self) -> None:
        """Windowed conv+upsample output with `halo >= rf` must equal full-sequence output."""
        layers = [
            Conv1dSpec(kernel_size=7, dilation=1),
            ConvTranspose1dSpec(kernel_size=8, stride=4),
            MRFBlockSpec(
                branches=(
                    (Conv1dSpec(kernel_size=3, dilation=1), Conv1dSpec(kernel_size=3, dilation=3)),
                    (Conv1dSpec(kernel_size=7, dilation=1), Conv1dSpec(kernel_size=7, dilation=5)),
                )
            ),
            Conv1dSpec(kernel_size=7, dilation=1),
        ]
        rf = VocoderWindowPlanner.compute_receptive_field_frames(layers)
        self.assertGreater(rf, 3)

        win = VocoderWindowPlanner.plan_window(
            core_frames=16,
            receptive_field_frames=rf,
            halo_frames="auto",
            safety_margin_frames=0,
        )
        self.assertEqual(win.halo, rf)
        self.assertEqual(win.frames, win.core + 2 * win.halo)

        with self.assertRaises(ValueError):
            VocoderWindowPlanner.plan_window(
                core_frames=16,
                receptive_field_frames=rf,
                halo_frames=rf - 1,
            )

        # Build a deterministic tiny NumPy network matching `layers` and test seam equivalence.
        rng = np.random.default_rng(7)
        k_pre = rng.normal(0.0, 0.2, size=(4, 4, 7))
        k_up = rng.normal(0.0, 0.2, size=(4, 2, 8))
        k_b1_a = rng.normal(0.0, 0.2, size=(2, 2, 3))
        k_b1_b = rng.normal(0.0, 0.2, size=(2, 2, 3))
        k_b2_a = rng.normal(0.0, 0.2, size=(2, 2, 7))
        k_b2_b = rng.normal(0.0, 0.2, size=(2, 2, 7))
        k_post = rng.normal(0.0, 0.2, size=(1, 2, 7))

        def run_net(x_in: np.ndarray) -> np.ndarray:
            h = np.tanh(_numpy_conv1d_same(x_in, k_pre, dilation=1))
            h = _numpy_conv_transpose1d(h, k_up, stride=4)
            b1 = _numpy_conv1d_same(np.tanh(_numpy_conv1d_same(h, k_b1_a, 1)), k_b1_b, 3)
            b2 = _numpy_conv1d_same(np.tanh(_numpy_conv1d_same(h, k_b2_a, 1)), k_b2_b, 5)
            h = h + 0.5 * (b1 + b2)
            return _numpy_conv1d_same(h, k_post, dilation=1)

        total_frames = 52
        hop = 4
        x_full = rng.normal(0.0, 1.0, size=(4, total_frames))
        y_full = run_net(x_full)  # [1, total_frames * hop]

        # Stitch two consecutive interior 16-frame core chunks [10..26) and [26..42)
        # using `halo = rf` and verify exact seam equivalence against `y_full`.
        stitched_chunks: list[np.ndarray] = []
        for start in (10, 26):
            end = start + win.core
            x_win = x_full[:, start - win.halo : end + win.halo]
            self.assertEqual(x_win.shape[1], win.frames)
            y_win = run_net(x_win)
            y_core = y_win[:, win.halo * hop : (win.halo + win.core) * hop]
            stitched_chunks.append(y_core)

        y_stitched = np.concatenate(stitched_chunks, axis=1)
        y_expected = y_full[:, 10 * hop : 42 * hop]
        max_diff = float(np.max(np.abs(y_expected - y_stitched)))
        self.assertLess(max_diff, 1e-12)

        # Confirm that an insufficient halo breaks seam equivalence.
        bad_halo = 4
        x_bad = x_full[:, 16 - bad_halo : 32 + bad_halo]
        y_bad = run_net(x_bad)[:, bad_halo * hop : (bad_halo + 16) * hop]
        self.assertGreater(float(np.max(np.abs(y_full[:, 16 * hop : 32 * hop] - y_bad))), 1e-3)

    def test_memory_estimator_across_precisions(self) -> None:
        """Weight footprint scales monotonically fp32 > fp16 > w8 > w4 and KV/activations match."""
        estimates = {
            prec: MemoryEstimator.estimate_stage_memory(
                num_params=10_000_000,
                precision=prec,  # type: ignore[arg-type]
                window_frames=160,
                initial_channels=512,
                upsample_rates=(8, 8, 2, 5),
                kv_layers=24,
                kv_heads=8,
                kv_head_dim=64,
                kv_capacity=1024,
            )
            for prec in ("fp32", "fp16", "w8", "w4")
        }
        self.assertGreater(estimates["fp32"].weight_bytes, estimates["fp16"].weight_bytes)
        self.assertGreater(estimates["fp16"].weight_bytes, estimates["w8"].weight_bytes)
        self.assertGreater(estimates["w8"].weight_bytes, estimates["w4"].weight_bytes)
        # Exact KV cache bytes: 2 * 24 * 8 * 64 * 1024 * 2 bytes (fp16)
        self.assertEqual(estimates["fp16"].kv_cache_bytes, 2 * 24 * 8 * 64 * 1024 * 2)
        self.assertGreater(estimates["fp16"].peak_activation_bytes, 0)


if __name__ == "__main__":
    unittest.main()

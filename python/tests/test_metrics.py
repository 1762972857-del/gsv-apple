"""Tests for `gsv_apple.core.metrics` (`NumericRuler` and `QualityGate`)."""

from __future__ import annotations

import unittest

import numpy as np

from gsv_apple.core.metrics import (
    NonFiniteError,
    NumericRuler,
    NumericThresholds,
    QualityGate,
)


class MetricsTest(unittest.TestCase):
    """Verify vectorized NumericRuler parity metrics, NaN rejection, and QualityGate."""

    def test_waveform_metrics_at_multiple_sample_rates(self) -> None:
        """Waveform metrics work cleanly at 24 kHz, 32 kHz, and 48 kHz without hardcoded rates."""
        rng = np.random.default_rng(123)
        for sr in (24000, 32000, 48000):
            # Broadband signal with energy across 4-16 kHz plus tiny perturbation.
            ref = rng.normal(0.0, 0.25, size=sr // 2)
            cand = ref + rng.normal(0.0, 1e-4, size=ref.shape)
            report = NumericRuler.compare_waveforms(ref, cand, sample_rate=sr)
            self.assertLess(report.max_abs, 1e-3)
            self.assertGreater(report.snr_db, 50.0)
            self.assertIsNotNone(report.high_band_lsd_db)
            self.assertLess(report.high_band_lsd_db or 99.0, 0.1)

    def test_logits_kl_and_top1(self) -> None:
        """KL divergence and top-1 agreement accurately measure distribution parity."""
        ref = np.array([[4.0, 1.0, -1.0], [0.1, 3.5, 0.2]], dtype=np.float64)
        cand = np.array([[3.95, 1.02, -1.0], [0.1, 3.45, 0.25]], dtype=np.float64)
        report = NumericRuler.compare_logits(ref, cand)
        self.assertEqual(report.top1_agreement, 1.0)
        self.assertLess(report.kl_divergence or 99.0, 1e-3)

    def test_nan_and_inf_strictly_rejected(self) -> None:
        """`NaN` and `Inf` must immediately raise `NonFiniteError`."""
        ref = np.ones(128, dtype=np.float32)
        bad_nan = ref.copy()
        bad_nan[10] = np.nan
        bad_inf = ref.copy()
        bad_inf[20] = np.inf

        with self.assertRaises(NonFiniteError):
            NumericRuler.max_abs_error(ref, bad_nan)
        with self.assertRaises(NonFiniteError):
            NumericRuler.snr_db(ref, bad_inf)
        with self.assertRaises(NonFiniteError):
            NumericRuler.high_band_lsd_db(bad_nan, ref, sample_rate=32000)

        logits = np.ones((2, 8), dtype=np.float32)
        bad_logits = logits.copy()
        bad_logits[1, 3] = -np.inf
        with self.assertRaises(NonFiniteError):
            NumericRuler.kl_divergence(logits, bad_logits)
        with self.assertRaises(NonFiniteError):
            NumericRuler.top1_agreement(logits, bad_logits)

    def test_quality_gate_keeps_ear_review_pending(self) -> None:
        """Passing numeric ruler must keep `ear_review == 'pending'` until user confirms."""
        ref = np.sin(np.linspace(0.0, 20.0, 16000))
        cand = ref + 1e-5
        report = NumericRuler.compare_waveforms(ref, cand, sample_rate=32000)
        gate = QualityGate.evaluate(
            report,
            NumericThresholds(),
            metrics_file="quality/numeric.json",
        )
        self.assertEqual(gate["numeric"]["status"], "pass")
        self.assertEqual(gate["ear_review"], "pending")

        with self.assertRaises(PermissionError):
            QualityGate.record_ear_review(
                gate,
                "approved",
                reviewed_at="2026-11-18T12:00:00Z",
                user_confirmed=False,
            )

        approved = QualityGate.record_ear_review(
            gate,
            "approved",
            reviewed_at="2026-11-18T12:00:00Z",
            user_confirmed=True,
        )
        self.assertEqual(approved["ear_review"], "approved")


if __name__ == "__main__":
    unittest.main()

"""Two-ruler quality metrics (`NumericRuler` + `QualityGate`).

1. Programmatic numeric ruler (`NumericRuler`): vectorized NumPy comparisons
   between PyTorch golden outputs and Apple backend predictions with strict
   `np.isfinite` rejection of `NaN`/`Inf`.
2. Quality gate (`QualityGate`): records numeric pass/fail while strictly keeping
   `ear_review = "pending"` separate until explicit human blind-listening approval.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Literal, Mapping

import numpy as np


EarReviewStatus = Literal["pending", "approved", "rejected"]


class NonFiniteError(ValueError):
    """Raised when `NumericRuler` encounters any `NaN` or `Inf` value."""


@dataclasses.dataclass(frozen=True, slots=True)
class NumericThresholds:
    """Acceptance thresholds for the programmatic numeric parity ruler."""

    max_abs_max: float = 1e-2
    min_snr_db: float = 30.0
    max_high_band_lsd_db: float = 2.0
    max_kl_divergence: float = 0.05
    min_top1_agreement: float = 0.98


@dataclasses.dataclass(frozen=True, slots=True)
class NumericReport:
    """Measured numeric parity metrics between reference and candidate arrays.

    Attributes:
        max_abs: Maximum pointwise absolute error.
        snr_db: Signal-to-noise ratio in decibels.
        high_band_lsd_db: Optional 4-16 kHz log-spectral distance in dB (for waveforms).
        kl_divergence: Optional mean KL divergence (for logits/distributions).
        top1_agreement: Optional top-1 argmax agreement in `[0.0, 1.0]`.
        all_finite: True iff all inspected arrays contained only finite values.
    """

    max_abs: float
    snr_db: float
    high_band_lsd_db: float | None = None
    kl_divergence: float | None = None
    top1_agreement: float | None = None
    all_finite: bool = True

    def to_summary_dict(self) -> dict[str, float]:
        """Convert non-None numeric metrics to a manifest-compatible float dict."""
        summary: dict[str, float] = {
            "max_abs": float(self.max_abs),
            "snr_db": float(self.snr_db),
        }
        if self.high_band_lsd_db is not None:
            summary["high_band_lsd_db"] = float(self.high_band_lsd_db)
        if self.kl_divergence is not None:
            summary["kl_divergence"] = float(self.kl_divergence)
        if self.top1_agreement is not None:
            summary["top1_agreement"] = float(self.top1_agreement)
        return summary


class NumericRuler:
    """Fast vectorized NumPy metrics comparing Apple backend outputs vs PyTorch."""

    @staticmethod
    def _prepare_pair(
        reference: np.ndarray,
        candidate: np.ndarray,
        *,
        label: str = "tensor",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate matching shapes and strict `np.isfinite` finiteness."""
        ref = np.asarray(reference, dtype=np.float64)
        cand = np.asarray(candidate, dtype=np.float64)
        if ref.shape != cand.shape:
            raise ValueError(
                f"{label} shape mismatch: reference {ref.shape} != candidate {cand.shape}"
            )
        if ref.size == 0:
            raise ValueError(f"{label} must be non-empty")
        if not bool(np.all(np.isfinite(ref))):
            raise NonFiniteError(f"Reference {label} contains NaN or Inf")
        if not bool(np.all(np.isfinite(cand))):
            raise NonFiniteError(f"Candidate {label} contains NaN or Inf")
        return ref, cand

    @classmethod
    def max_abs_error(cls, reference: np.ndarray, candidate: np.ndarray) -> float:
        """Compute maximum pointwise absolute difference `max(|ref - cand|)`.

        Args:
            reference: PyTorch golden array.
            candidate: Apple backend array with matching shape.

        Returns:
            Non-negative scalar maximum absolute error.

        Raises:
            NonFiniteError: If either array contains `NaN` or `Inf`.
            ValueError: If shapes mismatch or arrays are empty.
        """
        ref, cand = cls._prepare_pair(reference, candidate, label="max_abs")
        return float(np.max(np.abs(ref - cand)))

    @classmethod
    def snr_db(
        cls,
        reference: np.ndarray,
        candidate: np.ndarray,
        *,
        eps: float = 1e-12,
    ) -> float:
        """Compute global signal-to-noise ratio in dB: `10 * log10(||ref||^2 / ||ref - cand||^2)`.

        Args:
            reference: PyTorch golden array.
            candidate: Apple backend array.
            eps: Numerical floor preventing division by zero on exact matches.

        Returns:
            SNR in decibels (higher is better).

        Raises:
            NonFiniteError: If either array contains `NaN` or `Inf`.
            ValueError: If shapes mismatch or arrays are empty.
        """
        ref, cand = cls._prepare_pair(reference, candidate, label="snr_db")
        signal_power = float(np.sum(ref * ref))
        noise = ref - cand
        noise_power = float(np.sum(noise * noise))
        ratio = max(signal_power, eps) / max(noise_power, eps)
        return float(10.0 * np.log10(ratio))

    @classmethod
    def high_band_lsd_db(
        cls,
        reference: np.ndarray,
        candidate: np.ndarray,
        *,
        sample_rate: int,
        f_low_hz: float = 4000.0,
        f_high_hz: float = 16000.0,
        n_fft: int = 2048,
        hop_length: int = 512,
        eps: float = 1e-12,
    ) -> float:
        """Compute 4-16 kHz Log-Spectral Distance (dB) via vectorized rFFT.

        Args:
            reference: 1D mono waveform array `[N]`.
            candidate: 1D mono waveform array `[N]`.
            sample_rate: Audio sample rate in Hz (read from manifest, never hardcoded).
            f_low_hz: Lower frequency bound in Hz (default `4000.0`).
            f_high_hz: Upper frequency bound in Hz, clamped to Nyquist `sample_rate / 2`.
            n_fft: FFT size in samples.
            hop_length: Frame stride in samples.
            eps: Spectral power floor preventing `log10(0)`.

        Returns:
            Mean frame-wise RMS log-power spectral distance in dB (lower is better).

        Raises:
            NonFiniteError: If either waveform contains `NaN` or `Inf`.
            ValueError: On invalid shapes, sample rate, or empty high-frequency band.
        """
        ref, cand = cls._prepare_pair(reference, candidate, label="waveform")
        if ref.ndim != 1:
            raise ValueError(f"high_band_lsd_db expects 1D mono waveforms, got {ref.ndim}D")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if n_fft < 16 or hop_length < 1:
            raise ValueError("Invalid STFT n_fft / hop_length")

        nyquist = 0.5 * float(sample_rate)
        upper_hz = min(float(f_high_hz), nyquist)
        if f_low_hz >= upper_hz:
            raise ValueError(
                f"Empty high-frequency band [{f_low_hz}, {upper_hz}] Hz for sample_rate={sample_rate}"
            )

        # Pad short waveforms once so at least one full `n_fft` frame exists.
        if ref.shape[0] < n_fft:
            pad_len = n_fft - ref.shape[0]
            ref = np.pad(ref, (0, pad_len))  # [N] -> [n_fft]
            cand = np.pad(cand, (0, pad_len))  # [N] -> [n_fft]

        # `np.lib.stride_tricks.sliding_window_view` creates strided zero-copy frames
        # `[num_windows, n_fft]` that we subsample at `hop_length`.
        ref_frames = np.lib.stride_tricks.sliding_window_view(ref, n_fft)[::hop_length]  # [F, n_fft]
        cand_frames = np.lib.stride_tricks.sliding_window_view(cand, n_fft)[::hop_length]  # [F, n_fft]

        window = np.hanning(n_fft)[None, :]  # [1, n_fft]
        # `np.fft.rfft` computes the real-input half-spectrum `[F, n_fft // 2 + 1]`.
        ref_spec = np.fft.rfft(ref_frames * window, axis=-1)  # [F, K]
        cand_spec = np.fft.rfft(cand_frames * window, axis=-1)  # [F, K]

        # `np.fft.rfftfreq` maps each bin index to Hz for `[K]` selection.
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))  # [K]
        band_mask = (freqs >= f_low_hz) & (freqs <= upper_hz)  # [K]
        if not bool(np.any(band_mask)):
            raise ValueError("No rFFT frequency bins fell inside the requested band")

        ref_power = (ref_spec.real ** 2 + ref_spec.imag ** 2)[:, band_mask]  # [F, K_band]
        cand_power = (cand_spec.real ** 2 + cand_spec.imag ** 2)[:, band_mask]  # [F, K_band]

        ref_log = 10.0 * np.log10(ref_power + eps)  # [F, K_band]
        cand_log = 10.0 * np.log10(cand_power + eps)  # [F, K_band]
        frame_lsd = np.sqrt(np.mean((ref_log - cand_log) ** 2, axis=-1))  # [F]
        return float(np.mean(frame_lsd))

    @classmethod
    def kl_divergence(
        cls,
        reference: np.ndarray,
        candidate: np.ndarray,
        *,
        axis: int = -1,
        from_logits: bool = True,
        eps: float = 1e-12,
    ) -> float:
        """Compute mean KL divergence `KL(P_ref || P_cand)` across leading axes.

        Args:
            reference: Reference logits or probabilities (`[..., V]`).
            candidate: Candidate logits or probabilities (`[..., V]`).
            axis: Vocabulary/class axis over which distributions normalize.
            from_logits: If True, apply numerically stable log-softmax; if False,
                treat inputs as non-negative distributions and normalize.
            eps: Probability floor when `from_logits=False`.

        Returns:
            Mean scalar KL divergence in nats (`>= 0`).

        Raises:
            NonFiniteError: If either array contains `NaN` or `Inf`.
        """
        ref, cand = cls._prepare_pair(reference, candidate, label="kl_divergence")
        if from_logits:
            ref_shift = ref - np.max(ref, axis=axis, keepdims=True)  # [..., V]
            ref_log_p = ref_shift - np.log(np.sum(np.exp(ref_shift), axis=axis, keepdims=True))
            ref_p = np.exp(ref_log_p)  # [..., V]

            cand_shift = cand - np.max(cand, axis=axis, keepdims=True)  # [..., V]
            cand_log_p = cand_shift - np.log(np.sum(np.exp(cand_shift), axis=axis, keepdims=True))
        else:
            if np.any(ref < 0.0) or np.any(cand < 0.0):
                raise ValueError("Probabilities must be non-negative when from_logits=False")
            ref_p = np.clip(ref, eps, None)
            ref_p = ref_p / np.sum(ref_p, axis=axis, keepdims=True)
            ref_log_p = np.log(ref_p)
            cand_p = np.clip(cand, eps, None)
            cand_p = cand_p / np.sum(cand_p, axis=axis, keepdims=True)
            cand_log_p = np.log(cand_p)

        kl_per_pos = np.sum(ref_p * (ref_log_p - cand_log_p), axis=axis)  # [...]
        return float(np.maximum(0.0, np.mean(kl_per_pos)))

    @classmethod
    def top1_agreement(
        cls,
        reference: np.ndarray,
        candidate: np.ndarray,
        *,
        axis: int = -1,
    ) -> float:
        """Compute fraction of positions where `argmax(ref) == argmax(cand)`.

        Args:
            reference: Reference logits/probabilities (`[..., V]`).
            candidate: Candidate logits/probabilities (`[..., V]`).
            axis: Class axis along which argmax is taken.

        Returns:
            Agreement ratio in `[0.0, 1.0]`.

        Raises:
            NonFiniteError: If either array contains `NaN` or `Inf`.
        """
        ref, cand = cls._prepare_pair(reference, candidate, label="top1_agreement")
        ref_top1 = np.argmax(ref, axis=axis)  # [...]
        cand_top1 = np.argmax(cand, axis=axis)  # [...]
        return float(np.mean(ref_top1 == cand_top1))

    @classmethod
    def compare_waveforms(
        cls,
        reference: np.ndarray,
        candidate: np.ndarray,
        *,
        sample_rate: int,
        f_low_hz: float = 4000.0,
        f_high_hz: float = 16000.0,
    ) -> NumericReport:
        """Compute full waveform parity report (`max_abs`, `snr_db`, `high_band_lsd_db`).

        Args:
            reference: Golden 1D PyTorch waveform `[N]`.
            candidate: Candidate 1D Apple waveform `[N]`.
            sample_rate: Audio sample rate in Hz.
            f_low_hz: High-band LSD lower bound (Hz).
            f_high_hz: High-band LSD upper bound (Hz).

        Returns:
            `NumericReport` with waveform parity metrics.
        """
        return NumericReport(
            max_abs=cls.max_abs_error(reference, candidate),
            snr_db=cls.snr_db(reference, candidate),
            high_band_lsd_db=cls.high_band_lsd_db(
                reference,
                candidate,
                sample_rate=sample_rate,
                f_low_hz=f_low_hz,
                f_high_hz=f_high_hz,
            ),
            all_finite=True,
        )

    @classmethod
    def compare_logits(
        cls,
        reference: np.ndarray,
        candidate: np.ndarray,
        *,
        axis: int = -1,
    ) -> NumericReport:
        """Compute full logits parity report (`max_abs`, `snr_db`, `kl`, `top1`).

        Args:
            reference: Golden PyTorch logits `[..., V]`.
            candidate: Candidate Apple logits `[..., V]`.
            axis: Vocabulary axis.

        Returns:
            `NumericReport` with distribution and top-1 metrics.
        """
        return NumericReport(
            max_abs=cls.max_abs_error(reference, candidate),
            snr_db=cls.snr_db(reference, candidate),
            kl_divergence=cls.kl_divergence(reference, candidate, axis=axis, from_logits=True),
            top1_agreement=cls.top1_agreement(reference, candidate, axis=axis),
            all_finite=True,
        )


class QualityGate:
    """Evaluates `NumericReport` against thresholds without auto-approving `ear_review`."""

    @staticmethod
    def evaluate(
        report: NumericReport,
        thresholds: NumericThresholds | None = None,
        *,
        metrics_file: str | None = None,
    ) -> dict[str, Any]:
        """Build a manifest-ready `quality_gate` block keeping `ear_review='pending'`.

        Passing the numeric ruler proves conversion correctness only; `ear_review`
        always remains `'pending'` until explicit human blind-listening approval.

        Args:
            report: Measured `NumericReport`.
            thresholds: Optional threshold policy; defaults to `NumericThresholds()`.
            metrics_file: Optional bundle-relative path to detailed `numeric.json`.

        Returns:
            Dictionary matching `qualityGate` in `voicebundle-1.schema.json`.
        """
        th = thresholds or NumericThresholds()
        passed = (
            report.all_finite
            and report.max_abs <= th.max_abs_max
            and report.snr_db >= th.min_snr_db
            and (
                report.high_band_lsd_db is None
                or report.high_band_lsd_db <= th.max_high_band_lsd_db
            )
            and (
                report.kl_divergence is None
                or report.kl_divergence <= th.max_kl_divergence
            )
            and (
                report.top1_agreement is None
                or report.top1_agreement >= th.min_top1_agreement
            )
        )

        numeric_block: dict[str, Any] = {
            "status": "pass" if passed else "fail",
            "summary": report.to_summary_dict(),
        }
        if metrics_file is not None:
            numeric_block["metrics_file"] = metrics_file

        return {
            "numeric": numeric_block,
            "ear_review": "pending",
        }

    @staticmethod
    def record_ear_review(
        gate: Mapping[str, Any],
        decision: Literal["approved", "rejected"],
        *,
        reviewed_at: str,
        user_confirmed: bool = False,
    ) -> dict[str, Any]:
        """Transition `ear_review` only upon explicit user confirmation.

        Args:
            gate: Existing `quality_gate` mapping.
            decision: Human blind-listening decision (`'approved'` or `'rejected'`).
            reviewed_at: RFC 3339 timestamp string.
            user_confirmed: Must be explicitly `True` to authorize recording approval.

        Returns:
            Updated `quality_gate` copy.

        Raises:
            PermissionError: If `user_confirmed` is not True.
            ValueError: If `decision` is invalid.
        """
        if not user_confirmed:
            raise PermissionError(
                "ear_review cannot be transitioned without explicit user confirmation"
            )
        if decision not in ("approved", "rejected"):
            raise ValueError(f"Invalid ear_review decision: {decision!r}")
        updated = dict(gate)
        updated["ear_review"] = decision
        updated["reviewed_at"] = reviewed_at
        return updated

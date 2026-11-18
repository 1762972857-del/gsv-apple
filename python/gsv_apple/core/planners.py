"""Generic export planners: BucketPlanner, VocoderWindowPlanner, and MemoryEstimator.

All planners live in `gsv_apple.core` and remain strictly model-agnostic:
no sample rates, bucket tables, or architecture constants are hardcoded here.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Literal, Sequence, Union

import numpy as np


CoverageName = Literal["p50", "p90", "p95", "p99", "max"]
PrecisionName = Literal["fp32", "fp16", "w8", "w4", "mixed"]

_COVERAGE_QUANTILES: dict[str, float] = {
    "p50": 0.50,
    "p90": 0.90,
    "p95": 0.95,
    "p99": 0.99,
    "max": 1.00,
}

WEIGHT_BYTES_PER_PARAM: dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "w8": 1.0,
    "w4": 0.5,
}

ACTIVATION_BYTES_PER_ELEM: dict[str, int] = {
    "fp32": 4,
    "fp16": 2,
}


@dataclasses.dataclass(frozen=True, slots=True)
class BucketPlan:
    """Result of evaluating or optimizing a static capacity bucket table.

    Attributes:
        buckets: Strictly ascending static capacity values.
        quantiles: Corpus length summary (`min`, `p50`, `p90`, `p95`, `p99`, `max`, `mean`).
        expected_padding_waste: Expected fraction of padded compute `E[(B - L) / B]`
            over covered items.
        overflow_rate: Fraction of corpus lengths strictly exceeding `buckets[-1]`.
        multifunction_cost: Complexity penalty `bucket_cost_weight * len(buckets)`.
        total_cost: Sum of `expected_padding_waste` and `multifunction_cost`.
    """

    buckets: tuple[int, ...]
    quantiles: dict[str, float]
    expected_padding_waste: float
    overflow_rate: float
    multifunction_cost: float
    total_cost: float


class BucketPlanner:
    """Vectorized corpus-driven static bucket planner."""

    @staticmethod
    def _validate_lengths(lengths: Sequence[int] | np.ndarray) -> np.ndarray:
        """Convert length sequence to a validated 1D int64 NumPy array `[N]`."""
        arr = np.asarray(lengths, dtype=np.int64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("lengths must be a non-empty 1D sequence of positive integers")
        if np.any(arr <= 0):
            raise ValueError("All corpus lengths must be strictly positive")
        return arr

    @classmethod
    def compute_corpus_quantiles(
        cls,
        lengths: Sequence[int] | np.ndarray,
    ) -> dict[str, float]:
        """Compute corpus length quantiles (`P50`, `P90`, `P95`, `P99`) via NumPy.

        Args:
            lengths: Sequence or 1D array of positive integer segment lengths.

        Returns:
            Dictionary with `min`, `p50`, `p90`, `p95`, `p99`, `max`, and `mean`.

        Raises:
            ValueError: If `lengths` is empty, non-1D, or contains values <= 0.
        """
        arr = cls._validate_lengths(lengths)  # [N]
        qs = np.quantile(arr, [0.50, 0.90, 0.95, 0.99])  # [4]
        return {
            "min": float(np.min(arr)),
            "p50": float(qs[0]),
            "p90": float(qs[1]),
            "p95": float(qs[2]),
            "p99": float(qs[3]),
            "max": float(np.max(arr)),
            "mean": float(np.mean(arr)),
        }

    @classmethod
    def evaluate_buckets(
        cls,
        lengths: Sequence[int] | np.ndarray,
        buckets: Sequence[int],
        *,
        bucket_cost_weight: float = 0.02,
    ) -> BucketPlan:
        """Evaluate padding waste and multifunction cost for a given bucket list.

        Args:
            lengths: Corpus lengths (`[N]`).
            buckets: Candidate strictly ascending positive bucket capacities (`[K]`).
            bucket_cost_weight: Penalty per bucket function in multifunction models.

        Returns:
            `BucketPlan` with waste, overflow, and combined cost metrics.

        Raises:
            ValueError: If `buckets` is empty, non-positive, or not strictly ascending.
        """
        arr = cls._validate_lengths(lengths)  # [N]
        b_arr = np.asarray(buckets, dtype=np.int64)  # [K]
        if b_arr.ndim != 1 or b_arr.size == 0 or np.any(b_arr <= 0):
            raise ValueError("buckets must be a non-empty 1D sequence of positive integers")
        if b_arr.size > 1 and np.any(b_arr[:-1] >= b_arr[1:]):
            raise ValueError(f"buckets must be strictly ascending, got {list(buckets)!r}")
        if bucket_cost_weight < 0.0:
            raise ValueError("bucket_cost_weight must be non-negative")

        # `np.searchsorted(..., side="left")` returns the first bucket index >= len.
        idx = np.searchsorted(b_arr, arr, side="left")  # [N]
        covered_mask = idx < b_arr.size  # [N]
        overflow_rate = float(np.mean(~covered_mask))

        if np.any(covered_mask):
            covered_lens = arr[covered_mask].astype(np.float64)  # [N_cov]
            assigned = b_arr[idx[covered_mask]].astype(np.float64)  # [N_cov]
            waste = float(np.mean((assigned - covered_lens) / assigned))
        else:
            waste = 1.0

        mf_cost = float(bucket_cost_weight * b_arr.size)
        return BucketPlan(
            buckets=tuple(int(x) for x in b_arr.tolist()),
            quantiles=cls.compute_corpus_quantiles(arr),
            expected_padding_waste=waste,
            overflow_rate=overflow_rate,
            multifunction_cost=mf_cost,
            total_cost=waste + mf_cost,
        )

    @classmethod
    def plan_buckets(
        cls,
        lengths: Sequence[int] | np.ndarray,
        *,
        max_buckets: int = 6,
        coverage: CoverageName = "p99",
        bucket_cost_weight: float = 0.02,
        align: int = 16,
        min_bucket: int = 1,
    ) -> BucketPlan:
        """Select optimal strictly ascending buckets trading padding waste vs bucket count.

        Uses vectorized prefix sums and dynamic programming over snapped unique
        corpus lengths to minimize `expected_padding_waste + bucket_cost_weight * k`
        while guaranteeing `buckets[-1]` covers the requested `coverage` quantile.

        Args:
            lengths: Corpus segment lengths (`[N]`).
            max_buckets: Maximum allowed bucket functions (`1..16`).
            coverage: Target quantile (`p50`, `p90`, `p95`, `p99`, `max`).
            bucket_cost_weight: Trade-off penalty per added multifunction bucket.
            align: Alignment step (e.g., 16 or 32) to snap candidate capacities up to.
            min_bucket: Minimum allowed bucket capacity.

        Returns:
            Optimal `BucketPlan` evaluated against the original `lengths`.

        Raises:
            ValueError: On invalid arguments or unsupported `coverage` name.
        """
        arr = cls._validate_lengths(lengths)  # [N]
        if not (1 <= max_buckets <= 16):
            raise ValueError(f"max_buckets must be in [1, 16], got {max_buckets}")
        if coverage not in _COVERAGE_QUANTILES:
            raise ValueError(f"Unsupported coverage {coverage!r}")
        if align < 1 or min_bucket < 1:
            raise ValueError("align and min_bucket must be >= 1")

        q_val = float(np.quantile(arr, _COVERAGE_QUANTILES[coverage]))
        cap_max = max(min_bucket, int(math.ceil(q_val / align) * align))

        # Keep covered corpus lengths and snap upward to `align` to form discrete grid.
        covered = arr[arr <= cap_max]
        if covered.size == 0:
            covered = np.array([cap_max], dtype=np.int64)
        snapped = np.maximum(min_bucket, ((covered + align - 1) // align) * align)  # [N_cov]
        snapped = np.minimum(snapped, cap_max)

        uniq_u, counts = np.unique(snapped, return_counts=True)  # [M], [M]
        probs = counts.astype(np.float64) / float(counts.sum())  # [M]

        # Ensure `cap_max` is present as the terminal candidate capacity.
        if uniq_u[-1] < cap_max:
            uniq_u = np.append(uniq_u, cap_max)  # [M+1]
            probs = np.append(probs, 0.0)  # [M+1]

        # Cap candidate grid size at 256 by merging adjacent fine bins when needed.
        if uniq_u.size > 256:
            grid = np.unique(
                np.clip(
                    ((np.linspace(uniq_u[0], cap_max, 256) + align - 1) // align) * align,
                    min_bucket,
                    cap_max,
                ).astype(np.int64)
            )
            if grid[-1] < cap_max:
                grid = np.append(grid, cap_max)
            bin_idx = np.searchsorted(grid, uniq_u, side="left")
            merged_probs = np.bincount(bin_idx, weights=probs, minlength=grid.size)
            nonzero = (merged_probs > 0) | (grid == cap_max)
            uniq_u = grid[nonzero]
            probs = merged_probs[nonzero]

        m = int(uniq_u.size)
        u_f = uniq_u.astype(np.float64)  # [M]

        # Build vectorized [M, M] segment cost matrix:
        # waste(i, j) = sum_{t=i..j} p[t] * (u[j] - u[t]) / u[j]
        #             = sum_p(i, j) - sum_pu(i, j) / u[j].
        pref_p = np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(probs)])  # [M+1]
        pref_pu = np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(probs * u_f)])  # [M+1]
        sum_p = pref_p[None, 1:] - pref_p[:-1, None]  # [M, M]
        sum_pu = pref_pu[None, 1:] - pref_pu[:-1, None]  # [M, M]
        waste_mat = sum_p - (sum_pu / u_f[None, :])  # [M, M]
        # Mask invalid lower-triangular entries (i > j) with +inf so argmin ignores them.
        upper_mask = np.triu(np.ones((m, m), dtype=bool))  # [M, M]
        waste_mat = np.where(upper_mask, np.maximum(0.0, waste_mat), np.inf)  # [M, M]

        k_limit = min(max_buckets, m)
        dp_prev = waste_mat[0, :].copy()  # [M]: cost of 1 bucket covering 0..j
        backpointers: list[np.ndarray] = []

        best_k = 1
        best_score = float(dp_prev[-1] + bucket_cost_weight)
        best_buckets: tuple[int, ...] = (int(uniq_u[-1]),)

        # Iteratively add one bucket boundary at a time via vectorized column argmin.
        for k in range(2, k_limit + 1):
            # Transition matrix [M-1, M]: split after index `i` (0..M-2), last bucket ends at `j`.
            cand = dp_prev[:-1, None] + waste_mat[1:, :]  # [M-1, M]
            split_i = np.argmin(cand, axis=0)  # [M]
            dp_curr = cand[split_i, np.arange(m)]  # [M]
            backpointers.append(split_i)

            score = float(dp_curr[-1] + bucket_cost_weight * k)
            if score < best_score:
                best_score = score
                best_k = k
                # Reconstruct chosen bucket end indices backwards from `m - 1`.
                chosen_idx = [m - 1]
                cur = m - 1
                for step in range(len(backpointers) - 1, -1, -1):
                    cur = int(backpointers[step][cur])
                    chosen_idx.append(cur)
                chosen_idx.reverse()
                best_buckets = tuple(int(uniq_u[idx]) for idx in chosen_idx)

            dp_prev = dp_curr

        if best_k == 1:
            best_buckets = (int(uniq_u[-1]),)

        return cls.evaluate_buckets(arr, best_buckets, bucket_cost_weight=bucket_cost_weight)


@dataclasses.dataclass(frozen=True, slots=True)
class Conv1dSpec:
    """1D convolution layer descriptor for receptive-field calculation."""

    kernel_size: int
    dilation: int = 1
    stride: int = 1


@dataclasses.dataclass(frozen=True, slots=True)
class ConvTranspose1dSpec:
    """1D transposed convolution (upsampling) layer descriptor."""

    kernel_size: int
    stride: int
    dilation: int = 1


@dataclasses.dataclass(frozen=True, slots=True)
class MRFBlockSpec:
    """Parallel multi-receptive-field residual block descriptor."""

    branches: tuple[tuple[Conv1dSpec, ...], ...]


VocoderLayerSpec = Union[Conv1dSpec, ConvTranspose1dSpec, MRFBlockSpec]


@dataclasses.dataclass(frozen=True, slots=True)
class VocoderWindowPlan:
    """Validated sliding-window specification for masked vocoder streaming.

    Attributes:
        frames: Total window width (`core + 2 * halo`).
        core: Valid central frames kept per window call.
        halo: One-sided context frames on each side (`halo >= receptive_field_frames`).
        receptive_field_frames: Minimum safe one-sided halo from layer geometry.
        safety_margin_frames: Extra margin `halo - receptive_field_frames`.
        halo_overhead_ratio: Compute overhead fraction `(2 * halo) / core`.
    """

    frames: int
    core: int
    halo: int
    receptive_field_frames: int
    safety_margin_frames: int
    halo_overhead_ratio: float


class VocoderWindowPlanner:
    """Exact multi-layer dilated-conv receptive field and window planner."""

    @staticmethod
    def compute_receptive_field_frames(layers: Sequence[VocoderLayerSpec]) -> int:
        """Compute exact one-sided input receptive field across conv/upsample layers.

        Traverses `layers` from output back to input, tracking the one-sided
        support radius in units of the current layer's coordinate frame.

        Args:
            layers: Ordered sequence of `Conv1dSpec`, `ConvTranspose1dSpec`, and
                `MRFBlockSpec` from vocoder input to waveform output.

        Returns:
            Minimum integer one-sided `receptive_field_frames` (`>= 0`).

        Raises:
            ValueError: If any kernel size, dilation, or stride is `< 1`.
        """
        radius = 0.0
        # Walk output -> input so each upsampling stride scales down downstream reach.
        for layer in reversed(layers):
            if isinstance(layer, Conv1dSpec):
                if layer.kernel_size < 1 or layer.dilation < 1 or layer.stride < 1:
                    raise ValueError(f"Invalid Conv1dSpec: {layer}")
                half_span = 0.5 * float(layer.kernel_size - 1) * float(layer.dilation)
                radius = radius * float(layer.stride) + half_span
            elif isinstance(layer, ConvTranspose1dSpec):
                if layer.kernel_size < 1 or layer.dilation < 1 or layer.stride < 1:
                    raise ValueError(f"Invalid ConvTranspose1dSpec: {layer}")
                half_span = 0.5 * float(layer.kernel_size - 1) * float(layer.dilation)
                radius = (radius + half_span) / float(layer.stride)
            elif isinstance(layer, MRFBlockSpec):
                if not layer.branches:
                    raise ValueError("MRFBlockSpec must contain at least one branch")
                max_branch_span = 0.0
                for branch in layer.branches:
                    branch_span = 0.0
                    for conv in branch:
                        if conv.kernel_size < 1 or conv.dilation < 1 or conv.stride != 1:
                            raise ValueError(f"Invalid residual Conv1dSpec in MRFBlock: {conv}")
                        branch_span += 0.5 * float(conv.kernel_size - 1) * float(conv.dilation)
                    if branch_span > max_branch_span:
                        max_branch_span = branch_span
                radius += max_branch_span
            else:
                raise TypeError(f"Unsupported layer spec: {type(layer).__name__}")

        return int(math.ceil(radius))

    @staticmethod
    def plan_window(
        *,
        core_frames: int,
        receptive_field_frames: int,
        halo_frames: int | Literal["auto"] = "auto",
        safety_margin_frames: int = 0,
    ) -> VocoderWindowPlan:
        """Plan a vocoder sliding window and strictly enforce `halo >= receptive_field`.

        Args:
            core_frames: Central valid frames emitted per vocoder call (`>= 1`).
            receptive_field_frames: Exact one-sided receptive field in frames (`>= 0`).
            halo_frames: `'auto'` (`receptive_field_frames + safety_margin_frames`)
                or an explicit integer `>= receptive_field_frames`.
            safety_margin_frames: Additional safety frames added when `halo_frames == 'auto'`.

        Returns:
            Validated `VocoderWindowPlan`.

        Raises:
            ValueError: If `core_frames < 1`, `receptive_field_frames < 0`,
                `safety_margin_frames < 0`, or explicit `halo_frames < receptive_field_frames`.
        """
        if core_frames < 1:
            raise ValueError(f"core_frames must be >= 1, got {core_frames}")
        if receptive_field_frames < 0:
            raise ValueError(f"receptive_field_frames must be >= 0, got {receptive_field_frames}")
        if safety_margin_frames < 0:
            raise ValueError(f"safety_margin_frames must be >= 0, got {safety_margin_frames}")

        if halo_frames == "auto":
            resolved_halo = receptive_field_frames + safety_margin_frames
        elif isinstance(halo_frames, int) and not isinstance(halo_frames, bool):
            resolved_halo = halo_frames
        else:
            raise ValueError(f"halo_frames must be 'auto' or an integer, got {halo_frames!r}")

        if resolved_halo < receptive_field_frames:
            raise ValueError(
                f"halo ({resolved_halo}) must be >= receptive_field_frames ({receptive_field_frames}) "
                "to preserve window seam equivalence"
            )

        total_frames = core_frames + 2 * resolved_halo
        return VocoderWindowPlan(
            frames=total_frames,
            core=core_frames,
            halo=resolved_halo,
            receptive_field_frames=receptive_field_frames,
            safety_margin_frames=resolved_halo - receptive_field_frames,
            halo_overhead_ratio=(2.0 * float(resolved_halo)) / float(core_frames),
        )


@dataclasses.dataclass(frozen=True, slots=True)
class MemoryEstimate:
    """Memory footprint estimate for one stage or window configuration.

    Attributes:
        precision: Weight precision label (`fp32`, `fp16`, `w8`, `w4`, `mixed`).
        weight_bytes: Estimated resident model weight bytes.
        kv_cache_bytes: Static KV-state buffer bytes (`0` for stateless stages).
        peak_activation_bytes: Peak intermediate activation buffer bytes.
        total_bytes: Sum of `weight_bytes + kv_cache_bytes + peak_activation_bytes`.
    """

    precision: str
    weight_bytes: int
    kv_cache_bytes: int
    peak_activation_bytes: int
    total_bytes: int

    @property
    def total_mb(self) -> float:
        """Return `total_bytes` in mebibytes (MiB)."""
        return float(self.total_bytes) / (1024.0 * 1024.0)


class MemoryEstimator:
    """Estimates static KV cache, weight bytes, and peak window activations."""

    @staticmethod
    def estimate_weight_bytes(
        num_params: int,
        precision: PrecisionName,
        *,
        fp32_fraction: float = 0.1,
        mixed_base_precision: Literal["fp16", "w8", "w4"] = "fp16",
    ) -> int:
        """Estimate resident weight size in bytes for a parameter count and precision.

        Args:
            num_params: Total scalar parameter count (`>= 0`).
            precision: Target weight precision (`fp32`, `fp16`, `w8`, `w4`, `mixed`).
            fp32_fraction: Fraction of parameters kept in `fp32` when `precision == 'mixed'`.
            mixed_base_precision: Precision of the remaining parameters under `'mixed'`.

        Returns:
            Estimated integer byte count.

        Raises:
            ValueError: On negative `num_params`, invalid `precision`, or out-of-range fraction.
        """
        if num_params < 0:
            raise ValueError(f"num_params must be >= 0, got {num_params}")
        if precision == "mixed":
            if not (0.0 <= fp32_fraction <= 1.0):
                raise ValueError(f"fp32_fraction must be in [0, 1], got {fp32_fraction}")
            base_bpp = WEIGHT_BYTES_PER_PARAM[mixed_base_precision]
            avg_bpp = fp32_fraction * 4.0 + (1.0 - fp32_fraction) * base_bpp
            return int(math.ceil(num_params * avg_bpp))
        if precision not in WEIGHT_BYTES_PER_PARAM:
            raise ValueError(f"Unsupported precision {precision!r}")
        return int(math.ceil(num_params * WEIGHT_BYTES_PER_PARAM[precision]))

    @staticmethod
    def estimate_kv_cache_bytes(
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        kv_capacity: int,
        batch_size: int = 1,
        dtype: Literal["fp16", "fp32"] = "fp16",
    ) -> int:
        """Estimate static stateful KV cache size in bytes.

        Args:
            num_layers: Number of transformer decoder layers.
            num_kv_heads: Number of key/value attention heads per layer.
            head_dim: Feature dimension per head.
            kv_capacity: Static maximum sequence length allocated in KV state.
            batch_size: Batch size (typically `1`).
            dtype: KV buffer element precision (`fp16` or `fp32`).

        Returns:
            Total bytes across both K and V buffers for all layers.

        Raises:
            ValueError: If any dimension is `< 1` or `dtype` is unsupported.
        """
        if min(num_layers, num_kv_heads, head_dim, kv_capacity, batch_size) < 1:
            raise ValueError("All KV cache dimensions must be >= 1")
        if dtype not in ACTIVATION_BYTES_PER_ELEM:
            raise ValueError(f"Unsupported KV cache dtype {dtype!r}")
        elem_bytes = ACTIVATION_BYTES_PER_ELEM[dtype]
        # Factor of 2 accounts for separate Key and Value state tensors per layer.
        return 2 * num_layers * num_kv_heads * head_dim * kv_capacity * batch_size * elem_bytes

    @staticmethod
    def estimate_peak_window_activation_bytes(
        *,
        window_frames: int,
        initial_channels: int,
        upsample_rates: Sequence[int] = (),
        batch_size: int = 1,
        activation_dtype: Literal["fp16", "fp32"] = "fp16",
        channel_divisor_per_stage: int = 2,
        live_tensors_at_peak: int = 4,
    ) -> int:
        """Estimate peak activation bytes for a fixed-window convolutional/upsample stage.

        Args:
            window_frames: Total input window width (`core + 2 * halo`).
            initial_channels: Channel width entering the first stage.
            upsample_rates: Strides of sequential upsampling blocks (empty for flat stage).
            batch_size: Batch size (typically `1`).
            activation_dtype: Activation element type (`fp16` or `fp32`).
            channel_divisor_per_stage: Channel reduction factor at each upsample block.
            live_tensors_at_peak: Co-resident feature maps (e.g., skip + residual + output).

        Returns:
            Peak estimated activation footprint in bytes.

        Raises:
            ValueError: If dimensions are invalid or `activation_dtype` is unsupported.
        """
        if min(window_frames, initial_channels, batch_size, channel_divisor_per_stage, live_tensors_at_peak) < 1:
            raise ValueError("All activation sizing parameters must be >= 1")
        if activation_dtype not in ACTIVATION_BYTES_PER_ELEM:
            raise ValueError(f"Unsupported activation_dtype {activation_dtype!r}")

        elem_bytes = ACTIVATION_BYTES_PER_ELEM[activation_dtype]
        cur_frames = float(window_frames)
        cur_channels = float(initial_channels)
        peak_elems = cur_channels * cur_frames

        # Track `[B, C_s, T_s]` across each upsampling stage to locate the widest buffer.
        for rate in upsample_rates:
            if rate < 1:
                raise ValueError(f"upsample_rates must be >= 1, got {rate}")
            cur_frames *= float(rate)
            cur_channels = max(1.0, cur_channels / float(channel_divisor_per_stage))
            stage_elems = cur_channels * cur_frames
            if stage_elems > peak_elems:
                peak_elems = stage_elems

        return int(math.ceil(float(batch_size) * peak_elems * float(live_tensors_at_peak) * float(elem_bytes)))

    @classmethod
    def estimate_stage_memory(
        cls,
        *,
        num_params: int,
        precision: PrecisionName,
        window_frames: int,
        initial_channels: int,
        upsample_rates: Sequence[int] = (),
        kv_layers: int = 0,
        kv_heads: int = 0,
        kv_head_dim: int = 0,
        kv_capacity: int = 0,
        kv_dtype: Literal["fp16", "fp32"] = "fp16",
        activation_dtype: Literal["fp16", "fp32"] = "fp16",
        fp32_fraction: float = 0.1,
    ) -> MemoryEstimate:
        """Compute combined weight + KV cache + peak activation memory across precisions.

        Args:
            num_params: Stage parameter count.
            precision: Stage weight precision (`fp32`, `fp16`, `w8`, `w4`, `mixed`).
            window_frames: Active window or bucket length in frames/tokens.
            initial_channels: Feature width at stage input.
            upsample_rates: Optional upsample factors across vocoder stages.
            kv_layers: Transformer layers if stateful KV is present (`0` otherwise).
            kv_heads: KV heads per layer.
            kv_head_dim: Head dimension.
            kv_capacity: Static KV cache length.
            kv_dtype: KV element precision.
            activation_dtype: Activation element precision.
            fp32_fraction: Fraction kept in `fp32` when `precision == 'mixed'`.

        Returns:
            `MemoryEstimate` breakdown in bytes.
        """
        w_bytes = cls.estimate_weight_bytes(num_params, precision, fp32_fraction=fp32_fraction)
        kv_bytes = (
            cls.estimate_kv_cache_bytes(
                num_layers=kv_layers,
                num_kv_heads=kv_heads,
                head_dim=kv_head_dim,
                kv_capacity=kv_capacity,
                dtype=kv_dtype,
            )
            if kv_layers > 0
            else 0
        )
        act_bytes = cls.estimate_peak_window_activation_bytes(
            window_frames=window_frames,
            initial_channels=initial_channels,
            upsample_rates=upsample_rates,
            activation_dtype=activation_dtype,
        )
        return MemoryEstimate(
            precision=precision,
            weight_bytes=w_bytes,
            kv_cache_bytes=kv_bytes,
            peak_activation_bytes=act_bytes,
            total_bytes=w_bytes + kv_bytes + act_bytes,
        )

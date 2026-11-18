"""Plugin protocols, descriptors, and registry for the immutable gsv_apple.core base.

`gsv_apple.core` defines only abstract interfaces and data contracts. Concrete
model families, Apple backends, and language frontends live in separate plugins
and register themselves with `PluginRegistry` without `core` importing them.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable


@dataclasses.dataclass(frozen=True, slots=True)
class BackendCapabilities:
    """Capabilities advertised by an `AppleBackendPlugin` implementation.

    Attributes:
        stateful_kv: Supports in-place mutable KV cache state across steps.
        multifunction: Supports multiple named entrypoints inside one artifact.
        output_backings: Supports caller-owned output buffer reuse.
        zero_copy_outputs: Supports backend-native zero-copy output views.
        supported_formats: Artifact formats produced by this backend.
        min_ios_version: Minimum iOS deployment version string (e.g., `"18.0"`).
    """

    stateful_kv: bool
    multifunction: bool
    output_backings: bool
    zero_copy_outputs: bool
    supported_formats: tuple[str, ...]
    min_ios_version: str


@dataclasses.dataclass(frozen=True, slots=True)
class FamilyInspectionResult:
    """Metadata sniffed from source checkpoints without modifying them.

    Attributes:
        family_id: Architecture family identifier (e.g., `"gsv-vits"`).
        variant: Verified architecture variant (e.g., `"v2ProPlus"`).
        sample_rate: Output waveform sample rate in Hz read from checkpoint config.
        hop_samples: Waveform samples generated per vocoder input frame.
        receptive_field_frames: One-sided vocoder receptive field in input frames.
        source_sha256: Mapping from source checkpoint role to SHA-256 hex digest.
        model_config: Additional checkpoint-derived dimensions (never hardcoded).
    """

    family_id: str
    variant: str
    sample_rate: int
    hop_samples: int
    receptive_field_frames: int
    source_sha256: Mapping[str, str]
    model_config: Mapping[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True, slots=True)
class StageExportSpec:
    """Descriptor emitted by a family plugin for one convertible model stage.

    Attributes:
        stage_name: Logical stage identifier (`semantic`, `acoustic`, `encoder`, `cfm`, `vocoder`).
        wrapper_path: Path inside an external temp workspace to the exported graph/script.
        input_specs: Mapping of function name -> symbolic or concrete static input shapes/dtypes.
        compute_units: Backend-neutral compute preference for this stage.
        precision: Resolved weight precision for this stage.
        metadata: Extra stage metadata (e.g., KV capacity, quantization recipe).
    """

    stage_name: str
    wrapper_path: Path
    input_specs: Mapping[str, Any]
    compute_units: str
    precision: str
    metadata: Mapping[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True, slots=True)
class FrontendSegment:
    """Single synthesized text segment produced by a `LanguageFrontendPlugin`.

    Attributes:
        text: Normalized text slice for this segment.
        phone_ids: Sequence of integer phoneme IDs matching `symbol_set`.
        language: ISO language tag (e.g., `"ja"`).
    """

    text: str
    phone_ids: tuple[int, ...]
    language: str


# `@runtime_checkable` allows `isinstance(obj, Protocol)` verification against
# plugin objects at registration time without requiring inheritance.
@runtime_checkable
class LanguageFrontendPlugin(Protocol):
    """Contract for language text-to-phoneme frontends (Axis 3)."""

    @property
    def frontend_id(self) -> str:
        """Stable plugin identifier (e.g., `'ja-openjtalk'`)."""
        ...

    @property
    def symbol_set(self) -> str:
        """Phoneme-ID vocabulary version produced by this frontend."""
        ...

    def text_to_segments(
        self,
        text: str,
        language: str | None = None,
    ) -> Sequence[FrontendSegment]:
        """Convert input text into phoneme-ID segments.

        Args:
            text: Input text string.
            language: Optional language override tag.

        Returns:
            Ordered sequence of `FrontendSegment` instances.
        """
        ...

    def verify_assets(self, assets_dir: Path | None = None) -> bool:
        """Verify local dictionary/framework assets and their SHA-256 digests.

        Args:
            assets_dir: Optional directory containing external frontend assets.

        Returns:
            True when all required assets exist and pass integrity checks.
        """
        ...


@runtime_checkable
class ModelFamilyPlugin(Protocol):
    """Contract for model architecture family plugins (Axis 1)."""

    @property
    def family_id(self) -> str:
        """Architecture family identifier (e.g., `'gsv-vits'`, `'gsv-cfm'`)."""
        ...

    @property
    def supported_variants(self) -> tuple[str, ...]:
        """Verified checkpoint variants supported by this plugin."""
        ...

    @property
    def config_version(self) -> int:
        """Pipeline sub-schema version expected by this family."""
        ...

    @property
    def upstream_commit(self) -> str:
        """Pinned upstream commit SHA used when running in a temp copy."""
        ...

    def inspect_checkpoints(
        self,
        checkpoint_paths: Mapping[str, Path],
    ) -> FamilyInspectionResult:
        """Inspect source checkpoints read-only and extract model dimensions.

        Args:
            checkpoint_paths: Role -> checkpoint path mapping (e.g., `gpt`, `sovits`).

        Returns:
            `FamilyInspectionResult` with dimensions, digests, and receptive field.
        """
        ...

    def compute_receptive_field_frames(
        self,
        model_config: Mapping[str, Any],
    ) -> int:
        """Compute exact one-sided vocoder receptive field in input frames.

        Args:
            model_config: Vocoder kernel sizes, dilations, and upsample rates.

        Returns:
            Minimum safe one-sided halo frame count.
        """
        ...

    def compute_bucket_key(self, segment_stats: Mapping[str, int]) -> int:
        """Compute the family-defined bucket capacity key from segment lengths.

        Args:
            segment_stats: Length metrics such as `codes`, `phones`, or `mel_frames`.

        Returns:
            Integer length used to select the smallest covering static bucket.
        """
        ...

    def build_export_wrappers(
        self,
        checkpoint_paths: Mapping[str, Path],
        work_dir: Path,
        policy: Mapping[str, Any],
    ) -> Sequence[StageExportSpec]:
        """Prepare control-flow-free static-shape wrappers inside `work_dir`.

        Args:
            checkpoint_paths: Read-only paths to source checkpoints.
            work_dir: External temporary directory outside the git worktree.
            policy: Resolved export policy dictionary.

        Returns:
            Sequence of `StageExportSpec` descriptors for backend compilation.
        """
        ...

    def extract_voice_prompt(
        self,
        checkpoint_paths: Mapping[str, Path],
        ref_audio_path: Path,
        ref_text: str,
        frontend: LanguageFrontendPlugin,
        output_bin_path: Path,
    ) -> Mapping[str, Any]:
        """Precompute a little-endian `.bin` voice prompt outside the repository.

        Args:
            checkpoint_paths: Read-only paths to source checkpoints.
            ref_audio_path: Reference audio clip path.
            ref_text: Transcript for the reference clip.
            frontend: Frontend plugin producing phoneme IDs.
            output_bin_path: Destination `.bin` path outside the git worktree.

        Returns:
            Manifest-ready voice prompt descriptor (`path`, `sha256`, `bytes`, `tensors`).
        """
        ...

    def make_tiny_model(
        self,
        seed: int,
        output_dir: Path,
        variant: str | None = None,
    ) -> Mapping[str, Path]:
        """Generate shape-faithful, width-shrunk synthetic checkpoints in `output_dir`.

        Args:
            seed: Deterministic PRNG seed.
            output_dir: Temporary directory outside the git worktree.
            variant: Optional family variant override.

        Returns:
            Mapping from checkpoint role to generated synthetic file path.
        """
        ...


@runtime_checkable
class AppleBackendPlugin(Protocol):
    """Contract for Apple compilation and prediction backends (Axis 2)."""

    @property
    def backend_id(self) -> str:
        """Backend identifier (e.g., `'coreml'`, `'coreai'`)."""
        ...

    @property
    def capabilities(self) -> BackendCapabilities:
        """Static capability flags supported by this backend."""
        ...

    def capture_and_compile(
        self,
        stage_spec: StageExportSpec,
        work_dir: Path,
        output_dir: Path,
    ) -> Mapping[str, Any]:
        """Capture and compile a model stage into a backend artifact.

        Args:
            stage_spec: Stage export descriptor from the family plugin.
            work_dir: External temporary scratch directory.
            output_dir: External bundle output directory.

        Returns:
            Manifest-compatible artifact metadata (`path`, `format`, `sha256`, `bytes`, ...).
        """
        ...

    def run_prediction(
        self,
        artifact_path: Path,
        function_name: str,
        inputs: Mapping[str, Any],
        compute_units: str,
    ) -> Mapping[str, Any]:
        """Execute a compiled artifact inside an isolated `apple_runtime` process.

        Args:
            artifact_path: Compiled model bundle path outside the git worktree.
            function_name: Entrypoint function name (or default function).
            inputs: Mapping from input tensor name to NumPy array.
            compute_units: Backend-neutral compute preference string.

        Returns:
            Mapping from output tensor name to NumPy array.
        """
        ...

    def verify_compiled_artifact(self, artifact_path: Path) -> Mapping[str, Any]:
        """Run backend-specific static checks on a compiled artifact.

        Args:
            artifact_path: Compiled model bundle path outside the git worktree.

        Returns:
            Structured verification summary (e.g., negative-axis count).
        """
        ...


class PluginRegistry:
    """In-memory registry for family, backend, and frontend plugins.

    Plugins register themselves explicitly; `gsv_apple.core` never imports plugin
    packages directly.
    """

    def __init__(self) -> None:
        """Initialize empty registries for each pluggable axis."""
        self._families: dict[str, ModelFamilyPlugin] = {}
        self._backends: dict[str, AppleBackendPlugin] = {}
        self._frontends: dict[str, LanguageFrontendPlugin] = {}

    def register_family(self, plugin: ModelFamilyPlugin) -> None:
        """Register a `ModelFamilyPlugin` instance.

        Args:
            plugin: Object satisfying `ModelFamilyPlugin`.

        Raises:
            TypeError: If `plugin` does not satisfy `ModelFamilyPlugin`.
            ValueError: If `plugin.family_id` is already registered.
        """
        if not isinstance(plugin, ModelFamilyPlugin):
            raise TypeError(f"{plugin!r} does not implement ModelFamilyPlugin")
        if plugin.family_id in self._families:
            raise ValueError(f"Duplicate family plugin id: {plugin.family_id!r}")
        self._families[plugin.family_id] = plugin

    def register_backend(self, plugin: AppleBackendPlugin) -> None:
        """Register an `AppleBackendPlugin` instance.

        Args:
            plugin: Object satisfying `AppleBackendPlugin`.

        Raises:
            TypeError: If `plugin` does not satisfy `AppleBackendPlugin`.
            ValueError: If `plugin.backend_id` is already registered.
        """
        if not isinstance(plugin, AppleBackendPlugin):
            raise TypeError(f"{plugin!r} does not implement AppleBackendPlugin")
        if plugin.backend_id in self._backends:
            raise ValueError(f"Duplicate backend plugin id: {plugin.backend_id!r}")
        self._backends[plugin.backend_id] = plugin

    def register_frontend(self, plugin: LanguageFrontendPlugin) -> None:
        """Register a `LanguageFrontendPlugin` instance.

        Args:
            plugin: Object satisfying `LanguageFrontendPlugin`.

        Raises:
            TypeError: If `plugin` does not satisfy `LanguageFrontendPlugin`.
            ValueError: If `plugin.frontend_id` is already registered.
        """
        if not isinstance(plugin, LanguageFrontendPlugin):
            raise TypeError(f"{plugin!r} does not implement LanguageFrontendPlugin")
        if plugin.frontend_id in self._frontends:
            raise ValueError(f"Duplicate frontend plugin id: {plugin.frontend_id!r}")
        self._frontends[plugin.frontend_id] = plugin

    def get_family(self, family_id: str) -> ModelFamilyPlugin:
        """Look up a registered `ModelFamilyPlugin` by id.

        Raises:
            KeyError: If no matching family plugin is registered.
        """
        if family_id not in self._families:
            raise KeyError(f"Unknown model family plugin: {family_id!r}")
        return self._families[family_id]

    def get_backend(self, backend_id: str) -> AppleBackendPlugin:
        """Look up a registered `AppleBackendPlugin` by id.

        Raises:
            KeyError: If no matching backend plugin is registered.
        """
        if backend_id not in self._backends:
            raise KeyError(f"Unknown Apple backend plugin: {backend_id!r}")
        return self._backends[backend_id]

    def get_frontend(self, frontend_id: str) -> LanguageFrontendPlugin:
        """Look up a registered `LanguageFrontendPlugin` by id.

        Raises:
            KeyError: If no matching frontend plugin is registered.
        """
        if frontend_id not in self._frontends:
            raise KeyError(f"Unknown language frontend plugin: {frontend_id!r}")
        return self._frontends[frontend_id]

    def list_families(self) -> tuple[str, ...]:
        """Return registered family IDs in sorted order."""
        return tuple(sorted(self._families))

    def list_backends(self) -> tuple[str, ...]:
        """Return registered backend IDs in sorted order."""
        return tuple(sorted(self._backends))

    def list_frontends(self) -> tuple[str, ...]:
        """Return registered frontend IDs in sorted order."""
        return tuple(sorted(self._frontends))

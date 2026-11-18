"""Immutable Python base (`gsv_apple.core`).

Must never import `torch`, `coremltools`, `coreai_torch`, or `gsv_apple.plugins.*`.
"""

from gsv_apple.core.contract import (
    ContractValidationError,
    OutputPathFirewallError,
    ensure_output_outside_git_worktree,
    load_and_validate_policy,
    validate_against_schema,
    validate_manifest,
    validate_manifest_file,
    validate_manifest_semantics,
    validate_policy,
)
from gsv_apple.core.interfaces import (
    AppleBackendPlugin,
    BackendCapabilities,
    FamilyInspectionResult,
    FrontendSegment,
    LanguageFrontendPlugin,
    ModelFamilyPlugin,
    PluginRegistry,
    StageExportSpec,
)
from gsv_apple.core.metrics import (
    NonFiniteError,
    NumericReport,
    NumericRuler,
    NumericThresholds,
    QualityGate,
)
from gsv_apple.core.planners import (
    BucketPlan,
    BucketPlanner,
    Conv1dSpec,
    ConvTranspose1dSpec,
    MemoryEstimate,
    MemoryEstimator,
    MRFBlockSpec,
    VocoderWindowPlan,
    VocoderWindowPlanner,
)
from gsv_apple.core.process_runner import (
    StageExecutionError,
    StageResult,
    StageRole,
    StageTimeoutError,
    SubprocessStageRunner,
)

__all__ = [
    "AppleBackendPlugin",
    "BackendCapabilities",
    "BucketPlan",
    "BucketPlanner",
    "ContractValidationError",
    "Conv1dSpec",
    "ConvTranspose1dSpec",
    "FamilyInspectionResult",
    "FrontendSegment",
    "LanguageFrontendPlugin",
    "MRFBlockSpec",
    "MemoryEstimate",
    "MemoryEstimator",
    "ModelFamilyPlugin",
    "NonFiniteError",
    "NumericReport",
    "NumericRuler",
    "NumericThresholds",
    "OutputPathFirewallError",
    "PluginRegistry",
    "QualityGate",
    "StageExecutionError",
    "StageExportSpec",
    "StageResult",
    "StageRole",
    "StageTimeoutError",
    "SubprocessStageRunner",
    "VocoderWindowPlan",
    "VocoderWindowPlanner",
    "ensure_output_outside_git_worktree",
    "load_and_validate_policy",
    "validate_against_schema",
    "validate_manifest",
    "validate_manifest_file",
    "validate_manifest_semantics",
    "validate_policy",
]

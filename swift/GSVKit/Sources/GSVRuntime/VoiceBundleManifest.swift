import Foundation

/// Compute unit preference declared per artifact in `bundle_manifest.json`.
///
/// Maps neutrally across Apple backends (e.g., `MLComputeUnits` on Core ML or
/// `--preferred-compute` on Core AI) without importing backend frameworks.
public enum ComputeUnitPreference: String, Codable, Sendable, Equatable, Hashable, CaseIterable {
    case cpuOnly = "cpu_only"
    case cpuAndGPU = "cpu_and_gpu"
    case cpuAndNeuralEngine = "cpu_and_neural_engine"
    case all = "all"

    /// Convenience alias for ``cpuAndNeuralEngine``.
    public static let neuralEngine: ComputeUnitPreference = .cpuAndNeuralEngine
}

/// Supported model architecture family identifiers.
public enum ModelFamilyID: String, Codable, Sendable, Equatable, Hashable {
    case gsvVITS = "gsv-vits"
    case gsvCFM = "gsv-cfm"
}

/// Supported Apple inference backend identifiers.
public enum BackendID: String, Codable, Sendable, Equatable, Hashable {
    case coreml
    case coreai
}

/// Compiled or portable model artifact container formats.
public enum ArtifactFormat: String, Codable, Sendable, Equatable, Hashable {
    case mlmodelc
    case mlpackage
    case aimodel
    case aimodelc
}

/// Weight precision policy per artifact.
public enum WeightPrecision: String, Codable, Sendable, Equatable, Hashable {
    case fp32
    case fp16
    case w8
    case w4
    case mixed
}

/// Element data types supported in `VoicePrompt` binary tensors and runtime handles.
public enum TensorDType: String, Codable, Sendable, Equatable, Hashable {
    case int32
    case int64
    case float16
    case float32

    /// Number of bytes occupied by one scalar element of this dtype.
    @inlinable
    public var byteSize: Int {
        switch self {
        case .int32, .float32:
            return 4
        case .int64:
            return 8
        case .float16:
            return 2
        }
    }
}

/// Element data type for stateful KV caches.
public enum StateDType: String, Codable, Sendable, Equatable, Hashable {
    case fp16
    case fp32
}

/// Capability flags declared in `backend.required_capabilities`.
public enum BackendCapabilityFlag: String, Codable, Sendable, Equatable, Hashable {
    case statefulKV = "stateful_kv"
    case multifunction = "multifunction"
    case outputBackings = "output_backings"
    case zeroCopyOutputs = "zero_copy_outputs"
}

/// Reclamation actions executed at safe checkpoints after memory pressure events.
public enum PressureAction: String, Codable, Sendable, Equatable, Hashable {
    case evictIdleBuckets = "evict_idle_buckets"
    case shrinkScratch = "shrink_scratch"
    case releaseKVState = "release_kv_state"
    case cancelPrewarm = "cancel_prewarm"
    case releaseAllModels = "release_all_models"
}

/// Complete decoded `bundle_manifest.json` contract (`schemas/voicebundle-1.schema.json`).
public struct VoiceBundleManifest: Sendable, Equatable {
    public let schema: String
    public let requiresRuntime: String
    public let bundleID: String
    public let displayName: String?
    public let family: FamilySpec
    public let audio: AudioSpec
    public let frontend: FrontendSpec
    public let backend: BackendSpec
    public let artifacts: [String: ArtifactSpec]
    public let pipeline: PipelineConfig
    public let voices: VoicesSpec
    public let memoryPolicy: MemoryPolicySpec
    public let resolvedPolicy: ResolvedPolicySpec
    public let qualityGate: QualityGateSpec
    public let provenance: ProvenanceSpec

    /// Model family descriptor (`id`, `variant`, `config_version`).
    public struct FamilySpec: Codable, Sendable, Equatable {
        public let id: ModelFamilyID
        public let variant: String
        public let configVersion: Int

        enum CodingKeys: String, CodingKey {
            case id
            case variant
            case configVersion = "config_version"
        }
    }

    /// Output audio format parameters read dynamically by ``GSVAudio``.
    public struct AudioSpec: Codable, Sendable, Equatable {
        public let sampleRate: Int
        public let channels: Int
        public let sampleFormat: String

        enum CodingKeys: String, CodingKey {
            case sampleRate = "sample_rate"
            case channels
            case sampleFormat = "sample_format"
        }
    }

    /// Relative file reference with byte count and SHA-256 digest.
    public struct FileReference: Codable, Sendable, Equatable {
        public let path: String
        public let sha256: String
        public let bytes: Int
    }

    /// Language frontend contract specifying phoneme symbol set and optional assets.
    public struct FrontendSpec: Codable, Sendable, Equatable {
        public let id: String
        public let symbolSet: String
        public let assets: [FileReference]?
        public let artifacts: [String]?

        enum CodingKeys: String, CodingKey {
            case id
            case symbolSet = "symbol_set"
            case assets
            case artifacts
        }
    }

    /// Minimum OS deployment requirements per Apple platform.
    public struct MinOSSpec: Codable, Sendable, Equatable {
        public let iOS: String?
        public let macOS: String?
    }

    /// Target inference backend descriptor and required runtime capabilities.
    public struct BackendSpec: Codable, Sendable, Equatable {
        public let id: BackendID
        public let minOS: MinOSSpec
        public let requiredCapabilities: [BackendCapabilityFlag]?

        enum CodingKeys: String, CodingKey {
            case id
            case minOS = "min_os"
            case requiredCapabilities = "required_capabilities"
        }
    }

    /// Weight quantization metadata when an artifact uses `w4`, `w8`, or `mixed`.
    public struct QuantizationSpec: Codable, Sendable, Equatable {
        public let method: String?
        public let nbits: Int?
        public let granularity: String?
        public let blockSize: Int?
        public let fp32Ops: [String]?

        enum CodingKeys: String, CodingKey {
            case method
            case nbits
            case granularity
            case blockSize = "block_size"
            case fp32Ops = "fp32_ops"
        }
    }

    /// Stateful KV cache metadata declared by an artifact.
    public struct ArtifactStateSpec: Codable, Sendable, Equatable {
        public let kvCapacity: Int
        public let dtype: StateDType
        public let bytes: Int

        enum CodingKeys: String, CodingKey {
            case kvCapacity = "kv_capacity"
            case dtype
            case bytes
        }
    }

    /// Pre-specialization metadata for `.aimodelc` artifacts.
    public struct SpecializationSpec: Codable, Sendable, Equatable {
        public let architecture: String?
        public let preferredCompute: String?

        enum CodingKeys: String, CodingKey {
            case architecture
            case preferredCompute = "preferred_compute"
        }
    }

    /// Compiled or portable model artifact descriptor.
    public struct ArtifactSpec: Codable, Sendable, Equatable {
        public let path: String
        public let format: ArtifactFormat
        public let sha256: String
        public let bytes: Int
        public let precision: WeightPrecision
        public let quantization: QuantizationSpec?
        public let computeUnits: ComputeUnitPreference
        public let functions: [String]?
        public let state: ArtifactStateSpec?
        public let specialization: SpecializationSpec?

        enum CodingKeys: String, CodingKey {
            case path
            case format
            case sha256
            case bytes
            case precision
            case quantization
            case computeUnits = "compute_units"
            case functions
            case state
            case specialization
        }
    }

    /// Family-discriminated pipeline configuration.
    public enum PipelineConfig: Sendable, Equatable {
        case vits(VITSPipelineConfig)
        case cfm(CFMPipelineConfig)

        /// Semantic GPT stage shared by all currently supported families.
        public var semantic: SemanticStageConfig {
            switch self {
            case .vits(let cfg): return cfg.semantic
            case .cfm(let cfg): return cfg.semantic
            }
        }

        /// Windowed vocoder stage shared by all currently supported families.
        public var vocoder: VocoderStageConfig {
            switch self {
            case .vits(let cfg): return cfg.vocoder
            case .cfm(let cfg): return cfg.vocoder
            }
        }
    }

    /// Autoregressive semantic GPT stage configuration.
    public struct SemanticStageConfig: Codable, Sendable, Equatable {
        public let artifact: String
        public let prefillBuckets: [Int]
        public let functions: SemanticFunctions
        public let vocabSize: Int?
        public let eosToken: Int
        public let maxNewTokens: Int
        public let samplerDefaults: SamplerDefaults

        /// Physical function templates for prefill and stateful step.
        public struct SemanticFunctions: Codable, Sendable, Equatable {
            public let prefill: String
            public let step: String
        }

        /// Default token sampling parameters shipped with the bundle.
        public struct SamplerDefaults: Codable, Sendable, Equatable {
            public let topK: Int
            public let topP: Double
            public let temperature: Double
            public let repetitionPenalty: Double?

            enum CodingKeys: String, CodingKey {
                case topK = "top_k"
                case topP = "top_p"
                case temperature
                case repetitionPenalty = "repetition_penalty"
            }
        }

        enum CodingKeys: String, CodingKey {
            case artifact
            case prefillBuckets = "prefill_buckets"
            case functions
            case vocabSize = "vocab_size"
            case eosToken = "eos_token"
            case maxNewTokens = "max_new_tokens"
            case samplerDefaults = "sampler_defaults"
        }
    }

    /// Fixed-window masked vocoder configuration.
    public struct VocoderStageConfig: Codable, Sendable, Equatable {
        public let artifact: String
        public let function: String?
        public let input: String?
        public let hopSamples: Int
        public let receptiveFieldFrames: Int
        public let window: WindowSpec

        /// Core and halo frame geometry (`frames == core + 2 * halo`).
        public struct WindowSpec: Codable, Sendable, Equatable {
            public let frames: Int
            public let core: Int
            public let halo: Int
        }

        enum CodingKeys: String, CodingKey {
            case artifact
            case function
            case input
            case hopSamples = "hop_samples"
            case receptiveFieldFrames = "receptive_field_frames"
            case window
        }
    }

    /// Stage configuration for `gsv-vits` (`v1`, `v2`, `v2Pro`, `v2ProPlus`).
    public struct VITSPipelineConfig: Codable, Sendable, Equatable {
        public let semantic: SemanticStageConfig
        public let acoustic: AcousticStageConfig
        public let vocoder: VocoderStageConfig

        /// Bucketed VITS `prior + flow` acoustic stage configuration.
        public struct AcousticStageConfig: Codable, Sendable, Equatable {
            public let artifact: String
            public let buckets: [Int]
            public let functions: AcousticFunctions
            public let bucketKey: String
            public let latentFramesPerCode: Int

            /// Physical function templates for `prior` and `flow`.
            public struct AcousticFunctions: Codable, Sendable, Equatable {
                public let prior: String
                public let flow: String
            }

            enum CodingKeys: String, CodingKey {
                case artifact
                case buckets
                case functions
                case bucketKey = "bucket_key"
                case latentFramesPerCode = "latent_frames_per_code"
            }
        }
    }

    /// Stage configuration for `gsv-cfm` (`v3`, `v4`).
    public struct CFMPipelineConfig: Codable, Sendable, Equatable {
        public let semantic: SemanticStageConfig
        public let encoder: EncoderStageConfig
        public let cfm: CFMStageConfig
        public let vocoder: VocoderStageConfig

        /// Bucketed semantic-to-mel conditioning encoder stage.
        public struct EncoderStageConfig: Codable, Sendable, Equatable {
            public let artifact: String
            public let buckets: [Int]
            public let function: String
            public let bucketKey: String
            public let melFramesPerCode: Double

            enum CodingKeys: String, CodingKey {
                case artifact
                case buckets
                case function
                case bucketKey = "bucket_key"
                case melFramesPerCode = "mel_frames_per_code"
            }
        }

        /// Conditional flow matching ODE stage configuration.
        public struct CFMStageConfig: Codable, Sendable, Equatable {
            public let artifact: String
            public let function: String
            public let solver: String
            public let loop: String
            public let steps: StepsSpec
            public let chunkFrames: Int
            public let overlapFrames: Int
            public let promptFrames: Int
            public let melBins: Int

            /// Runtime step bounds (`min <= default <= max`).
            public struct StepsSpec: Codable, Sendable, Equatable {
                public let `default`: Int
                public let min: Int
                public let max: Int
            }

            enum CodingKeys: String, CodingKey {
                case artifact
                case function
                case solver
                case loop
                case steps
                case chunkFrames = "chunk_frames"
                case overlapFrames = "overlap_frames"
                case promptFrames = "prompt_frames"
                case melBins = "mel_bins"
            }
        }
    }

    /// Precomputed reference voice prompt manifest section.
    public struct VoicesSpec: Codable, Sendable, Equatable {
        public let defaultVoice: String
        public let tensorSchema: [String: String]
        public let prompts: [String: VoicePromptEntry]

        /// One precomputed `.bin` voice prompt packing multiple tensors at byte offsets.
        public struct VoicePromptEntry: Codable, Sendable, Equatable {
            public let path: String
            public let sha256: String
            public let bytes: Int
            public let language: String?
            public let tensors: [String: TensorSliceSpec]

            /// Byte offset and shape of a single tensor inside the `.bin` blob.
            public struct TensorSliceSpec: Codable, Sendable, Equatable {
                public let dtype: TensorDType
                public let shape: [Int]
                public let offset: Int
                public let byteLength: Int

                enum CodingKeys: String, CodingKey {
                    case dtype
                    case shape
                    case offset
                    case byteLength = "byte_length"
                }
            }
        }

        enum CodingKeys: String, CodingKey {
            case defaultVoice = "default_voice"
            case tensorSchema = "tensor_schema"
            case prompts
        }
    }

    /// Runtime memory budget and pressure response defaults.
    public struct MemoryPolicySpec: Codable, Sendable, Equatable {
        public let maxResidentBuckets: Int
        public let prewarm: PrewarmSpec
        public let kvState: KVStateSpec
        public let scratchPoolMaxMB: Int?
        public let pressureResponse: PressureResponseSpec

        /// Background bucket prewarm policy.
        public struct PrewarmSpec: Codable, Sendable, Equatable {
            public let enabled: Bool
            public let strategy: String?
            public let minAvailableMB: Int?

            enum CodingKeys: String, CodingKey {
                case enabled
                case strategy
                case minAvailableMB = "min_available_mb"
            }
        }

        /// Inter-utterance KV cache retention setting.
        public struct KVStateSpec: Codable, Sendable, Equatable {
            public let retainBetweenUtterances: Bool

            enum CodingKeys: String, CodingKey {
                case retainBetweenUtterances = "retain_between_utterances"
            }
        }

        /// Ordered action lists triggered by memory pressure events.
        public struct PressureResponseSpec: Codable, Sendable, Equatable {
            public let warning: [PressureAction]
            public let critical: [PressureAction]
            public let background: [PressureAction]?
        }

        enum CodingKeys: String, CodingKey {
            case maxResidentBuckets = "max_resident_buckets"
            case prewarm
            case kvState = "kv_state"
            case scratchPoolMaxMB = "scratch_pool_max_mb"
            case pressureResponse = "pressure_response"
        }
    }

    /// Resolved export policy audit record cross-checked against pipeline and artifacts.
    public struct ResolvedPolicySpec: Codable, Sendable, Equatable {
        public let policyVersion: Int
        public let profile: String
        public let policySHA256: String
        public let buckets: BucketsAuditSpec
        public let vocoderWindow: VocoderWindowAuditSpec
        public let precision: [String: WeightPrecision]
        public let computeUnits: [String: ComputeUnitPreference]
        public let cfm: CFMAuditSpec?

        /// Resolved bucket strategy and lists.
        public struct BucketsAuditSpec: Codable, Sendable, Equatable {
            public let strategy: String
            public let coverage: String?
            public let semanticPrefill: [Int]?
            public let acoustic: [Int]?
            public let encoder: [Int]?
            public let corpusStats: CorpusStatsSpec?

            /// Length quantile summary without raw corpus text.
            public struct CorpusStatsSpec: Codable, Sendable, Equatable {
                public let lines: Int?
                public let p50: Double?
                public let p95: Double?
                public let p99: Double?
                public let expectedPaddingWaste: Double?

                enum CodingKeys: String, CodingKey {
                    case lines
                    case p50
                    case p95
                    case p99
                    case expectedPaddingWaste = "expected_padding_waste"
                }
            }

            enum CodingKeys: String, CodingKey {
                case strategy
                case coverage
                case semanticPrefill = "semantic_prefill"
                case acoustic
                case encoder
                case corpusStats = "corpus_stats"
            }
        }

        /// Resolved vocoder window parameters.
        public struct VocoderWindowAuditSpec: Codable, Sendable, Equatable {
            public let coreFrames: Int
            public let haloFrames: Int
            public let safetyMarginFrames: Int

            enum CodingKeys: String, CodingKey {
                case coreFrames = "core_frames"
                case haloFrames = "halo_frames"
                case safetyMarginFrames = "safety_margin_frames"
            }
        }

        /// Resolved CFM ODE solver settings.
        public struct CFMAuditSpec: Codable, Sendable, Equatable {
            public let steps: Int?
            public let loop: String?
        }

        enum CodingKeys: String, CodingKey {
            case policyVersion = "policy_version"
            case profile
            case policySHA256 = "policy_sha256"
            case buckets
            case vocoderWindow = "vocoder_window"
            case precision
            case computeUnits = "compute_units"
            case cfm
        }
    }

    /// Dual-ruler quality gate metadata (`numeric` vs `ear_review`).
    public struct QualityGateSpec: Codable, Sendable, Equatable {
        public let numeric: NumericGateSpec
        public let earReview: String
        public let reviewedAt: String?

        /// Automated numerical parity ruler status.
        public struct NumericGateSpec: Codable, Sendable, Equatable {
            public let status: String
            public let metricsFile: String?
            public let summary: [String: Double]?

            enum CodingKeys: String, CodingKey {
                case status
                case metricsFile = "metrics_file"
                case summary
            }
        }

        enum CodingKeys: String, CodingKey {
            case numeric
            case earReview = "ear_review"
            case reviewedAt = "reviewed_at"
        }
    }

    /// Reproducibility provenance containing versions and source digests (never host paths).
    public struct ProvenanceSpec: Codable, Sendable, Equatable {
        public let toolVersion: String
        public let createdAt: String
        public let upstreamCommit: String?
        public let converterVersions: [String: String]?
        public let sourceSHA256: [String: String]

        enum CodingKeys: String, CodingKey {
            case toolVersion = "tool_version"
            case createdAt = "created_at"
            case upstreamCommit = "upstream_commit"
            case converterVersions = "converter_versions"
            case sourceSHA256 = "source_sha256"
        }

        /// Decode `provenance` while strictly enforcing `additionalProperties: false` so host path keys
        /// (e.g. `checkpoint_path`) are rejected at decode time.
        public init(from decoder: any Decoder) throws {
            let rawContainer = try decoder.container(keyedBy: AnyCodingKey.self)
            let allowed: Set<String> = [
                CodingKeys.toolVersion.rawValue,
                CodingKeys.createdAt.rawValue,
                CodingKeys.upstreamCommit.rawValue,
                CodingKeys.converterVersions.rawValue,
                CodingKeys.sourceSHA256.rawValue,
            ]
            for key in rawContainer.allKeys where !allowed.contains(key.stringValue) {
                throw DecodingError.dataCorrupted(
                    DecodingError.Context(
                        codingPath: decoder.codingPath + [key],
                        debugDescription: "Unknown property '\(key.stringValue)' is forbidden in provenance"
                    )
                )
            }
            let container = try decoder.container(keyedBy: CodingKeys.self)
            self.toolVersion = try container.decode(String.self, forKey: .toolVersion)
            self.createdAt = try container.decode(String.self, forKey: .createdAt)
            self.upstreamCommit = try container.decodeIfPresent(String.self, forKey: .upstreamCommit)
            self.converterVersions = try container.decodeIfPresent([String: String].self, forKey: .converterVersions)
            self.sourceSHA256 = try container.decode([String: String].self, forKey: .sourceSHA256)
        }
    }

    private struct AnyCodingKey: CodingKey {
        var stringValue: String
        var intValue: Int?

        init?(stringValue: String) {
            self.stringValue = stringValue
            self.intValue = nil
        }

        init?(intValue: Int) {
            self.stringValue = String(intValue)
            self.intValue = intValue
        }
    }

    /// Parsed symbolic tensor specification from `voices.tensor_schema` (e.g. `int32[1,T]`).
    public struct ParsedTensorSpec: Sendable, Equatable {
        /// Symbolic dimension entry inside a tensor specification.
        public enum Dimension: Sendable, Equatable {
            case fixed(Int)
            case symbolic(String)
        }

        public let dtype: TensorDType
        public let dimensions: [Dimension]

        /// Parse a symbolic tensor spec string such as `float32[1,1024,1]` or `int32[1,T]`.
        ///
        /// - Parameters:
        ///   - spec: Raw symbolic tensor string from `voices.tensor_schema`.
        /// - Returns: Parsed ``ParsedTensorSpec``, or `nil` if syntax is invalid.
        public static func parse(_ spec: String) -> ParsedTensorSpec? {
            guard let openBracket = spec.firstIndex(of: "["),
                  spec.hasSuffix("]") else {
                return nil
            }
            let dtypeStr = String(spec[..<openBracket])
            guard let dtype = TensorDType(rawValue: dtypeStr) else {
                return nil
            }
            let innerStart = spec.index(after: openBracket)
            let innerEnd = spec.index(before: spec.endIndex)
            guard innerStart < innerEnd else { return nil }
            let rawDims = spec[innerStart..<innerEnd].split(separator: ",", omittingEmptySubsequences: false)
            var parsedDims: [Dimension] = []
            parsedDims.reserveCapacity(rawDims.count)

            // Parse each comma-separated dimension token as either a non-negative integer or symbolic name.
            for token in rawDims {
                if token.isEmpty { return nil }
                if let fixedVal = Int(token), fixedVal >= 0, token.allSatisfy(\.isASCII) && token.allSatisfy(\.isNumber) {
                    parsedDims.append(.fixed(fixedVal))
                } else if let first = token.first,
                          first.isASCII && first.isUppercase,
                          token.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber) }) {
                    parsedDims.append(.symbolic(String(token)))
                } else {
                    return nil
                }
            }
            return ParsedTensorSpec(dtype: dtype, dimensions: parsedDims)
        }
    }
}

extension VoiceBundleManifest: Codable {
    private enum CodingKeys: String, CodingKey {
        case schema
        case requiresRuntime = "requires_runtime"
        case bundleID = "bundle_id"
        case displayName = "display_name"
        case family
        case audio
        case frontend
        case backend
        case artifacts
        case pipeline
        case voices
        case memoryPolicy = "memory_policy"
        case resolvedPolicy = "resolved_policy"
        case qualityGate = "quality_gate"
        case provenance
    }

    /// Decode `bundle_manifest.json`, selecting the typed `pipeline` decoder by `family.id`.
    ///
    /// - Parameters:
    ///   - decoder: `Decoder` instance reading JSON data.
    /// - Throws: `DecodingError` if required keys are missing or types mismatch.
    public init(from decoder: any Decoder) throws {
        // Enforce top-level `additionalProperties: false` while permitting experimental `^x-` keys.
        let rawContainer = try decoder.container(keyedBy: AnyCodingKey.self)
        let allowedTopKeys: Set<String> = [
            CodingKeys.schema.rawValue,
            CodingKeys.requiresRuntime.rawValue,
            CodingKeys.bundleID.rawValue,
            CodingKeys.displayName.rawValue,
            CodingKeys.family.rawValue,
            CodingKeys.audio.rawValue,
            CodingKeys.frontend.rawValue,
            CodingKeys.backend.rawValue,
            CodingKeys.artifacts.rawValue,
            CodingKeys.pipeline.rawValue,
            CodingKeys.voices.rawValue,
            CodingKeys.memoryPolicy.rawValue,
            CodingKeys.resolvedPolicy.rawValue,
            CodingKeys.qualityGate.rawValue,
            CodingKeys.provenance.rawValue,
        ]
        for key in rawContainer.allKeys {
            if !allowedTopKeys.contains(key.stringValue) && !key.stringValue.hasPrefix("x-") {
                throw DecodingError.dataCorrupted(
                    DecodingError.Context(
                        codingPath: decoder.codingPath + [key],
                        debugDescription: "Unknown top-level property '\(key.stringValue)' is forbidden (use 'x-' prefix for extensions)"
                    )
                )
            }
        }

        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.schema = try container.decode(String.self, forKey: .schema)
        self.requiresRuntime = try container.decode(String.self, forKey: .requiresRuntime)
        self.bundleID = try container.decode(String.self, forKey: .bundleID)
        self.displayName = try container.decodeIfPresent(String.self, forKey: .displayName)
        self.family = try container.decode(FamilySpec.self, forKey: .family)
        self.audio = try container.decode(AudioSpec.self, forKey: .audio)
        self.frontend = try container.decode(FrontendSpec.self, forKey: .frontend)
        self.backend = try container.decode(BackendSpec.self, forKey: .backend)
        self.artifacts = try container.decode([String: ArtifactSpec].self, forKey: .artifacts)
        switch self.family.id {
        case .gsvVITS:
            self.pipeline = .vits(try container.decode(VITSPipelineConfig.self, forKey: .pipeline))
        case .gsvCFM:
            self.pipeline = .cfm(try container.decode(CFMPipelineConfig.self, forKey: .pipeline))
        }
        self.voices = try container.decode(VoicesSpec.self, forKey: .voices)
        self.memoryPolicy = try container.decode(MemoryPolicySpec.self, forKey: .memoryPolicy)
        self.resolvedPolicy = try container.decode(ResolvedPolicySpec.self, forKey: .resolvedPolicy)
        self.qualityGate = try container.decode(QualityGateSpec.self, forKey: .qualityGate)
        self.provenance = try container.decode(ProvenanceSpec.self, forKey: .provenance)
    }

    /// Encode `bundle_manifest.json` back to its canonical JSON representation.
    ///
    /// - Parameters:
    ///   - encoder: `Encoder` instance writing JSON data.
    /// - Throws: `EncodingError` if encoding any nested section fails.
    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(schema, forKey: .schema)
        try container.encode(requiresRuntime, forKey: .requiresRuntime)
        try container.encode(bundleID, forKey: .bundleID)
        try container.encodeIfPresent(displayName, forKey: .displayName)
        try container.encode(family, forKey: .family)
        try container.encode(audio, forKey: .audio)
        try container.encode(frontend, forKey: .frontend)
        try container.encode(backend, forKey: .backend)
        try container.encode(artifacts, forKey: .artifacts)
        switch pipeline {
        case .vits(let cfg):
            try container.encode(cfg, forKey: .pipeline)
        case .cfm(let cfg):
            try container.encode(cfg, forKey: .pipeline)
        }
        try container.encode(voices, forKey: .voices)
        try container.encode(memoryPolicy, forKey: .memoryPolicy)
        try container.encode(resolvedPolicy, forKey: .resolvedPolicy)
        try container.encode(qualityGate, forKey: .qualityGate)
        try container.encode(provenance, forKey: .provenance)
    }
}

// MARK: - Loading & Semantic Validation

public extension VoiceBundleManifest {
    /// Load and semantically validate a `bundle_manifest.json` file from disk.
    ///
    /// - Parameters:
    ///   - url: File URL pointing to `bundle_manifest.json`.
    /// - Returns: Validated ``VoiceBundleManifest``.
    /// - Throws: ``GSVError.manifestDecodeFailed``, ``GSVError.unsupportedSchemaVersion``, or
    ///   ``GSVError.manifestValidationFailed``.
    static func load(from url: URL) throws -> VoiceBundleManifest {
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw GSVError.manifestDecodeFailed("Unable to read \(url.lastPathComponent): \(error.localizedDescription)")
        }
        return try decodeAndValidate(from: data)
    }

    /// Decode and semantically validate raw JSON bytes representing `bundle_manifest.json`.
    ///
    /// - Parameters:
    ///   - data: Raw UTF-8 JSON payload.
    /// - Returns: Validated ``VoiceBundleManifest``.
    /// - Throws: ``GSVError.manifestDecodeFailed``, ``GSVError.unsupportedSchemaVersion``, or
    ///   ``GSVError.manifestValidationFailed``.
    static func decodeAndValidate(from data: Data) throws -> VoiceBundleManifest {
        let manifest: VoiceBundleManifest
        do {
            manifest = try JSONDecoder().decode(VoiceBundleManifest.self, from: data)
        } catch {
            throw GSVError.manifestDecodeFailed(error.localizedDescription)
        }
        try manifest.validate()
        return manifest
    }

    /// Enforce structural constraints and cross-field semantic rules matching `voicebundle-1.schema.json`.
    ///
    /// - Throws: ``GSVError.unsupportedSchemaVersion`` if major schema version != 1, or
    ///   ``GSVError.manifestValidationFailed`` with all discovered rule violations.
    func validate() throws {
        if !Self.matchesRegex(schema, pattern: "^gsv-voicebundle/1\\.[0-9]+$") {
            throw GSVError.unsupportedSchemaVersion(schema)
        }

        var issues: [String] = []
        validateHeaderAndAudio(&issues)
        validateFrontendAndBackend(&issues)
        validateArtifacts(&issues)
        validatePipeline(&issues)
        validateVoices(&issues)
        validateMemoryAndResolvedPolicy(&issues)
        validateQualityAndProvenance(&issues)

        if !issues.isEmpty {
            throw GSVError.manifestValidationFailed(issues)
        }
    }

    private func validateHeaderAndAudio(_ issues: inout [String]) {
        if !Self.matchesRegex(requiresRuntime, pattern: "^[0-9]+\\.[0-9]+(\\.[0-9]+)?$") {
            issues.append("Invalid requires_runtime semver '\(requiresRuntime)'")
        }
        if !Self.matchesRegex(bundleID, pattern: "^[a-z0-9][a-z0-9._-]{0,63}$") {
            issues.append("Invalid bundle_id '\(bundleID)'")
        }
        if let displayName, displayName.count > 128 {
            issues.append("display_name exceeds 128 characters")
        }
        if family.configVersion < 1 {
            issues.append("family.config_version must be >= 1")
        }
        switch family.id {
        case .gsvVITS:
            let allowed = ["v1", "v2", "v2Pro", "v2ProPlus"]
            if !allowed.contains(family.variant) {
                issues.append("Unsupported gsv-vits variant '\(family.variant)'")
            }
        case .gsvCFM:
            let allowed = ["v3", "v4"]
            if !allowed.contains(family.variant) {
                issues.append("Unsupported gsv-cfm variant '\(family.variant)'")
            }
        }
        if !(8000...96000).contains(audio.sampleRate) {
            issues.append("audio.sample_rate \(audio.sampleRate) is outside 8000...96000")
        }
        if audio.channels != 1 {
            issues.append("audio.channels must equal 1 (got \(audio.channels))")
        }
        if audio.sampleFormat != "float32" {
            issues.append("audio.sample_format must equal 'float32' (got '\(audio.sampleFormat)')")
        }
    }

    private func validateFrontendAndBackend(_ issues: inout [String]) {
        if !Self.matchesRegex(frontend.id, pattern: "^[a-z]{2,3}-[a-z0-9-]+$") {
            issues.append("Invalid frontend.id '\(frontend.id)'")
        }
        if !Self.matchesRegex(frontend.symbolSet, pattern: "^[a-z0-9][a-z0-9.-]*$") {
            issues.append("Invalid frontend.symbol_set '\(frontend.symbolSet)'")
        }
        if let assets = frontend.assets {
            for asset in assets {
                Self.validateFileRef(asset, context: "frontend.assets", issues: &issues)
            }
        }
        if let frontendArtifacts = frontend.artifacts {
            var seen: Set<String> = []
            for name in frontendArtifacts {
                if !seen.insert(name).inserted {
                    issues.append("Duplicate artifact '\(name)' in frontend.artifacts")
                }
                if artifacts[name] == nil {
                    issues.append("frontend.artifacts references missing artifact '\(name)'")
                }
            }
        }
        if backend.minOS.iOS == nil && backend.minOS.macOS == nil {
            issues.append("backend.min_os must specify at least one of iOS or macOS")
        }
        if let iosVer = backend.minOS.iOS {
            if !Self.matchesRegex(iosVer, pattern: "^[0-9]+\\.[0-9]+(\\.[0-9]+)?$") {
                issues.append("Invalid backend.min_os.iOS version '\(iosVer)'")
            } else if let major = Self.majorVersion(of: iosVer) {
                if backend.id == .coreml && major < 18 {
                    issues.append("backend.min_os.iOS must be >= 18.0 for coreml (got \(iosVer))")
                }
                if backend.id == .coreai && major < 27 {
                    issues.append("backend.min_os.iOS must be >= 27.0 for coreai (got \(iosVer))")
                }
            }
        }
        if let macVer = backend.minOS.macOS,
           !Self.matchesRegex(macVer, pattern: "^[0-9]+\\.[0-9]+(\\.[0-9]+)?$") {
            issues.append("Invalid backend.min_os.macOS version '\(macVer)'")
        }
        if let caps = backend.requiredCapabilities {
            var seen: Set<BackendCapabilityFlag> = []
            for cap in caps where !seen.insert(cap).inserted {
                issues.append("Duplicate backend.required_capabilities entry '\(cap.rawValue)'")
            }
            if seen.contains(.multifunction) {
                let hasMultifunctionArtifact = artifacts.values.contains { !($0.functions?.isEmpty ?? true) }
                if !hasMultifunctionArtifact {
                    issues.append("backend.required_capabilities includes 'multifunction' but no artifact declares non-empty functions")
                }
            }
            if seen.contains(.statefulKV) {
                let semArtName = pipeline.semantic.artifact
                if let semArt = artifacts[semArtName], semArt.state == nil {
                    issues.append("backend.required_capabilities includes 'stateful_kv' but artifacts.\(semArtName).state is missing")
                }
            }
        }
    }

    private func validateArtifacts(_ issues: inout [String]) {
        if artifacts.isEmpty {
            issues.append("artifacts dictionary must not be empty")
        }
        for (name, artifact) in artifacts {
            if !Self.isValidIdentifier(name) {
                issues.append("Invalid artifact identifier '\(name)'")
            }
            if !Self.isValidRelpath(artifact.path) {
                issues.append("artifacts.\(name).path '\(artifact.path)' violates relpath rule")
            }
            if !Self.isValidSHA256(artifact.sha256) {
                issues.append("artifacts.\(name).sha256 must be 64 lowercase hex digits")
            }
            if artifact.bytes < 0 {
                issues.append("artifacts.\(name).bytes must be >= 0")
            }
            switch backend.id {
            case .coreml:
                if artifact.format != .mlmodelc && artifact.format != .mlpackage {
                    issues.append("artifacts.\(name).format '\(artifact.format.rawValue)' is invalid for coreml")
                }
            case .coreai:
                if artifact.format != .aimodel && artifact.format != .aimodelc {
                    issues.append("artifacts.\(name).format '\(artifact.format.rawValue)' is invalid for coreai")
                }
            }
            if artifact.precision == .mixed {
                if artifact.quantization == nil {
                    issues.append("artifacts.\(name) has precision 'mixed' without quantization metadata")
                } else if artifact.quantization?.fp32Ops?.isEmpty ?? true {
                    issues.append("artifacts.\(name) with precision 'mixed' requires non-empty quantization.fp32_ops")
                }
            }
            if let q = artifact.quantization {
                if let method = q.method, method != "linear" && method != "palettize" {
                    issues.append("artifacts.\(name).quantization.method '\(method)' is invalid")
                }
                if let nbits = q.nbits, ![2, 3, 4, 6, 8].contains(nbits) {
                    issues.append("artifacts.\(name).quantization.nbits '\(nbits)' is invalid")
                }
                if let gran = q.granularity, !["per_tensor", "per_channel", "per_block"].contains(gran) {
                    issues.append("artifacts.\(name).quantization.granularity '\(gran)' is invalid")
                }
                if let bs = q.blockSize, bs < 1 {
                    issues.append("artifacts.\(name).quantization.block_size must be >= 1")
                }
            }
            if let fnList = artifact.functions {
                var seen: Set<String> = []
                for fn in fnList {
                    if !Self.matchesRegex(fn, pattern: "^[A-Za-z_][A-Za-z0-9_]*$") {
                        issues.append("artifacts.\(name).functions contains invalid name '\(fn)'")
                    }
                    if !seen.insert(fn).inserted {
                        issues.append("artifacts.\(name).functions contains duplicate '\(fn)'")
                    }
                }
            }
            if let state = artifact.state {
                if state.kvCapacity < 1 {
                    issues.append("artifacts.\(name).state.kv_capacity must be >= 1")
                }
                if state.bytes < 0 {
                    issues.append("artifacts.\(name).state.bytes must be >= 0")
                }
            }
            if let spec = artifact.specialization {
                if artifact.format != .aimodelc {
                    issues.append("artifacts.\(name).specialization is only valid for 'aimodelc' artifacts")
                }
                if let arch = spec.architecture, !Self.matchesRegex(arch, pattern: "^[A-Za-z0-9_.-]+$") {
                    issues.append("artifacts.\(name).specialization.architecture '\(arch)' is invalid")
                }
                if let pref = spec.preferredCompute, !["gpu", "neural-engine", "none"].contains(pref) {
                    issues.append("artifacts.\(name).specialization.preferred_compute '\(pref)' is invalid")
                }
            }
        }
    }

    private func validatePipeline(_ issues: inout [String]) {
        let semantic = pipeline.semantic
        if let semanticArtifact = artifacts[semantic.artifact] {
            Self.validateBucketList(semantic.prefillBuckets, context: "pipeline.semantic.prefill_buckets", issues: &issues)
            Self.validateTemplate(semantic.functions.prefill, context: "pipeline.semantic.functions.prefill", issues: &issues)
            Self.validateSingleFunctionName(semantic.functions.step, context: "pipeline.semantic.functions.step", issues: &issues)
            if let state = semanticArtifact.state,
               let maxPrefill = semantic.prefillBuckets.max(),
               state.kvCapacity < maxPrefill {
                issues.append("artifacts.\(semantic.artifact).state.kv_capacity (\(state.kvCapacity)) must be >= max prefill bucket (\(maxPrefill))")
            }
            if let declaredFunctions = semanticArtifact.functions {
                let declaredSet = Set(declaredFunctions)
                for b in semantic.prefillBuckets {
                    let resolved = Self.resolveBucketTemplate(semantic.functions.prefill, bucket: b)
                    if !declaredSet.contains(resolved) {
                        issues.append("Semantic prefill function '\(resolved)' missing from artifacts.\(semantic.artifact).functions")
                    }
                }
                if !declaredSet.contains(semantic.functions.step) {
                    issues.append("Semantic step function '\(semantic.functions.step)' missing from artifacts.\(semantic.artifact).functions")
                }
            }
        } else {
            issues.append("pipeline.semantic.artifact '\(semantic.artifact)' does not exist in artifacts")
        }

        if semantic.eosToken < 0 {
            issues.append("pipeline.semantic.eos_token must be >= 0")
        }
        if semantic.maxNewTokens < 1 {
            issues.append("pipeline.semantic.max_new_tokens must be >= 1")
        }
        if let vocabSize = semantic.vocabSize {
            if vocabSize < 2 {
                issues.append("pipeline.semantic.vocab_size must be >= 2")
            } else if semantic.eosToken >= vocabSize {
                issues.append("pipeline.semantic.eos_token (\(semantic.eosToken)) must be < vocab_size (\(vocabSize))")
            }
        }
        if semantic.samplerDefaults.topK < 1 {
            issues.append("pipeline.semantic.sampler_defaults.top_k must be >= 1")
        }
        if !(semantic.samplerDefaults.topP > 0.0 && semantic.samplerDefaults.topP <= 1.0) {
            issues.append("pipeline.semantic.sampler_defaults.top_p must be in (0, 1]")
        }
        if semantic.samplerDefaults.temperature <= 0.0 {
            issues.append("pipeline.semantic.sampler_defaults.temperature must be > 0")
        }
        if let rp = semantic.samplerDefaults.repetitionPenalty, rp < 1.0 {
            issues.append("pipeline.semantic.sampler_defaults.repetition_penalty must be >= 1.0")
        }

        switch pipeline {
        case .vits(let vits):
            if let acousticArtifact = artifacts[vits.acoustic.artifact] {
                Self.validateBucketList(vits.acoustic.buckets, context: "pipeline.acoustic.buckets", issues: &issues)
                Self.validateTemplate(vits.acoustic.functions.prior, context: "pipeline.acoustic.functions.prior", issues: &issues)
                Self.validateTemplate(vits.acoustic.functions.flow, context: "pipeline.acoustic.functions.flow", issues: &issues)
                if let declaredFunctions = acousticArtifact.functions {
                    let declaredSet = Set(declaredFunctions)
                    for b in vits.acoustic.buckets {
                        let priorFn = Self.resolveBucketTemplate(vits.acoustic.functions.prior, bucket: b)
                        let flowFn = Self.resolveBucketTemplate(vits.acoustic.functions.flow, bucket: b)
                        if !declaredSet.contains(priorFn) {
                            issues.append("Acoustic prior function '\(priorFn)' missing from artifacts.\(vits.acoustic.artifact).functions")
                        }
                        if !declaredSet.contains(flowFn) {
                            issues.append("Acoustic flow function '\(flowFn)' missing from artifacts.\(vits.acoustic.artifact).functions")
                        }
                    }
                }
            } else {
                issues.append("pipeline.acoustic.artifact '\(vits.acoustic.artifact)' does not exist in artifacts")
            }
            if vits.acoustic.bucketKey != "max_codes_phones" {
                issues.append("pipeline.acoustic.bucket_key must be 'max_codes_phones'")
            }
            if vits.acoustic.latentFramesPerCode < 1 {
                issues.append("pipeline.acoustic.latent_frames_per_code must be >= 1")
            }

        case .cfm(let cfm):
            if let encArtifact = artifacts[cfm.encoder.artifact] {
                Self.validateBucketList(cfm.encoder.buckets, context: "pipeline.encoder.buckets", issues: &issues)
                Self.validateTemplate(cfm.encoder.function, context: "pipeline.encoder.function", issues: &issues)
                if let declaredFunctions = encArtifact.functions {
                    let declaredSet = Set(declaredFunctions)
                    for b in cfm.encoder.buckets {
                        let fn = Self.resolveBucketTemplate(cfm.encoder.function, bucket: b)
                        if !declaredSet.contains(fn) {
                            issues.append("Encoder function '\(fn)' missing from artifacts.\(cfm.encoder.artifact).functions")
                        }
                    }
                }
            } else {
                issues.append("pipeline.encoder.artifact '\(cfm.encoder.artifact)' does not exist in artifacts")
            }
            if cfm.encoder.bucketKey != "mel_frames" {
                issues.append("pipeline.encoder.bucket_key must be 'mel_frames'")
            }
            if cfm.encoder.melFramesPerCode <= 0.0 {
                issues.append("pipeline.encoder.mel_frames_per_code must be > 0")
            }

            if let cfmArtifact = artifacts[cfm.cfm.artifact] {
                Self.validateSingleFunctionName(cfm.cfm.function, context: "pipeline.cfm.function", issues: &issues)
                if let declaredFunctions = cfmArtifact.functions,
                   !declaredFunctions.contains(cfm.cfm.function) {
                    issues.append("CFM function '\(cfm.cfm.function)' missing from artifacts.\(cfm.cfm.artifact).functions")
                }
            } else {
                issues.append("pipeline.cfm.artifact '\(cfm.cfm.artifact)' does not exist in artifacts")
            }
            if !["euler", "midpoint", "heun"].contains(cfm.cfm.solver) {
                issues.append("pipeline.cfm.solver '\(cfm.cfm.solver)' is invalid")
            }
            if !["host", "unrolled"].contains(cfm.cfm.loop) {
                issues.append("pipeline.cfm.loop '\(cfm.cfm.loop)' is invalid")
            }
            if cfm.cfm.steps.min < 1 || cfm.cfm.steps.min > cfm.cfm.steps.default || cfm.cfm.steps.default > cfm.cfm.steps.max {
                issues.append("pipeline.cfm.steps must satisfy 1 <= min <= default <= max")
            }
            if cfm.cfm.loop == "unrolled" && !(cfm.cfm.steps.min == cfm.cfm.steps.default && cfm.cfm.steps.default == cfm.cfm.steps.max) {
                issues.append("pipeline.cfm.loop == 'unrolled' requires steps.min == steps.default == steps.max")
            }
            if cfm.cfm.chunkFrames < 1 || cfm.cfm.overlapFrames < 0 || cfm.cfm.overlapFrames >= cfm.cfm.chunkFrames || cfm.cfm.promptFrames < 0 || cfm.cfm.melBins < 1 {
                issues.append("pipeline.cfm frame/mel dimensions are invalid (overlap_frames must be < chunk_frames)")
            }
        }

        let voc = pipeline.vocoder
        if let vocArtifact = artifacts[voc.artifact] {
            if let fn = voc.function {
                Self.validateSingleFunctionName(fn, context: "pipeline.vocoder.function", issues: &issues)
                if let declared = vocArtifact.functions, !declared.contains(fn) {
                    issues.append("Vocoder function '\(fn)' missing from artifacts.\(voc.artifact).functions")
                }
            }
        } else {
            issues.append("pipeline.vocoder.artifact '\(voc.artifact)' does not exist in artifacts")
        }
        if let inputKind = voc.input, inputKind != "latent" && inputKind != "mel" {
            issues.append("pipeline.vocoder.input '\(inputKind)' must be 'latent' or 'mel'")
        }
        if voc.hopSamples < 1 {
            issues.append("pipeline.vocoder.hop_samples must be >= 1")
        }
        if voc.receptiveFieldFrames < 0 {
            issues.append("pipeline.vocoder.receptive_field_frames must be >= 0")
        }
        if voc.window.core < 1 || voc.window.halo < 0 {
            issues.append("pipeline.vocoder.window core must be >= 1 and halo >= 0")
        }
        if voc.window.frames != voc.window.core + 2 * voc.window.halo {
            issues.append("pipeline.vocoder.window.frames (\(voc.window.frames)) must equal core + 2*halo (\(voc.window.core + 2 * voc.window.halo))")
        }
        if voc.window.halo < voc.receptiveFieldFrames {
            issues.append("pipeline.vocoder.window.halo (\(voc.window.halo)) must be >= receptive_field_frames (\(voc.receptiveFieldFrames))")
        }
    }

    private func validateVoices(_ issues: inout [String]) {
        if !Self.isValidIdentifier(voices.defaultVoice) {
            issues.append("Invalid voices.default_voice identifier '\(voices.defaultVoice)'")
        }
        if voices.tensorSchema.isEmpty {
            issues.append("voices.tensor_schema must not be empty")
        }
        var parsedSpecs: [String: ParsedTensorSpec] = [:]
        for (tensorName, specString) in voices.tensorSchema {
            if !Self.isValidIdentifier(tensorName) {
                issues.append("Invalid identifier '\(tensorName)' in voices.tensor_schema")
            }
            if let parsed = ParsedTensorSpec.parse(specString) {
                parsedSpecs[tensorName] = parsed
            } else {
                issues.append("Invalid tensor_schema spec '\(specString)' for '\(tensorName)'")
            }
        }
        if voices.prompts.isEmpty {
            issues.append("voices.prompts must not be empty")
        }
        if voices.prompts[voices.defaultVoice] == nil {
            issues.append("voices.default_voice '\(voices.defaultVoice)' is missing from voices.prompts")
        }

        for (voiceName, prompt) in voices.prompts {
            if !Self.isValidIdentifier(voiceName) {
                issues.append("Invalid voice identifier '\(voiceName)'")
            }
            if !Self.isValidRelpath(prompt.path) {
                issues.append("voices.prompts.\(voiceName).path '\(prompt.path)' violates relpath rule")
            }
            if !Self.isValidSHA256(prompt.sha256) {
                issues.append("voices.prompts.\(voiceName).sha256 must be 64 lowercase hex digits")
            }
            if prompt.bytes < 0 {
                issues.append("voices.prompts.\(voiceName).bytes must be >= 0")
            }
            if let lang = prompt.language, !Self.matchesRegex(lang, pattern: "^[a-z]{2,3}$") {
                issues.append("voices.prompts.\(voiceName).language '\(lang)' is invalid")
            }
            if prompt.tensors.isEmpty {
                issues.append("voices.prompts.\(voiceName).tensors must not be empty")
            }

            // Ensure every tensor required by tensor_schema exists in this prompt.
            for requiredTensor in parsedSpecs.keys where prompt.tensors[requiredTensor] == nil {
                issues.append("voices.prompts.\(voiceName) is missing required tensor '\(requiredTensor)'")
            }

            var occupiedRanges: [(name: String, start: Int, end: Int)] = []
            for (tensorName, slice) in prompt.tensors {
                if !Self.isValidIdentifier(tensorName) {
                    issues.append("voices.prompts.\(voiceName).tensors has invalid name '\(tensorName)'")
                }
                if slice.shape.isEmpty || slice.shape.contains(where: { $0 < 0 }) {
                    issues.append("voices.prompts.\(voiceName).tensors.\(tensorName) has invalid shape \(slice.shape)")
                }
                if slice.offset < 0 || slice.byteLength < 0 {
                    issues.append("voices.prompts.\(voiceName).tensors.\(tensorName) has negative offset or byte_length")
                }
                let elementCount = slice.shape.reduce(1, *)
                let expectedBytes = elementCount * slice.dtype.byteSize
                if slice.byteLength != expectedBytes {
                    issues.append("voices.prompts.\(voiceName).tensors.\(tensorName) byte_length (\(slice.byteLength)) != shape*dtype (\(expectedBytes))")
                }
                if slice.offset + slice.byteLength > prompt.bytes {
                    issues.append("voices.prompts.\(voiceName).tensors.\(tensorName) exceeds prompt.bytes (\(prompt.bytes))")
                }

                // Cross-check against symbolic tensor_schema rank and static dimensions.
                if let expectedSpec = parsedSpecs[tensorName] {
                    if slice.dtype != expectedSpec.dtype {
                        issues.append("voices.prompts.\(voiceName).tensors.\(tensorName) dtype '\(slice.dtype.rawValue)' != schema '\(expectedSpec.dtype.rawValue)'")
                    }
                    if slice.shape.count != expectedSpec.dimensions.count {
                        issues.append("voices.prompts.\(voiceName).tensors.\(tensorName) rank \(slice.shape.count) != schema rank \(expectedSpec.dimensions.count)")
                    } else {
                        for (dimIdx, dimRule) in expectedSpec.dimensions.enumerated() {
                            if case .fixed(let expectedDim) = dimRule, slice.shape[dimIdx] != expectedDim {
                                issues.append("voices.prompts.\(voiceName).tensors.\(tensorName) dim[\(dimIdx)] \(slice.shape[dimIdx]) != schema \(expectedDim)")
                            }
                        }
                    }
                }
                if slice.byteLength > 0 {
                    occupiedRanges.append((tensorName, slice.offset, slice.offset + slice.byteLength))
                }
            }

            // Verify tensor byte slices inside the packed .bin do not overlap.
            let sortedRanges = occupiedRanges.sorted { $0.start < $1.start }
            for idx in 1..<sortedRanges.count {
                if sortedRanges[idx].start < sortedRanges[idx - 1].end {
                    issues.append("voices.prompts.\(voiceName) tensors '\(sortedRanges[idx - 1].name)' and '\(sortedRanges[idx].name)' overlap")
                }
            }
        }
    }

    private func validateMemoryAndResolvedPolicy(_ issues: inout [String]) {
        if !(1...8).contains(memoryPolicy.maxResidentBuckets) {
            issues.append("memory_policy.max_resident_buckets must be in 1...8")
        }
        if let strategy = memoryPolicy.prewarm.strategy, strategy != "predicted_bucket" && strategy != "none" {
            issues.append("memory_policy.prewarm.strategy '\(strategy)' is invalid")
        }
        if let minMB = memoryPolicy.prewarm.minAvailableMB, minMB < 0 {
            issues.append("memory_policy.prewarm.min_available_mb must be >= 0")
        }
        if let scratchMB = memoryPolicy.scratchPoolMaxMB, scratchMB < 1 {
            issues.append("memory_policy.scratch_pool_max_mb must be >= 1")
        }
        Self.validateUniqueActions(memoryPolicy.pressureResponse.warning, context: "memory_policy.pressure_response.warning", issues: &issues)
        Self.validateUniqueActions(memoryPolicy.pressureResponse.critical, context: "memory_policy.pressure_response.critical", issues: &issues)
        if let bg = memoryPolicy.pressureResponse.background {
            Self.validateUniqueActions(bg, context: "memory_policy.pressure_response.background", issues: &issues)
        }

        if resolvedPolicy.policyVersion != 1 {
            issues.append("resolved_policy.policy_version must equal 1")
        }
        if !Self.matchesRegex(resolvedPolicy.profile, pattern: "^[a-z0-9_-]+$") {
            issues.append("Invalid resolved_policy.profile '\(resolvedPolicy.profile)'")
        }
        if !Self.isValidSHA256(resolvedPolicy.policySHA256) {
            issues.append("resolved_policy.policy_sha256 must be 64 lowercase hex digits")
        }
        let voc = pipeline.vocoder
        if resolvedPolicy.vocoderWindow.coreFrames != voc.window.core {
            issues.append("resolved_policy.vocoder_window.core_frames (\(resolvedPolicy.vocoderWindow.coreFrames)) != pipeline.vocoder.window.core (\(voc.window.core))")
        }
        if resolvedPolicy.vocoderWindow.haloFrames != voc.window.halo {
            issues.append("resolved_policy.vocoder_window.halo_frames (\(resolvedPolicy.vocoderWindow.haloFrames)) != pipeline.vocoder.window.halo (\(voc.window.halo))")
        }
        if resolvedPolicy.vocoderWindow.safetyMarginFrames < 0 {
            issues.append("resolved_policy.vocoder_window.safety_margin_frames must be >= 0")
        }
        if let rpSem = resolvedPolicy.buckets.semanticPrefill, rpSem != pipeline.semantic.prefillBuckets {
            issues.append("resolved_policy.buckets.semantic_prefill does not match pipeline.semantic.prefill_buckets")
        }
        if let stats = resolvedPolicy.buckets.corpusStats {
            if let lines = stats.lines, lines < 0 {
                issues.append("resolved_policy.buckets.corpus_stats.lines must be >= 0")
            }
            if let p50 = stats.p50, p50 < 0 {
                issues.append("resolved_policy.buckets.corpus_stats.p50 must be >= 0")
            }
            if let p95 = stats.p95, p95 < 0 {
                issues.append("resolved_policy.buckets.corpus_stats.p95 must be >= 0")
            }
            if let p99 = stats.p99, p99 < 0 {
                issues.append("resolved_policy.buckets.corpus_stats.p99 must be >= 0")
            }
            if let p50 = stats.p50, let p95 = stats.p95, p50 > p95 {
                issues.append("resolved_policy.buckets.corpus_stats must satisfy p50 <= p95")
            }
            if let p95 = stats.p95, let p99 = stats.p99, p95 > p99 {
                issues.append("resolved_policy.buckets.corpus_stats must satisfy p95 <= p99")
            }
            if let p50 = stats.p50, let p99 = stats.p99, p50 > p99 {
                issues.append("resolved_policy.buckets.corpus_stats must satisfy p50 <= p99")
            }
            if let waste = stats.expectedPaddingWaste, !(0.0...1.0).contains(waste) {
                issues.append("resolved_policy.buckets.corpus_stats.expected_padding_waste must be in 0...1")
            }
        }
        switch pipeline {
        case .vits(let vits):
            if let rpAc = resolvedPolicy.buckets.acoustic, rpAc != vits.acoustic.buckets {
                issues.append("resolved_policy.buckets.acoustic does not match pipeline.acoustic.buckets")
            }
        case .cfm(let cfm):
            if let rpEnc = resolvedPolicy.buckets.encoder, rpEnc != cfm.encoder.buckets {
                issues.append("resolved_policy.buckets.encoder does not match pipeline.encoder.buckets")
            }
            if let rpCFM = resolvedPolicy.cfm {
                if let steps = rpCFM.steps, steps != cfm.cfm.steps.default {
                    issues.append("resolved_policy.cfm.steps (\(steps)) != pipeline.cfm.steps.default (\(cfm.cfm.steps.default))")
                }
                if let loop = rpCFM.loop, loop != cfm.cfm.loop {
                    issues.append("resolved_policy.cfm.loop (\(loop)) != pipeline.cfm.loop (\(cfm.cfm.loop))")
                }
            }
        }
        for (stageName, prec) in resolvedPolicy.precision {
            if let artifact = artifacts[stageName], artifact.precision != prec {
                issues.append("resolved_policy.precision.\(stageName) (\(prec.rawValue)) != artifacts.\(stageName).precision (\(artifact.precision.rawValue))")
            }
        }
        for (stageName, units) in resolvedPolicy.computeUnits {
            if let artifact = artifacts[stageName], artifact.computeUnits != units {
                issues.append("resolved_policy.compute_units.\(stageName) (\(units.rawValue)) != artifacts.\(stageName).compute_units (\(artifact.computeUnits.rawValue))")
            }
        }
    }

    private func validateQualityAndProvenance(_ issues: inout [String]) {
        if !["pass", "fail", "not_run"].contains(qualityGate.numeric.status) {
            issues.append("quality_gate.numeric.status '\(qualityGate.numeric.status)' is invalid")
        }
        if let metricsFile = qualityGate.numeric.metricsFile, !Self.isValidRelpath(metricsFile) {
            issues.append("quality_gate.numeric.metrics_file '\(metricsFile)' violates relpath rule")
        }
        if !["pending", "approved", "rejected"].contains(qualityGate.earReview) {
            issues.append("quality_gate.ear_review '\(qualityGate.earReview)' is invalid")
        }
        if !Self.matchesRegex(provenance.toolVersion, pattern: "^gsv-apple [0-9]+\\.[0-9]+\\.[0-9]+([.-][A-Za-z0-9.]+)?$") {
            issues.append("provenance.tool_version '\(provenance.toolVersion)' is invalid")
        }
        if provenance.sourceSHA256.isEmpty {
            issues.append("provenance.source_sha256 must not be empty")
        }
        for (name, digest) in provenance.sourceSHA256 {
            if !Self.isValidIdentifier(name) {
                issues.append("provenance.source_sha256 has invalid key '\(name)'")
            }
            if !Self.isValidSHA256(digest) {
                issues.append("provenance.source_sha256.\(name) must be 64 lowercase hex digits")
            }
        }
        if let commit = provenance.upstreamCommit, !Self.matchesRegex(commit, pattern: "^[0-9a-f]{7,40}$") {
            issues.append("provenance.upstream_commit '\(commit)' is invalid")
        }
    }

    // MARK: - Validation Helpers

    /// Expand a `{B}` bucket placeholder inside a function template string.
    ///
    /// - Parameters:
    ///   - template: Template such as `prefill_{B}` or fixed function name such as `step`.
    ///   - bucket: Static integer bucket capacity.
    /// - Returns: Resolved physical function name.
    static func resolveBucketTemplate(_ template: String, bucket: Int) -> String {
        template.replacingOccurrences(of: "{B}", with: String(bucket))
    }

    private static func validateFileRef(_ ref: FileReference, context: String, issues: inout [String]) {
        if !isValidRelpath(ref.path) {
            issues.append("\(context) path '\(ref.path)' violates relpath rule")
        }
        if !isValidSHA256(ref.sha256) {
            issues.append("\(context) sha256 must be 64 lowercase hex digits")
        }
        if ref.bytes < 0 {
            issues.append("\(context) bytes must be >= 0")
        }
    }

    private static func validateBucketList(_ buckets: [Int], context: String, issues: inout [String]) {
        if buckets.isEmpty || buckets.count > 16 {
            issues.append("\(context) must contain 1...16 buckets")
            return
        }
        var previous = 0
        for value in buckets {
            if !(1...65536).contains(value) {
                issues.append("\(context) value \(value) is outside 1...65536")
            }
            if value <= previous {
                issues.append("\(context) must be strictly ascending (\(buckets))")
                return
            }
            previous = value
        }
    }

    private static func validateTemplate(_ template: String, context: String, issues: inout [String]) {
        if !matchesRegex(template, pattern: "^[A-Za-z_][A-Za-z0-9_]*(\\{B\\}[A-Za-z0-9_]*)?$") {
            issues.append("\(context) '\(template)' is not a valid function template")
        }
    }

    private static func validateSingleFunctionName(_ name: String, context: String, issues: inout [String]) {
        if name.contains("{B}") || !matchesRegex(name, pattern: "^[A-Za-z_][A-Za-z0-9_]*$") {
            issues.append("\(context) '\(name)' must be a non-bucketed single function name without '{B}'")
        }
    }

    private static func validateUniqueActions(_ actions: [PressureAction], context: String, issues: inout [String]) {
        var seen: Set<PressureAction> = []
        for action in actions where !seen.insert(action).inserted {
            issues.append("Duplicate pressure action '\(action.rawValue)' in \(context)")
        }
    }

    private static func isValidIdentifier(_ value: String) -> Bool {
        matchesRegex(value, pattern: "^[a-z][a-z0-9_]{0,47}$")
    }

    private static func isValidSHA256(_ value: String) -> Bool {
        matchesRegex(value, pattern: "^[0-9a-f]{64}$")
    }

    private static func isValidRelpath(_ value: String) -> Bool {
        guard !value.isEmpty && value.count <= 255 else { return false }
        if value.hasPrefix("/") || value.hasPrefix("~") || value.contains("..") || value.contains("\\") {
            return false
        }
        return matchesRegex(value, pattern: "^[A-Za-z0-9._/-]+$")
    }

    private static func majorVersion(of semver: String) -> Int? {
        guard let first = semver.split(separator: ".").first else { return nil }
        return Int(first)
    }

    private static func matchesRegex(_ string: String, pattern: String) -> Bool {
        // Reject embedded newlines because ICU `$` matches before a trailing `\n`.
        guard !string.contains("\n"), !string.contains("\r") else {
            return false
        }
        var anchoredPattern = pattern
        if anchoredPattern.hasPrefix("^") {
            anchoredPattern = "\\A" + anchoredPattern.dropFirst()
        }
        if anchoredPattern.hasSuffix("$") {
            anchoredPattern = String(anchoredPattern.dropLast()) + "\\z"
        }
        guard let regex = try? NSRegularExpression(pattern: anchoredPattern) else {
            return false
        }
        let range = NSRange(string.startIndex..<string.endIndex, in: string)
        return regex.firstMatch(in: string, range: range) != nil
    }
}

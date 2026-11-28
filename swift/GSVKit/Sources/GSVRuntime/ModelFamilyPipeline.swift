import Foundation

/// Pre-resolved static bucket entry pairing capacity with its physical artifact function name.
public struct ResolvedBucket: Sendable, Equatable {
    public let capacity: Int
    public let functionName: String

    /// Create a resolved bucket entry.
    ///
    /// - Parameters:
    ///   - capacity: Static bucket sequence length capacity.
    ///   - functionName: Physical compiled function name resolved at load time.
    public init(capacity: Int, functionName: String) {
        self.capacity = capacity
        self.functionName = functionName
    }
}

/// Zero-allocation static bucket selector constructed once at bundle load time.
///
/// Replaces per-call string formatting (`"prefill_{B}"`) and dictionary lookups with
/// a compact `ContiguousArray` scan over `<= 16` ascending bucket entries.
public struct BucketSelector: Sendable, Equatable {
    @usableFromInline
    internal let buckets: ContiguousArray<ResolvedBucket>

    /// Build a ``BucketSelector`` from manifest bucket capacities and an optional `{B}` template.
    ///
    /// - Parameters:
    ///   - capacities: Strictly ascending static bucket sizes from `bundle_manifest.json`.
    ///   - functionTemplate: Physical function name template (e.g. `"prefill_{B}"`).
    public init(capacities: [Int], functionTemplate: String) {
        var resolved = ContiguousArray<ResolvedBucket>()
        resolved.reserveCapacity(capacities.count)
        // Resolve every `{B}` placeholder once at load time so hot paths perform zero string formatting.
        for cap in capacities {
            let fnName = VoiceBundleManifest.resolveBucketTemplate(functionTemplate, bucket: cap)
            resolved.append(ResolvedBucket(capacity: cap, functionName: fnName))
        }
        self.buckets = resolved
    }

    /// All resolved buckets in ascending capacity order.
    @inlinable
    public var allBuckets: ContiguousArray<ResolvedBucket> {
        buckets
    }

    /// Select the smallest static bucket whose capacity is `>= length`.
    ///
    /// - Parameters:
    ///   - length: Actual unpadded sequence or frame count.
    /// - Returns: Matching ``ResolvedBucket``.
    /// - Throws: ``GSVError.bucketNotFound`` if `length` exceeds the largest declared bucket.
    @inlinable
    public func select(forLength length: Int) throws -> ResolvedBucket {
        for idx in 0..<buckets.count {
            if buckets[idx].capacity >= length {
                return buckets[idx]
            }
        }
        throw GSVError.bucketNotFound(
            requestedLength: length,
            availableBuckets: buckets.map(\.capacity)
        )
    }

    /// Predict the best-effort bucket for background prewarming without throwing if out of range.
    ///
    /// - Parameters:
    ///   - estimatedLength: Heuristic length (e.g. derived from phoneme count).
    /// - Returns: Smallest matching bucket, or the largest bucket if `estimatedLength` exceeds max.
    @inlinable
    public func predictBucket(forEstimatedLength estimatedLength: Int) -> ResolvedBucket? {
        for idx in 0..<buckets.count {
            if buckets[idx].capacity >= estimatedLength {
                return buckets[idx]
            }
        }
        return buckets.last
    }
}

/// Geometry for a single fixed-size masked vocoder window (`frames == core + 2 * halo`).
public struct VocoderWindowSlice: Sendable, Equatable {
    /// Zero-based window index.
    public let windowIndex: Int
    /// Signed input start frame (`coreStart - halo`); negative values require left zero-padding.
    public let inputStartFrame: Int
    /// Total fixed input frame width `W = core + 2 * halo`.
    public let inputFrameCount: Int
    /// First valid core frame in the full utterance (`windowIndex * core`).
    public let coreStartFrame: Int
    /// Number of valid core frames kept from this window (`<= core`).
    public let validCoreFrames: Int
    /// Output PCM sample offset where the valid core starts inside the `W * hopSamples` vocoder output.
    public let outputSampleOffset: Int
    /// Number of valid PCM samples emitted for this window (`validCoreFrames * hopSamples`).
    public let outputSampleCount: Int
    /// Global sample offset in the utterance timeline (`coreStartFrame * hopSamples`).
    public let utteranceStartSample: Int64

    /// Create a vocoder window slice descriptor.
    @usableFromInline
    internal init(
        windowIndex: Int,
        inputStartFrame: Int,
        inputFrameCount: Int,
        coreStartFrame: Int,
        validCoreFrames: Int,
        outputSampleOffset: Int,
        outputSampleCount: Int,
        utteranceStartSample: Int64
    ) {
        self.windowIndex = windowIndex
        self.inputStartFrame = inputStartFrame
        self.inputFrameCount = inputFrameCount
        self.coreStartFrame = coreStartFrame
        self.validCoreFrames = validCoreFrames
        self.outputSampleOffset = outputSampleOffset
        self.outputSampleCount = outputSampleCount
        self.utteranceStartSample = utteranceStartSample
    }
}

/// Computes exact core/halo frame windows and hop sample slices for any `sample_rate`,
/// `hop_samples`, and `window` geometry declared in `bundle_manifest.json`.
///
/// When `window.halo >= receptive_field_frames`, concatenating the central `core` slices of
/// consecutive windows is mathematically equivalent to running the vocoder on the whole utterance.
public struct VocoderWindowSlicer: Sendable, Equatable {
    public let windowFrames: Int
    public let coreFrames: Int
    public let haloFrames: Int
    public let hopSamples: Int
    public let sampleRate: Int
    public let receptiveFieldFrames: Int

    /// Total PCM samples produced per full `windowFrames` vocoder call (`windowFrames * hopSamples`).
    @inlinable
    public var totalWindowSamples: Int {
        windowFrames * hopSamples
    }

    /// Initialize a slicer directly from `manifest.pipeline.vocoder` and `manifest.audio.sampleRate`.
    ///
    /// - Parameters:
    ///   - config: Validated ``VoiceBundleManifest.VocoderStageConfig``.
    ///   - sampleRate: Output PCM sample rate from `manifest.audio.sample_rate`.
    public init(config: VoiceBundleManifest.VocoderStageConfig, sampleRate: Int) {
        self.windowFrames = config.window.frames
        self.coreFrames = config.window.core
        self.haloFrames = config.window.halo
        self.hopSamples = config.hopSamples
        self.sampleRate = sampleRate
        self.receptiveFieldFrames = config.receptiveFieldFrames
    }

    /// Compute the total number of vocoder window invocations required for `totalFrames`.
    ///
    /// - Parameters:
    ///   - totalFrames: Total acoustic latent or mel frames in the segment.
    /// - Returns: Ceiling division `ceil(totalFrames / coreFrames)`, or `0` if `totalFrames <= 0`.
    @inlinable
    public func windowCount(forTotalFrames totalFrames: Int) -> Int {
        guard totalFrames > 0 else { return 0 }
        return (totalFrames + coreFrames - 1) / coreFrames
    }

    /// Compute exact input/output slice bounds for window `windowIndex` over `totalFrames`.
    ///
    /// - Parameters:
    ///   - windowIndex: Zero-based window index.
    ///   - totalFrames: Total sequence frame length.
    /// - Returns: ``VocoderWindowSlice``, or `nil` if `windowIndex` is out of range.
    @inlinable
    public func slice(at windowIndex: Int, totalFrames: Int) -> VocoderWindowSlice? {
        guard windowIndex >= 0, totalFrames > 0 else { return nil }
        let coreStart = windowIndex * coreFrames
        guard coreStart < totalFrames else { return nil }
        let coreEnd = min(coreStart + coreFrames, totalFrames)
        let validCore = coreEnd - coreStart
        let inputStart = coreStart - haloFrames
        let outOffset = haloFrames * hopSamples
        let outCount = validCore * hopSamples
        let startSample = Int64(coreStart) * Int64(hopSamples)
        return VocoderWindowSlice(
            windowIndex: windowIndex,
            inputStartFrame: inputStart,
            inputFrameCount: windowFrames,
            coreStartFrame: coreStart,
            validCoreFrames: validCore,
            outputSampleOffset: outOffset,
            outputSampleCount: outCount,
            utteranceStartSample: startSample
        )
    }
}

/// Mutable per-utterance execution context passed through ``ModelFamilyPipeline.synthesizeSegment``.
///
/// Bundles preallocated ``ScratchBufferPool``, deterministic PRNGs, cooperative ``GSVCancellationToken``,
/// and ``MemoryBudgetManager`` so every safe point checks both cancellation and memory pressure together.
public struct SynthesisContext<Backend: InferenceBackend> {
    public let utteranceID: UUID
    public let sampleRate: Int
    public let scratchPool: ScratchBufferPool
    public let cancellationToken: GSVCancellationToken
    public let memoryManager: MemoryBudgetManager<Backend>
    public var rng: SplitMix64RNG
    public var noiseRNG: SplitMix64RNG
    public var chunkIndexCounter: Int
    public var emittedSampleOffset: Int64
    public var truncatedSegmentCount: Int

    /// Create a synthesis execution context for one utterance.
    ///
    /// - Parameters:
    ///   - utteranceID: Unique utterance identifier.
    ///   - sampleRate: Output PCM sample rate from `manifest.audio.sample_rate`.
    ///   - scratchPool: Reusable preallocated scratch buffer pool.
    ///   - cancellationToken: Cooperative cancellation token.
    ///   - memoryManager: Budget manager enforcing LRU limits and safe-point pressure reclamation.
    ///   - rng: SplitMix64 PRNG for token sampling.
    ///   - noiseRNG: SplitMix64 PRNG for flow/CFM noise generation.
    public init(
        utteranceID: UUID,
        sampleRate: Int,
        scratchPool: ScratchBufferPool,
        cancellationToken: GSVCancellationToken,
        memoryManager: MemoryBudgetManager<Backend>,
        rng: SplitMix64RNG,
        noiseRNG: SplitMix64RNG
    ) {
        self.utteranceID = utteranceID
        self.sampleRate = sampleRate
        self.scratchPool = scratchPool
        self.cancellationToken = cancellationToken
        self.memoryManager = memoryManager
        self.rng = rng
        self.noiseRNG = noiseRNG
        self.chunkIndexCounter = 0
        self.emittedSampleOffset = 0
        self.truncatedSegmentCount = 0
    }

    /// Unified safe checkpoint invoked at every GPT step, ODE step, vocoder window, and stage boundary.
    ///
    /// Checks cooperative cancellation first, then performs a single lock-free atomic read on
    /// ``MemoryPressureMonitor``; reclamation runs only if a pressure flag is set.
    ///
    /// - Throws: ``GSVError.cancelled`` or ``GSVError.modelUnloadedOnMemoryPressure``.
    @inlinable
    public mutating func checkSafePoint() throws {
        try cancellationToken.throwIfCancelled()
        try memoryManager.checkPressureAndDrainIfNeeded(
            scratchPool: scratchPool,
            cancellationToken: cancellationToken
        )
    }
}

/// Summary metrics returned after a full utterance finishes synthesis.
public struct SynthesisResult: Sendable, Equatable {
    public let utteranceID: UUID
    public let sampleRate: Int
    public let totalSamples: Int64
    public let totalChunks: Int
    public let segmentCount: Int
    public let elapsedSeconds: Double
    public let truncatedSegmentCount: Int

    public var hitMaxStepsWithoutEOS: Bool {
        truncatedSegmentCount > 0
    }

    /// Audio duration in seconds (`totalSamples / sampleRate`).
    public var audioDurationSeconds: Double {
        guard sampleRate > 0 else { return 0.0 }
        return Double(totalSamples) / Double(sampleRate)
    }

    /// Real-time factor (`elapsedSeconds / audioDurationSeconds`); `< 1.0` means faster than real time.
    public var realTimeFactor: Double {
        guard audioDurationSeconds > 0 else { return 0.0 }
        return elapsedSeconds / audioDurationSeconds
    }

    /// Create a synthesis completion summary.
    public init(
        utteranceID: UUID,
        sampleRate: Int,
        totalSamples: Int64,
        totalChunks: Int,
        segmentCount: Int,
        elapsedSeconds: Double,
        truncatedSegmentCount: Int = 0
    ) {
        self.utteranceID = utteranceID
        self.sampleRate = sampleRate
        self.totalSamples = totalSamples
        self.totalChunks = totalChunks
        self.segmentCount = segmentCount
        self.elapsedSeconds = elapsedSeconds
        self.truncatedSegmentCount = truncatedSegmentCount
    }
}

/// Architecture family pipeline contract (e.g. `VITSPipeline<Backend>` or `CFMPipeline<Backend>`).
///
/// Generic over `Backend: InferenceBackend` so Swift specializes the entire hot path per backend
/// without existential `any` boxing or virtual dispatch.
public protocol ModelFamilyPipeline: Sendable {
    associatedtype Backend: InferenceBackend
    associatedtype Frontend: TextFrontend

    /// Architecture family identifier (`gsv-vits` or `gsv-cfm`).
    static var familyID: ModelFamilyID { get }

    /// Bundle manifest backing this pipeline.
    var manifest: VoiceBundleManifest { get }
    /// Root `.gsvbundle` directory URL.
    var bundleURL: URL { get }
    /// Concrete backend instance used for tensor/model operations.
    var backend: Backend { get }
    /// Language frontend validated against `manifest.frontend`.
    var frontend: Frontend { get }
    /// Memory budget manager shared across stages.
    var memoryManager: MemoryBudgetManager<Backend> { get }
    /// Memory-mapped voice prompt store.
    var voiceStore: VoicePromptStore { get }

    /// Synthesize one phoneme segment, invoking `emit` synchronously as each ``AudioChunk`` completes.
    ///
    /// - Parameters:
    ///   - segment: Borrowed ``FrontendSegment`` containing phoneme IDs.
    ///   - voice: Borrowed memory-mapped ``VoicePrompt``.
    ///   - context: Mutable per-utterance ``SynthesisContext``.
    ///   - emit: Synchronous streaming callback invoked per produced ``AudioChunk``.
    /// - Throws: ``GSVError`` on cancellation, memory pressure unload, or backend failure.
    func synthesizeSegment(
        _ segment: borrowing FrontendSegment,
        voice: borrowing VoicePrompt,
        context: inout SynthesisContext<Backend>,
        emit: (borrowing AudioChunk) throws -> Void
    ) throws

    func drainBackgroundWork()
}

public extension ModelFamilyPipeline {
    func drainBackgroundWork() {}
}

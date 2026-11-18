import Foundation
import GSVRuntime

/// Deterministic mock ``TextFrontend`` emitting fixed phoneme sequences for unit tests.
public struct MockTextFrontend: TextFrontend {
    public let frontendID: String
    public let symbolSet: String
    public let phonesPerSegment: Int

    /// Create a mock language frontend matching a manifest's `frontend` descriptor.
    ///
    /// - Parameters:
    ///   - frontendID: Frontend identifier matching `manifest.frontend.id`.
    ///   - symbolSet: Symbol set identifier matching `manifest.frontend.symbol_set`.
    ///   - phonesPerSegment: Number of synthetic phoneme IDs emitted per text segment.
    public init(
        frontendID: String = "ja-openjtalk",
        symbolSet: String = "gsv-symbols-v2",
        phonesPerSegment: Int = 12
    ) {
        self.frontendID = frontendID
        self.symbolSet = symbolSet
        self.phonesPerSegment = max(1, phonesPerSegment)
    }

    /// Split non-empty text by newline or sentence punctuation into deterministic ``FrontendSegment`` items.
    public func process(text: String) throws -> [FrontendSegment] {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [] }
        let parts = trimmed
            .split(whereSeparator: { $0 == "\n" || $0 == "|" })
            .map { String($0).trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }

        return parts.enumerated().map { idx, part in
            var ids: [Int32] = []
            ids.reserveCapacity(phonesPerSegment)
            for p in 0..<phonesPerSegment {
                ids.append(Int32(((idx + 1) * 13 + p * 7) % 200 + 1))
            }
            return FrontendSegment(phoneIDs: ids, text: part, language: "ja")
        }
    }
}

/// Sample statically specialized ``ModelFamilyPipeline`` built exclusively on immutable `GSVRuntime` primitives.
///
/// Exercises:
/// - Load-time compatibility checks (``BackendValidator``, ``FrontendValidator``) and bucket table resolution.
/// - Cooperative cancellation + atomic memory-pressure safe points inside GPT decode and vocoder windows.
/// - Zero-allocation ``SplitMix64Sampler`` + ``ScratchBufferPool`` reuse inside `autoreleasepool`.
/// - ``MemoryBudgetManager`` bucket pinning + LRU residency + KV state lifecycle.
/// - ``VocoderWindowSlicer`` windowed streaming for any `sample_rate` and `hop_samples`.
public struct MockFamilyPipeline<Backend: InferenceBackend, Frontend: TextFrontend>: ModelFamilyPipeline {
    public static var familyID: ModelFamilyID { .gsvVITS }

    public let manifest: VoiceBundleManifest
    public let bundleURL: URL
    public let backend: Backend
    public let frontend: Frontend
    public let memoryManager: MemoryBudgetManager<Backend>
    public let voiceStore: VoicePromptStore

    private let semanticSpec: VoiceBundleManifest.SemanticStageConfig
    private let semanticArtifact: VoiceBundleManifest.ArtifactSpec
    private let acousticArtifact: VoiceBundleManifest.ArtifactSpec
    private let vocoderArtifact: VoiceBundleManifest.ArtifactSpec
    private let prefillBuckets: BucketSelector
    private let acousticBuckets: BucketSelector
    private let flowBuckets: BucketSelector
    private let vocoderSlicer: VocoderWindowSlicer
    private let samplerConfig: SamplerConfig
    private let latentFramesPerCode: Int
    private let latentChannels: Int
    private let vocabSize: Int

    /// Initialize a statically specialized mock VITS-shaped pipeline from a validated manifest.
    ///
    /// - Parameters:
    ///   - manifest: Validated ``VoiceBundleManifest`` (`gsv-vits` family).
    ///   - bundleURL: Bundle root URL outside the git repo.
    ///   - backend: Concrete ``InferenceBackend``.
    ///   - frontend: Concrete ``TextFrontend``.
    ///   - memoryManager: Budget manager governing bucket LRU and pressure reclamation.
    ///   - latentChannels: Latent channel width matching the test backend (default `8`).
    /// - Throws: ``GSVError`` on incompatible backend/frontend or missing manifest artifacts.
    public init(
        manifest: VoiceBundleManifest,
        bundleURL: URL,
        backend: Backend,
        frontend: Frontend,
        memoryManager: MemoryBudgetManager<Backend>,
        latentChannels: Int = 8
    ) throws {
        try BackendValidator.validateCompatibility(manifest: manifest, backendType: Backend.self)
        try FrontendValidator.validateCompatibility(manifest: manifest, frontend: frontend)

        guard case .vits(let vitsConfig) = manifest.pipeline else {
            throw GSVError.manifestValidationFailed(["MockFamilyPipeline requires a gsv-vits manifest"])
        }
        guard let semArt = manifest.artifacts[vitsConfig.semantic.artifact],
              let acArt = manifest.artifacts[vitsConfig.acoustic.artifact],
              let vocArt = manifest.artifacts[vitsConfig.vocoder.artifact] else {
            throw GSVError.manifestValidationFailed(["Missing required artifact in manifest"])
        }

        self.manifest = manifest
        self.bundleURL = bundleURL
        self.backend = backend
        self.frontend = frontend
        self.memoryManager = memoryManager
        self.voiceStore = VoicePromptStore(bundleURL: bundleURL, manifest: manifest)

        self.semanticSpec = vitsConfig.semantic
        self.semanticArtifact = semArt
        self.acousticArtifact = acArt
        self.vocoderArtifact = vocArt
        self.prefillBuckets = BucketSelector(
            capacities: vitsConfig.semantic.prefillBuckets,
            functionTemplate: vitsConfig.semantic.functions.prefill
        )
        self.acousticBuckets = BucketSelector(
            capacities: vitsConfig.acoustic.buckets,
            functionTemplate: vitsConfig.acoustic.functions.prior
        )
        self.flowBuckets = BucketSelector(
            capacities: vitsConfig.acoustic.buckets,
            functionTemplate: vitsConfig.acoustic.functions.flow
        )
        self.vocoderSlicer = VocoderWindowSlicer(
            config: vitsConfig.vocoder,
            sampleRate: manifest.audio.sampleRate
        )
        self.samplerConfig = SamplerConfig(
            from: vitsConfig.semantic,
            minTokens: 4,
            defaultRepetitionPenalty: 1.35
        )
        self.latentFramesPerCode = vitsConfig.acoustic.latentFramesPerCode
        self.latentChannels = latentChannels
        self.vocabSize = vitsConfig.semantic.vocabSize ?? 1025
    }

    /// Run one full segment synthesis through GPT semantic -> bucketed acoustic -> windowed vocoder.
    public func synthesizeSegment(
        _ segment: borrowing FrontendSegment,
        voice: borrowing VoicePrompt,
        context: inout SynthesisContext<Backend>,
        emit: (borrowing AudioChunk) throws -> Void
    ) throws {
        try context.checkSafePoint()

        // Stage 1: Autoregressive GPT prefill + step loop using pinned KV state and zero-allocation sampling.
        let kvCap = semanticArtifact.state?.kvCapacity ?? 1024
        let kvDType = semanticArtifact.state?.dtype ?? .fp16

        var generatedCodes: [Int32] = []
        generatedCodes.reserveCapacity(min(128, semanticSpec.maxNewTokens))

        var promptTokenCount = segment.phoneIDs.count
        if let promptCodesDesc = voice.descriptor(for: "prompt_codes") {
            promptTokenCount += promptCodesDesc.elementCount
        }
        let prefillBucket = try prefillBuckets.select(forLength: promptTokenCount)

        // Preallocate reusable input/output tensors once outside the GPT decode loop.
        var prefillInput = try backend.makeTensor(shape: [1, prefillBucket.capacity], dtype: .int32)
        try segment.phoneIDs.withUnsafeBufferPointer { buf in
            try backend.writeInt32(buf, into: &prefillInput)
        }
        let stepInput = try backend.makeTensor(shape: [1, 1], dtype: .int32)
        let logitsOut = try backend.makeTensor(shape: [1, vocabSize], dtype: .float32)
        var stepInputs = [stepInput]
        let prefillInputs = [prefillInput]
        var logitsOutputs = [logitsOut]

        var singleTokenBuffer: [Int32] = [0]

        try memoryManager.withPinnedKVState(
            artifact: semanticArtifact,
            bundleURL: bundleURL,
            capacity: kvCap,
            dtype: kvDType,
            backend: backend
        ) { kvState in
            // Prefill step under pinned prefill bucket.
            try memoryManager.withPinnedBucket(
                stageID: "semantic_prefill",
                artifact: semanticArtifact,
                bundleURL: bundleURL,
                functionName: prefillBucket.functionName,
                computeUnits: semanticArtifact.computeUnits,
                backend: backend
            ) { prefillFn in
                try MemoryBudgetManager<Backend>.withAutoreleasePool {
                    try prefillFn.invoke(inputs: prefillInputs, state: kvState, outputs: &logitsOutputs)
                }
            }

            // Prewarm predicted acoustic bucket on background check if headroom allows.
            if let predicted = acousticBuckets.predictBucket(forEstimatedLength: max(segment.phoneIDs.count, 32)) {
                _ = try? memoryManager.prewarmBucketIfPermitted(
                    stageID: "acoustic",
                    artifact: acousticArtifact,
                    bundleURL: bundleURL,
                    functionName: predicted.functionName,
                    computeUnits: acousticArtifact.computeUnits,
                    backend: backend,
                    estimatedBytes: acousticArtifact.bytes
                )
            }

            // Autoregressive decode loop: sample first token from prefill logits, then invoke `step`.
            let maxSteps = semanticSpec.maxNewTokens
            for stepIndex in 0..<maxSteps {
                try context.checkSafePoint()

                if stepIndex > 0 {
                    try memoryManager.withPinnedBucket(
                        stageID: "semantic_step",
                        artifact: semanticArtifact,
                        bundleURL: bundleURL,
                        functionName: semanticSpec.functions.step,
                        computeUnits: semanticArtifact.computeUnits,
                        backend: backend
                    ) { stepFn in
                        try MemoryBudgetManager<Backend>.withAutoreleasePool {
                            try stepFn.invoke(inputs: stepInputs, state: kvState, outputs: &logitsOutputs)
                        }
                    }
                }

                let sampled = try context.scratchPool.withIOFloatBuffer(count: vocabSize) { hostLogits in
                    let readCount = try backend.readFloat32(from: logitsOutputs[0], into: hostLogits)
                    let logitsSlice = UnsafeBufferPointer(start: hostLogits.baseAddress, count: readCount)
                    return try generatedCodes.withUnsafeBufferPointer { historyBuf in
                        try SplitMix64Sampler.sampleToken(
                            logits: logitsSlice,
                            history: historyBuf,
                            iteration: stepIndex,
                            config: samplerConfig,
                            scratch: context.scratchPool,
                            rng: &context.rng
                        )
                    }
                }

                if sampled.finished {
                    break
                }
                generatedCodes.append(sampled.token)
                singleTokenBuffer[0] = sampled.token
                try singleTokenBuffer.withUnsafeBufferPointer { tokBuf in
                    try backend.writeInt32(tokBuf, into: &stepInputs[0])
                }
            }
        }

        if generatedCodes.isEmpty {
            return
        }

        // Stage 2: Bucketed acoustic synthesis (`max(codes, phones)`).
        try context.checkSafePoint()
        let bucketKeyLen = max(generatedCodes.count, segment.phoneIDs.count)
        let priorBucket = try acousticBuckets.select(forLength: bucketKeyLen)
        let flowBucket = try flowBuckets.select(forLength: bucketKeyLen)
        let totalLatentFrames = generatedCodes.count * latentFramesPerCode

        var codeTensor = try backend.makeTensor(shape: [1, priorBucket.capacity], dtype: .int32)
        try generatedCodes.withUnsafeBufferPointer { buf in
            try backend.writeInt32(buf, into: &codeTensor)
        }
        let latentOut = try backend.makeTensor(
            shape: [1, latentChannels, totalLatentFrames],
            dtype: .float32
        )
        let acousticInputs = [codeTensor]
        var acousticOutputs = [latentOut]

        try memoryManager.withPinnedBucket(
            stageID: "acoustic",
            artifact: acousticArtifact,
            bundleURL: bundleURL,
            functionName: priorBucket.functionName,
            computeUnits: acousticArtifact.computeUnits,
            backend: backend
        ) { priorFn in
            try MemoryBudgetManager<Backend>.withAutoreleasePool {
                try priorFn.invoke(inputs: acousticInputs, state: nil, outputs: &acousticOutputs)
            }
        }

        // Stage 3: Windowed masked vocoder streaming (`W = core + 2 * halo`).
        let vocoderFnName = manifest.pipeline.vocoder.function ?? "vocoder"
        var windowInput = try backend.makeTensor(
            shape: [1, latentChannels, vocoderSlicer.windowFrames],
            dtype: .float32
        )
        let windowOutput = try backend.makeTensor(
            shape: [1, 1, vocoderSlicer.totalWindowSamples],
            dtype: .float32
        )
        var vocoderOutputs = [windowOutput]
        let windowCount = vocoderSlicer.windowCount(forTotalFrames: totalLatentFrames)

        _ = flowBucket

        try memoryManager.withPinnedBucket(
            stageID: "vocoder",
            artifact: vocoderArtifact,
            bundleURL: bundleURL,
            functionName: vocoderFnName,
            computeUnits: vocoderArtifact.computeUnits,
            backend: backend
        ) { vocoderFn in
            for winIdx in 0..<windowCount {
                try context.checkSafePoint()
                guard let slice = vocoderSlicer.slice(at: winIdx, totalFrames: totalLatentFrames) else {
                    continue
                }

                // [1, C, T_total] -> [1, C, W]: slice window with halo zero-padding at utterance edges.
                try backend.copyFrameWindow(
                    from: acousticOutputs[0],
                    axis: 2,
                    startFrame: slice.inputStartFrame,
                    frameCount: slice.inputFrameCount,
                    into: &windowInput
                )

                try MemoryBudgetManager<Backend>.withAutoreleasePool {
                    try vocoderFn.invoke(inputs: [windowInput], state: nil, outputs: &vocoderOutputs)
                }

                // Extract central core samples `[halo * hop ..< (halo + validCore) * hop]`.
                let pcmChunkSamples: [Float] = try context.scratchPool.withIOFloatBuffer(
                    count: vocoderSlicer.totalWindowSamples
                ) { hostWindowPCM in
                    _ = try backend.readFloat32(from: vocoderOutputs[0], into: hostWindowPCM)
                    let start = slice.outputSampleOffset
                    let end = start + slice.outputSampleCount
                    return Array(hostWindowPCM[start..<end])
                }

                let chunk = AudioChunk(
                    utteranceID: context.utteranceID,
                    index: context.chunkIndexCounter,
                    startSample: context.emittedSampleOffset,
                    sampleRate: context.sampleRate,
                    samples: pcmChunkSamples
                )
                try emit(chunk)
                context.chunkIndexCounter += 1
                context.emittedSampleOffset += Int64(pcmChunkSamples.count)
            }
        }
    }

    /// Reference helper running the mock vocoder in a single whole-utterance pass padded by `halo`
    /// on both sides so unit tests can assert `windowed == wholeUtterance` seam equivalence.
    ///
    /// - Parameters:
    ///   - totalFrames: Total synthetic latent frame count.
    /// - Returns: Concatenated PCM samples from both windowed slicing and single-shot padded vocoding.
    /// - Throws: ``GSVError`` if backend tensor or vocoder invocation fails.
    public func compareWindowedVsWholeUtteranceVocoder(
        totalFrames: Int
    ) throws -> (windowed: [Float], wholeUtterance: [Float]) {
        let halo = vocoderSlicer.haloFrames
        let hop = vocoderSlicer.hopSamples
        let vocFnName = manifest.pipeline.vocoder.function ?? "vocoder"

        // Build deterministic synthetic latent [1, C, totalFrames].
        var sourceLatent = try backend.makeTensor(shape: [1, latentChannels, totalFrames], dtype: .float32)
        var rawLatent = [Float](repeating: 0, count: latentChannels * totalFrames)
        for c in 0..<latentChannels {
            for f in 0..<totalFrames {
                rawLatent[c * totalFrames + f] = 0.35 * sin(Float(f + 1) * 0.19 + Float(c) * 0.41)
            }
        }
        try rawLatent.withUnsafeBufferPointer { buf in
            try backend.writeFloat32(buf, into: &sourceLatent)
        }

        let vocoderFn = try backend.loadFunction(
            artifact: vocoderArtifact,
            bundleURL: bundleURL,
            functionName: vocFnName,
            computeUnits: vocoderArtifact.computeUnits
        )

        // 1. Whole-utterance pass on `[ -halo ..< totalFrames + halo )`.
        let paddedFrames = totalFrames + 2 * halo
        var wholeInput = try backend.makeTensor(shape: [1, latentChannels, paddedFrames], dtype: .float32)
        try backend.copyFrameWindow(
            from: sourceLatent,
            axis: 2,
            startFrame: -halo,
            frameCount: paddedFrames,
            into: &wholeInput
        )
        var wholeOutputs = [try backend.makeTensor(shape: [1, 1, paddedFrames * hop], dtype: .float32)]
        try vocoderFn.invoke(inputs: [wholeInput], state: nil, outputs: &wholeOutputs)

        var wholeHost = [Float](repeating: 0, count: paddedFrames * hop)
        _ = try wholeHost.withUnsafeMutableBufferPointer { dst in
            try backend.readFloat32(from: wholeOutputs[0], into: dst)
        }
        let wholeTrimmed = Array(wholeHost[(halo * hop)..<((halo + totalFrames) * hop)])

        // 2. Windowed pass using `VocoderWindowSlicer`.
        var winInput = try backend.makeTensor(shape: [1, latentChannels, vocoderSlicer.windowFrames], dtype: .float32)
        var winOutputs = [try backend.makeTensor(shape: [1, 1, vocoderSlicer.totalWindowSamples], dtype: .float32)]
        var winHost = [Float](repeating: 0, count: vocoderSlicer.totalWindowSamples)
        var windowedConcat: [Float] = []
        windowedConcat.reserveCapacity(totalFrames * hop)

        let count = vocoderSlicer.windowCount(forTotalFrames: totalFrames)
        for winIdx in 0..<count {
            guard let slice = vocoderSlicer.slice(at: winIdx, totalFrames: totalFrames) else { continue }
            try backend.copyFrameWindow(
                from: sourceLatent,
                axis: 2,
                startFrame: slice.inputStartFrame,
                frameCount: slice.inputFrameCount,
                into: &winInput
            )
            try vocoderFn.invoke(inputs: [winInput], state: nil, outputs: &winOutputs)
            _ = try winHost.withUnsafeMutableBufferPointer { dst in
                try backend.readFloat32(from: winOutputs[0], into: dst)
            }
            windowedConcat.append(
                contentsOf: winHost[slice.outputSampleOffset..<(slice.outputSampleOffset + slice.outputSampleCount)]
            )
        }

        return (windowedConcat, wholeTrimmed)
    }
}

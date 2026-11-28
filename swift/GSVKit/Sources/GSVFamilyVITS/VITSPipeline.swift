import Foundation
import GSVRuntime
import os

public final class VITSPipeline<Backend: InferenceBackend, Frontend: TextFrontend>: ModelFamilyPipeline, @unchecked Sendable {
    public static var familyID: ModelFamilyID { .gsvVITS }

    public let manifest: VoiceBundleManifest
    public let bundleURL: URL
    public let backend: Backend
    public let frontend: Frontend
    public let memoryManager: MemoryBudgetManager<Backend>
    public let voiceStore: VoicePromptStore

    @usableFromInline internal let semanticArtifact: VoiceBundleManifest.ArtifactSpec
    @usableFromInline internal let acousticArtifact: VoiceBundleManifest.ArtifactSpec
    @usableFromInline internal let vocoderArtifact: VoiceBundleManifest.ArtifactSpec
    @usableFromInline internal let prefillBuckets: BucketSelector
    @usableFromInline internal let priorBuckets: BucketSelector
    @usableFromInline internal let flowBuckets: BucketSelector
    @usableFromInline internal let vocoderSlicer: VocoderWindowSlicer
    @usableFromInline internal let samplerConfig: SamplerConfig
    @usableFromInline internal let stepFunctionName: String
    @usableFromInline internal let vocoderFunctionName: String
    @usableFromInline internal let kvCapacity: Int
    @usableFromInline internal let kvDType: StateDType
    @usableFromInline internal let vocabSize: Int
    @usableFromInline internal let maxNewTokens: Int
    @usableFromInline internal let maxAcousticBucket: Int
    @usableFromInline internal let latentFramesPerCode: Int
    @usableFromInline internal let prewarmEnabled: Bool
    @usableFromInline internal let interSegmentSilenceSeconds: Double

    @usableFromInline internal let promptPhoneIDsKey: String
    @usableFromInline internal let promptCodesKey: String
    @usableFromInline internal let geKey: String
    @usableFromInline internal let geTextKey: String

    @usableFromInline internal let semanticPrefillStageID = "semantic_prefill"
    @usableFromInline internal let semanticStepStageID = "semantic_step"
    @usableFromInline internal let acousticPriorStageID = "acoustic_prior"
    @usableFromInline internal let acousticFlowStageID = "acoustic_flow"
    @usableFromInline internal let vocoderStageID = "vocoder"

    private static var defaultKVCapacity: Int { 1024 }

    @usableFromInline internal let latentChannelsLock: OSAllocatedUnfairLock<Int?>
    private let prewarmQueue = DispatchQueue(label: "com.gsvkit.vits.prewarm", qos: .utility)

    public init(
        manifest: VoiceBundleManifest,
        bundleURL: URL,
        backend: Backend,
        frontend: Frontend,
        memoryManager: MemoryBudgetManager<Backend>? = nil,
        voiceStore: VoicePromptStore? = nil,
        latentChannels: Int? = nil,
        interSegmentSilenceSeconds: Double = 0.0,
        minTokens: Int = 11
    ) throws {
        guard manifest.family.id == .gsvVITS else {
            throw GSVError.manifestValidationFailed([
                "VITSPipeline requires family 'gsv-vits', got '\(manifest.family.id.rawValue)'",
            ])
        }
        try BackendValidator.validateCompatibility(manifest: manifest, backendType: Backend.self)
        try FrontendValidator.validateCompatibility(manifest: manifest, frontend: frontend)

        guard case .vits(let vitsConfig) = manifest.pipeline else {
            throw GSVError.manifestValidationFailed(["Manifest pipeline configuration is not gsv-vits"])
        }
        guard let semArt = manifest.artifacts[vitsConfig.semantic.artifact],
              let acArt = manifest.artifacts[vitsConfig.acoustic.artifact],
              let vocArt = manifest.artifacts[vitsConfig.vocoder.artifact] else {
            throw GSVError.manifestValidationFailed(["Missing semantic, acoustic, or vocoder artifact in manifest"])
        }

        let requiredVoiceKeys = ["prompt_phone_ids", "prompt_codes", "ge", "ge_text"]
        let missingVoiceKeys = requiredVoiceKeys.filter { manifest.voices.tensorSchema[$0] == nil }
        if !missingVoiceKeys.isEmpty {
            throw GSVError.manifestValidationFailed([
                "Missing required VITS voice tensor schema keys: \(missingVoiceKeys.joined(separator: ", "))",
            ])
        }
        if let latentChannels, latentChannels <= 0 {
            throw GSVError.invalidTensorShape("latentChannels must be positive, got \(latentChannels)")
        }

        self.manifest = manifest
        self.bundleURL = bundleURL
        self.backend = backend
        self.frontend = frontend
        self.memoryManager = memoryManager ?? MemoryBudgetManager(policy: manifest.memoryPolicy)
        self.voiceStore = voiceStore ?? VoicePromptStore(bundleURL: bundleURL, manifest: manifest)

        self.semanticArtifact = semArt
        self.acousticArtifact = acArt
        self.vocoderArtifact = vocArt
        self.prefillBuckets = BucketSelector(
            capacities: vitsConfig.semantic.prefillBuckets,
            functionTemplate: vitsConfig.semantic.functions.prefill
        )
        self.priorBuckets = BucketSelector(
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
            minTokens: minTokens,
            defaultRepetitionPenalty: 1.35
        )
        self.stepFunctionName = vitsConfig.semantic.functions.step
        self.vocoderFunctionName = vitsConfig.vocoder.function ?? "main"
        self.kvCapacity = semArt.state?.kvCapacity ?? Self.defaultKVCapacity
        self.kvDType = semArt.state?.dtype ?? .fp16
        self.vocabSize = vitsConfig.semantic.vocabSize ?? (vitsConfig.semantic.eosToken + 1)
        self.maxNewTokens = vitsConfig.semantic.maxNewTokens
        self.maxAcousticBucket = vitsConfig.acoustic.buckets.last ?? vitsConfig.semantic.maxNewTokens
        self.latentFramesPerCode = vitsConfig.acoustic.latentFramesPerCode
        self.prewarmEnabled = manifest.memoryPolicy.prewarm.enabled
        self.interSegmentSilenceSeconds = max(0.0, interSegmentSilenceSeconds)

        self.promptPhoneIDsKey = "prompt_phone_ids"
        self.promptCodesKey = "prompt_codes"
        self.geKey = "ge"
        self.geTextKey = "ge_text"
        self.latentChannelsLock = OSAllocatedUnfairLock(initialState: latentChannels)
    }

    public static var defaultMaxTokensPerPhone: Double { 2.5 }
    public static var minimumSafeTargetPhones: Int { 16 }

    public static func safeMaxTargetPhones(
        manifest: VoiceBundleManifest,
        promptPhoneCount: Int,
        promptCodeCount: Int,
        maxTokensPerPhone: Double = defaultMaxTokensPerPhone
    ) -> Int {
        guard maxTokensPerPhone.isFinite, maxTokensPerPhone > 0 else { return 0 }
        guard case .vits(let cfg) = manifest.pipeline else { return 0 }
        let refTotal = max(0, promptPhoneCount) + max(0, promptCodeCount)
        let maxPrefill = cfg.semantic.prefillBuckets.max() ?? 0
        let maxAcoustic = cfg.acoustic.buckets.max() ?? cfg.semantic.maxNewTokens
        let kvCap = manifest.artifacts[cfg.semantic.artifact]?.state?.kvCapacity ?? Self.defaultKVCapacity

        let wallPrefill = maxPrefill - refTotal
        let wallKV = clampedFloorInt(Double(kvCap - refTotal) / (1.0 + maxTokensPerPhone))
        let wallAcoustic = clampedFloorInt(Double(maxAcoustic) / maxTokensPerPhone)
        let wallMaxNew = clampedFloorInt(Double(cfg.semantic.maxNewTokens) / maxTokensPerPhone)
        return max(0, min(wallPrefill, min(wallKV, min(wallAcoustic, wallMaxNew))))
    }

    public func safeMaxTargetPhones(
        promptPhoneCount: Int,
        promptCodeCount: Int,
        maxTokensPerPhone: Double = defaultMaxTokensPerPhone
    ) -> Int {
        Self.safeMaxTargetPhones(
            manifest: manifest,
            promptPhoneCount: promptPhoneCount,
            promptCodeCount: promptCodeCount,
            maxTokensPerPhone: maxTokensPerPhone
        )
    }

    private static func clampedFloorInt(_ value: Double) -> Int {
        guard value.isFinite, value > 0 else { return 0 }
        let floored = floor(value)
        if floored >= Double(Int.max) {
            return Int.max
        }
        return Int(floored)
    }

    public static func maxTargetPhones(
        manifest: VoiceBundleManifest,
        promptPhoneCount: Int,
        promptCodeCount: Int,
        minGenerationSteps: Int = 16
    ) -> Int {
        guard case .vits(let vitsConfig) = manifest.pipeline else { return 0 }
        let refTotal = max(0, promptPhoneCount) + max(0, promptCodeCount)
        let minSteps = max(0, minGenerationSteps)
        let maxAcousticBucket = vitsConfig.acoustic.buckets.max() ?? vitsConfig.semantic.maxNewTokens
        let maxPrefillBucket = vitsConfig.semantic.prefillBuckets.max() ?? 0
        let kvCapacity = manifest.artifacts[vitsConfig.semantic.artifact]?.state?.kvCapacity ?? Self.defaultKVCapacity
        let budget = min(
            maxAcousticBucket,
            min(maxPrefillBucket - refTotal, kvCapacity - refTotal - minSteps)
        )
        return max(0, budget)
    }

    public func maxTargetPhones(for voice: VoicePrompt, minGenerationSteps: Int = 16) throws -> Int {
        let promptPhoneCount = try voice.withInt32Tensor(promptPhoneIDsKey) { buf, _ in buf.count }
        let promptCodeCount = try voice.withInt32Tensor(promptCodesKey) { buf, _ in buf.count }
        return Self.maxTargetPhones(
            manifest: manifest,
            promptPhoneCount: promptPhoneCount,
            promptCodeCount: promptCodeCount,
            minGenerationSteps: minGenerationSteps
        )
    }

    public func drainBackgroundWork() {
        prewarmQueue.sync {}
    }

    internal func waitForPendingPrewarmForTesting() {
        drainBackgroundWork()
    }

    @inlinable
    public func synthesizeSegment(
        _ segment: borrowing FrontendSegment,
        voice: borrowing VoicePrompt,
        context: inout SynthesisContext<Backend>,
        emit: (borrowing AudioChunk) throws -> Void
    ) throws {
        try context.checkSafePoint()
        guard !segment.phoneIDs.isEmpty else { return }

        let segmentPrewarmToken = GSVCancellationToken()
        defer { segmentPrewarmToken.cancel() }

        let (tokenHistory, promptCodeCount) = try runSemanticStage(
            segment: segment,
            voice: voice,
            context: &context,
            segmentPrewarmToken: segmentPrewarmToken
        )
        let generatedCount = tokenHistory.count - promptCodeCount
        guard generatedCount > 0 else { return }

        try context.checkSafePoint()
        let (latent, interChannels, validFrames, geTensor) = try runAcousticStage(
            tokenHistory: tokenHistory,
            promptCodeCount: promptCodeCount,
            generatedCount: generatedCount,
            targetPhones: segment.phoneIDs,
            voice: voice,
            context: &context
        )
        segmentPrewarmToken.cancel()

        try context.checkSafePoint()
        try runVocoderStage(
            latent: latent,
            geTensor: geTensor,
            interChannels: interChannels,
            validFrames: validFrames,
            context: &context,
            emit: emit
        )
    }

    @usableFromInline
    internal func runSemanticStage(
        segment: borrowing FrontendSegment,
        voice: borrowing VoicePrompt,
        context: inout SynthesisContext<Backend>,
        segmentPrewarmToken: GSVCancellationToken
    ) throws -> (history: ContiguousArray<Int32>, promptCodeCount: Int) {
        let promptPhoneCount = try voice.withInt32Tensor(promptPhoneIDsKey) { buf, _ in buf.count }
        let promptCodeCount = try voice.withInt32Tensor(promptCodesKey) { buf, _ in buf.count }
        let textLen = promptPhoneCount + segment.phoneIDs.count
        let l0 = textLen + promptCodeCount
        guard l0 > 0 else { return (ContiguousArray<Int32>(), 0) }

        let prefillBucket = try prefillBuckets.select(forLength: l0)
        let bucketCap = prefillBucket.capacity
        let kvRemaining = max(0, kvCapacity - l0)
        let maxSteps = min(maxNewTokens, min(kvRemaining, maxAcousticBucket))
        if maxSteps <= 0 {
            if !segment.phoneIDs.isEmpty {
                throw GSVError.backendFailure(
                    "Semantic KV capacity exhausted before generation: l0=\(l0) (promptPhones=\(promptPhoneCount), targetPhones=\(segment.phoneIDs.count), promptCodes=\(promptCodeCount)), kvCapacity=\(kvCapacity), maxNewTokens=\(maxNewTokens), maxAcousticBucket=\(maxAcousticBucket)"
                )
            }
            return (ContiguousArray<Int32>(), promptCodeCount)
        }

        var tokenIDsTensor = try backend.makeTensor(shape: [1, bucketCap], dtype: .int32)
        var posIDsTensor = try backend.makeTensor(shape: [1, bucketCap], dtype: .int32)
        var isAudioTensor = try backend.makeTensor(shape: [1, bucketCap], dtype: .float32)
        var attentionBiasTensor = try backend.makeTensor(shape: [1, 1, bucketCap, bucketCap], dtype: .float32)
        var logitPosTensor = try backend.makeTensor(shape: [1], dtype: .int32)

        // Pre-size tokenHistory once before decode so per-step appends perform zero heap allocations
        // and stay immune to scratchPool.shrink() under warning memory pressure.
        var tokenHistory = ContiguousArray<Int32>()
        tokenHistory.reserveCapacity(promptCodeCount + maxSteps)

        try context.scratchPool.withIOInt32Buffer(count: bucketCap) { i32Buf in
            guard let base = i32Buf.baseAddress else { return }
            memset(base, 0, bucketCap * MemoryLayout<Int32>.stride)

            try voice.withInt32Tensor(promptPhoneIDsKey) { refPhones, _ in
                if let src = refPhones.baseAddress, refPhones.count > 0 {
                    base.update(from: src, count: refPhones.count)
                }
            }
            segment.phoneIDs.withUnsafeBufferPointer { targetPhones in
                if let src = targetPhones.baseAddress, targetPhones.count > 0 {
                    base.advanced(by: promptPhoneCount).update(from: src, count: targetPhones.count)
                }
            }
            try voice.withInt32Tensor(promptCodesKey) { refCodes, _ in
                if let src = refCodes.baseAddress, refCodes.count > 0 {
                    base.advanced(by: textLen).update(from: src, count: refCodes.count)
                    for idx in 0..<refCodes.count {
                        tokenHistory.append(src[idx])
                    }
                }
            }
            try backend.writeInt32(UnsafeBufferPointer(i32Buf), into: &tokenIDsTensor)

            memset(base, 0, bucketCap * MemoryLayout<Int32>.stride)
            for idx in 0..<textLen {
                base[idx] = Int32(idx)
            }
            for idx in 0..<promptCodeCount {
                base[textLen + idx] = Int32(idx)
            }
            try backend.writeInt32(UnsafeBufferPointer(i32Buf), into: &posIDsTensor)
        }

        try context.scratchPool.withIOFloatBuffer(count: bucketCap) { f32Buf in
            guard let base = f32Buf.baseAddress else { return }
            memset(base, 0, bucketCap * MemoryLayout<Float>.stride)
            for idx in textLen..<l0 {
                base[idx] = 1.0
            }
            try backend.writeFloat32(UnsafeBufferPointer(f32Buf), into: &isAudioTensor)
        }

        try context.scratchPool.withIOFloatBuffer(count: bucketCap * bucketCap) { biasBuf in
            try VITSAttentionBias.fillPrefillAttentionBias(
                textLength: textLen,
                promptLength: promptCodeCount,
                bucket: bucketCap,
                into: biasBuf
            )
            try backend.writeFloat32(UnsafeBufferPointer(biasBuf), into: &attentionBiasTensor)
        }

        var logitPosScalar = Int32(l0 - 1)
        try withUnsafePointer(to: &logitPosScalar) { ptr in
            try backend.writeInt32(UnsafeBufferPointer(start: ptr, count: 1), into: &logitPosTensor)
        }

        let prefillInputs = [
            tokenIDsTensor,
            posIDsTensor,
            isAudioTensor,
            attentionBiasTensor,
            logitPosTensor,
        ]
        var stepInputs = [
            try backend.makeTensor(shape: [1, 1], dtype: .int32),
            try backend.makeTensor(shape: [1], dtype: .int32),
            try backend.makeTensor(shape: [1], dtype: .int32),
        ]
        var logitsOutputs = [try backend.makeTensor(shape: [1, vocabSize], dtype: .float32)]

        // Pre-warm scratch capacities before entering the zero-allocation decode loop.
        let scratch = context.scratchPool
        scratch.ensureVocabCapacity(vocabSize, requiredTopK: samplerConfig.topK)
        scratch.withIOFloatBuffer(count: vocabSize) { _ in }

        let semanticStageToken = GSVCancellationToken()
        defer { semanticStageToken.cancel() }

        var hitEOS = false

        // Pin semantic/step before creating KV state so CoreMLBackend registers the loaded
        // MLModel in its weak state-model cache and avoids a duplicate cold-start disk load.
        try memoryManager.withPinnedBucket(
            stageID: semanticStepStageID,
            artifact: semanticArtifact,
            bundleURL: bundleURL,
            functionName: stepFunctionName,
            computeUnits: semanticArtifact.computeUnits,
            backend: backend,
            residency: .pinnedBase
        ) { stepFn in
            try memoryManager.withPinnedKVState(
                artifact: semanticArtifact,
                bundleURL: bundleURL,
                capacity: kvCapacity,
                dtype: kvDType,
                backend: backend
            ) { kvState in
                try memoryManager.withPinnedBucket(
                    stageID: semanticPrefillStageID,
                    artifact: semanticArtifact,
                    bundleURL: bundleURL,
                    functionName: prefillBucket.functionName,
                    computeUnits: semanticArtifact.computeUnits,
                    backend: backend,
                    residency: .bucketed
                ) { prefillFn in
                    try MemoryBudgetManager<Backend>.withAutoreleasePool {
                        try prefillFn.invoke(inputs: prefillInputs, state: kvState, outputs: &logitsOutputs)
                    }
                }

                if prewarmEnabled {
                    let estimatedLen = max(segment.phoneIDs.count * 2, segment.phoneIDs.count)
                    let predictedPrior = priorBuckets.predictBucket(forEstimatedLength: estimatedLen)
                    let predictedFlow = flowBuckets.predictBucket(forEstimatedLength: estimatedLen)
                    if predictedPrior != nil || predictedFlow != nil {
                        let cancellationToken = context.cancellationToken
                        let prewarmEpoch = memoryManager.currentEpoch
                        // Scope commit abort to the segment's semantic+acoustic lifetime so an
                        // already in-flight flow/prior load commits in time for runAcousticStage,
                        // while semanticStageToken prevents starting new prewarms after decode exits.
                        let shouldAbort: @Sendable () -> Bool = {
                            cancellationToken.isCancelled || segmentPrewarmToken.isCancelled
                        }
                        prewarmQueue.async { [weak self] in
                            guard let self, !shouldAbort(), !semanticStageToken.isCancelled else { return }
                            if let predictedPrior {
                                _ = try? MemoryBudgetManager<Backend>.withAutoreleasePool {
                                    try self.memoryManager.prewarmBucketIfPermitted(
                                        stageID: self.acousticPriorStageID,
                                        artifact: self.acousticArtifact,
                                        bundleURL: self.bundleURL,
                                        functionName: predictedPrior.functionName,
                                        computeUnits: self.acousticArtifact.computeUnits,
                                        backend: self.backend,
                                        estimatedBytes: self.acousticArtifact.bytes,
                                        residency: .bucketed,
                                        expectedEpoch: prewarmEpoch,
                                        shouldAbort: shouldAbort
                                    )
                                }
                            }
                            guard !shouldAbort(), !semanticStageToken.isCancelled else { return }
                            if let predictedFlow {
                                _ = try? MemoryBudgetManager<Backend>.withAutoreleasePool {
                                    try self.memoryManager.prewarmBucketIfPermitted(
                                        stageID: self.acousticFlowStageID,
                                        artifact: self.acousticArtifact,
                                        bundleURL: self.bundleURL,
                                        functionName: predictedFlow.functionName,
                                        computeUnits: self.acousticArtifact.computeUnits,
                                        backend: self.backend,
                                        estimatedBytes: self.acousticArtifact.bytes,
                                        residency: .bucketed,
                                        expectedEpoch: prewarmEpoch,
                                        shouldAbort: shouldAbort
                                    )
                                }
                            }
                        }
                    }
                }

                var singleToken: Int32 = 0
                var singleAudioPos: Int32 = 0
                var singleCachePos: Int32 = 0

                for stepIndex in 0..<maxSteps {
                    try context.checkSafePoint()

                    let sampled = try scratch.withIOFloatBuffer(count: vocabSize) { hostLogits in
                        let readCount = try backend.readFloat32(from: logitsOutputs[0], into: hostLogits)
                        let logitsSlice = UnsafeBufferPointer(start: hostLogits.baseAddress, count: readCount)
                        return try tokenHistory.withUnsafeBufferPointer { historyBuf in
                            try SplitMix64Sampler.sampleToken(
                                logits: logitsSlice,
                                history: historyBuf,
                                iteration: stepIndex,
                                config: samplerConfig,
                                scratch: scratch,
                                rng: &context.rng
                            )
                        }
                    }

                    if sampled.finished {
                        hitEOS = true
                        break
                    }
                    tokenHistory.append(sampled.token)

                    if stepIndex + 1 < maxSteps {
                        singleToken = sampled.token
                        singleAudioPos = Int32(promptCodeCount + stepIndex)
                        singleCachePos = Int32(l0 + stepIndex)
                        try withUnsafePointer(to: &singleToken) { ptr in
                            try backend.writeInt32(UnsafeBufferPointer(start: ptr, count: 1), into: &stepInputs[0])
                        }
                        try withUnsafePointer(to: &singleAudioPos) { ptr in
                            try backend.writeInt32(UnsafeBufferPointer(start: ptr, count: 1), into: &stepInputs[1])
                        }
                        try withUnsafePointer(to: &singleCachePos) { ptr in
                            try backend.writeInt32(UnsafeBufferPointer(start: ptr, count: 1), into: &stepInputs[2])
                        }
                        try MemoryBudgetManager<Backend>.withAutoreleasePool {
                            try stepFn.invoke(inputs: stepInputs, state: kvState, outputs: &logitsOutputs)
                        }
                    }
                }
            }
        }

        if !hitEOS {
            context.truncatedSegmentCount += 1
        }

        return (tokenHistory, promptCodeCount)
    }

    @usableFromInline
    internal func runAcousticStage(
        tokenHistory: ContiguousArray<Int32>,
        promptCodeCount: Int,
        generatedCount: Int,
        targetPhones: [Int32],
        voice: borrowing VoicePrompt,
        context: inout SynthesisContext<Backend>
    ) throws -> (latent: Backend.Tensor, interChannels: Int, validFrames: Int, geTensor: Backend.Tensor) {
        let bucketKey = max(generatedCount, targetPhones.count)
        let priorBucket = try priorBuckets.select(forLength: bucketKey)
        let flowBucket = try flowBuckets.select(forLength: bucketKey)
        let bucketCap = priorBucket.capacity
        let frameCap = latentFramesPerCode * bucketCap
        let validFrames = latentFramesPerCode * generatedCount

        var codesTensor = try backend.makeTensor(shape: [1, 1, bucketCap], dtype: .int32)
        var phonesTensor = try backend.makeTensor(shape: [1, bucketCap], dtype: .int32)
        var codeLenTensor = try backend.makeTensor(shape: [1], dtype: .int32)
        var phoneLenTensor = try backend.makeTensor(shape: [1], dtype: .int32)

        try context.scratchPool.withIOInt32Buffer(count: bucketCap) { i32Buf in
            guard let base = i32Buf.baseAddress else { return }
            memset(base, 0, bucketCap * MemoryLayout<Int32>.stride)
            tokenHistory.withUnsafeBufferPointer { hist in
                if let src = hist.baseAddress {
                    base.update(from: src.advanced(by: promptCodeCount), count: generatedCount)
                }
            }
            try backend.writeInt32(UnsafeBufferPointer(i32Buf), into: &codesTensor)

            memset(base, 0, bucketCap * MemoryLayout<Int32>.stride)
            targetPhones.withUnsafeBufferPointer { phones in
                if let src = phones.baseAddress, phones.count > 0 {
                    base.update(from: src, count: phones.count)
                }
            }
            try backend.writeInt32(UnsafeBufferPointer(i32Buf), into: &phonesTensor)
        }

        var codeLenScalar = Int32(generatedCount)
        try withUnsafePointer(to: &codeLenScalar) { ptr in
            try backend.writeInt32(UnsafeBufferPointer(start: ptr, count: 1), into: &codeLenTensor)
        }
        var phoneLenScalar = Int32(targetPhones.count)
        try withUnsafePointer(to: &phoneLenScalar) { ptr in
            try backend.writeInt32(UnsafeBufferPointer(start: ptr, count: 1), into: &phoneLenTensor)
        }

        let geTextTensor: Backend.Tensor = try voice.withFloat32Tensor(geTextKey) { buf, shape in
            var tensor = try backend.makeTensor(shape: shape, dtype: .float32)
            try backend.writeFloat32(buf, into: &tensor)
            return tensor
        }

        let priorInputs = [
            codesTensor,
            phonesTensor,
            geTextTensor,
            codeLenTensor,
            phoneLenTensor,
        ]
        var priorOutputs: [Backend.Tensor]
        if let knownChannels = latentChannelsLock.withLock({ $0 }) {
            priorOutputs = [
                try backend.makeTensor(shape: [1, knownChannels, frameCap], dtype: .float32),
                try backend.makeTensor(shape: [1, knownChannels, frameCap], dtype: .float32),
                try backend.makeTensor(shape: [1, 1, frameCap], dtype: .float32),
            ]
        } else {
            // Empty outputs lets the backend return backend-owned tensors so interChannels is discovered dynamically.
            priorOutputs = []
        }

        try memoryManager.withPinnedBucket(
            stageID: acousticPriorStageID,
            artifact: acousticArtifact,
            bundleURL: bundleURL,
            functionName: priorBucket.functionName,
            computeUnits: acousticArtifact.computeUnits,
            backend: backend,
            residency: .bucketed
        ) { priorFn in
            try MemoryBudgetManager<Backend>.withAutoreleasePool {
                try priorFn.invoke(inputs: priorInputs, state: nil, outputs: &priorOutputs)
            }
        }

        guard priorOutputs.count >= 3,
              priorOutputs[0].shape.count == 3,
              priorOutputs[0].shape[1] > 0 else {
            throw GSVError.invalidTensorShape(
                "Expected 3 prior outputs with rank-3 mean [1, C, T], got count=\(priorOutputs.count)"
            )
        }
        let interChannels = priorOutputs[0].shape[1]
        latentChannelsLock.withLock { cached in
            if cached == nil {
                cached = interChannels
            }
        }

        try context.checkSafePoint()

        let noiseCount = interChannels * frameCap
        var noiseTensor = try backend.makeTensor(shape: [1, interChannels, frameCap], dtype: .float32)
        let scratch = context.scratchPool
        try scratch.withIOFloatBuffer(count: noiseCount) { noiseBuf in
            if let base = noiseBuf.baseAddress {
                memset(base, 0, noiseCount * MemoryLayout<Float>.stride)
                for c in 0..<interChannels {
                    let rowSlice = UnsafeMutableBufferPointer(
                        start: base.advanced(by: c * frameCap),
                        count: validFrames
                    )
                    context.noiseRNG.fillNormalFloat32(rowSlice)
                }
            }
            try backend.writeFloat32(UnsafeBufferPointer(noiseBuf), into: &noiseTensor)
        }

        let geTensor: Backend.Tensor = try voice.withFloat32Tensor(geKey) { buf, shape in
            var tensor = try backend.makeTensor(shape: shape, dtype: .float32)
            try backend.writeFloat32(buf, into: &tensor)
            return tensor
        }

        let flowInputs = [
            priorOutputs[0],
            priorOutputs[1],
            noiseTensor,
            priorOutputs[2],
            geTensor,
        ]
        var flowOutputs = [try backend.makeTensor(shape: [1, interChannels, frameCap], dtype: .float32)]

        try memoryManager.withPinnedBucket(
            stageID: acousticFlowStageID,
            artifact: acousticArtifact,
            bundleURL: bundleURL,
            functionName: flowBucket.functionName,
            computeUnits: acousticArtifact.computeUnits,
            backend: backend,
            residency: .bucketed
        ) { flowFn in
            try MemoryBudgetManager<Backend>.withAutoreleasePool {
                try flowFn.invoke(inputs: flowInputs, state: nil, outputs: &flowOutputs)
            }
        }

        guard !flowOutputs.isEmpty else {
            throw GSVError.invalidTensorShape("Flow stage produced no latent output tensor")
        }
        return (flowOutputs[0], interChannels, validFrames, geTensor)
    }

    @usableFromInline
    internal func runVocoderStage(
        latent: Backend.Tensor,
        geTensor: Backend.Tensor,
        interChannels: Int,
        validFrames: Int,
        context: inout SynthesisContext<Backend>,
        emit: (borrowing AudioChunk) throws -> Void
    ) throws {
        if interSegmentSilenceSeconds > 0.0 && context.chunkIndexCounter > 0 {
            let silenceSamples = Int((interSegmentSilenceSeconds * Double(context.sampleRate)).rounded())
            if silenceSamples > 0 {
                let silenceChunk = AudioChunk(
                    utteranceID: context.utteranceID,
                    index: context.chunkIndexCounter,
                    startSample: context.emittedSampleOffset,
                    sampleRate: context.sampleRate,
                    samples: [Float](repeating: 0.0, count: silenceSamples)
                )
                try emit(silenceChunk)
                context.chunkIndexCounter += 1
                context.emittedSampleOffset += Int64(silenceSamples)
            }
        }

        let winFrames = vocoderSlicer.windowFrames
        let totalWinSamples = vocoderSlicer.totalWindowSamples
        let windowCount = vocoderSlicer.windowCount(forTotalFrames: validFrames)
        guard windowCount > 0 else { return }

        var vocoderInputs = [
            try backend.makeTensor(shape: [1, interChannels, winFrames], dtype: .float32),
            try backend.makeTensor(shape: [1, 1, winFrames], dtype: .float32),
            geTensor,
        ]
        var vocoderOutputs = [try backend.makeTensor(shape: [1, 1, totalWinSamples], dtype: .float32)]

        try memoryManager.withPinnedBucket(
            stageID: vocoderStageID,
            artifact: vocoderArtifact,
            bundleURL: bundleURL,
            functionName: vocoderFunctionName,
            computeUnits: vocoderArtifact.computeUnits,
            backend: backend,
            residency: .pinnedBase
        ) { vocoderFn in
            for winIdx in 0..<windowCount {
                try context.checkSafePoint()
                guard let slice = vocoderSlicer.slice(at: winIdx, totalFrames: validFrames) else {
                    continue
                }

                try backend.copyFrameWindow(
                    from: latent,
                    axis: 2,
                    startFrame: slice.inputStartFrame,
                    frameCount: winFrames,
                    into: &vocoderInputs[0]
                )

                try context.scratchPool.withIOFloatBuffer(count: winFrames) { maskBuf in
                    for t in 0..<winFrames {
                        let globalFrame = slice.inputStartFrame + t
                        maskBuf[t] = (globalFrame >= 0 && globalFrame < validFrames) ? 1.0 : 0.0
                    }
                    try backend.writeFloat32(UnsafeBufferPointer(maskBuf), into: &vocoderInputs[1])
                }

                try MemoryBudgetManager<Backend>.withAutoreleasePool {
                    try vocoderFn.invoke(inputs: vocoderInputs, state: nil, outputs: &vocoderOutputs)
                }

                let chunkSamples: [Float] = try context.scratchPool.withIOFloatBuffer(count: totalWinSamples) { hostWave in
                    let readCount = try backend.readFloat32(from: vocoderOutputs[0], into: hostWave)
                    let start = slice.outputSampleOffset
                    let end = start + slice.outputSampleCount
                    guard end <= readCount else {
                        throw GSVError.invalidTensorShape(
                            "Vocoder output length \(readCount) smaller than required core slice [\(start)..<\(end)]"
                        )
                    }
                    var out = [Float](repeating: 0.0, count: slice.outputSampleCount)
                    for i in 0..<slice.outputSampleCount {
                        let s = hostWave[start + i]
                        if !s.isFinite {
                            throw GSVError.nonFiniteValues("Non-finite PCM sample at window \(winIdx) index \(i)")
                        }
                        out[i] = s
                    }
                    return out
                }

                let chunk = AudioChunk(
                    utteranceID: context.utteranceID,
                    index: context.chunkIndexCounter,
                    startSample: context.emittedSampleOffset,
                    sampleRate: context.sampleRate,
                    samples: chunkSamples
                )
                try emit(chunk)
                context.chunkIndexCounter += 1
                context.emittedSampleOffset += Int64(chunkSamples.count)
            }
        }
    }
}

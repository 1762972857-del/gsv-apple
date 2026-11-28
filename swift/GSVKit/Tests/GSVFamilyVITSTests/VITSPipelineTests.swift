import Darwin.malloc
import Foundation
@testable import GSVFamilyVITS
import GSVRuntime
import GSVTestSupport
import os
import XCTest

final class VITSPipelineTests: XCTestCase {
    private var tempDirs: [URL] = []

    override func tearDown() {
        for dir in tempDirs {
            try? FileManager.default.removeItem(at: dir)
        }
        tempDirs.removeAll()
        super.tearDown()
    }

    func testAttentionBiasMaskInvariants() throws {
        let textLen = 5
        let promptLen = 3
        let bucket = 12
        let l0 = textLen + promptLen
        var bias = [Float](repeating: 0.0, count: bucket * bucket)

        try bias.withUnsafeMutableBufferPointer { buf in
            try VITSAttentionBias.fillPrefillAttentionBias(
                textLength: textLen,
                promptLength: promptLen,
                bucket: bucket,
                into: buf
            )
        }

        for q in 0..<bucket {
            for k in 0..<bucket {
                let val = bias[q * bucket + k]
                let expectedOpen: Bool
                if q < textLen {
                    expectedOpen = (k < textLen)
                } else if q < l0 {
                    expectedOpen = (k <= q)
                } else {
                    expectedOpen = (k == q)
                }
                if expectedOpen {
                    XCTAssertEqual(val, 0.0, "Expected unmasked (0.0) at (\(q), \(k))")
                } else {
                    XCTAssertEqual(val, VITSAttentionBias.maskValue, "Expected masked at (\(q), \(k))")
                }
            }
        }

        XCTAssertThrowsError(
            try bias.withUnsafeMutableBufferPointer { buf in
                try VITSAttentionBias.fillPrefillAttentionBias(
                    textLength: 8,
                    promptLength: 8,
                    bucket: bucket,
                    into: buf
                )
            }
        )
    }

    func testEndToEndAcross24k32k48kAndDynamicInterChannels() async throws {
        let configs: [(sampleRate: Int, hop: Int, core: Int, halo: Int, rf: Int, interCh: Int, targetCodes: Int)] = [
            (24_000, 480, 16, 12, 11, 16, 20),
            (32_000, 640, 24, 16, 11, 64, 26),
            (48_000, 480, 20, 12, 12, 192, 22),
        ]

        for cfg in configs {
            let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
                sampleRate: cfg.sampleRate,
                hopSamples: cfg.hop,
                coreFrames: cfg.core,
                haloFrames: cfg.halo,
                receptiveFieldFrames: cfg.rf,
                maxResidentBuckets: 2,
                prewarmEnabled: true,
                prewarmMinAvailableMB: 1
            )
            tempDirs.append(bundleURL)

            let backend = VITSMockBackend(
                targetSemanticTokens: cfg.targetCodes,
                interChannels: cfg.interCh,
                hopSamples: cfg.hop,
                receptiveFieldFrames: cfg.rf
            )
            let frontend = MockTextFrontend(phonesPerSegment: 10)
            let pipeline = try VITSPipeline(
                manifest: manifest,
                bundleURL: bundleURL,
                backend: backend,
                frontend: frontend,
                latentChannels: nil,
                interSegmentSilenceSeconds: 0.05
            )
            let worker = SerialSynthesisWorker(pipeline: pipeline)

            final class ChunkCollector: @unchecked Sendable {
                var chunks: [AudioChunk] = []
            }
            let collector = ChunkCollector()
            let result = try await worker.synthesize(
                text: "first segment|second segment",
                seed: 2026,
                noiseSeed: 9001
            ) { chunk in
                XCTAssertEqual(chunk.sampleRate, cfg.sampleRate)
                XCTAssertTrue(chunk.samples.allSatisfy(\.isFinite))
                collector.chunks.append(chunk)
            }

            let telemetry = backend.telemetrySnapshot()
            XCTAssertEqual(result.sampleRate, cfg.sampleRate)
            XCTAssertEqual(result.segmentCount, 2)
            XCTAssertEqual(telemetry.prefillCalls.count, 2)

            // Verify prefill input structure for segment 0 (4 prompt phones + 10 target phones = 14 text, 4 prompt codes => l0 = 18).
            let p0 = telemetry.prefillCalls[0]
            XCTAssertEqual(p0.bucket, 256)
            XCTAssertEqual(p0.logitPos, 17)
            XCTAssertEqual(Array(p0.posIDs[0..<14]), Array(0..<14).map(Int32.init))
            XCTAssertEqual(Array(p0.posIDs[14..<18]), Array(0..<4).map(Int32.init))
            XCTAssertEqual(Array(p0.isAudio[0..<14]), [Float](repeating: 0.0, count: 14))
            XCTAssertEqual(Array(p0.isAudio[14..<18]), [Float](repeating: 1.0, count: 4))
            XCTAssertEqual(p0.isAudio[18], 0.0)
            XCTAssertEqual(p0.attentionBias[18 * 256 + 18], 0.0)
            XCTAssertEqual(p0.attentionBias[0 * 256 + 14], VITSAttentionBias.maskValue)

            // Verify step audio_pos and cache_pos progression for segment 0.
            let seg0Steps = cfg.targetCodes
            XCTAssertGreaterThanOrEqual(telemetry.stepCalls.count, seg0Steps)
            for s in 0..<seg0Steps {
                XCTAssertEqual(telemetry.stepCalls[s].audioPos, Int32(4 + s))
                XCTAssertEqual(telemetry.stepCalls[s].cachePos, Int32(18 + s))
            }

            // Verify dynamic interChannels discovery & Box-Muller noise valid/tail invariant.
            XCTAssertEqual(telemetry.flowNoiseChecks.count, 2)
            for noiseCheck in telemetry.flowNoiseChecks {
                XCTAssertEqual(noiseCheck.channels, cfg.interCh)
                XCTAssertEqual(noiseCheck.validFrames, cfg.targetCodes * 2)
                XCTAssertTrue(noiseCheck.hasNonZeroInValid)
                XCTAssertTrue(noiseCheck.allZeroInTail)
            }

            // Verify vocoder window mask (1.0 on [0..<validFrames), 0.0 on left halo and right padding).
            let validFrames = cfg.targetCodes * 2
            let expectedWindowsPerSeg = (validFrames + cfg.core - 1) / cfg.core
            XCTAssertEqual(telemetry.vocoderMasks.count, expectedWindowsPerSeg * 2)
            let firstMask = telemetry.vocoderMasks[0]
            for t in 0..<cfg.halo {
                XCTAssertEqual(firstMask[t], 0.0, "Left halo frame \(t) must be masked")
            }
            for t in cfg.halo..<min(firstMask.count, cfg.halo + validFrames) {
                XCTAssertEqual(firstMask[t], 1.0, "Valid frame \(t) must be unmasked")
            }

            // Verify exact sample count (2 segments + 0.05s inter-segment silence) & monotonic chunk offsets.
            let silenceSamples = Int((0.05 * Double(cfg.sampleRate)).rounded())
            let expectedTotalSamples = Int64(2 * validFrames * cfg.hop + silenceSamples)
            XCTAssertEqual(result.totalSamples, expectedTotalSamples)
            var runningSample: Int64 = 0
            for (idx, chunk) in collector.chunks.enumerated() {
                XCTAssertEqual(chunk.index, idx)
                XCTAssertEqual(chunk.startSample, runningSample)
                runningSample += Int64(chunk.samples.count)
            }
            XCTAssertEqual(runningSample, expectedTotalSamples)
        }
    }

    func testZeroHeapAllocationsPerGPTStep() throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            sampleRate: 32_000,
            hopSamples: 640,
            coreFrames: 64,
            haloFrames: 16,
            receptiveFieldFrames: 11,
            prewarmEnabled: false
        )
        tempDirs.append(bundleURL)

        final class AllocTracker: @unchecked Sendable {
            var before = malloc_statistics_t()
            var after = malloc_statistics_t()
            var recordedStart = false
            var recordedEnd = false
        }
        let tracker = AllocTracker()

        let backend = VITSMockBackend(
            targetSemanticTokens: 60,
            interChannels: 16,
            hopSamples: 640,
            receptiveFieldFrames: 11,
            recordHistory: false,
            onStepHook: { stepIdx in
                if stepIdx == 5 {
                    malloc_zone_statistics(nil, &tracker.before)
                    tracker.recordedStart = true
                } else if stepIdx == 55 {
                    malloc_zone_statistics(nil, &tracker.after)
                    tracker.recordedEnd = true
                }
            }
        )
        let frontend = MockTextFrontend(phonesPerSegment: 8)
        let memoryManager = MemoryBudgetManager<VITSMockBackend>(
            policy: manifest.memoryPolicy,
            monitor: MemoryPressureMonitor(enableSystemSource: false)
        )
        let pipeline = try VITSPipeline(
            manifest: manifest,
            bundleURL: bundleURL,
            backend: backend,
            frontend: frontend,
            memoryManager: memoryManager,
            latentChannels: 16
        )
        let voice = try pipeline.voiceStore.loadPrompt()
        let segment = try XCTUnwrap(try frontend.process(text: "alloc check").first)
        let scratch = ScratchBufferPool(
            initialVocabCapacity: 2048,
            initialTopKCapacity: 64,
            initialIOFloatCapacity: 131072,
            initialIOInt32Capacity: 4096
        )

        // Warmup run so all functions & KV state are resident.
        var warmCtx = SynthesisContext<VITSMockBackend>(
            utteranceID: UUID(),
            sampleRate: 32_000,
            scratchPool: scratch,
            cancellationToken: GSVCancellationToken(),
            memoryManager: memoryManager,
            rng: SplitMix64RNG(seed: 1),
            noiseRNG: SplitMix64RNG(seed: 2)
        )
        try pipeline.synthesizeSegment(segment, voice: voice, context: &warmCtx) { _ in }

        tracker.recordedStart = false
        tracker.recordedEnd = false

        var measureCtx = SynthesisContext<VITSMockBackend>(
            utteranceID: UUID(),
            sampleRate: 32_000,
            scratchPool: scratch,
            cancellationToken: GSVCancellationToken(),
            memoryManager: memoryManager,
            rng: SplitMix64RNG(seed: 3),
            noiseRNG: SplitMix64RNG(seed: 4)
        )
        try pipeline.synthesizeSegment(segment, voice: voice, context: &measureCtx) { _ in }

        XCTAssertTrue(tracker.recordedStart)
        XCTAssertTrue(tracker.recordedEnd)
        XCTAssertLessThanOrEqual(
            tracker.after.blocks_in_use,
            tracker.before.blocks_in_use,
            "Live heap block count grew during 50 GPT decode steps"
        )
        XCTAssertEqual(
            tracker.after.size_allocated,
            tracker.before.size_allocated,
            "Heap bytes were allocated during 50 GPT decode steps"
        )
    }

    func testPredictedBucketPrewarmGating() throws {
        // High headroom => prewarms prior_96 and flow_96 during Stage 1, yielding cache hits in Stage 2.
        do {
            let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
                maxResidentBuckets: 2,
                prewarmEnabled: true,
                prewarmMinAvailableMB: 400
            )
            tempDirs.append(bundleURL)

            let monitor = MemoryPressureMonitor(
                enableSystemSource: false,
                availableMemoryOverride: { 1024 * 1024 * 1024 }
            )
            let memoryManager = MemoryBudgetManager<VITSMockBackend>(policy: manifest.memoryPolicy, monitor: monitor)
            final class PipelineBox: @unchecked Sendable {
                weak var pipeline: VITSPipeline<VITSMockBackend, MockTextFrontend>?
            }
            let box = PipelineBox()
            let backend = VITSMockBackend(
                targetSemanticTokens: 16,
                interChannels: 16,
                onStepHook: { stepIdx in
                    if stepIdx == 0 {
                        box.pipeline?.waitForPendingPrewarmForTesting()
                    }
                }
            )
            let frontend = MockTextFrontend(phonesPerSegment: 10)
            let pipeline = try VITSPipeline(
                manifest: manifest,
                bundleURL: bundleURL,
                backend: backend,
                frontend: frontend,
                memoryManager: memoryManager
            )
            box.pipeline = pipeline
            let voice = try pipeline.voiceStore.loadPrompt()
            let segment = try XCTUnwrap(try frontend.process(text: "prewarm allow").first)
            var ctx = SynthesisContext<VITSMockBackend>(
                utteranceID: UUID(),
                sampleRate: 32_000,
                scratchPool: ScratchBufferPool(),
                cancellationToken: GSVCancellationToken(),
                memoryManager: memoryManager,
                rng: SplitMix64RNG(seed: 10),
                noiseRNG: SplitMix64RNG(seed: 11)
            )
            try pipeline.synthesizeSegment(segment, voice: voice, context: &ctx) { _ in }
            pipeline.waitForPendingPrewarmForTesting()

            let metrics = memoryManager.metricsSnapshot()
            XCTAssertEqual(metrics.prewarmSkippedCount, 0)
            XCTAssertGreaterThanOrEqual(metrics.hitCount, 2, "Expected prior & flow cache hits from prewarm")
            XCTAssertTrue(memoryManager.isResident(stageID: "acoustic_prior", functionName: "prior_96"))
            XCTAssertTrue(memoryManager.isResident(stageID: "acoustic_flow", functionName: "flow_96"))
        }

        // Low headroom => prewarm skipped, no Stage 2 prewarm hits, prewarmSkippedCount incremented.
        do {
            let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
                maxResidentBuckets: 2,
                prewarmEnabled: true,
                prewarmMinAvailableMB: 400
            )
            tempDirs.append(bundleURL)

            let monitor = MemoryPressureMonitor(
                enableSystemSource: false,
                availableMemoryOverride: { 128 * 1024 * 1024 }
            )
            let memoryManager = MemoryBudgetManager<VITSMockBackend>(policy: manifest.memoryPolicy, monitor: monitor)
            final class PipelineBox: @unchecked Sendable {
                weak var pipeline: VITSPipeline<VITSMockBackend, MockTextFrontend>?
            }
            let box = PipelineBox()
            let backend = VITSMockBackend(
                targetSemanticTokens: 16,
                interChannels: 16,
                onStepHook: { stepIdx in
                    if stepIdx == 0 {
                        box.pipeline?.waitForPendingPrewarmForTesting()
                    }
                }
            )
            let frontend = MockTextFrontend(phonesPerSegment: 10)
            let pipeline = try VITSPipeline(
                manifest: manifest,
                bundleURL: bundleURL,
                backend: backend,
                frontend: frontend,
                memoryManager: memoryManager
            )
            box.pipeline = pipeline
            let voice = try pipeline.voiceStore.loadPrompt()
            let segment = try XCTUnwrap(try frontend.process(text: "prewarm skip").first)
            var ctx = SynthesisContext<VITSMockBackend>(
                utteranceID: UUID(),
                sampleRate: 32_000,
                scratchPool: ScratchBufferPool(),
                cancellationToken: GSVCancellationToken(),
                memoryManager: memoryManager,
                rng: SplitMix64RNG(seed: 12),
                noiseRNG: SplitMix64RNG(seed: 13)
            )
            try pipeline.synthesizeSegment(segment, voice: voice, context: &ctx) { _ in }
            pipeline.waitForPendingPrewarmForTesting()

            let metrics = memoryManager.metricsSnapshot()
            XCTAssertEqual(metrics.prewarmSkippedCount, 2)
            XCTAssertEqual(metrics.hitCount, 0)
        }
    }

    func testCancellationAndMemoryPressureSafePoints() throws {
        // 1. Mid-GPT cancellation aborts cleanly before acoustic/vocoder stages.
        do {
            let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(prewarmEnabled: false)
            tempDirs.append(bundleURL)
            let token = GSVCancellationToken()
            let backend = VITSMockBackend(
                targetSemanticTokens: 40,
                interChannels: 16,
                onStepHook: { stepIdx in
                    if stepIdx == 3 {
                        token.cancel()
                    }
                }
            )
            let frontend = MockTextFrontend(phonesPerSegment: 8)
            let memoryManager = MemoryBudgetManager<VITSMockBackend>(
                policy: manifest.memoryPolicy,
                monitor: MemoryPressureMonitor(enableSystemSource: false)
            )
            let pipeline = try VITSPipeline(
                manifest: manifest,
                bundleURL: bundleURL,
                backend: backend,
                frontend: frontend,
                memoryManager: memoryManager
            )
            let voice = try pipeline.voiceStore.loadPrompt()
            let segment = try XCTUnwrap(try frontend.process(text: "cancel mid gpt").first)
            var ctx = SynthesisContext<VITSMockBackend>(
                utteranceID: UUID(),
                sampleRate: 32_000,
                scratchPool: ScratchBufferPool(),
                cancellationToken: token,
                memoryManager: memoryManager,
                rng: SplitMix64RNG(seed: 20),
                noiseRNG: SplitMix64RNG(seed: 21)
            )

            XCTAssertThrowsError(try pipeline.synthesizeSegment(segment, voice: voice, context: &ctx) { _ in }) { err in
                XCTAssertEqual(err as? GSVError, .cancelled)
            }
            let invoked = backend.telemetrySnapshot().invokedFunctions
            XCTAssertFalse(invoked.contains(where: { $0.hasPrefix("prior_") || $0.hasPrefix("flow_") }))
        }

        // 2. Warning pressure shrinks scratch & evicts idle buckets without aborting; critical with release_all_models throws.
        do {
            let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
                prewarmEnabled: false,
                pressureCriticalActions: [
                    "cancel_prewarm",
                    "evict_idle_buckets",
                    "shrink_scratch",
                    "release_kv_state",
                    "release_all_models",
                ]
            )
            tempDirs.append(bundleURL)
            let monitor = MemoryPressureMonitor(enableSystemSource: false)
            let memoryManager = MemoryBudgetManager<VITSMockBackend>(policy: manifest.memoryPolicy, monitor: monitor)
            let backend = VITSMockBackend(
                targetSemanticTokens: 20,
                interChannels: 16,
                onStepHook: { stepIdx in
                    if stepIdx == 2 {
                        monitor.simulatePressure(.warning)
                    } else if stepIdx == 6 {
                        monitor.simulatePressure(.critical)
                    }
                }
            )
            let frontend = MockTextFrontend(phonesPerSegment: 8)
            let pipeline = try VITSPipeline(
                manifest: manifest,
                bundleURL: bundleURL,
                backend: backend,
                frontend: frontend,
                memoryManager: memoryManager
            )
            let voice = try pipeline.voiceStore.loadPrompt()
            let segment = try XCTUnwrap(try frontend.process(text: "pressure check").first)
            let scratch = ScratchBufferPool(initialVocabCapacity: 4096, initialIOFloatCapacity: 65536)
            let token = GSVCancellationToken()
            var ctx = SynthesisContext<VITSMockBackend>(
                utteranceID: UUID(),
                sampleRate: 32_000,
                scratchPool: scratch,
                cancellationToken: token,
                memoryManager: memoryManager,
                rng: SplitMix64RNG(seed: 30),
                noiseRNG: SplitMix64RNG(seed: 31)
            )

            XCTAssertThrowsError(try pipeline.synthesizeSegment(segment, voice: voice, context: &ctx) { _ in }) { err in
                XCTAssertEqual(err as? GSVError, .modelUnloadedOnMemoryPressure)
            }
            XCTAssertGreaterThan(scratch.shrinkCount, 0)
            XCTAssertTrue(token.isCancelled)
        }
    }

    func testValidationErrorsAndNonFiniteVocoderRejection() throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(prewarmEnabled: false)
        tempDirs.append(bundleURL)

        let backend = VITSMockBackend(targetSemanticTokens: 14, interChannels: 16, injectNonFiniteVocoder: true)
        let badFrontend = MockTextFrontend(frontendID: "wrong-frontend", symbolSet: "gsv-symbols-v2")
        XCTAssertThrowsError(
            try VITSPipeline(manifest: manifest, bundleURL: bundleURL, backend: backend, frontend: badFrontend)
        ) { err in
            guard case GSVError.frontendMismatch = err else {
                XCTFail("Expected frontendMismatch, got \(err)")
                return
            }
        }

        let goodFrontend = MockTextFrontend(phonesPerSegment: 8)
        let pipeline = try VITSPipeline(
            manifest: manifest,
            bundleURL: bundleURL,
            backend: backend,
            frontend: goodFrontend
        )
        let voice = try pipeline.voiceStore.loadPrompt()
        let segment = try XCTUnwrap(try goodFrontend.process(text: "nan check").first)
        var ctx = SynthesisContext<VITSMockBackend>(
            utteranceID: UUID(),
            sampleRate: 32_000,
            scratchPool: ScratchBufferPool(),
            cancellationToken: GSVCancellationToken(),
            memoryManager: pipeline.memoryManager,
            rng: SplitMix64RNG(seed: 40),
            noiseRNG: SplitMix64RNG(seed: 41)
        )

        XCTAssertThrowsError(try pipeline.synthesizeSegment(segment, voice: voice, context: &ctx) { _ in }) { err in
            guard case GSVError.nonFiniteValues = err else {
                XCTFail("Expected nonFiniteValues, got \(err)")
                return
            }
        }

        // Oversized phoneme segment exceeds largest prefill bucket -> bucketNotFound.
        let oversized = FrontendSegment(phoneIDs: [Int32](repeating: 10, count: 500), text: "oversized")
        XCTAssertThrowsError(try pipeline.synthesizeSegment(oversized, voice: voice, context: &ctx) { _ in }) { err in
            guard case GSVError.bucketNotFound = err else {
                XCTFail("Expected bucketNotFound, got \(err)")
                return
            }
        }
    }

    func testAsyncPrewarmDoesNotBlockGPTStepsAndRespectsCancellation() throws {
        final class PrewarmInterceptBackend: InferenceBackend, @unchecked Sendable {
            typealias Tensor = VITSMockTensor
            typealias State = VITSMockKVState
            typealias Function = VITSMockFunction

            static var backendID: BackendID { .coreml }
            static var capabilities: BackendCapabilities { [.statefulKV, .multifunction, .outputBackings] }

            let inner: VITSMockBackend
            let onLoadHook: @Sendable (String) -> Void

            init(inner: VITSMockBackend, onLoadHook: @escaping @Sendable (String) -> Void) {
                self.inner = inner
                self.onLoadHook = onLoadHook
            }

            func loadFunction(
                artifact: VoiceBundleManifest.ArtifactSpec,
                bundleURL: URL,
                functionName: String,
                computeUnits: ComputeUnitPreference
            ) throws -> VITSMockFunction {
                onLoadHook(functionName)
                return try inner.loadFunction(
                    artifact: artifact,
                    bundleURL: bundleURL,
                    functionName: functionName,
                    computeUnits: computeUnits
                )
            }

            func makeState(
                artifact: VoiceBundleManifest.ArtifactSpec,
                bundleURL: URL,
                capacity: Int,
                dtype: StateDType
            ) throws -> VITSMockKVState {
                try inner.makeState(artifact: artifact, bundleURL: bundleURL, capacity: capacity, dtype: dtype)
            }

            func makeTensor(shape: [Int], dtype: TensorDType) throws -> VITSMockTensor {
                try inner.makeTensor(shape: shape, dtype: dtype)
            }

            func makeTensorWrappingHostBuffer(
                shape: [Int],
                dtype: TensorDType,
                baseAddress: UnsafeMutableRawPointer,
                byteCount: Int
            ) throws -> VITSMockTensor {
                try inner.makeTensorWrappingHostBuffer(
                    shape: shape,
                    dtype: dtype,
                    baseAddress: baseAddress,
                    byteCount: byteCount
                )
            }

            func writeInt32(_ source: UnsafeBufferPointer<Int32>, into tensor: inout VITSMockTensor) throws {
                try inner.writeInt32(source, into: &tensor)
            }

            func writeFloat32(_ source: UnsafeBufferPointer<Float>, into tensor: inout VITSMockTensor) throws {
                try inner.writeFloat32(source, into: &tensor)
            }

            func readFloat32(from tensor: VITSMockTensor, into destination: UnsafeMutableBufferPointer<Float>) throws -> Int {
                try inner.readFloat32(from: tensor, into: destination)
            }

            func copyFrameWindow(
                from source: VITSMockTensor,
                axis: Int,
                startFrame: Int,
                frameCount: Int,
                into destination: inout VITSMockTensor
            ) throws {
                try inner.copyFrameWindow(
                    from: source,
                    axis: axis,
                    startFrame: startFrame,
                    frameCount: frameCount,
                    into: &destination
                )
            }
        }

        // Part A: GPT decode steps proceed while predicted acoustic prewarm is blocked on a latch.
        do {
            let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
                maxResidentBuckets: 2,
                prewarmEnabled: true,
                prewarmMinAvailableMB: 1
            )
            tempDirs.append(bundleURL)

            let enteredPriorLoad = DispatchSemaphore(value: 0)
            let releasePriorLoad = DispatchSemaphore(value: 0)
            let stateLock = OSAllocatedUnfairLock(initialState: (
                priorLoaded: false,
                stepsWhileBlocked: 0,
                enteredConfirmed: false,
                released: false
            ))
            final class PipelineBox: @unchecked Sendable {
                weak var pipeline: VITSPipeline<PrewarmInterceptBackend, MockTextFrontend>?
            }
            let box = PipelineBox()

            let inner = VITSMockBackend(
                targetSemanticTokens: 16,
                interChannels: 16,
                onStepHook: { stepIdx in
                    if stepIdx == 1 {
                        let waited = enteredPriorLoad.wait(timeout: .now() + 5.0)
                        if waited == .success {
                            stateLock.withLock { $0.enteredConfirmed = true }
                        }
                    } else if stepIdx >= 2 && stepIdx <= 5 {
                        stateLock.withLock { s in
                            if !s.priorLoaded {
                                s.stepsWhileBlocked += 1
                            }
                        }
                    } else if stepIdx == 6 {
                        let shouldSignal = stateLock.withLock { s -> Bool in
                            if s.released { return false }
                            s.released = true
                            return true
                        }
                        if shouldSignal {
                            releasePriorLoad.signal()
                        }
                        box.pipeline?.waitForPendingPrewarmForTesting()
                    }
                }
            )
            let backend = PrewarmInterceptBackend(inner: inner) { fnName in
                if fnName == "prior_96" {
                    enteredPriorLoad.signal()
                    _ = releasePriorLoad.wait(timeout: .now() + 5.0)
                    stateLock.withLock { $0.priorLoaded = true }
                }
            }

            let monitor = MemoryPressureMonitor(
                enableSystemSource: false,
                availableMemoryOverride: { 1024 * 1024 * 1024 }
            )
            let memoryManager = MemoryBudgetManager<PrewarmInterceptBackend>(
                policy: manifest.memoryPolicy,
                monitor: monitor
            )
            let frontend = MockTextFrontend(phonesPerSegment: 10)
            let pipeline = try VITSPipeline(
                manifest: manifest,
                bundleURL: bundleURL,
                backend: backend,
                frontend: frontend,
                memoryManager: memoryManager
            )
            box.pipeline = pipeline
            let voice = try pipeline.voiceStore.loadPrompt()
            let segment = try XCTUnwrap(try frontend.process(text: "async prewarm").first)
            var ctx = SynthesisContext<PrewarmInterceptBackend>(
                utteranceID: UUID(),
                sampleRate: 32_000,
                scratchPool: ScratchBufferPool(),
                cancellationToken: GSVCancellationToken(),
                memoryManager: memoryManager,
                rng: SplitMix64RNG(seed: 50),
                noiseRNG: SplitMix64RNG(seed: 51)
            )

            try pipeline.synthesizeSegment(segment, voice: voice, context: &ctx) { _ in }
            pipeline.waitForPendingPrewarmForTesting()

            let snap = stateLock.withLock { $0 }
            XCTAssertTrue(snap.enteredConfirmed, "Prewarm should start concurrently during GPT decode")
            XCTAssertEqual(snap.stepsWhileBlocked, 4, "GPT steps 2..5 must proceed without blocking on prior_96 load")
            XCTAssertTrue(snap.priorLoaded)
            XCTAssertTrue(memoryManager.isResident(stageID: "acoustic_prior", functionName: "prior_96"))
            XCTAssertTrue(memoryManager.isResident(stageID: "acoustic_flow", functionName: "flow_96"))
            XCTAssertGreaterThanOrEqual(memoryManager.metricsSnapshot().hitCount, 2)
        }

        // Part B: Cancelling cancellationToken skips subsequent flow_96 prewarm cleanly.
        do {
            let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
                maxResidentBuckets: 2,
                prewarmEnabled: true,
                prewarmMinAvailableMB: 1
            )
            tempDirs.append(bundleURL)

            let enteredPriorLoad = DispatchSemaphore(value: 0)
            let releasePriorLoad = DispatchSemaphore(value: 0)
            let token = GSVCancellationToken()

            let inner = VITSMockBackend(
                targetSemanticTokens: 16,
                interChannels: 16,
                onStepHook: { stepIdx in
                    if stepIdx == 1 {
                        _ = enteredPriorLoad.wait(timeout: .now() + 5.0)
                        token.cancel()
                    }
                }
            )
            let backend = PrewarmInterceptBackend(inner: inner) { fnName in
                if fnName == "prior_96" {
                    enteredPriorLoad.signal()
                    _ = releasePriorLoad.wait(timeout: .now() + 5.0)
                }
            }

            let monitor = MemoryPressureMonitor(
                enableSystemSource: false,
                availableMemoryOverride: { 1024 * 1024 * 1024 }
            )
            let memoryManager = MemoryBudgetManager<PrewarmInterceptBackend>(
                policy: manifest.memoryPolicy,
                monitor: monitor
            )
            let frontend = MockTextFrontend(phonesPerSegment: 10)
            let pipeline = try VITSPipeline(
                manifest: manifest,
                bundleURL: bundleURL,
                backend: backend,
                frontend: frontend,
                memoryManager: memoryManager
            )
            let voice = try pipeline.voiceStore.loadPrompt()
            let segment = try XCTUnwrap(try frontend.process(text: "async cancel").first)
            var ctx = SynthesisContext<PrewarmInterceptBackend>(
                utteranceID: UUID(),
                sampleRate: 32_000,
                scratchPool: ScratchBufferPool(),
                cancellationToken: token,
                memoryManager: memoryManager,
                rng: SplitMix64RNG(seed: 60),
                noiseRNG: SplitMix64RNG(seed: 61)
            )

            XCTAssertThrowsError(try pipeline.synthesizeSegment(segment, voice: voice, context: &ctx) { _ in }) { err in
                XCTAssertEqual(err as? GSVError, .cancelled)
            }
            releasePriorLoad.signal()
            pipeline.waitForPendingPrewarmForTesting()

            let loaded = inner.telemetrySnapshot().loadedFunctions
            XCTAssertFalse(loaded.contains("flow_96"), "Cancelled prewarm must skip flow_96 load")
            XCTAssertFalse(memoryManager.isResident(stageID: "acoustic_flow", functionName: "flow_96"))
        }

        // Part C: Normal runSemanticStage exit (e.g. bucket misprediction with uncancelled token) cancels stale prewarm.
        do {
            let (bundleURL, _) = try MockBundleGenerator.createTemporaryVITSBundle(
                maxResidentBuckets: 2,
                prewarmEnabled: true,
                prewarmMinAvailableMB: 1
            )
            tempDirs.append(bundleURL)
            let manifestURL = bundleURL.appendingPathComponent("bundle_manifest.json")
            var json = try XCTUnwrap(
                try JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as? [String: Any]
            )
            var pipelineJSON = try XCTUnwrap(json["pipeline"] as? [String: Any])
            var semanticJSON = try XCTUnwrap(pipelineJSON["semantic"] as? [String: Any])
            semanticJSON["max_new_tokens"] = 128
            pipelineJSON["semantic"] = semanticJSON
            json["pipeline"] = pipelineJSON
            try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys]).write(to: manifestURL)
            let manifest = try VoiceBundleManifest.load(from: manifestURL)

            let enteredPriorLoad = DispatchSemaphore(value: 0)
            let releasePriorLoad = DispatchSemaphore(value: 0)

            let inner = VITSMockBackend(
                targetSemanticTokens: 100,
                interChannels: 16,
                onStepHook: { stepIdx in
                    if stepIdx == 1 {
                        _ = enteredPriorLoad.wait(timeout: .now() + 5.0)
                    }
                }
            )
            let backend = PrewarmInterceptBackend(inner: inner) { fnName in
                if fnName == "prior_96" {
                    enteredPriorLoad.signal()
                    _ = releasePriorLoad.wait(timeout: .now() + 5.0)
                }
            }

            let monitor = MemoryPressureMonitor(
                enableSystemSource: false,
                availableMemoryOverride: { 1024 * 1024 * 1024 }
            )
            let memoryManager = MemoryBudgetManager<PrewarmInterceptBackend>(
                policy: manifest.memoryPolicy,
                monitor: monitor
            )
            let frontend = MockTextFrontend(phonesPerSegment: 10)
            let pipeline = try VITSPipeline(
                manifest: manifest,
                bundleURL: bundleURL,
                backend: backend,
                frontend: frontend,
                memoryManager: memoryManager
            )
            let voice = try pipeline.voiceStore.loadPrompt()
            let segment = try XCTUnwrap(try frontend.process(text: "mispredict").first)
            let token = GSVCancellationToken()
            var ctx = SynthesisContext<PrewarmInterceptBackend>(
                utteranceID: UUID(),
                sampleRate: 32_000,
                scratchPool: ScratchBufferPool(),
                cancellationToken: token,
                memoryManager: memoryManager,
                rng: SplitMix64RNG(seed: 62),
                noiseRNG: SplitMix64RNG(seed: 63)
            )

            // Predicted bucket is 96 (10 phones * 2), actual generated count is 100 -> uses 128 while prior_96 is blocked.
            try pipeline.synthesizeSegment(segment, voice: voice, context: &ctx) { _ in }
            XCTAssertFalse(token.isCancelled)
            releasePriorLoad.signal()
            pipeline.waitForPendingPrewarmForTesting()

            let loaded = inner.telemetrySnapshot().loadedFunctions
            XCTAssertFalse(loaded.contains("flow_96"), "Stale prewarm after runSemanticStage exit must skip flow_96")
            XCTAssertFalse(memoryManager.isResident(stageID: "acoustic_flow", functionName: "flow_96"))
            XCTAssertTrue(memoryManager.isResident(stageID: "acoustic_flow", functionName: "flow_128"))
        }
    }

    func testKVCapacityExhaustionThrowsAndMaxTargetPhonesBudget() throws {
        // Default bundle: prefillBuckets=[256, 384], acoustic=[96, 128, 256], kvCapacity=1024, ref=(4 phones + 4 codes).
        let (defaultURL, defaultManifest) = try MockBundleGenerator.createTemporaryVITSBundle(prewarmEnabled: false)
        tempDirs.append(defaultURL)

        XCTAssertEqual(
            VITSPipeline<VITSMockBackend, MockTextFrontend>.maxTargetPhones(
                manifest: defaultManifest,
                promptPhoneCount: 4,
                promptCodeCount: 4,
                minGenerationSteps: 16
            ),
            256
        )
        XCTAssertEqual(
            VITSPipeline<VITSMockBackend, MockTextFrontend>.maxTargetPhones(
                manifest: defaultManifest,
                promptPhoneCount: 100,
                promptCodeCount: 200,
                minGenerationSteps: 16
            ),
            84
        )
        XCTAssertEqual(
            VITSPipeline<VITSMockBackend, MockTextFrontend>.maxTargetPhones(
                manifest: defaultManifest,
                promptPhoneCount: 100,
                promptCodeCount: 200,
                minGenerationSteps: 680
            ),
            44
        )

        // Patch kv_capacity=384 (== max prefill bucket 384) so l0 == kvCapacity hits kvRemaining == 0.
        let (tightURL, _) = try MockBundleGenerator.createTemporaryVITSBundle(prewarmEnabled: false)
        tempDirs.append(tightURL)
        let manifestURL = tightURL.appendingPathComponent("bundle_manifest.json")
        var json = try XCTUnwrap(
            try JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as? [String: Any]
        )
        var artifacts = try XCTUnwrap(json["artifacts"] as? [String: Any])
        var semantic = try XCTUnwrap(artifacts["semantic"] as? [String: Any])
        var stateSpec = try XCTUnwrap(semantic["state"] as? [String: Any])
        stateSpec["kv_capacity"] = 384
        semantic["state"] = stateSpec
        artifacts["semantic"] = semantic
        json["artifacts"] = artifacts
        try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys]).write(to: manifestURL)

        let tightManifest = try VoiceBundleManifest.load(from: manifestURL)
        XCTAssertEqual(
            VITSPipeline<VITSMockBackend, MockTextFrontend>.maxTargetPhones(
                manifest: tightManifest,
                promptPhoneCount: 100,
                promptCodeCount: 100,
                minGenerationSteps: 16
            ),
            168
        )
        XCTAssertEqual(
            VITSPipeline<VITSMockBackend, MockTextFrontend>.maxTargetPhones(
                manifest: tightManifest,
                promptPhoneCount: 190,
                promptCodeCount: 190,
                minGenerationSteps: 16
            ),
            0
        )

        let backend = VITSMockBackend(targetSemanticTokens: 16, interChannels: 16)
        let frontend = MockTextFrontend(phonesPerSegment: 8)
        let pipeline = try VITSPipeline(
            manifest: tightManifest,
            bundleURL: tightURL,
            backend: backend,
            frontend: frontend
        )
        let voice = try pipeline.voiceStore.loadPrompt()
        XCTAssertEqual(try pipeline.maxTargetPhones(for: voice, minGenerationSteps: 16), 256)
        XCTAssertEqual(try pipeline.maxTargetPhones(for: voice, minGenerationSteps: 200), 176)

        var ctx = SynthesisContext<VITSMockBackend>(
            utteranceID: UUID(),
            sampleRate: 32_000,
            scratchPool: ScratchBufferPool(),
            cancellationToken: GSVCancellationToken(),
            memoryManager: pipeline.memoryManager,
            rng: SplitMix64RNG(seed: 70),
            noiseRNG: SplitMix64RNG(seed: 71)
        )

        // promptPhones(4) + targetPhones(376) + promptCodes(4) == 384 == kvCapacity -> kvRemaining == 0.
        let exactLimitSegment = FrontendSegment(phoneIDs: [Int32](repeating: 10, count: 376), text: "exact-kv")
        XCTAssertThrowsError(try pipeline.synthesizeSegment(exactLimitSegment, voice: voice, context: &ctx) { _ in }) { err in
            guard case GSVError.backendFailure(let detail) = err else {
                XCTFail("Expected GSVError.backendFailure when kvRemaining == 0, got \(err)")
                return
            }
            XCTAssertTrue(detail.contains("l0=384"), "Detail should cite l0: \(detail)")
            XCTAssertTrue(detail.contains("kvCapacity=384"), "Detail should cite kvCapacity: \(detail)")
            XCTAssertTrue(detail.contains("promptPhones=4"), "Detail should cite promptPhones: \(detail)")
            XCTAssertTrue(detail.contains("promptCodes=4"), "Detail should cite promptCodes: \(detail)")
            XCTAssertTrue(detail.contains("targetPhones=376"), "Detail should cite targetPhones: \(detail)")
        }

        // Manifest omitting optional artifacts.semantic.state falls back to kvCapacity == 1024 in BOTH init & maxTargetPhones.
        let (noStateURL, _) = try MockBundleGenerator.createTemporaryVITSBundle(prewarmEnabled: false)
        tempDirs.append(noStateURL)
        let noStateManifestURL = noStateURL.appendingPathComponent("bundle_manifest.json")
        var noStateJSON = try XCTUnwrap(
            try JSONSerialization.jsonObject(with: Data(contentsOf: noStateManifestURL)) as? [String: Any]
        )
        var noStateBackend = try XCTUnwrap(noStateJSON["backend"] as? [String: Any])
        noStateBackend["required_capabilities"] = ["multifunction"]
        noStateJSON["backend"] = noStateBackend

        var noStateArtifacts = try XCTUnwrap(noStateJSON["artifacts"] as? [String: Any])
        var noStateSemantic = try XCTUnwrap(noStateArtifacts["semantic"] as? [String: Any])
        noStateSemantic.removeValue(forKey: "state")
        noStateSemantic["functions"] = ["prefill_512", "prefill_1024", "step"]
        noStateArtifacts["semantic"] = noStateSemantic
        var noStateAcoustic = try XCTUnwrap(noStateArtifacts["acoustic"] as? [String: Any])
        noStateAcoustic["functions"] = ["prior_256", "prior_512", "flow_256", "flow_512"]
        noStateArtifacts["acoustic"] = noStateAcoustic
        noStateJSON["artifacts"] = noStateArtifacts

        var noStatePipeline = try XCTUnwrap(noStateJSON["pipeline"] as? [String: Any])
        var noStateSemPipe = try XCTUnwrap(noStatePipeline["semantic"] as? [String: Any])
        noStateSemPipe["prefill_buckets"] = [512, 1024]
        noStatePipeline["semantic"] = noStateSemPipe
        var noStateAcPipe = try XCTUnwrap(noStatePipeline["acoustic"] as? [String: Any])
        noStateAcPipe["buckets"] = [256, 512]
        noStatePipeline["acoustic"] = noStateAcPipe
        noStateJSON["pipeline"] = noStatePipeline

        var noStateResolved = try XCTUnwrap(noStateJSON["resolved_policy"] as? [String: Any])
        var noStateBuckets = try XCTUnwrap(noStateResolved["buckets"] as? [String: Any])
        noStateBuckets["semantic_prefill"] = [512, 1024]
        noStateBuckets["acoustic"] = [256, 512]
        noStateResolved["buckets"] = noStateBuckets
        noStateJSON["resolved_policy"] = noStateResolved

        try JSONSerialization.data(withJSONObject: noStateJSON, options: [.sortedKeys]).write(to: noStateManifestURL)
        let noStateManifest = try VoiceBundleManifest.load(from: noStateManifestURL)
        XCTAssertNil(noStateManifest.artifacts["semantic"]?.state)
        // min(512, 1024 - 700, 1024 - 700 - 64) == 260 (NOT 324).
        XCTAssertEqual(
            VITSPipeline<VITSMockBackend, MockTextFrontend>.maxTargetPhones(
                manifest: noStateManifest,
                promptPhoneCount: 300,
                promptCodeCount: 400,
                minGenerationSteps: 64
            ),
            260
        )
    }

    func testColdStartLoadsSemanticStepOnceBeforeMakeState() async throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            maxResidentBuckets: 2,
            prewarmEnabled: false,
            retainKVState: true
        )
        tempDirs.append(bundleURL)

        let backend = VITSMockBackend(targetSemanticTokens: 16, interChannels: 16)
        let frontend = MockTextFrontend(phonesPerSegment: 10)
        let pipeline = try VITSPipeline(
            manifest: manifest,
            bundleURL: bundleURL,
            backend: backend,
            frontend: frontend
        )
        let worker = SerialSynthesisWorker(pipeline: pipeline)
        _ = try await worker.synthesize(text: "cold start order", seed: 101, noiseSeed: 102) { _ in }

        let telemetry = backend.telemetrySnapshot()
        XCTAssertEqual(
            telemetry.loadedFunctions.filter { $0 == "step" }.count,
            1,
            "semantic/step must be loaded exactly once on cold start"
        )
        let stepLoadIdx = try XCTUnwrap(telemetry.lifecycleEvents.firstIndex(of: "load:step"))
        let makeStateIdx = try XCTUnwrap(telemetry.lifecycleEvents.firstIndex(of: "makeState"))
        XCTAssertLessThan(
            stepLoadIdx,
            makeStateIdx,
            "semantic/step must load BEFORE makeState so CoreMLBackend reuses the cached MLModel instead of double-loading"
        )
    }

    func testSafeMaxTargetPhonesFourWallSpecTable() throws {
        let (bundleURL, _) = try MockBundleGenerator.createTemporaryVITSBundle(prewarmEnabled: false)
        tempDirs.append(bundleURL)
        let manifestURL = bundleURL.appendingPathComponent("bundle_manifest.json")
        var json = try XCTUnwrap(
            try JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as? [String: Any]
        )

        var artifacts = try XCTUnwrap(json["artifacts"] as? [String: Any])
        var semanticArt = try XCTUnwrap(artifacts["semantic"] as? [String: Any])
        semanticArt["functions"] = ["prefill_256", "prefill_384", "prefill_512", "prefill_640", "step"]
        var stateSpec = try XCTUnwrap(semanticArt["state"] as? [String: Any])
        stateSpec["kv_capacity"] = 1024
        semanticArt["state"] = stateSpec
        artifacts["semantic"] = semanticArt

        var acousticArt = try XCTUnwrap(artifacts["acoustic"] as? [String: Any])
        acousticArt["functions"] = [
            "prior_96", "prior_128", "prior_192", "prior_256", "prior_384", "prior_512",
            "flow_96", "flow_128", "flow_192", "flow_256", "flow_384", "flow_512",
        ]
        artifacts["acoustic"] = acousticArt
        json["artifacts"] = artifacts

        var pipelineJSON = try XCTUnwrap(json["pipeline"] as? [String: Any])
        var semPipe = try XCTUnwrap(pipelineJSON["semantic"] as? [String: Any])
        semPipe["prefill_buckets"] = [256, 384, 512, 640]
        semPipe["max_new_tokens"] = 1000
        pipelineJSON["semantic"] = semPipe
        var acPipe = try XCTUnwrap(pipelineJSON["acoustic"] as? [String: Any])
        acPipe["buckets"] = [96, 128, 192, 256, 384, 512]
        pipelineJSON["acoustic"] = acPipe
        json["pipeline"] = pipelineJSON

        var resolved = try XCTUnwrap(json["resolved_policy"] as? [String: Any])
        var buckets = try XCTUnwrap(resolved["buckets"] as? [String: Any])
        buckets["semantic_prefill"] = [256, 384, 512, 640]
        buckets["acoustic"] = [96, 128, 192, 256, 384, 512]
        resolved["buckets"] = buckets
        json["resolved_policy"] = resolved

        try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys]).write(to: manifestURL)
        let manifest = try VoiceBundleManifest.load(from: manifestURL)

        typealias Pipeline = VITSPipeline<VITSMockBackend, MockTextFrontend>
        XCTAssertEqual(Pipeline.defaultMaxTokensPerPhone, 2.5)
        XCTAssertEqual(Pipeline.minimumSafeTargetPhones, 16)

        // R = 85 + 190 = 275 -> wallAcoustic = floor(512 / 2.5) = 204
        XCTAssertEqual(Pipeline.safeMaxTargetPhones(manifest: manifest, promptPhoneCount: 85, promptCodeCount: 190), 204)
        // R = 160 + 290 = 450 -> wallKV = floor((1024 - 450) / 3.5) = 164
        XCTAssertEqual(Pipeline.safeMaxTargetPhones(manifest: manifest, promptPhoneCount: 160, promptCodeCount: 290), 164)
        // R = 230 + 400 = 630 -> wallPrefill = 640 - 630 = 10 (< minimumSafeTargetPhones 16)
        let lowHeadroom = Pipeline.safeMaxTargetPhones(manifest: manifest, promptPhoneCount: 230, promptCodeCount: 400)
        XCTAssertEqual(lowHeadroom, 10)
        XCTAssertLessThan(lowHeadroom, Pipeline.minimumSafeTargetPhones)

        // Instance method parity & invalid alpha guard
        let pipeline = try Pipeline(
            manifest: manifest,
            bundleURL: bundleURL,
            backend: VITSMockBackend(),
            frontend: MockTextFrontend(phonesPerSegment: 8)
        )
        XCTAssertEqual(pipeline.safeMaxTargetPhones(promptPhoneCount: 85, promptCodeCount: 190), 204)
        XCTAssertEqual(pipeline.safeMaxTargetPhones(promptPhoneCount: 160, promptCodeCount: 290), 164)
        XCTAssertEqual(pipeline.safeMaxTargetPhones(promptPhoneCount: 230, promptCodeCount: 400), 10)
        XCTAssertEqual(pipeline.safeMaxTargetPhones(promptPhoneCount: 85, promptCodeCount: 190, maxTokensPerPhone: 0.0), 0)
        XCTAssertEqual(pipeline.safeMaxTargetPhones(promptPhoneCount: 85, promptCodeCount: 190, maxTokensPerPhone: -1.0), 0)
        XCTAssertEqual(pipeline.safeMaxTargetPhones(promptPhoneCount: 85, promptCodeCount: 190, maxTokensPerPhone: .nan), 0)

        // wallMaxNew binding when max_new_tokens is small (200 / 2.5 = 80)
        semPipe["max_new_tokens"] = 200
        pipelineJSON["semantic"] = semPipe
        json["pipeline"] = pipelineJSON
        try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys]).write(to: manifestURL)
        let maxNewManifest = try VoiceBundleManifest.load(from: manifestURL)
        XCTAssertEqual(Pipeline.safeMaxTargetPhones(manifest: maxNewManifest, promptPhoneCount: 85, promptCodeCount: 190), 80)
    }

    func testTruncationObservabilityWhenMaxStepsExhaustedWithoutEOS() async throws {
        // Default mock bundle has max_new_tokens = 64.
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(prewarmEnabled: false)
        tempDirs.append(bundleURL)

        // 1. Mock GPT never emits EOS (targetSemanticTokens >> max_new_tokens=64) -> truncatedSegmentCount == 1.
        do {
            let backend = VITSMockBackend(targetSemanticTokens: 10_000, interChannels: 16)
            let frontend = MockTextFrontend(phonesPerSegment: 8)
            let pipeline = try VITSPipeline(
                manifest: manifest,
                bundleURL: bundleURL,
                backend: backend,
                frontend: frontend
            )
            let worker = SerialSynthesisWorker(pipeline: pipeline)
            let result = try await worker.synthesize(text: "never stops", seed: 201, noiseSeed: 202) { _ in }
            XCTAssertEqual(result.segmentCount, 1)
            XCTAssertEqual(result.truncatedSegmentCount, 1)
            XCTAssertTrue(result.hitMaxStepsWithoutEOS)
        }

        // 2. Normal EOS before maxSteps -> truncatedSegmentCount == 0 & hitMaxStepsWithoutEOS == false.
        do {
            let backend = VITSMockBackend(targetSemanticTokens: 16, interChannels: 16)
            let frontend = MockTextFrontend(phonesPerSegment: 8)
            let pipeline = try VITSPipeline(
                manifest: manifest,
                bundleURL: bundleURL,
                backend: backend,
                frontend: frontend
            )
            let worker = SerialSynthesisWorker(pipeline: pipeline)
            let result = try await worker.synthesize(text: "normal eos", seed: 203, noiseSeed: 204) { _ in }
            XCTAssertEqual(result.segmentCount, 1)
            XCTAssertEqual(result.truncatedSegmentCount, 0)
            XCTAssertFalse(result.hitMaxStepsWithoutEOS)
        }
    }

    func testTwoTierResidencySoftBucketsVsFullUnload() async throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            maxResidentBuckets: 4,
            prewarmEnabled: false,
            retainKVState: true
        )
        tempDirs.append(bundleURL)

        let backend = VITSMockBackend(targetSemanticTokens: 16, interChannels: 16)
        let frontend = MockTextFrontend(phonesPerSegment: 10)
        let memoryManager = MemoryBudgetManager<VITSMockBackend>(
            policy: manifest.memoryPolicy,
            monitor: MemoryPressureMonitor(enableSystemSource: false)
        )
        let pipeline = try VITSPipeline(
            manifest: manifest,
            bundleURL: bundleURL,
            backend: backend,
            frontend: frontend,
            memoryManager: memoryManager
        )
        let worker = SerialSynthesisWorker(pipeline: pipeline)

        _ = try await worker.synthesize(text: "two tier residency", seed: 301, noiseSeed: 302) { _ in }

        // All 5 stages should be resident after synthesis (maxResidentBuckets == 4 covers 3 bucketed + 2 pinnedBase).
        XCTAssertTrue(memoryManager.isResident(stageID: "semantic_step", functionName: "step"))
        XCTAssertTrue(memoryManager.isResident(stageID: "vocoder", functionName: "vocoder"))
        XCTAssertTrue(memoryManager.isResident(stageID: "semantic_prefill", functionName: "prefill_256"))
        XCTAssertTrue(memoryManager.isResident(stageID: "acoustic_prior", functionName: "prior_96"))
        XCTAssertTrue(memoryManager.isResident(stageID: "acoustic_flow", functionName: "flow_96"))
        XCTAssertEqual(backend.telemetrySnapshot().stateReleaseCount, 0)

        // Soft idle eviction: pinnedBase (semantic_step, vocoder) remain resident; bucketed stages and KV state are evicted.
        await worker.evictIdleCaches(level: .softBuckets(releaseKVState: true))
        XCTAssertTrue(memoryManager.isResident(stageID: "semantic_step", functionName: "step"))
        XCTAssertTrue(memoryManager.isResident(stageID: "vocoder", functionName: "vocoder"))
        XCTAssertFalse(memoryManager.isResident(stageID: "semantic_prefill", functionName: "prefill_256"))
        XCTAssertFalse(memoryManager.isResident(stageID: "acoustic_prior", functionName: "prior_96"))
        XCTAssertFalse(memoryManager.isResident(stageID: "acoustic_flow", functionName: "flow_96"))
        XCTAssertEqual(backend.telemetrySnapshot().stateReleaseCount, 1)

        // Full unload: all 5 stages (including pinnedBase) are evicted.
        await worker.evictIdleCaches(level: .fullUnload)
        XCTAssertFalse(memoryManager.isResident(stageID: "semantic_step", functionName: "step"))
        XCTAssertFalse(memoryManager.isResident(stageID: "vocoder", functionName: "vocoder"))
        XCTAssertFalse(memoryManager.isResident(stageID: "semantic_prefill", functionName: "prefill_256"))
        XCTAssertFalse(memoryManager.isResident(stageID: "acoustic_prior", functionName: "prior_96"))
        XCTAssertFalse(memoryManager.isResident(stageID: "acoustic_flow", functionName: "flow_96"))
        XCTAssertEqual(memoryManager.residentBucketCount(), 0)
    }

    func testInFlightPrewarmCommitsDuringAcousticStageAndDiscardsAfterSegmentReturn() throws {
        final class LoadInterceptBackend: InferenceBackend, @unchecked Sendable {
            typealias Tensor = VITSMockTensor
            typealias State = VITSMockKVState
            typealias Function = VITSMockFunction

            static var backendID: BackendID { .coreml }
            static var capabilities: BackendCapabilities { [.statefulKV, .multifunction, .outputBackings] }

            let inner: VITSMockBackend
            let onLoadHook: @Sendable (String) -> Void

            init(inner: VITSMockBackend, onLoadHook: @escaping @Sendable (String) -> Void) {
                self.inner = inner
                self.onLoadHook = onLoadHook
            }

            func loadFunction(
                artifact: VoiceBundleManifest.ArtifactSpec,
                bundleURL: URL,
                functionName: String,
                computeUnits: ComputeUnitPreference
            ) throws -> VITSMockFunction {
                onLoadHook(functionName)
                return try inner.loadFunction(
                    artifact: artifact,
                    bundleURL: bundleURL,
                    functionName: functionName,
                    computeUnits: computeUnits
                )
            }

            func makeState(
                artifact: VoiceBundleManifest.ArtifactSpec,
                bundleURL: URL,
                capacity: Int,
                dtype: StateDType
            ) throws -> VITSMockKVState {
                try inner.makeState(artifact: artifact, bundleURL: bundleURL, capacity: capacity, dtype: dtype)
            }

            func makeTensor(shape: [Int], dtype: TensorDType) throws -> VITSMockTensor {
                try inner.makeTensor(shape: shape, dtype: dtype)
            }

            func makeTensorWrappingHostBuffer(
                shape: [Int],
                dtype: TensorDType,
                baseAddress: UnsafeMutableRawPointer,
                byteCount: Int
            ) throws -> VITSMockTensor {
                try inner.makeTensorWrappingHostBuffer(
                    shape: shape,
                    dtype: dtype,
                    baseAddress: baseAddress,
                    byteCount: byteCount
                )
            }

            func writeInt32(_ source: UnsafeBufferPointer<Int32>, into tensor: inout VITSMockTensor) throws {
                try inner.writeInt32(source, into: &tensor)
            }

            func writeFloat32(_ source: UnsafeBufferPointer<Float>, into tensor: inout VITSMockTensor) throws {
                try inner.writeFloat32(source, into: &tensor)
            }

            func readFloat32(from tensor: VITSMockTensor, into destination: UnsafeMutableBufferPointer<Float>) throws -> Int {
                try inner.readFloat32(from: tensor, into: destination)
            }

            func copyFrameWindow(
                from source: VITSMockTensor,
                axis: Int,
                startFrame: Int,
                frameCount: Int,
                into destination: inout VITSMockTensor
            ) throws {
                try inner.copyFrameWindow(
                    from: source,
                    axis: axis,
                    startFrame: startFrame,
                    frameCount: frameCount,
                    into: &destination
                )
            }
        }

        // Part A: flow_96 prewarm starts during runSemanticStage, stays in-flight across runSemanticStage exit,
        // and finishes during runAcousticStage's prior_96 invoke -> commits cleanly with flow_96 loadCount == 1.
        do {
            let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
                maxResidentBuckets: 2,
                prewarmEnabled: true,
                prewarmMinAvailableMB: 1
            )
            tempDirs.append(bundleURL)

            let enteredFlowPrewarm = DispatchSemaphore(value: 0)
            let releaseFlowPrewarm = DispatchSemaphore(value: 0)
            final class PipelineBox: @unchecked Sendable {
                weak var pipeline: VITSPipeline<LoadInterceptBackend, MockTextFrontend>?
            }
            let box = PipelineBox()
            let flowWaitEntered = OSAllocatedUnfairLock(initialState: false)

            let inner = VITSMockBackend(
                targetSemanticTokens: 12,
                interChannels: 16,
                onStepHook: { stepIdx in
                    if stepIdx == 1 {
                        // Ensure prewarmQueue has already entered flow_96 load before runSemanticStage exits.
                        _ = enteredFlowPrewarm.wait(timeout: .now() + 5.0)
                    }
                },
                onPriorInvokeHook: {
                    // Release flow_96 during runAcousticStage (after runSemanticStage has returned)
                    // and wait for prewarmQueue so commit completes before runAcousticStage pins flow_96.
                    releaseFlowPrewarm.signal()
                    box.pipeline?.drainBackgroundWork()
                }
            )
            let backend = LoadInterceptBackend(inner: inner) { fnName in
                if fnName == "flow_96" {
                    let shouldBlock = flowWaitEntered.withLock { entered -> Bool in
                        if entered { return false }
                        entered = true
                        return true
                    }
                    if shouldBlock {
                        enteredFlowPrewarm.signal()
                        _ = releaseFlowPrewarm.wait(timeout: .now() + 5.0)
                    }
                }
            }

            let monitor = MemoryPressureMonitor(
                enableSystemSource: false,
                availableMemoryOverride: { 1024 * 1024 * 1024 }
            )
            let memoryManager = MemoryBudgetManager<LoadInterceptBackend>(
                policy: manifest.memoryPolicy,
                monitor: monitor
            )
            let frontend = MockTextFrontend(phonesPerSegment: 10)
            let pipeline = try VITSPipeline(
                manifest: manifest,
                bundleURL: bundleURL,
                backend: backend,
                frontend: frontend,
                memoryManager: memoryManager
            )
            box.pipeline = pipeline
            let voice = try pipeline.voiceStore.loadPrompt()
            let segment = try XCTUnwrap(try frontend.process(text: "commit in acoustic").first)
            var ctx = SynthesisContext<LoadInterceptBackend>(
                utteranceID: UUID(),
                sampleRate: 32_000,
                scratchPool: ScratchBufferPool(),
                cancellationToken: GSVCancellationToken(),
                memoryManager: memoryManager,
                rng: SplitMix64RNG(seed: 401),
                noiseRNG: SplitMix64RNG(seed: 402)
            )

            try pipeline.synthesizeSegment(segment, voice: voice, context: &ctx) { _ in }
            pipeline.drainBackgroundWork()

            let flowLoads = inner.telemetrySnapshot().loadedFunctions.filter { $0 == "flow_96" }.count
            XCTAssertEqual(flowLoads, 1, "In-flight flow_96 prewarm finishing during runAcousticStage must commit without reload")
            XCTAssertTrue(memoryManager.isResident(stageID: "acoustic_flow", functionName: "flow_96"))
            XCTAssertGreaterThanOrEqual(memoryManager.metricsSnapshot().hitCount, 2)
        }

        // Part B: A slow mispredicted prewarm finishing AFTER synthesizeSegment returns is discarded.
        do {
            let (bundleURL, _) = try MockBundleGenerator.createTemporaryVITSBundle(
                maxResidentBuckets: 2,
                prewarmEnabled: true,
                prewarmMinAvailableMB: 1
            )
            tempDirs.append(bundleURL)
            let manifestURL = bundleURL.appendingPathComponent("bundle_manifest.json")
            var json = try XCTUnwrap(
                try JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as? [String: Any]
            )
            var pipelineJSON = try XCTUnwrap(json["pipeline"] as? [String: Any])
            var semanticJSON = try XCTUnwrap(pipelineJSON["semantic"] as? [String: Any])
            semanticJSON["max_new_tokens"] = 128
            pipelineJSON["semantic"] = semanticJSON
            json["pipeline"] = pipelineJSON
            try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys]).write(to: manifestURL)
            let manifest = try VoiceBundleManifest.load(from: manifestURL)

            let enteredPrior96 = DispatchSemaphore(value: 0)
            let releasePrior96 = DispatchSemaphore(value: 0)

            let inner = VITSMockBackend(
                targetSemanticTokens: 100,
                interChannels: 16,
                onStepHook: { stepIdx in
                    if stepIdx == 1 {
                        _ = enteredPrior96.wait(timeout: .now() + 5.0)
                    }
                }
            )
            let backend = LoadInterceptBackend(inner: inner) { fnName in
                if fnName == "prior_96" {
                    enteredPrior96.signal()
                    _ = releasePrior96.wait(timeout: .now() + 5.0)
                }
            }

            let monitor = MemoryPressureMonitor(
                enableSystemSource: false,
                availableMemoryOverride: { 1024 * 1024 * 1024 }
            )
            let memoryManager = MemoryBudgetManager<LoadInterceptBackend>(
                policy: manifest.memoryPolicy,
                monitor: monitor
            )
            let frontend = MockTextFrontend(phonesPerSegment: 10)
            let pipeline = try VITSPipeline(
                manifest: manifest,
                bundleURL: bundleURL,
                backend: backend,
                frontend: frontend,
                memoryManager: memoryManager
            )
            let voice = try pipeline.voiceStore.loadPrompt()
            let segment = try XCTUnwrap(try frontend.process(text: "discard after return").first)
            var ctx = SynthesisContext<LoadInterceptBackend>(
                utteranceID: UUID(),
                sampleRate: 32_000,
                scratchPool: ScratchBufferPool(),
                cancellationToken: GSVCancellationToken(),
                memoryManager: memoryManager,
                rng: SplitMix64RNG(seed: 403),
                noiseRNG: SplitMix64RNG(seed: 404)
            )

            // Actual generated tokens (100) use bucket 128; prior_96 prewarm finishes only after synthesizeSegment returns.
            try pipeline.synthesizeSegment(segment, voice: voice, context: &ctx) { _ in }
            releasePrior96.signal()
            pipeline.drainBackgroundWork()

            XCTAssertFalse(
                memoryManager.isResident(stageID: "acoustic_prior", functionName: "prior_96"),
                "Prewarm finishing after synthesizeSegment returns must be discarded"
            )
            XCTAssertFalse(memoryManager.isResident(stageID: "acoustic_flow", functionName: "flow_96"))
            XCTAssertTrue(memoryManager.isResident(stageID: "acoustic_prior", functionName: "prior_128"))
            XCTAssertTrue(memoryManager.isResident(stageID: "acoustic_flow", functionName: "flow_128"))
        }
    }
}

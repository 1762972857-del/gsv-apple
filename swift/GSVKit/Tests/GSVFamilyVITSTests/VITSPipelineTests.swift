import Darwin.malloc
import Foundation
import GSVFamilyVITS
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
            let backend = VITSMockBackend(targetSemanticTokens: 16, interChannels: 16)
            let frontend = MockTextFrontend(phonesPerSegment: 10)
            let pipeline = try VITSPipeline(
                manifest: manifest,
                bundleURL: bundleURL,
                backend: backend,
                frontend: frontend,
                memoryManager: memoryManager
            )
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
            let backend = VITSMockBackend(targetSemanticTokens: 16, interChannels: 16)
            let frontend = MockTextFrontend(phonesPerSegment: 10)
            let pipeline = try VITSPipeline(
                manifest: manifest,
                bundleURL: bundleURL,
                backend: backend,
                frontend: frontend,
                memoryManager: memoryManager
            )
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
}

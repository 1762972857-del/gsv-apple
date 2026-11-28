import Dispatch
import Foundation
import os

public final class SerialSynthesisWorker<Pipeline: ModelFamilyPipeline>: @unchecked Sendable {
    public let pipeline: Pipeline
    public let inferenceQueue: DispatchQueue

    // Accessed exclusively on `inferenceQueue`.
    private let scratchPool: ScratchBufferPool
    private let shutdownLock = OSAllocatedUnfairLock<Bool>(initialState: false)
    private var pressureObserverID: UUID?

    public init(
        pipeline: Pipeline,
        queueLabel: String = "com.gsvkit.inference.serial"
    ) {
        self.pipeline = pipeline
        self.inferenceQueue = DispatchQueue(label: queueLabel, qos: .userInitiated)
        let vocabCap = max(2048, pipeline.manifest.pipeline.semantic.vocabSize ?? 2048)
        let topKCap = max(64, pipeline.manifest.pipeline.semantic.samplerDefaults.topK)
        let vocoderSamples = pipeline.manifest.pipeline.vocoder.window.frames * pipeline.manifest.pipeline.vocoder.hopSamples
        self.scratchPool = ScratchBufferPool(
            initialVocabCapacity: vocabCap,
            initialTopKCapacity: topKCap,
            initialIOFloatCapacity: max(65536, vocoderSamples),
            initialIOInt32Capacity: 4096
        )

        self.pressureObserverID = pipeline.memoryManager.monitor.addRisingEdgeHandler { [weak self] in
            guard let self else { return }
            self.inferenceQueue.async { [weak self] in
                guard let self else { return }
                self.drainPendingPressureOnInferenceQueue()
            }
        }
    }

    deinit {
        if let observerID = pressureObserverID {
            pipeline.memoryManager.monitor.removeRisingEdgeHandler(observerID)
        }
    }

    public func preloadVoice(named voiceName: String? = nil) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            inferenceQueue.async {
                dispatchPrecondition(condition: .notOnQueue(.main))
                if self.shutdownLock.withLock({ $0 }) {
                    continuation.resume(throwing: GSVError.cancelled)
                    return
                }
                do {
                    _ = try self.pipeline.voiceStore.loadPrompt(named: voiceName)
                    continuation.resume()
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    public func evictIdleCaches(level: CacheEvictionLevel) async {
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            inferenceQueue.async {
                dispatchPrecondition(condition: .notOnQueue(.main))
                switch level {
                case .softBuckets:
                    self.pipeline.memoryManager.evictIdleCaches(level: level, scratchPool: self.scratchPool)
                case .fullUnload:
                    self.performFullUnloadOnInferenceQueue()
                }
                continuation.resume()
            }
        }
    }

    public func shutdownAndDrain() async {
        shutdownLock.withLock { $0 = true }
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            inferenceQueue.async {
                dispatchPrecondition(condition: .notOnQueue(.main))
                self.performFullUnloadOnInferenceQueue()
                continuation.resume()
            }
        }
    }

    public func enqueueSynthesis(
        text: String,
        voiceName: String? = nil,
        utteranceID: UUID = UUID(),
        seed: UInt64? = nil,
        noiseSeed: UInt64? = nil,
        cancellationToken: GSVCancellationToken,
        onSynthesisStarted: (@Sendable () -> Void)? = nil,
        onChunkReady: @escaping @Sendable (AudioChunk) throws -> Void,
        completion: @escaping @Sendable (Result<SynthesisResult, Error>) -> Void
    ) {
        inferenceQueue.async {
            dispatchPrecondition(condition: .notOnQueue(.main))
            if self.shutdownLock.withLock({ $0 }) {
                completion(.failure(GSVError.cancelled))
                return
            }

            let startTime = DispatchTime.now().uptimeNanoseconds
            let memoryManager = self.pipeline.memoryManager

            do {
                try cancellationToken.throwIfCancelled()
                memoryManager.beginUtterance()
                onSynthesisStarted?()
                defer {
                    memoryManager.finishUtteranceKVLifecycle()
                }

                let voice = try self.pipeline.voiceStore.loadPrompt(named: voiceName)
                try cancellationToken.throwIfCancelled()
                try memoryManager.checkPressureAndDrainIfNeeded(
                    scratchPool: self.scratchPool,
                    cancellationToken: cancellationToken
                )

                let segments = try self.pipeline.frontend.process(text: text)
                let sampleRate = self.pipeline.manifest.audio.sampleRate
                var context = SynthesisContext<Pipeline.Backend>(
                    utteranceID: utteranceID,
                    sampleRate: sampleRate,
                    scratchPool: self.scratchPool,
                    cancellationToken: cancellationToken,
                    memoryManager: memoryManager,
                    rng: SplitMix64RNG(seed: seed),
                    noiseRNG: SplitMix64RNG(seed: noiseSeed)
                )

                var totalChunks = 0
                var totalSamples: Int64 = 0

                for segment in segments {
                    try context.checkSafePoint()
                    try self.pipeline.synthesizeSegment(
                        segment,
                        voice: voice,
                        context: &context
                    ) { chunk in
                        dispatchPrecondition(condition: .notOnQueue(.main))
                        try onChunkReady(chunk)
                        totalChunks += 1
                        totalSamples += Int64(chunk.samples.count)
                    }
                    context.chunkIndexCounter = totalChunks
                    context.emittedSampleOffset = totalSamples
                }

                let elapsedNs = DispatchTime.now().uptimeNanoseconds - startTime
                let result = SynthesisResult(
                    utteranceID: utteranceID,
                    sampleRate: sampleRate,
                    totalSamples: totalSamples,
                    totalChunks: totalChunks,
                    segmentCount: segments.count,
                    elapsedSeconds: Double(elapsedNs) / 1_000_000_000.0,
                    truncatedSegmentCount: context.truncatedSegmentCount
                )
                completion(.success(result))
            } catch {
                if error as? GSVError == .modelUnloadedOnMemoryPressure {
                    self.pipeline.drainBackgroundWork()
                    self.pipeline.voiceStore.clearCache()
                    self.pipeline.backend.purgeExpiredCaches()
                }
                completion(.failure(error))
            }
        }
    }

    public func synthesize(
        text: String,
        voiceName: String? = nil,
        utteranceID: UUID = UUID(),
        seed: UInt64? = nil,
        noiseSeed: UInt64? = nil,
        cancellationToken: GSVCancellationToken = GSVCancellationToken(),
        onChunkReady: (@Sendable (AudioChunk) throws -> Void)? = nil,
        onSynthesisStarted: (@Sendable () -> Void)? = nil
    ) async throws -> SynthesisResult {
        try await withCheckedThrowingContinuation { continuation in
            enqueueSynthesis(
                text: text,
                voiceName: voiceName,
                utteranceID: utteranceID,
                seed: seed,
                noiseSeed: noiseSeed,
                cancellationToken: cancellationToken,
                onSynthesisStarted: onSynthesisStarted,
                onChunkReady: { chunk in
                    try onChunkReady?(chunk)
                },
                completion: { result in
                    continuation.resume(with: result)
                }
            )
        }
    }

    private func drainPendingPressureOnInferenceQueue() {
        dispatchPrecondition(condition: .notOnQueue(.main))
        guard pipeline.memoryManager.monitor.hasPendingPressure else { return }
        let outcome = try? pipeline.memoryManager.drainPendingPressureInternal(
            scratchPool: scratchPool,
            cancellationToken: nil,
            throwOnReleaseAll: false
        )
        if outcome?.triggeredFullUnload == true {
            pipeline.drainBackgroundWork()
            pipeline.voiceStore.clearCache()
            pipeline.backend.purgeExpiredCaches()
        }
    }

    private func performFullUnloadOnInferenceQueue() {
        // Bump epoch and cancel prewarm first, wait for in-flight background prewarms to exit,
        // then sweep again so no stale prewarm can repopulate caches after teardown.
        pipeline.memoryManager.evictIdleCaches(level: .fullUnload, scratchPool: scratchPool)
        pipeline.drainBackgroundWork()
        pipeline.memoryManager.evictIdleCaches(level: .fullUnload, scratchPool: scratchPool)
        pipeline.voiceStore.clearCache()
        pipeline.backend.purgeExpiredCaches()
    }
}

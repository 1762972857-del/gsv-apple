import Dispatch
import Foundation

/// Dedicated non-`MainActor` serial inference worker owning one statically specialized ``ModelFamilyPipeline``.
///
/// Architectural guarantees:
/// - Executes voice loading, text frontend tokenization, model bucket loading, and synthesis strictly
///   on `DispatchQueue(label: "com.gsvkit.inference.serial", qos: .userInitiated)`.
/// - Enforces `dispatchPrecondition(condition: .notOnQueue(.main))` at entry points so SwiftUI/UI
///   threads are never blocked by inference or memory reclamation.
/// - Coordinates `MemoryBudgetManager` utterance lifecycle (`beginUtterance()`, `finishUtteranceKVLifecycle()`)
///   and per-utterance `ScratchBufferPool` reuse across jobs on the serial queue.
public final class SerialSynthesisWorker<Pipeline: ModelFamilyPipeline>: @unchecked Sendable {
    public let pipeline: Pipeline

    /// Dedicated serial background queue for all inference, G2P, and safe-point reclamation.
    public let inferenceQueue: DispatchQueue

    // Accessed exclusively on `inferenceQueue`.
    private let scratchPool: ScratchBufferPool

    /// Create a serial synthesis worker wrapping a statically specialized pipeline.
    ///
    /// - Parameters:
    ///   - pipeline: Initialized ``ModelFamilyPipeline`` instance.
    ///   - queueLabel: Optional custom `DispatchQueue` label.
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
    }

    /// Preload the default (or named) memory-mapped voice prompt on `inferenceQueue`.
    ///
    /// - Parameters:
    ///   - voiceName: Optional voice prompt key; `nil` uses `manifest.voices.defaultVoice`.
    /// - Throws: ``GSVError.voiceNotFound`` or ``GSVError.voicePromptIntegrityFailed``.
    public func preloadVoice(named voiceName: String? = nil) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            inferenceQueue.async {
                dispatchPrecondition(condition: .notOnQueue(.main))
                do {
                    _ = try self.pipeline.voiceStore.loadPrompt(named: voiceName)
                    continuation.resume()
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    /// Enqueue one streaming synthesis job onto `inferenceQueue`.
    ///
    /// If `cancellationToken` is already cancelled when this job reaches the head of `inferenceQueue`
    /// (for example during rapid `A -> B -> A` preemption), returns ``GSVError.cancelled`` immediately.
    ///
    /// - Parameters:
    ///   - text: Input text to tokenize and synthesize.
    ///   - voiceName: Free-form voice prompt name (`nil` selects `manifest.voices.defaultVoice`).
    ///   - utteranceID: Unique identifier for this utterance.
    ///   - seed: Optional deterministic SplitMix64 seed for token sampling.
    ///   - noiseSeed: Optional deterministic SplitMix64 seed for acoustic/CFM noise.
    ///   - cancellationToken: Cooperative cancellation token checked at every safe point.
    ///   - onChunkReady: Synchronous callback executed on `inferenceQueue` as each ``AudioChunk`` is ready.
    ///   - completion: Completion handler invoked on `inferenceQueue` with ``SynthesisResult`` or error.
    public func enqueueSynthesis(
        text: String,
        voiceName: String? = nil,
        utteranceID: UUID = UUID(),
        seed: UInt64? = nil,
        noiseSeed: UInt64? = nil,
        cancellationToken: GSVCancellationToken,
        onChunkReady: @escaping @Sendable (AudioChunk) throws -> Void,
        completion: @escaping @Sendable (Result<SynthesisResult, Error>) -> Void
    ) {
        inferenceQueue.async {
            dispatchPrecondition(condition: .notOnQueue(.main))
            let startTime = DispatchTime.now().uptimeNanoseconds
            let memoryManager = self.pipeline.memoryManager

            do {
                try cancellationToken.throwIfCancelled()
                memoryManager.beginUtterance()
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
                    elapsedSeconds: Double(elapsedNs) / 1_000_000_000.0
                )
                completion(.success(result))
            } catch {
                completion(.failure(error))
            }
        }
    }

    /// Execute one serialized synthesis job using Swift structured `async throws`.
    ///
    /// - Parameters:
    ///   - text: Input text to synthesize.
    ///   - voiceName: Optional voice prompt name (`nil` uses `manifest.voices.defaultVoice`).
    ///   - utteranceID: Unique identifier for this utterance.
    ///   - seed: Optional deterministic sampler seed.
    ///   - noiseSeed: Optional deterministic noise seed.
    ///   - cancellationToken: Optional cooperative cancellation token.
    ///   - onChunkReady: Optional streaming callback invoked on `inferenceQueue` per chunk.
    /// - Returns: Completed ``SynthesisResult``.
    /// - Throws: ``GSVError`` on cancellation, memory pressure, or pipeline failure.
    public func synthesize(
        text: String,
        voiceName: String? = nil,
        utteranceID: UUID = UUID(),
        seed: UInt64? = nil,
        noiseSeed: UInt64? = nil,
        cancellationToken: GSVCancellationToken = GSVCancellationToken(),
        onChunkReady: (@Sendable (AudioChunk) throws -> Void)? = nil
    ) async throws -> SynthesisResult {
        try await withCheckedThrowingContinuation { continuation in
            enqueueSynthesis(
                text: text,
                voiceName: voiceName,
                utteranceID: utteranceID,
                seed: seed,
                noiseSeed: noiseSeed,
                cancellationToken: cancellationToken,
                onChunkReady: { chunk in
                    try onChunkReady?(chunk)
                },
                completion: { result in
                    continuation.resume(with: result)
                }
            )
        }
    }
}

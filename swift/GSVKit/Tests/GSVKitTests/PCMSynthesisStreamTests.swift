import Dispatch
import Foundation
import GSVAudio
import GSVRuntime
import GSVTestSupport
import os
import XCTest

private struct CountingPipelineWrapper<Inner: ModelFamilyPipeline>: ModelFamilyPipeline {
    static var familyID: ModelFamilyID { Inner.familyID }
    typealias Backend = Inner.Backend
    typealias Frontend = Inner.Frontend

    let inner: Inner
    let onBeforeEmit: (@Sendable (AudioChunk) -> Void)?
    let onAfterEmit: (@Sendable (AudioChunk) -> Void)?

    var manifest: VoiceBundleManifest { inner.manifest }
    var bundleURL: URL { inner.bundleURL }
    var backend: Backend { inner.backend }
    var frontend: Frontend { inner.frontend }
    var memoryManager: MemoryBudgetManager<Backend> { inner.memoryManager }
    var voiceStore: VoicePromptStore { inner.voiceStore }

    func synthesizeSegment(
        _ segment: borrowing FrontendSegment,
        voice: borrowing VoicePrompt,
        context: inout SynthesisContext<Backend>,
        emit: (borrowing AudioChunk) throws -> Void
    ) throws {
        try inner.synthesizeSegment(segment, voice: voice, context: &context) { chunk in
            let copy = AudioChunk(
                utteranceID: chunk.utteranceID,
                index: chunk.index,
                startSample: chunk.startSample,
                sampleRate: chunk.sampleRate,
                samples: chunk.samples
            )
            onBeforeEmit?(copy)
            try emit(chunk)
            onAfterEmit?(copy)
        }
    }
}

final class PCMSynthesisStreamTests: XCTestCase {
    private var tempDirs: [URL] = []

    override func tearDown() {
        for dir in tempDirs {
            try? FileManager.default.removeItem(at: dir)
        }
        tempDirs.removeAll()
        super.tearDown()
    }

    func testStreamChunkOrderingAndParityAcross24k32k48k() async throws {
        for (sampleRate, hop) in [(24_000, 480), (32_000, 640), (48_000, 480)] {
            let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
                sampleRate: sampleRate,
                hopSamples: hop,
                coreFrames: 8,
                haloFrames: 12,
                receptiveFieldFrames: 11
            )
            tempDirs.append(bundleURL)

            // Prefill bucket is 256; targetSemanticTokens = 272 produces 17 codes (34 frames -> 5 chunks/segment).
            let backend = MockBackend(targetSemanticTokens: 272, hopSamples: hop, receptiveFieldFrames: 11)
            let frontend = MockTextFrontend(phonesPerSegment: 8)
            let memoryManager = MemoryBudgetManager<MockBackend>(policy: manifest.memoryPolicy)
            let pipeline = try MockFamilyPipeline(
                manifest: manifest,
                bundleURL: bundleURL,
                backend: backend,
                frontend: frontend,
                memoryManager: memoryManager
            )
            let worker = SerialSynthesisWorker(pipeline: pipeline)
            let pcmStream = PCMSynthesisStream(worker: worker)
            XCTAssertEqual(pcmStream.sampleRate, sampleRate)

            let uid = UUID()
            var streamedChunks: [AudioChunk] = []
            for try await chunk in pcmStream.stream(
                text: "segment one\nsegment two",
                seed: 77,
                noiseSeed: 88,
                utteranceID: uid,
                maxBufferedChunks: 3
            ) {
                streamedChunks.append(chunk)
            }

            XCTAssertGreaterThanOrEqual(streamedChunks.count, 4)

            var expectedStart: Int64 = 0
            for (idx, chunk) in streamedChunks.enumerated() {
                XCTAssertEqual(chunk.utteranceID, uid)
                XCTAssertEqual(chunk.index, idx)
                XCTAssertEqual(chunk.sampleRate, sampleRate)
                XCTAssertEqual(chunk.startSample, expectedStart)
                XCTAssertFalse(chunk.samples.isEmpty)
                XCTAssertTrue(chunk.samples.allSatisfy(\.isFinite))
                expectedStart += Int64(chunk.samples.count)
            }

            let referenceChunks = OSAllocatedUnfairLock(initialState: [AudioChunk]())
            _ = try await worker.synthesize(
                text: "segment one\nsegment two",
                utteranceID: uid,
                seed: 77,
                noiseSeed: 88
            ) { chunk in
                referenceChunks.withLock { $0.append(chunk) }
            }
            let expected = referenceChunks.withLock { $0 }
            XCTAssertEqual(streamedChunks, expected)
        }
    }

    func testEmptyTextCompletesWithZeroChunks() async throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(sampleRate: 32_000, hopSamples: 640)
        tempDirs.append(bundleURL)

        let pipeline = try MockFamilyPipeline(
            manifest: manifest,
            bundleURL: bundleURL,
            backend: MockBackend(targetSemanticTokens: 8, hopSamples: 640, receptiveFieldFrames: 11),
            frontend: MockTextFrontend(phonesPerSegment: 4),
            memoryManager: MemoryBudgetManager<MockBackend>(policy: manifest.memoryPolicy)
        )
        let pcmStream = PCMSynthesisStream(worker: SerialSynthesisWorker(pipeline: pipeline))
        let token = GSVCancellationToken()

        var count = 0
        for try await _ in pcmStream.stream(text: "   \n  ", cancellationToken: token) {
            count += 1
        }
        XCTAssertEqual(count, 0)
        XCTAssertFalse(token.isCancelled)
    }

    func testBoundedBackpressurePausesProducerWithoutDroppingChunks() async throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            sampleRate: 32_000,
            hopSamples: 640,
            coreFrames: 4,
            haloFrames: 12,
            receptiveFieldFrames: 11
        )
        tempDirs.append(bundleURL)

        let counts = OSAllocatedUnfairLock(initialState: (started: 0, finished: 0))
        // Prefill bucket is 256; targetSemanticTokens = 279 produces 24 codes -> 48 frames -> 12 chunks at coreFrames=4.
        let inner = try MockFamilyPipeline(
            manifest: manifest,
            bundleURL: bundleURL,
            backend: MockBackend(targetSemanticTokens: 279, hopSamples: 640, receptiveFieldFrames: 11),
            frontend: MockTextFrontend(phonesPerSegment: 8),
            memoryManager: MemoryBudgetManager<MockBackend>(policy: manifest.memoryPolicy)
        )
        let wrapped = CountingPipelineWrapper(
            inner: inner,
            onBeforeEmit: { _ in counts.withLock { $0.started += 1 } },
            onAfterEmit: { _ in counts.withLock { $0.finished += 1 } }
        )
        let worker = SerialSynthesisWorker(pipeline: wrapped)
        let pcmStream = PCMSynthesisStream(worker: worker)

        let maxBuffered = 2
        var received: [AudioChunk] = []

        for try await chunk in pcmStream.stream(
            text: "long utterance for backpressure",
            seed: 42,
            maxBufferedChunks: maxBuffered
        ) {
            received.append(chunk)
            if received.count == 1 {
                // Hold the consumer while the producer fills its bounded queue and blocks.
                try await Task.sleep(for: .milliseconds(80))
                let snapshot = counts.withLock { $0 }
                // At most 1 delivered + maxBuffered queued can finish emit; 1 more may block inside push.
                XCTAssertLessThanOrEqual(snapshot.finished, 1 + maxBuffered)
                XCTAssertLessThanOrEqual(snapshot.started, 1 + maxBuffered + 1)
            }
        }

        // 24 semantic codes * 2 latent frames / 4 core frames = 12 chunks.
        XCTAssertEqual(received.count, 12)
        for (idx, chunk) in received.enumerated() {
            XCTAssertEqual(chunk.index, idx)
        }
        let finalSnapshot = counts.withLock { $0 }
        XCTAssertEqual(finalSnapshot.finished, 12)
    }

    func testEarlyBreakCancelsTokenAndUnblocksProducer() async throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            sampleRate: 24_000,
            hopSamples: 480,
            coreFrames: 4,
            haloFrames: 12,
            receptiveFieldFrames: 11
        )
        tempDirs.append(bundleURL)

        let inner = try MockFamilyPipeline(
            manifest: manifest,
            bundleURL: bundleURL,
            backend: MockBackend(targetSemanticTokens: 279, hopSamples: 480, receptiveFieldFrames: 11),
            frontend: MockTextFrontend(phonesPerSegment: 8),
            memoryManager: MemoryBudgetManager<MockBackend>(policy: manifest.memoryPolicy)
        )
        let worker = SerialSynthesisWorker(pipeline: inner)
        let pcmStream = PCMSynthesisStream(worker: worker)
        let token = GSVCancellationToken()

        var receivedCount = 0
        for try await _ in pcmStream.stream(
            text: "break early test",
            seed: 11,
            maxBufferedChunks: 1,
            cancellationToken: token
        ) {
            receivedCount += 1
            if receivedCount == 2 {
                // Allow producer to hit backpressure before breaking.
                try await Task.sleep(for: .milliseconds(40))
                break
            }
        }

        XCTAssertEqual(receivedCount, 2)
        XCTAssertTrue(token.isCancelled)

        let queueDrained = expectation(description: "Inference queue exited cleanly after break")
        worker.inferenceQueue.async {
            queueDrained.fulfill()
        }
        await fulfillment(of: [queueDrained], timeout: 2.0)
    }

    func testTaskCancellationCancelsTokenAndUnblocksProducer() async throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            sampleRate: 48_000,
            hopSamples: 480,
            coreFrames: 4,
            haloFrames: 12,
            receptiveFieldFrames: 11
        )
        tempDirs.append(bundleURL)

        let inner = try MockFamilyPipeline(
            manifest: manifest,
            bundleURL: bundleURL,
            backend: MockBackend(targetSemanticTokens: 284, hopSamples: 480, receptiveFieldFrames: 11),
            frontend: MockTextFrontend(phonesPerSegment: 8),
            memoryManager: MemoryBudgetManager<MockBackend>(policy: manifest.memoryPolicy)
        )
        let worker = SerialSynthesisWorker(pipeline: inner)
        let pcmStream = PCMSynthesisStream(worker: worker)
        let token = GSVCancellationToken()

        let firstChunkSeen = expectation(description: "First chunk received")
        let consumerTask = Task<Int, Error> {
            var count = 0
            for try await _ in pcmStream.stream(
                text: "task cancel test",
                seed: 22,
                maxBufferedChunks: 1,
                cancellationToken: token
            ) {
                count += 1
                if count == 1 {
                    firstChunkSeen.fulfill()
                    try await Task.sleep(for: .seconds(5))
                }
            }
            return count
        }

        await fulfillment(of: [firstChunkSeen], timeout: 2.0)
        try await Task.sleep(for: .milliseconds(40))
        consumerTask.cancel()

        do {
            _ = try await consumerTask.value
            XCTFail("Expected task cancellation to abort stream")
        } catch {
            // Task.sleep throws CancellationError or stream throws GSVError.cancelled.
        }

        XCTAssertTrue(token.isCancelled)

        let queueDrained = expectation(description: "Inference queue exited cleanly after Task.cancel")
        worker.inferenceQueue.async {
            queueDrained.fulfill()
        }
        await fulfillment(of: [queueDrained], timeout: 2.0)
    }

    func testExternalCancellationTokenExitsStreamCleanly() async throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            sampleRate: 32_000,
            hopSamples: 640,
            coreFrames: 4,
            haloFrames: 12,
            receptiveFieldFrames: 11
        )
        tempDirs.append(bundleURL)

        let inner = try MockFamilyPipeline(
            manifest: manifest,
            bundleURL: bundleURL,
            backend: MockBackend(targetSemanticTokens: 284, hopSamples: 640, receptiveFieldFrames: 11),
            frontend: MockTextFrontend(phonesPerSegment: 8),
            memoryManager: MemoryBudgetManager<MockBackend>(policy: manifest.memoryPolicy)
        )
        let worker = SerialSynthesisWorker(pipeline: inner)
        let pcmStream = PCMSynthesisStream(worker: worker)
        let token = GSVCancellationToken()

        var received = 0
        do {
            for try await _ in pcmStream.stream(
                text: "external token cancel test",
                seed: 33,
                maxBufferedChunks: 1,
                cancellationToken: token
            ) {
                received += 1
                if received == 1 {
                    try await Task.sleep(for: .milliseconds(40))
                    token.cancel()
                }
            }
            XCTFail("Expected GSVError.cancelled")
        } catch let error as GSVError {
            XCTAssertEqual(error, .cancelled)
        }

        XCTAssertEqual(received, 1)
        XCTAssertTrue(token.isCancelled)

        let queueDrained = expectation(description: "Inference queue exited cleanly after token.cancel")
        worker.inferenceQueue.async {
            queueDrained.fulfill()
        }
        await fulfillment(of: [queueDrained], timeout: 2.0)
    }
}

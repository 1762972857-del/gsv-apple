import AVFoundation
import Dispatch
import Foundation
import GSVAudio
import GSVRuntime
import GSVTestSupport
import os
import XCTest

final class AudioStreamPlayerAndCoordinatorTests: XCTestCase {
    private var tempDirs: [URL] = []

    override func tearDown() {
        for dir in tempDirs {
            try? FileManager.default.removeItem(at: dir)
        }
        tempDirs.removeAll()
        super.tearDown()
    }

    func testManualRenderStreamingParityAcross24k32k48k() throws {
        for sampleRate in [24_000, 32_000, 48_000] {
            let player = try AudioStreamPlayer(
                sampleRate: sampleRate,
                mode: .manualRender,
                maxPendingChunks: 4
            )
            XCTAssertEqual(player.activeMode, .manualRender)
            XCTAssertEqual(player.pcmFormat.sampleRate, Double(sampleRate))

            let scheduledHookSamples = OSAllocatedUnfairLock(initialState: [AudioChunk]())
            player.onPCMChunkScheduled = { chunk in
                scheduledHookSamples.withLock { $0.append(chunk) }
            }

            let completedExp = expectation(description: "Playback completed at \(sampleRate) Hz")
            let uid = UUID()
            player.onPlaybackCompleted = { finishedID in
                if finishedID == uid {
                    completedExp.fulfill()
                }
            }

            let gen = player.startUtterance(uid)
            XCTAssertGreaterThan(gen, 0)

            // Schedule 2 chunks of 1024 samples each (0.5 amplitude sine).
            var expectedAll: [Float] = []
            for chunkIdx in 0..<2 {
                var samples = [Float](repeating: 0, count: 1024)
                for i in 0..<1024 {
                    samples[i] = 0.5 * sin(2.0 * Float.pi * 440.0 * Float(chunkIdx * 1024 + i) / Float(sampleRate))
                }
                expectedAll.append(contentsOf: samples)
                let chunk = AudioChunk(
                    utteranceID: uid,
                    index: chunkIdx,
                    startSample: Int64(chunkIdx * 1024),
                    sampleRate: sampleRate,
                    samples: samples
                )
                try player.enqueueChunk(chunk)
            }
            player.markProducerFinished(utteranceID: uid, generationID: gen)

            // Pull exact 2048 frames via offline manual rendering in 512-frame quanta,
            // allowing AVAudioPlayerNode to process scheduled buffers and fire `.dataConsumed`.
            var rendered: [Float] = []
            rendered.reserveCapacity(2048)
            Thread.sleep(forTimeInterval: 0.01)
            for _ in 0..<4 {
                rendered.append(contentsOf: try player.renderManualFrames(512))
            }
            XCTAssertEqual(rendered.count, 2048)

            // Confirm rendered waveform matches scheduled PCM energy (allowing mixer unity pass-through).
            var maxAbsErr: Float = 0
            for i in 0..<2048 {
                let err = abs(rendered[i] - expectedAll[i])
                if err > maxAbsErr { maxAbsErr = err }
            }
            XCTAssertLessThan(maxAbsErr, 1e-4, "Offline render mismatch at \(sampleRate) Hz")

            // Pull one small extra render buffer so AVAudioPlayerNode drains `.dataConsumed` completion.
            _ = try player.renderManualFrames(512)
            wait(for: [completedExp], timeout: 2.0)

            let hookChunks = scheduledHookSamples.withLock { $0 }
            XCTAssertEqual(hookChunks.count, 2)
            XCTAssertEqual(hookChunks[0].sampleRate, sampleRate)
        }
    }

    func testBoundedBackpressureAndMidStreamCancellation() throws {
        let player = try AudioStreamPlayer(
            sampleRate: 32_000,
            mode: .manualRender,
            maxPendingChunks: 2
        )
        let uid = UUID()
        let token = GSVCancellationToken()
        player.startUtterance(uid, cancellationToken: token)

        let chunkSamples = [Float](repeating: 0.2, count: 1024)
        try player.enqueueChunk(AudioChunk(utteranceID: uid, index: 0, startSample: 0, sampleRate: 32_000, samples: chunkSamples), cancellationToken: token)
        try player.enqueueChunk(AudioChunk(utteranceID: uid, index: 1, startSample: 1024, sampleRate: 32_000, samples: chunkSamples), cancellationToken: token)

        // Chunk 3 must block on bounded backpressure (`maxPendingChunks == 2`) until cancelled.
        let blockedEntered = expectation(description: "Producer entered third enqueue")
        let blockedExited = expectation(description: "Producer exited with cancellation")

        DispatchQueue.global(qos: .userInitiated).async {
            blockedEntered.fulfill()
            do {
                try player.enqueueChunk(
                    AudioChunk(utteranceID: uid, index: 2, startSample: 2048, sampleRate: 32_000, samples: chunkSamples),
                    cancellationToken: token
                )
                XCTFail("Expected enqueueChunk to throw GSVError.cancelled")
            } catch let error as GSVError {
                XCTAssertEqual(error, .cancelled)
                blockedExited.fulfill()
            } catch {
                XCTFail("Unexpected error: \(error)")
            }
        }

        wait(for: [blockedEntered], timeout: 2.0)
        Thread.sleep(forTimeInterval: 0.05)
        token.cancel()
        wait(for: [blockedExited], timeout: 2.0)
    }

    func testCoordinatorPreemptionABAcrossSampleRates() throws {
        for (sampleRate, hop) in [(24_000, 480), (32_000, 640), (48_000, 480)] {
            let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
                sampleRate: sampleRate,
                hopSamples: hop,
                coreFrames: 8,
                haloFrames: 12,
                receptiveFieldFrames: 11
            )
            tempDirs.append(bundleURL)

            let firstChunkQueued = DispatchSemaphore(value: 0)
            let resumeA = DispatchSemaphore(value: 0)

            let backend = MockBackend(targetSemanticTokens: 16, hopSamples: hop, receptiveFieldFrames: 11)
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
            let player = try AudioStreamPlayer(manifest: manifest, mode: .manualRender, maxPendingChunks: 4)
            let coordinator = StreamingSynthesizerCoordinator(worker: worker, player: player)

            let aCancelledExp = expectation(description: "A cancelled at \(sampleRate)")
            let bProducerExp = expectation(description: "B producer finished at \(sampleRate)")
            let bFinishedExp = expectation(description: "B playback finished at \(sampleRate)")

            let idA = UUID()
            let idB = UUID()

            coordinator.onSpeechCancelled = { uid in
                if uid == idA { aCancelledExp.fulfill() }
            }
            coordinator.onProducerFinished = { uid in
                if uid == idB { bProducerExp.fulfill() }
            }
            coordinator.onSpeechFinished = { uid, result in
                if uid == idB {
                    XCTAssertEqual(result?.sampleRate, sampleRate)
                    bFinishedExp.fulfill()
                } else {
                    XCTFail("Preempted utterance \(uid) must never emit onSpeechFinished")
                }
            }

            // Launch utterance A and pause inside chunk 0 hook until B preempts it.
            coordinator.speak(text: "utterance A", seed: 10, utteranceID: idA) { _ in
                firstChunkQueued.signal()
                _ = resumeA.wait(timeout: .now() + 2.0)
            }

            XCTAssertEqual(firstChunkQueued.wait(timeout: .now() + 2.0), .success)
            coordinator.speak(text: "utterance B", seed: 20, utteranceID: idB)
            resumeA.signal()

            wait(for: [aCancelledExp, bProducerExp], timeout: 3.0)
            XCTAssertEqual(coordinator.activeUtteranceID(), idB)

            // Drain B's audio via manualRender until `.dataConsumed` completes B.
            for _ in 0..<24 {
                _ = try player.renderManualFrames(4096)
            }
            wait(for: [bFinishedExp], timeout: 3.0)
            XCTAssertNil(coordinator.activeUtteranceID())
        }
    }

    func testComputeUnitAliases() {
        XCTAssertEqual(ComputeUnitPreference.neuralEngine, .cpuAndNeuralEngine)
        XCTAssertEqual(ComputeUnitPreference.cpuOnly.rawValue, "cpu_only")
        XCTAssertEqual(ComputeUnitPreference.cpuAndGPU.rawValue, "cpu_and_gpu")
        XCTAssertEqual(ComputeUnitPreference.all.rawValue, "all")
    }

    func testRapidABAPreemptionWithSameUtteranceIDAndPlaybackClock() throws {
        let player = try AudioStreamPlayer(sampleRate: 32_000, mode: .manualRender, maxPendingChunks: 4)
        let idA = UUID()
        let idB = UUID()

        let genA1 = player.startUtterance(idA)
        let samples = [Float](repeating: 0.25, count: 1024)
        try player.enqueueChunk(AudioChunk(utteranceID: idA, index: 0, startSample: 0, sampleRate: 32_000, samples: samples))

        let genB = player.startUtterance(idB)
        XCTAssertGreaterThan(genB, genA1)
        try player.enqueueChunk(AudioChunk(utteranceID: idB, index: 0, startSample: 0, sampleRate: 32_000, samples: samples))

        // Restart A with the SAME UUID `idA`: generation ID must increment and stale A1/B completions must be ignored.
        let genA2 = player.startUtterance(idA)
        XCTAssertGreaterThan(genA2, genB)

        let completedA2 = expectation(description: "A2 completed")
        player.onPlaybackCompleted = { uid in
            if uid == idA {
                completedA2.fulfill()
            }
        }

        try player.enqueueChunk(AudioChunk(utteranceID: idA, index: 0, startSample: 0, sampleRate: 32_000, samples: samples))
        player.markProducerFinished(utteranceID: idA, generationID: genA2)

        // Calling markProducerFinished with stale generation genA1 must NOT complete A2 prematurely.
        player.markProducerFinished(utteranceID: idA, generationID: genA1)
        XCTAssertEqual(player.diagnosticsSnapshot().generationID, genA2)
        XCTAssertNotNil(player.currentPlaybackSample())

        Thread.sleep(forTimeInterval: 0.01)
        for _ in 0..<4 {
            _ = try player.renderManualFrames(512)
        }
        wait(for: [completedA2], timeout: 2.0)
    }
}

import AVFoundation
import Dispatch
import Foundation
@testable import GSVAudio
import GSVRuntime
import GSVTestSupport
import os
import XCTest

final class AudioPlayerHardeningTests: XCTestCase {
    private var tempDirs: [URL] = []

    override func tearDown() {
        for dir in tempDirs {
            try? FileManager.default.removeItem(at: dir)
        }
        tempDirs.removeAll()
        super.tearDown()
    }

    func testAudioSessionOwnershipSDKManagedVsHostManaged() throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(sampleRate: 32_000, hopSamples: 640)
        tempDirs.append(bundleURL)

        let defaultManifestPlayer = try AudioStreamPlayer(manifest: manifest, mode: .manualRender)
        XCTAssertEqual(defaultManifestPlayer.sessionOwnership, .sdkManaged)

        let hostManifestPlayer = try AudioStreamPlayer(
            manifest: manifest,
            mode: .manualRender,
            sessionOwnership: .hostManaged
        )
        XCTAssertEqual(hostManifestPlayer.sessionOwnership, .hostManaged)

        let sdkCalls = OSAllocatedUnfairLock(initialState: 0)
        let sdkPlayer = try AudioStreamPlayer(
            sampleRate: 32_000,
            mode: .manualRender,
            sessionOwnership: .sdkManaged,
            sessionConfigurator: {
                sdkCalls.withLock { $0 += 1 }
            }
        )
        XCTAssertEqual(sdkPlayer.sessionOwnership, .sdkManaged)
        XCTAssertEqual(sdkCalls.withLock { $0 }, 1)

        try sdkPlayer.recoverAudioEngine()
        XCTAssertEqual(sdkCalls.withLock { $0 }, 2)

        let hostCalls = OSAllocatedUnfairLock(initialState: 0)
        let hostPlayer = try AudioStreamPlayer(
            sampleRate: 32_000,
            mode: .manualRender,
            sessionOwnership: .hostManaged,
            sessionConfigurator: {
                hostCalls.withLock { $0 += 1 }
            }
        )
        XCTAssertEqual(hostPlayer.sessionOwnership, .hostManaged)
        XCTAssertEqual(hostCalls.withLock { $0 }, 0)

        try hostPlayer.recoverAudioEngine()
        XCTAssertEqual(hostCalls.withLock { $0 }, 0)

        let configChangedExp = expectation(description: "Host-managed config change callback")
        hostPlayer.onEngineConfigurationChanged = {
            configChangedExp.fulfill()
        }
        hostPlayer.handleEngineConfigurationChange()
        wait(for: [configChangedExp], timeout: 2.0)
        Thread.sleep(forTimeInterval: 0.05)
        XCTAssertEqual(hostCalls.withLock { $0 }, 0)
    }

    func testEngineConfigurationChangeRecoveryResumesCleanPlayback() throws {
        let player = try AudioStreamPlayer(
            sampleRate: 24_000,
            mode: .manualRender,
            maxPendingChunks: 1,
            sessionOwnership: .hostManaged
        )

        let configChangedExp = expectation(description: "onEngineConfigurationChanged fired")
        let recoveryFailed = OSAllocatedUnfairLock(initialState: false)
        player.onEngineConfigurationChanged = {
            configChangedExp.fulfill()
        }
        player.onEngineRecoveryFailed = { _ in
            recoveryFailed.withLock { $0 = true }
        }

        // Block a producer thread on bounded backpressure (`maxPendingChunks == 1`) before config change.
        let staleID = UUID()
        let staleToken = GSVCancellationToken()
        let tokenCancelledExp = expectation(description: "Stale token cancelled by recovery")
        staleToken.addCancellationHandler {
            tokenCancelledExp.fulfill()
        }
        let genBefore = player.startUtterance(staleID, cancellationToken: staleToken)
        let dummySamples = [Float](repeating: 0.1, count: 512)
        try player.enqueueChunk(
            AudioChunk(utteranceID: staleID, index: 0, startSample: 0, sampleRate: 24_000, samples: dummySamples),
            cancellationToken: staleToken
        )

        let blockedEntered = expectation(description: "Blocked producer entered")
        let blockedExited = expectation(description: "Blocked producer unblocked on recovery")
        DispatchQueue.global(qos: .userInitiated).async {
            blockedEntered.fulfill()
            do {
                try player.enqueueChunk(
                    AudioChunk(utteranceID: staleID, index: 1, startSample: 512, sampleRate: 24_000, samples: dummySamples),
                    cancellationToken: staleToken
                )
                XCTFail("Expected pre-reset waiter to throw GSVError.cancelled")
            } catch let error as GSVError {
                XCTAssertEqual(error, .cancelled)
                blockedExited.fulfill()
            } catch {
                XCTFail("Unexpected error: \(error)")
            }
        }

        wait(for: [blockedEntered], timeout: 2.0)
        Thread.sleep(forTimeInterval: 0.03)

        player.handleEngineConfigurationChange()
        wait(for: [configChangedExp, blockedExited, tokenCancelledExp], timeout: 2.0)

        XCTAssertTrue(staleToken.isCancelled)
        XCTAssertFalse(recoveryFailed.withLock { $0 })
        XCTAssertGreaterThan(player.diagnosticsSnapshot().generationID, genBefore)
        XCTAssertEqual(player.diagnosticsSnapshot().pendingChunks, 0)

        // Ensure subsequent utterance plays cleanly after recovery.
        let nextID = UUID()
        let completedExp = expectation(description: "Post-recovery playback completed")
        player.onPlaybackCompleted = { uid in
            if uid == nextID {
                completedExp.fulfill()
            }
        }
        let genAfter = player.startUtterance(nextID)
        XCTAssertGreaterThan(genAfter, genBefore)

        var expected = [Float](repeating: 0, count: 1024)
        for i in 0..<1024 {
            expected[i] = 0.4 * sin(2.0 * Float.pi * 330.0 * Float(i) / 24_000.0)
        }
        try player.enqueueChunk(
            AudioChunk(utteranceID: nextID, index: 0, startSample: 0, sampleRate: 24_000, samples: expected)
        )
        player.markProducerFinished(utteranceID: nextID, generationID: genAfter)

        Thread.sleep(forTimeInterval: 0.01)
        var rendered: [Float] = []
        rendered.append(contentsOf: try player.renderManualFrames(512))
        rendered.append(contentsOf: try player.renderManualFrames(512))
        _ = try player.renderManualFrames(512)

        wait(for: [completedExp], timeout: 2.0)
        var maxErr: Float = 0
        for i in 0..<1024 {
            maxErr = max(maxErr, abs(rendered[i] - expected[i]))
        }
        XCTAssertLessThan(maxErr, 1e-4)
    }

    func testForcedRecoveryFailureNotifiesCallbackAndUnblocksWaiters() throws {
        let shouldFailStart = OSAllocatedUnfairLock(initialState: false)
        let player = try AudioStreamPlayer(
            sampleRate: 32_000,
            mode: .manualRender,
            maxPendingChunks: 1,
            sessionOwnership: .sdkManaged,
            sessionConfigurator: { },
            engineStarter: { engine in
                if shouldFailStart.withLock({ $0 }) {
                    throw GSVError.audioFailure("Simulated engine start failure")
                }
                try engine.start()
            }
        )

        let events = OSAllocatedUnfairLock(initialState: [String]())
        let failedExp = expectation(description: "onEngineRecoveryFailed fired")
        player.onEngineConfigurationChanged = {
            events.withLock { $0.append("changed") }
        }
        player.onEngineRecoveryFailed = { error in
            events.withLock { $0.append("failed:\(error.localizedDescription)") }
            failedExp.fulfill()
        }

        let uid = UUID()
        let token = GSVCancellationToken()
        let genBefore = player.startUtterance(uid, cancellationToken: token)
        let samples = [Float](repeating: 0.2, count: 512)
        try player.enqueueChunk(
            AudioChunk(utteranceID: uid, index: 0, startSample: 0, sampleRate: 32_000, samples: samples),
            cancellationToken: token
        )

        let waiterEntered = expectation(description: "Waiter entered")
        let waiterUnblocked = expectation(description: "Waiter unblocked despite recovery failure")
        DispatchQueue.global(qos: .userInitiated).async {
            waiterEntered.fulfill()
            do {
                try player.enqueueChunk(
                    AudioChunk(utteranceID: uid, index: 1, startSample: 512, sampleRate: 32_000, samples: samples),
                    cancellationToken: token
                )
                XCTFail("Expected waiter to exit with GSVError.cancelled")
            } catch let error as GSVError {
                XCTAssertEqual(error, .cancelled)
                waiterUnblocked.fulfill()
            } catch {
                XCTFail("Unexpected error: \(error)")
            }
        }

        wait(for: [waiterEntered], timeout: 2.0)
        Thread.sleep(forTimeInterval: 0.03)

        shouldFailStart.withLock { $0 = true }
        player.handleEngineConfigurationChange()
        wait(for: [failedExp, waiterUnblocked], timeout: 2.0)

        XCTAssertTrue(token.isCancelled)
        XCTAssertGreaterThan(player.diagnosticsSnapshot().generationID, genBefore)
        let recorded = events.withLock { $0 }
        XCTAssertEqual(recorded.first, "changed")
        XCTAssertEqual(recorded.count, 2)
        XCTAssertTrue(recorded[1].contains("Simulated engine start failure"))

        // Clearing fault allows subsequent explicit recovery to succeed.
        shouldFailStart.withLock { $0 = false }
        XCTAssertNoThrow(try player.recoverAudioEngine())
    }

    func testConcurrentStartStopPreemptionStressOnPlayerAndCoordinator() throws {
        // 1. Direct AudioStreamPlayer concurrent start/enqueue/pause/resume/stop/query stress.
        let stressPlayer = try AudioStreamPlayer(
            sampleRate: 32_000,
            mode: .manualRender,
            maxPendingChunks: 2,
            sessionOwnership: .hostManaged
        )
        let group = DispatchGroup()
        let samplePayload = [Float](repeating: 0.15, count: 256)

        for workerIdx in 0..<4 {
            group.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                defer { group.leave() }
                for iter in 0..<30 {
                    let uid = UUID()
                    let token = GSVCancellationToken()
                    let gen = stressPlayer.startUtterance(uid, cancellationToken: token)
                    _ = stressPlayer.currentClockAnchor()
                    _ = try? stressPlayer.enqueueChunk(
                        AudioChunk(
                            utteranceID: uid,
                            index: 0,
                            startSample: 0,
                            sampleRate: 32_000,
                            samples: samplePayload
                        ),
                        cancellationToken: token
                    )
                    if iter % 3 == 0 {
                        stressPlayer.pause()
                        stressPlayer.resume()
                    }
                    if (iter + workerIdx) % 4 == 0 {
                        stressPlayer.stop()
                    } else {
                        stressPlayer.markProducerFinished(utteranceID: uid, generationID: gen)
                    }
                }
            }
        }

        XCTAssertEqual(group.wait(timeout: .now() + 10.0), .success)
        let genAfterStorm = stressPlayer.diagnosticsSnapshot().generationID
        stressPlayer.stop()
        let finalDiag = stressPlayer.diagnosticsSnapshot()
        XCTAssertGreaterThan(finalDiag.generationID, genAfterStorm)
        XCTAssertEqual(finalDiag.pendingChunks, 0)
        XCTAssertNil(stressPlayer.currentPlaybackSample())

        // 2. StreamingSynthesizerCoordinator rapid speak/stop preemption stress.
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            sampleRate: 32_000,
            hopSamples: 640,
            coreFrames: 8,
            haloFrames: 12,
            receptiveFieldFrames: 11
        )
        tempDirs.append(bundleURL)

        let pipeline = try MockFamilyPipeline(
            manifest: manifest,
            bundleURL: bundleURL,
            backend: MockBackend(targetSemanticTokens: 12, hopSamples: 640, receptiveFieldFrames: 11),
            frontend: MockTextFrontend(phonesPerSegment: 6),
            memoryManager: MemoryBudgetManager<MockBackend>(policy: manifest.memoryPolicy)
        )
        let worker = SerialSynthesisWorker(pipeline: pipeline)
        let coordPlayer = try AudioStreamPlayer(
            manifest: manifest,
            mode: .manualRender,
            maxPendingChunks: 2,
            sessionOwnership: .hostManaged
        )
        let coordinator = StreamingSynthesizerCoordinator(worker: worker, player: coordPlayer)

        let finishedIDs = OSAllocatedUnfairLock(initialState: Set<UUID>())
        coordinator.onSpeechFinished = { uid, _ in
            finishedIDs.withLock { _ = $0.insert(uid) }
        }

        let stormGroup = DispatchGroup()
        var stormIDs: [UUID] = []
        let stormIDLock = OSAllocatedUnfairLock(initialState: [UUID]())

        for t in 0..<3 {
            stormGroup.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                defer { stormGroup.leave() }
                for i in 0..<15 {
                    let uid = coordinator.speak(text: "storm \(t)-\(i)", seed: UInt64(t * 100 + i))
                    stormIDLock.withLock { $0.append(uid) }
                    if i % 4 == 3 {
                        coordinator.stop()
                    }
                }
            }
        }
        XCTAssertEqual(stormGroup.wait(timeout: .now() + 10.0), .success)
        stormIDs = stormIDLock.withLock { $0 }

        coordinator.stop()
        let queueSettled = expectation(description: "Coordinator worker queue drained after storm")
        worker.inferenceQueue.async {
            queueSettled.fulfill()
        }
        wait(for: [queueSettled], timeout: 5.0)
        coordinator.flushCallbacks()

        XCTAssertNil(coordinator.activeUtteranceID())
        let strayFinished = finishedIDs.withLock { $0 }
        for id in stormIDs {
            XCTAssertFalse(strayFinished.contains(id), "Preempted/stopped storm utterance must not complete")
        }

        // Clean final utterance must still complete end-to-end after the storm.
        let finalID = UUID()
        let finalProducerExp = expectation(description: "Final producer finished")
        let finalSpeechExp = expectation(description: "Final speech finished")
        coordinator.onProducerFinished = { uid in
            if uid == finalID { finalProducerExp.fulfill() }
        }
        coordinator.onSpeechFinished = { uid, result in
            if uid == finalID {
                XCTAssertEqual(result?.sampleRate, 32_000)
                finalSpeechExp.fulfill()
            }
        }
        coordinator.speak(text: "final clean utterance", seed: 999, utteranceID: finalID)
        wait(for: [finalProducerExp], timeout: 5.0)

        for _ in 0..<24 {
            _ = try coordPlayer.renderManualFrames(4096)
        }
        wait(for: [finalSpeechExp], timeout: 5.0)
        XCTAssertNil(coordinator.activeUtteranceID())
    }
}

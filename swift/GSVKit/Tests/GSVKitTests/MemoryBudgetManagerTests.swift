import Foundation
import GSVRuntime
import GSVTestSupport
import os
import XCTest

final class MemoryBudgetManagerTests: XCTestCase {
    private var tempDirs: [URL] = []

    override func tearDown() {
        for dir in tempDirs {
            try? FileManager.default.removeItem(at: dir)
        }
        tempDirs.removeAll()
        super.tearDown()
    }

    func testLRUEvictionWithMaxResidentBuckets1And2() throws {
        // Test maxResidentBuckets = 1.
        do {
            let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(maxResidentBuckets: 1)
            tempDirs.append(bundleURL)
            let backend = MockBackend()
            let manager = MemoryBudgetManager<MockBackend>(policy: manifest.memoryPolicy)
            let artifact = try XCTUnwrap(manifest.artifacts["acoustic"])

            try manager.withPinnedBucket(stageID: "acoustic", artifact: artifact, bundleURL: bundleURL, functionName: "prior_96", computeUnits: .cpuAndGPU, backend: backend) { _ in
                XCTAssertEqual(manager.residentBucketCount(forStage: "acoustic"), 1)
            }
            try manager.withPinnedBucket(stageID: "acoustic", artifact: artifact, bundleURL: bundleURL, functionName: "prior_128", computeUnits: .cpuAndGPU, backend: backend) { _ in
                XCTAssertEqual(manager.residentBucketCount(forStage: "acoustic"), 1)
                XCTAssertTrue(manager.isResident(stageID: "acoustic", functionName: "prior_128"))
                XCTAssertFalse(manager.isResident(stageID: "acoustic", functionName: "prior_96"))
            }
            XCTAssertEqual(manager.metricsSnapshot().evictionCount, 1)
            XCTAssertEqual(backend.telemetrySnapshot().deallocatedCount, 1)
        }

        // Test maxResidentBuckets = 2: A, B, A (refreshes A), C -> evicts B, keeps A & C.
        do {
            let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(maxResidentBuckets: 2)
            tempDirs.append(bundleURL)
            let backend = MockBackend()
            let manager = MemoryBudgetManager<MockBackend>(policy: manifest.memoryPolicy)
            let artifact = try XCTUnwrap(manifest.artifacts["acoustic"])

            try manager.withPinnedBucket(stageID: "acoustic", artifact: artifact, bundleURL: bundleURL, functionName: "prior_96", computeUnits: .cpuAndGPU, backend: backend) { _ in }
            try manager.withPinnedBucket(stageID: "acoustic", artifact: artifact, bundleURL: bundleURL, functionName: "prior_128", computeUnits: .cpuAndGPU, backend: backend) { _ in }
            try manager.withPinnedBucket(stageID: "acoustic", artifact: artifact, bundleURL: bundleURL, functionName: "prior_96", computeUnits: .cpuAndGPU, backend: backend) { _ in }
            try manager.withPinnedBucket(stageID: "acoustic", artifact: artifact, bundleURL: bundleURL, functionName: "prior_256", computeUnits: .cpuAndGPU, backend: backend) { _ in }

            XCTAssertEqual(manager.residentBucketCount(forStage: "acoustic"), 2)
            XCTAssertTrue(manager.isResident(stageID: "acoustic", functionName: "prior_96"))
            XCTAssertFalse(manager.isResident(stageID: "acoustic", functionName: "prior_128"))
            XCTAssertTrue(manager.isResident(stageID: "acoustic", functionName: "prior_256"))
            XCTAssertEqual(manager.metricsSnapshot().hitCount, 1)
        }
    }

    func testPinnedActiveBucketIsProtectedDuringOverflowAndPressure() throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(maxResidentBuckets: 1)
        tempDirs.append(bundleURL)
        let backend = MockBackend()
        let monitor = MemoryPressureMonitor(enableSystemSource: false)
        let manager = MemoryBudgetManager<MockBackend>(policy: manifest.memoryPolicy, monitor: monitor)
        let artifact = try XCTUnwrap(manifest.artifacts["acoustic"])
        let scratch = ScratchBufferPool(initialVocabCapacity: 4096, initialIOFloatCapacity: 32768)

        try manager.withPinnedBucket(
            stageID: "acoustic",
            artifact: artifact,
            bundleURL: bundleURL,
            functionName: "prior_96",
            computeUnits: .cpuAndGPU,
            backend: backend
        ) { _ in
            // Load another bucket while `prior_96` is pinned: `prior_96` must NOT be evicted.
            try manager.withPinnedBucket(
                stageID: "acoustic",
                artifact: artifact,
                bundleURL: bundleURL,
                functionName: "prior_128",
                computeUnits: .cpuAndGPU,
                backend: backend
            ) { _ in
                XCTAssertTrue(manager.isResident(stageID: "acoustic", functionName: "prior_96"))
                XCTAssertTrue(manager.isResident(stageID: "acoustic", functionName: "prior_128"))
            }

            // Now `prior_128` is idle and gets evicted by `maxResidentBuckets = 1` on unpin,
            // while pinned `prior_96` remains resident even after `.warning` pressure!
            manager.handleMemoryWarning()
            try manager.checkPressureAndDrainIfNeeded(scratchPool: scratch)

            XCTAssertTrue(manager.isResident(stageID: "acoustic", functionName: "prior_96"))
            XCTAssertGreaterThan(scratch.shrinkCount, 0)
        }
    }

    func testCriticalPressureBackgroundAndReleaseAllModels() throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            maxResidentBuckets: 2,
            retainKVState: true,
            pressureCriticalActions: [
                "cancel_prewarm",
                "evict_idle_buckets",
                "shrink_scratch",
                "release_kv_state",
                "release_all_models",
            ]
        )
        tempDirs.append(bundleURL)

        let backend = MockBackend()
        let monitor = MemoryPressureMonitor(enableSystemSource: false)
        let manager = MemoryBudgetManager<MockBackend>(policy: manifest.memoryPolicy, monitor: monitor)
        let semArtifact = try XCTUnwrap(manifest.artifacts["semantic"])
        let acArtifact = try XCTUnwrap(manifest.artifacts["acoustic"])
        let scratch = ScratchBufferPool(initialVocabCapacity: 4096, initialIOFloatCapacity: 32768)
        let token = GSVCancellationToken()

        // Create and retain KV state + load an idle bucket.
        try manager.withPinnedKVState(artifact: semArtifact, bundleURL: bundleURL, capacity: 1024, dtype: .fp16, backend: backend) { _ in }
        try manager.withPinnedBucket(stageID: "acoustic", artifact: acArtifact, bundleURL: bundleURL, functionName: "prior_96", computeUnits: .cpuAndGPU, backend: backend) { _ in }
        XCTAssertTrue(manager.metricsSnapshot().hasResidentKVState)
        XCTAssertEqual(manager.residentBucketCount(), 1)

        // Background transition evicts idle buckets and releases KV state per manifest policy.
        manager.handleDidEnterBackground()
        try manager.checkPressureAndDrainIfNeeded(scratchPool: scratch, cancellationToken: token)
        XCTAssertEqual(manager.residentBucketCount(), 0)
        XCTAssertFalse(manager.metricsSnapshot().hasResidentKVState)
        XCTAssertEqual(backend.telemetrySnapshot().stateReleaseCount, 1)
        XCTAssertFalse(token.isCancelled)

        // Critical pressure with `release_all_models` cancels token and throws at safe checkpoint.
        monitor.simulatePressure(.critical)
        XCTAssertThrowsError(
            try manager.checkPressureAndDrainIfNeeded(scratchPool: scratch, cancellationToken: token)
        ) { err in
            XCTAssertEqual(err as? GSVError, .modelUnloadedOnMemoryPressure)
        }
        XCTAssertTrue(token.isCancelled)
    }

    func testPrewarmHeadroomGate() throws {
        final class MemoryBox: @unchecked Sendable {
            private let lock = OSAllocatedUnfairLock(initialState: UInt64(512 * 1024 * 1024))
            var bytes: UInt64 {
                get { lock.withLock { $0 } }
                set { lock.withLock { $0 = newValue } }
            }
        }
        let memoryBox = MemoryBox()
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            prewarmEnabled: true,
            prewarmMinAvailableMB: 400
        )
        tempDirs.append(bundleURL)

        let backend = MockBackend()
        let monitor = MemoryPressureMonitor(enableSystemSource: false) {
            memoryBox.bytes
        }
        let manager = MemoryBudgetManager<MockBackend>(policy: manifest.memoryPolicy, monitor: monitor)
        let acArtifact = try XCTUnwrap(manifest.artifacts["acoustic"])

        // 512 MiB >= 400 MiB -> permitted.
        XCTAssertTrue(manager.canPrewarmNextBucket(requiredBytes: 16 * 1024 * 1024))
        let didPrewarm = try manager.prewarmBucketIfPermitted(
            stageID: "acoustic",
            artifact: acArtifact,
            bundleURL: bundleURL,
            functionName: "prior_128",
            computeUnits: .cpuAndGPU,
            backend: backend
        )
        XCTAssertTrue(didPrewarm)
        XCTAssertTrue(manager.isResident(stageID: "acoustic", functionName: "prior_128"))

        // Drop available memory to 250 MiB (< 400 MiB) -> prewarm skipped.
        memoryBox.bytes = 250 * 1024 * 1024
        XCTAssertFalse(manager.canPrewarmNextBucket())
        let skipped = try manager.prewarmBucketIfPermitted(
            stageID: "acoustic",
            artifact: acArtifact,
            bundleURL: bundleURL,
            functionName: "prior_256",
            computeUnits: .cpuAndGPU,
            backend: backend
        )
        XCTAssertFalse(skipped)
        XCTAssertFalse(manager.isResident(stageID: "acoustic", functionName: "prior_256"))
        XCTAssertGreaterThan(manager.metricsSnapshot().prewarmSkippedCount, 0)
    }
}

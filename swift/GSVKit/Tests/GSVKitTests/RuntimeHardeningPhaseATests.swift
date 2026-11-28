import Dispatch
import Foundation
import GSVRuntime
import GSVTestSupport
import os
import Synchronization
import XCTest

final class RuntimeHardeningPhaseATests: XCTestCase {
    private var tempDirs: [URL] = []

    override func tearDown() {
        for dir in tempDirs {
            try? FileManager.default.removeItem(at: dir)
        }
        tempDirs.removeAll()
        super.tearDown()
    }

    // MARK: - Local Test Doubles

    private struct DummyTensor: TensorHandle {
        let shape: [Int]
        let dtype: TensorDType
        let byteCount: Int
    }

    private final class DummyState: StateHandle, @unchecked Sendable {
        let capacity: Int
        private let releasedFlag = Atomic<Bool>(false)
        private let onRelease: (@Sendable () -> Void)?

        init(capacity: Int, onRelease: (@Sendable () -> Void)? = nil) {
            self.capacity = capacity
            self.onRelease = onRelease
        }

        var isReleased: Bool {
            releasedFlag.load(ordering: .acquiring)
        }

        func reset() throws {}

        func release() throws {
            releasedFlag.store(true, ordering: .releasing)
            onRelease?()
        }
    }

    private final class ProbeFunction: CompiledFunction, @unchecked Sendable {
        typealias Tensor = DummyTensor
        typealias State = DummyState

        let functionName: String
        let estimatedMemoryBytes: Int
        private let onDeinit: (@Sendable () -> Void)?

        init(functionName: String, estimatedMemoryBytes: Int = 1024, onDeinit: (@Sendable () -> Void)? = nil) {
            self.functionName = functionName
            self.estimatedMemoryBytes = estimatedMemoryBytes
            self.onDeinit = onDeinit
        }

        deinit {
            onDeinit?()
        }

        func invoke(inputs: borrowing [DummyTensor], state: DummyState?, outputs: inout [DummyTensor]) throws {}
    }

    private final class ProbeBackend: InferenceBackend, @unchecked Sendable {
        typealias Tensor = DummyTensor
        typealias State = DummyState
        typealias Function = ProbeFunction

        static var backendID: BackendID { .coreml }
        static var capabilities: BackendCapabilities {
            [.statefulKV, .multifunction, .outputBackings, .zeroCopyOutputs]
        }

        private struct Counters {
            var loadCounts: [String: Int] = [:]
            var deinitCounts: [String: Int] = [:]
            var purgeCount: Int = 0
            var stateReleaseCount: Int = 0
            var loadHandler: (@Sendable (String) throws -> ProbeFunction)?
            var deinitHook: (@Sendable (String) -> Void)?
        }

        private let stateLock = OSAllocatedUnfairLock(initialState: Counters())

        func setLoadHandler(_ handler: (@Sendable (String) throws -> ProbeFunction)?) {
            stateLock.withLock { $0.loadHandler = handler }
        }

        func setDeinitHook(_ hook: (@Sendable (String) -> Void)?) {
            stateLock.withLock { $0.deinitHook = hook }
        }

        func loadCount(for functionName: String) -> Int {
            stateLock.withLock { $0.loadCounts[functionName] ?? 0 }
        }

        func deinitCount(for functionName: String) -> Int {
            stateLock.withLock { $0.deinitCounts[functionName] ?? 0 }
        }

        var purgeCount: Int {
            stateLock.withLock { $0.purgeCount }
        }

        var stateReleaseCount: Int {
            stateLock.withLock { $0.stateReleaseCount }
        }

        func loadFunction(
            artifact: VoiceBundleManifest.ArtifactSpec,
            bundleURL: URL,
            functionName: String,
            computeUnits: ComputeUnitPreference
        ) throws -> ProbeFunction {
            let (customHandler, deinitHook) = stateLock.withLock { state -> ((@Sendable (String) throws -> ProbeFunction)?, (@Sendable (String) -> Void)?) in
                state.loadCounts[functionName, default: 0] += 1
                return (state.loadHandler, state.deinitHook)
            }
            if let customHandler {
                return try customHandler(functionName)
            }
            return ProbeFunction(functionName: functionName) { [weak self] in
                self?.stateLock.withLock { $0.deinitCounts[functionName, default: 0] += 1 }
                deinitHook?(functionName)
            }
        }

        func makeState(
            artifact: VoiceBundleManifest.ArtifactSpec,
            bundleURL: URL,
            capacity: Int,
            dtype: StateDType
        ) throws -> DummyState {
            DummyState(capacity: capacity) { [weak self] in
                self?.stateLock.withLock { $0.stateReleaseCount += 1 }
            }
        }

        func makeTensor(shape: [Int], dtype: TensorDType) throws -> DummyTensor {
            DummyTensor(shape: shape, dtype: dtype, byteCount: shape.reduce(1, *) * dtype.byteSize)
        }

        func makeTensorWrappingHostBuffer(
            shape: [Int],
            dtype: TensorDType,
            baseAddress: UnsafeMutableRawPointer,
            byteCount: Int
        ) throws -> DummyTensor {
            DummyTensor(shape: shape, dtype: dtype, byteCount: byteCount)
        }

        func writeInt32(_ source: UnsafeBufferPointer<Int32>, into tensor: inout DummyTensor) throws {}
        func writeFloat32(_ source: UnsafeBufferPointer<Float>, into tensor: inout DummyTensor) throws {}
        func readFloat32(from tensor: DummyTensor, into destination: UnsafeMutableBufferPointer<Float>) throws -> Int { 0 }
        func copyFrameWindow(from source: DummyTensor, axis: Int, startFrame: Int, frameCount: Int, into destination: inout DummyTensor) throws {}

        func purgeExpiredCaches() {
            stateLock.withLock { $0.purgeCount += 1 }
        }
    }

    private final class ProbePipeline: ModelFamilyPipeline, @unchecked Sendable {
        typealias Backend = ProbeBackend
        typealias Frontend = MockTextFrontend

        static var familyID: ModelFamilyID { .gsvVITS }

        let manifest: VoiceBundleManifest
        let bundleURL: URL
        let backend: ProbeBackend
        let frontend: MockTextFrontend
        let memoryManager: MemoryBudgetManager<ProbeBackend>
        let voiceStore: VoicePromptStore

        private struct Hooks {
            var drainCount: Int = 0
            var drainHandler: (@Sendable () -> Void)?
            var segmentHandler: (@Sendable (inout SynthesisContext<ProbeBackend>) throws -> Void)?
            var truncateEverySegment: Bool = false
        }

        private let hooksLock = OSAllocatedUnfairLock(initialState: Hooks())

        init(
            manifest: VoiceBundleManifest,
            bundleURL: URL,
            backend: ProbeBackend,
            frontend: MockTextFrontend = MockTextFrontend(phonesPerSegment: 4),
            memoryManager: MemoryBudgetManager<ProbeBackend>
        ) {
            self.manifest = manifest
            self.bundleURL = bundleURL
            self.backend = backend
            self.frontend = frontend
            self.memoryManager = memoryManager
            self.voiceStore = VoicePromptStore(bundleURL: bundleURL, manifest: manifest)
        }

        var drainCount: Int {
            hooksLock.withLock { $0.drainCount }
        }

        func setDrainHandler(_ handler: (@Sendable () -> Void)?) {
            hooksLock.withLock { $0.drainHandler = handler }
        }

        func setSegmentHandler(_ handler: (@Sendable (inout SynthesisContext<ProbeBackend>) throws -> Void)?) {
            hooksLock.withLock { $0.segmentHandler = handler }
        }

        func setTruncateEverySegment(_ value: Bool) {
            hooksLock.withLock { $0.truncateEverySegment = value }
        }

        func synthesizeSegment(
            _ segment: borrowing FrontendSegment,
            voice: borrowing VoicePrompt,
            context: inout SynthesisContext<ProbeBackend>,
            emit: (borrowing AudioChunk) throws -> Void
        ) throws {
            let (handler, shouldTruncate) = hooksLock.withLock { ($0.segmentHandler, $0.truncateEverySegment) }
            if let handler {
                try handler(&context)
            }
            if shouldTruncate {
                context.truncatedSegmentCount += 1
            }
            let chunk = AudioChunk(
                utteranceID: context.utteranceID,
                index: context.chunkIndexCounter,
                startSample: context.emittedSampleOffset,
                sampleRate: context.sampleRate,
                samples: [0.1, 0.2, 0.3, 0.4]
            )
            try emit(chunk)
        }

        func drainBackgroundWork() {
            let handler = hooksLock.withLock { state -> (@Sendable () -> Void)? in
                state.drainCount += 1
                return state.drainHandler
            }
            handler?()
        }
    }

    // MARK: - 1. MemoryPressureMonitor phys_footprint + Rising-Edge + Idle Worker Reclamation

    func testPhysFootprintAndRisingEdgeHandlerAndIdleWorkerReclamation() throws {
        XCTAssertGreaterThan(MemoryPressureMonitor.currentResidentMemoryBytes(), 0)

        let monitor = MemoryPressureMonitor(enableSystemSource: false)
        let edgeCount = Atomic<Int>(0)
        let handlerID = monitor.addRisingEdgeHandler {
            _ = edgeCount.add(1, ordering: .acquiringAndReleasing)
        }

        // Only 0 -> non-zero transitions trigger rising-edge callbacks.
        monitor.handleMemoryWarning()
        XCTAssertEqual(edgeCount.load(ordering: .acquiring), 1)
        monitor.handleDidEnterBackground()
        monitor.handleCriticalMemoryWarning()
        XCTAssertEqual(edgeCount.load(ordering: .acquiring), 1)

        let consumed = monitor.consumePendingEvents()
        XCTAssertTrue(consumed.hasWarning)
        XCTAssertTrue(consumed.hasBackground)
        XCTAssertTrue(consumed.hasCritical)
        XCTAssertEqual(consumed.highestLevel, .critical)

        // Next 0 -> non-zero triggers a second rising edge.
        monitor.handleMemoryWarning()
        XCTAssertEqual(edgeCount.load(ordering: .acquiring), 2)

        monitor.removeRisingEdgeHandler(handlerID)
        _ = monitor.consumePendingEvents()
        monitor.handleMemoryWarning()
        XCTAssertEqual(edgeCount.load(ordering: .acquiring), 2)
        _ = monitor.consumePendingEvents()

        // Idle SerialSynthesisWorker auto-reclaims on warning / background with zero active utterance.
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            maxResidentBuckets: 2,
            retainKVState: true
        )
        tempDirs.append(bundleURL)

        let backend = ProbeBackend()
        let workerMonitor = MemoryPressureMonitor(enableSystemSource: false)
        let manager = MemoryBudgetManager<ProbeBackend>(policy: manifest.memoryPolicy, monitor: workerMonitor)
        let pipeline = ProbePipeline(manifest: manifest, bundleURL: bundleURL, backend: backend, memoryManager: manager)
        let worker = SerialSynthesisWorker(pipeline: pipeline)

        let semArtifact = try XCTUnwrap(manifest.artifacts["semantic"])
        let acArtifact = try XCTUnwrap(manifest.artifacts["acoustic"])

        try manager.withPinnedBucket(
            stageID: "semantic_step",
            artifact: semArtifact,
            bundleURL: bundleURL,
            functionName: "step",
            computeUnits: .cpuAndGPU,
            backend: backend,
            residency: .pinnedBase
        ) { _ in }
        try manager.withPinnedBucket(
            stageID: "acoustic_prior",
            artifact: acArtifact,
            bundleURL: bundleURL,
            functionName: "prior_96",
            computeUnits: .cpuAndGPU,
            backend: backend,
            residency: .bucketed
        ) { _ in }
        try manager.withPinnedKVState(
            artifact: semArtifact,
            bundleURL: bundleURL,
            capacity: 1024,
            dtype: .fp16,
            backend: backend
        ) { _ in }
        _ = try pipeline.voiceStore.loadPrompt()

        // Remove voice file on disk; cache hit proves it is still cached prior to full unload.
        let voiceEntry = try XCTUnwrap(manifest.voices.prompts[manifest.voices.defaultVoice])
        let voiceFileURL = bundleURL.appendingPathComponent(voiceEntry.path, isDirectory: false)
        try FileManager.default.removeItem(at: voiceFileURL)
        _ = try pipeline.voiceStore.loadPrompt()

        // Idle warning: evicts bucketed entries, keeps pinnedBase and voice cache warm.
        manager.handleMemoryWarning()
        worker.inferenceQueue.sync {}

        XCTAssertFalse(manager.isResident(stageID: "acoustic_prior", functionName: "prior_96"))
        XCTAssertTrue(manager.isResident(stageID: "semantic_step", functionName: "step"))
        XCTAssertEqual(backend.purgeCount, 0)
        _ = try pipeline.voiceStore.loadPrompt()

        // Idle background: evicts pinnedBase too, releases KV, drains background work, clears voiceStore & purges backend.
        manager.handleDidEnterBackground()
        worker.inferenceQueue.sync {}

        XCTAssertEqual(manager.residentBucketCount(), 0)
        XCTAssertFalse(manager.metricsSnapshot().hasResidentKVState)
        XCTAssertGreaterThanOrEqual(pipeline.drainCount, 1)
        XCTAssertEqual(backend.purgeCount, 1)
        XCTAssertThrowsError(try pipeline.voiceStore.loadPrompt())
    }

    // MARK: - 2. Two-Tier Eviction

    func testTwoTierEvictionSoftBucketsVsFullUnload() async throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            maxResidentBuckets: 2,
            retainKVState: true
        )
        tempDirs.append(bundleURL)

        let backend = ProbeBackend()
        let monitor = MemoryPressureMonitor(enableSystemSource: false)
        let manager = MemoryBudgetManager<ProbeBackend>(policy: manifest.memoryPolicy, monitor: monitor)
        let pipeline = ProbePipeline(manifest: manifest, bundleURL: bundleURL, backend: backend, memoryManager: manager)
        let worker = SerialSynthesisWorker(pipeline: pipeline)

        let semArtifact = try XCTUnwrap(manifest.artifacts["semantic"])
        let acArtifact = try XCTUnwrap(manifest.artifacts["acoustic"])
        let vocArtifact = try XCTUnwrap(manifest.artifacts["vocoder"])

        try manager.withPinnedBucket(
            stageID: "semantic_step",
            artifact: semArtifact,
            bundleURL: bundleURL,
            functionName: "step",
            computeUnits: .cpuAndGPU,
            backend: backend,
            residency: .pinnedBase
        ) { _ in }
        try manager.withPinnedBucket(
            stageID: "vocoder",
            artifact: vocArtifact,
            bundleURL: bundleURL,
            functionName: "main",
            computeUnits: .cpuAndGPU,
            backend: backend,
            residency: .pinnedBase
        ) { _ in }
        try manager.withPinnedBucket(
            stageID: "acoustic_prior",
            artifact: acArtifact,
            bundleURL: bundleURL,
            functionName: "prior_96",
            computeUnits: .cpuAndGPU,
            backend: backend,
            residency: .bucketed
        ) { _ in }
        try manager.withPinnedKVState(
            artifact: semArtifact,
            bundleURL: bundleURL,
            capacity: 1024,
            dtype: .fp16,
            backend: backend
        ) { _ in }
        try await worker.preloadVoice()

        let voiceEntry = try XCTUnwrap(manifest.voices.prompts[manifest.voices.defaultVoice])
        try FileManager.default.removeItem(at: bundleURL.appendingPathComponent(voiceEntry.path, isDirectory: false))

        let epochBeforeSoftKeepKV = manager.currentEpoch
        await worker.evictIdleCaches(level: .softBuckets(releaseKVState: false))

        XCTAssertGreaterThan(manager.currentEpoch, epochBeforeSoftKeepKV)
        XCTAssertTrue(manager.isResident(stageID: "semantic_step", functionName: "step"))
        XCTAssertTrue(manager.isResident(stageID: "vocoder", functionName: "main"))
        XCTAssertFalse(manager.isResident(stageID: "acoustic_prior", functionName: "prior_96"))
        XCTAssertTrue(manager.metricsSnapshot().hasResidentKVState)
        XCTAssertEqual(backend.stateReleaseCount, 0)
        XCTAssertEqual(backend.purgeCount, 0)

        try manager.withPinnedBucket(
            stageID: "acoustic_prior",
            artifact: acArtifact,
            bundleURL: bundleURL,
            functionName: "prior_128",
            computeUnits: .cpuAndGPU,
            backend: backend,
            residency: .bucketed
        ) { _ in }

        let epochBeforeSoft = manager.currentEpoch
        await worker.evictIdleCaches(level: .softBuckets(releaseKVState: true))

        XCTAssertGreaterThan(manager.currentEpoch, epochBeforeSoft)
        XCTAssertTrue(manager.isResident(stageID: "semantic_step", functionName: "step"))
        XCTAssertTrue(manager.isResident(stageID: "vocoder", functionName: "main"))
        XCTAssertFalse(manager.isResident(stageID: "acoustic_prior", functionName: "prior_128"))
        XCTAssertFalse(manager.metricsSnapshot().hasResidentKVState)
        XCTAssertEqual(backend.stateReleaseCount, 1)
        XCTAssertEqual(backend.purgeCount, 0)
        _ = try pipeline.voiceStore.loadPrompt()

        await worker.evictIdleCaches(level: .fullUnload)

        XCTAssertEqual(manager.residentBucketCount(), 0)
        XCTAssertEqual(backend.purgeCount, 1)
        XCTAssertGreaterThanOrEqual(pipeline.drainCount, 1)
        XCTAssertThrowsError(try pipeline.voiceStore.loadPrompt())
    }

    // MARK: - 3. Out-of-Lock Destruction Proof

    func testOutOfLockDestructionNeverDeadlocksOnReentrantManagerAccess() throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            maxResidentBuckets: 1,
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

        let backend = ProbeBackend()
        let monitor = MemoryPressureMonitor(enableSystemSource: false)
        let manager = MemoryBudgetManager<ProbeBackend>(policy: manifest.memoryPolicy, monitor: monitor)
        let acArtifact = try XCTUnwrap(manifest.artifacts["acoustic"])
        let semArtifact = try XCTUnwrap(manifest.artifacts["semantic"])

        let reentrantSnapshots = Atomic<Int>(0)
        backend.setDeinitHook { _ in
            // If function deinit ever executed inside MemoryBudgetManager's non-recursive OSAllocatedUnfairLock,
            // calling metricsSnapshot() here would immediately deadlock.
            _ = manager.metricsSnapshot()
            _ = reentrantSnapshots.add(1, ordering: .acquiringAndReleasing)
        }

        // 1. Overflow eviction during acquireAndPin.
        try manager.withPinnedBucket(stageID: "acoustic", artifact: acArtifact, bundleURL: bundleURL, functionName: "prior_96", computeUnits: .cpuAndGPU, backend: backend) { _ in }
        try manager.withPinnedBucket(stageID: "acoustic", artifact: acArtifact, bundleURL: bundleURL, functionName: "prior_128", computeUnits: .cpuAndGPU, backend: backend) { _ in }
        XCTAssertEqual(reentrantSnapshots.load(ordering: .acquiring), 1)

        // 2. Eviction during evictIdleCaches(.softBuckets) and (.fullUnload).
        try manager.withPinnedBucket(stageID: "semantic_step", artifact: semArtifact, bundleURL: bundleURL, functionName: "step", computeUnits: .cpuAndGPU, backend: backend, residency: .pinnedBase) { _ in }
        manager.evictIdleCaches(level: .softBuckets(releaseKVState: true))
        XCTAssertEqual(reentrantSnapshots.load(ordering: .acquiring), 2)
        manager.evictIdleCaches(level: .fullUnload)
        XCTAssertEqual(reentrantSnapshots.load(ordering: .acquiring), 3)

        // 3. Eviction during drainPendingPressure and unpin under pendingReleaseAll.
        try manager.withPinnedBucket(stageID: "acoustic", artifact: acArtifact, bundleURL: bundleURL, functionName: "prior_96", computeUnits: .cpuAndGPU, backend: backend) { _ in }
        manager.handleMemoryWarning()
        try manager.checkPressureAndDrainIfNeeded()
        XCTAssertEqual(reentrantSnapshots.load(ordering: .acquiring), 4)

        try manager.withPinnedBucket(stageID: "acoustic", artifact: acArtifact, bundleURL: bundleURL, functionName: "prior_128", computeUnits: .cpuAndGPU, backend: backend) { _ in
            monitor.simulatePressure(.critical)
            XCTAssertThrowsError(try manager.checkPressureAndDrainIfNeeded())
        }
        XCTAssertEqual(reentrantSnapshots.load(ordering: .acquiring), 5)
    }

    // MARK: - 4. Prewarm Epoch Anti-Pollution

    func testStalePrewarmDiscardedAfterBeginUtteranceAndEvict() throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            maxResidentBuckets: 2,
            prewarmEnabled: true,
            prewarmMinAvailableMB: 64
        )
        tempDirs.append(bundleURL)

        let backend = ProbeBackend()
        let monitor = MemoryPressureMonitor(enableSystemSource: false) { 1024 * 1024 * 1024 }
        let manager = MemoryBudgetManager<ProbeBackend>(policy: manifest.memoryPolicy, monitor: monitor)
        let acArtifact = try XCTUnwrap(manifest.artifacts["acoustic"])

        let loadEntered = DispatchSemaphore(value: 0)
        let allowFinish = DispatchSemaphore(value: 0)
        let discardedDeinit = DispatchSemaphore(value: 0)

        backend.setLoadHandler { fnName in
            loadEntered.signal()
            allowFinish.wait()
            return ProbeFunction(functionName: fnName) {
                discardedDeinit.signal()
            }
        }

        manager.beginUtterance()
        let utterance1Epoch = manager.currentEpoch
        let prewarmResult = OSAllocatedUnfairLock<Bool?>(initialState: nil)
        let prewarmDone = DispatchSemaphore(value: 0)

        DispatchQueue.global(qos: .utility).async {
            let loaded = try? manager.prewarmBucketIfPermitted(
                stageID: "acoustic_prior",
                artifact: acArtifact,
                bundleURL: bundleURL,
                functionName: "prior_128",
                computeUnits: .cpuAndGPU,
                backend: backend,
                expectedEpoch: utterance1Epoch
            )
            prewarmResult.withLock { $0 = loaded }
            prewarmDone.signal()
        }

        XCTAssertEqual(loadEntered.wait(timeout: .now() + 5), .success)

        // Utterance 2 starts while utterance 1's prewarm is still loading.
        manager.beginUtterance()
        XCTAssertNotEqual(manager.currentEpoch, utterance1Epoch)

        allowFinish.signal()
        XCTAssertEqual(prewarmDone.wait(timeout: .now() + 5), .success)
        XCTAssertEqual(discardedDeinit.wait(timeout: .now() + 5), .success)

        XCTAssertEqual(prewarmResult.withLock { $0 }, false)
        XCTAssertFalse(manager.isResident(stageID: "acoustic_prior", functionName: "prior_128"))
        XCTAssertEqual(manager.residentBucketCount(), 0)

        // Also verify evictIdleCaches invalidates an in-flight prewarm started in the current epoch.
        let utterance2Epoch = manager.currentEpoch
        prewarmResult.withLock { $0 = nil }
        DispatchQueue.global(qos: .utility).async {
            let loaded = try? manager.prewarmBucketIfPermitted(
                stageID: "acoustic_prior",
                artifact: acArtifact,
                bundleURL: bundleURL,
                functionName: "prior_256",
                computeUnits: .cpuAndGPU,
                backend: backend,
                expectedEpoch: utterance2Epoch
            )
            prewarmResult.withLock { $0 = loaded }
            prewarmDone.signal()
        }

        XCTAssertEqual(loadEntered.wait(timeout: .now() + 5), .success)
        manager.evictIdleCaches(level: .softBuckets(releaseKVState: true))
        allowFinish.signal()
        XCTAssertEqual(prewarmDone.wait(timeout: .now() + 5), .success)
        XCTAssertEqual(discardedDeinit.wait(timeout: .now() + 5), .success)
        XCTAssertEqual(prewarmResult.withLock { $0 }, false)
        XCTAssertFalse(manager.isResident(stageID: "acoustic_prior", functionName: "prior_256"))
    }

    // MARK: - 5. Per-Key Single-Flight, Cross-Key Parallelism, and Error Propagation

    func testSingleFlightDedupCrossKeyNonBlockingAndFailureRetry() throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            maxResidentBuckets: 4,
            prewarmEnabled: true,
            prewarmMinAvailableMB: 64
        )
        tempDirs.append(bundleURL)

        let backend = ProbeBackend()
        let monitor = MemoryPressureMonitor(enableSystemSource: false) { 1024 * 1024 * 1024 }
        let manager = MemoryBudgetManager<ProbeBackend>(policy: manifest.memoryPolicy, monitor: monitor)
        let acArtifact = try XCTUnwrap(manifest.artifacts["acoustic"])

        // (a) Concurrent prewarm + withPinnedBucket for key A loads key A exactly ONCE,
        // and (b) slow load for key A does NOT block withPinnedBucket for key B.
        let keyAEntered = DispatchSemaphore(value: 0)
        let releaseKeyA = DispatchSemaphore(value: 0)

        backend.setLoadHandler { fnName in
            if fnName == "prior_128" {
                keyAEntered.signal()
                releaseKeyA.wait()
            }
            return ProbeFunction(functionName: fnName)
        }

        let epoch = manager.currentEpoch
        let prewarmDone = DispatchSemaphore(value: 0)
        DispatchQueue.global(qos: .utility).async {
            _ = try? manager.prewarmBucketIfPermitted(
                stageID: "acoustic_prior",
                artifact: acArtifact,
                bundleURL: bundleURL,
                functionName: "prior_128",
                computeUnits: .cpuAndGPU,
                backend: backend,
                expectedEpoch: epoch
            )
            prewarmDone.signal()
        }

        XCTAssertEqual(keyAEntered.wait(timeout: .now() + 5), .success)

        // Start active utterance waiting on key A concurrently.
        let waiterDone = DispatchSemaphore(value: 0)
        let waiterLoadedName = OSAllocatedUnfairLock<String?>(initialState: nil)
        DispatchQueue.global(qos: .userInitiated).async {
            let name = try? manager.withPinnedBucket(
                stageID: "acoustic_prior",
                artifact: acArtifact,
                bundleURL: bundleURL,
                functionName: "prior_128",
                computeUnits: .cpuAndGPU,
                backend: backend
            ) { fn in
                fn.functionName
            }
            waiterLoadedName.withLock { $0 = name }
            waiterDone.signal()
        }

        // While key A is still blocked inside loadFunction, key B must complete immediately!
        let keyBResult = try manager.withPinnedBucket(
            stageID: "acoustic_prior",
            artifact: acArtifact,
            bundleURL: bundleURL,
            functionName: "prior_256",
            computeUnits: .cpuAndGPU,
            backend: backend
        ) { fn in
            fn.functionName
        }
        XCTAssertEqual(keyBResult, "prior_256")
        XCTAssertEqual(backend.loadCount(for: "prior_256"), 1)

        // Unblock key A and confirm both prewarm and active utterance shared a single loadFunction call.
        releaseKeyA.signal()
        XCTAssertEqual(prewarmDone.wait(timeout: .now() + 5), .success)
        XCTAssertEqual(waiterDone.wait(timeout: .now() + 5), .success)
        XCTAssertEqual(waiterLoadedName.withLock { $0 }, "prior_128")
        XCTAssertEqual(backend.loadCount(for: "prior_128"), 1)
        XCTAssertTrue(manager.isResident(stageID: "acoustic_prior", functionName: "prior_128"))

        // (c) Failed load propagates cleanly to waiters and clears inFlightLoads so retry works.
        let shouldFail = Atomic<Bool>(true)
        let failEntered = DispatchSemaphore(value: 0)
        let releaseFail = DispatchSemaphore(value: 0)
        backend.setLoadHandler { fnName in
            if fnName == "prior_512" && shouldFail.load(ordering: .acquiring) {
                failEntered.signal()
                releaseFail.wait()
                throw GSVError.backendFailure("simulated load failure")
            }
            return ProbeFunction(functionName: fnName)
        }

        let err1Box = OSAllocatedUnfairLock<Error?>(initialState: nil)
        let err2Box = OSAllocatedUnfairLock<Error?>(initialState: nil)
        let failDone1 = DispatchSemaphore(value: 0)
        let failDone2 = DispatchSemaphore(value: 0)

        DispatchQueue.global(qos: .userInitiated).async {
            do {
                try manager.withPinnedBucket(stageID: "acoustic_prior", artifact: acArtifact, bundleURL: bundleURL, functionName: "prior_512", computeUnits: .cpuAndGPU, backend: backend) { _ in }
            } catch {
                err1Box.withLock { $0 = error }
            }
            failDone1.signal()
        }
        XCTAssertEqual(failEntered.wait(timeout: .now() + 5), .success)

        DispatchQueue.global(qos: .userInitiated).async {
            do {
                try manager.withPinnedBucket(stageID: "acoustic_prior", artifact: acArtifact, bundleURL: bundleURL, functionName: "prior_512", computeUnits: .cpuAndGPU, backend: backend) { _ in }
            } catch {
                err2Box.withLock { $0 = error }
            }
            failDone2.signal()
        }

        // Brief yield so waiter 2 joins inFlightLoads before failure is released.
        Thread.sleep(forTimeInterval: 0.02)
        releaseFail.signal()

        XCTAssertEqual(failDone1.wait(timeout: .now() + 5), .success)
        XCTAssertEqual(failDone2.wait(timeout: .now() + 5), .success)
        XCTAssertNotNil(err1Box.withLock { $0 })
        XCTAssertNotNil(err2Box.withLock { $0 })
        XCTAssertFalse(manager.isResident(stageID: "acoustic_prior", functionName: "prior_512"))

        // Retry succeeds cleanly once backend recovers.
        shouldFail.store(false, ordering: .releasing)
        let retried = try manager.withPinnedBucket(
            stageID: "acoustic_prior",
            artifact: acArtifact,
            bundleURL: bundleURL,
            functionName: "prior_512",
            computeUnits: .cpuAndGPU,
            backend: backend
        ) { $0.functionName }
        XCTAssertEqual(retried, "prior_512")
        XCTAssertTrue(manager.isResident(stageID: "acoustic_prior", functionName: "prior_512"))
    }

    func testDelayedPrewarmDoesNotResurrectEvictedBucketInSameEpoch() throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            maxResidentBuckets: 1,
            prewarmEnabled: true,
            prewarmMinAvailableMB: 64
        )
        tempDirs.append(bundleURL)

        let backend = ProbeBackend()
        let monitor = MemoryPressureMonitor(enableSystemSource: false) { 1024 * 1024 * 1024 }
        let manager = MemoryBudgetManager<ProbeBackend>(policy: manifest.memoryPolicy, monitor: monitor)
        let acArtifact = try XCTUnwrap(manifest.artifacts["acoustic"])

        let keyAEntered = DispatchSemaphore(value: 0)
        let releaseKeyA = DispatchSemaphore(value: 0)
        backend.setLoadHandler { fnName in
            if fnName == "prior_128" {
                keyAEntered.signal()
                releaseKeyA.wait()
            }
            return ProbeFunction(functionName: fnName)
        }

        let prewarmAtCommitGate = DispatchSemaphore(value: 0)
        let allowPrewarmCommit = DispatchSemaphore(value: 0)
        let abortChecks = Atomic<Int>(0)
        let prewarmResult = OSAllocatedUnfairLock<Bool?>(initialState: nil)
        let prewarmDone = DispatchSemaphore(value: 0)

        let startEpoch = manager.currentEpoch
        DispatchQueue.global(qos: .utility).async {
            let inserted = try? manager.prewarmBucketIfPermitted(
                stageID: "acoustic_prior",
                artifact: acArtifact,
                bundleURL: bundleURL,
                functionName: "prior_128",
                computeUnits: .cpuAndGPU,
                backend: backend,
                expectedEpoch: startEpoch,
                shouldAbort: {
                    let count = abortChecks.add(1, ordering: .acquiringAndReleasing).newValue
                    // 3rd call runs immediately after InFlightLoad finishes and before lock commit.
                    if count == 3 {
                        prewarmAtCommitGate.signal()
                        allowPrewarmCommit.wait()
                    }
                    return false
                }
            )
            prewarmResult.withLock { $0 = inserted }
            prewarmDone.signal()
        }

        XCTAssertEqual(keyAEntered.wait(timeout: .now() + 5), .success)

        // Active utterance joins inFlight1 for prior_128, installs & unpins it.
        let waiterDone = DispatchSemaphore(value: 0)
        DispatchQueue.global(qos: .userInitiated).async {
            _ = try? manager.withPinnedBucket(
                stageID: "acoustic_prior",
                artifact: acArtifact,
                bundleURL: bundleURL,
                functionName: "prior_128",
                computeUnits: .cpuAndGPU,
                backend: backend
            ) { _ in }
            waiterDone.signal()
        }

        releaseKeyA.signal()
        XCTAssertEqual(prewarmAtCommitGate.wait(timeout: .now() + 5), .success)
        XCTAssertEqual(waiterDone.wait(timeout: .now() + 5), .success)

        // Still within the same epoch, load prior_256 on the same stage (maxResidentBuckets == 1), evicting prior_128.
        try manager.withPinnedBucket(
            stageID: "acoustic_prior",
            artifact: acArtifact,
            bundleURL: bundleURL,
            functionName: "prior_256",
            computeUnits: .cpuAndGPU,
            backend: backend
        ) { _ in }
        XCTAssertFalse(manager.isResident(stageID: "acoustic_prior", functionName: "prior_128"))
        XCTAssertTrue(manager.isResident(stageID: "acoustic_prior", functionName: "prior_256"))
        XCTAssertEqual(manager.currentEpoch, startEpoch)

        // Let the delayed prewarm enter its commit lock: it must NOT resurrect prior_128 or evict prior_256.
        allowPrewarmCommit.signal()
        XCTAssertEqual(prewarmDone.wait(timeout: .now() + 5), .success)

        XCTAssertEqual(prewarmResult.withLock { $0 }, false)
        XCTAssertFalse(manager.isResident(stageID: "acoustic_prior", functionName: "prior_128"))
        XCTAssertTrue(manager.isResident(stageID: "acoustic_prior", functionName: "prior_256"))
        XCTAssertEqual(backend.loadCount(for: "prior_128"), 1)
    }

    // MARK: - 6. onSynthesisStarted FIFO Order & Pre-Cancelled Skip

    func testOnSynthesisStartedFIFOAndNeverFiresForPreCancelledJobs() throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle()
        tempDirs.append(bundleURL)

        let backend = ProbeBackend()
        let monitor = MemoryPressureMonitor(enableSystemSource: false)
        let manager = MemoryBudgetManager<ProbeBackend>(policy: manifest.memoryPolicy, monitor: monitor)
        let pipeline = ProbePipeline(manifest: manifest, bundleURL: bundleURL, backend: backend, memoryManager: manager)
        let worker = SerialSynthesisWorker(pipeline: pipeline)

        let job1Started = DispatchSemaphore(value: 0)
        let releaseJob1 = DispatchSemaphore(value: 0)
        let firstCall = Atomic<Bool>(true)
        pipeline.setSegmentHandler { _ in
            if firstCall.exchange(false, ordering: .acquiringAndReleasing) {
                job1Started.signal()
                releaseJob1.wait()
            }
        }

        let startedOrder = OSAllocatedUnfairLock<[String]>(initialState: [])
        let doneGroup = DispatchGroup()

        let token1 = GSVCancellationToken()
        let token2 = GSVCancellationToken()
        let token3 = GSVCancellationToken()
        let job2Error = OSAllocatedUnfairLock<Error?>(initialState: nil)

        doneGroup.enter()
        worker.enqueueSynthesis(
            text: "job1",
            cancellationToken: token1,
            onSynthesisStarted: { startedOrder.withLock { $0.append("job1") } },
            onChunkReady: { _ in },
            completion: { _ in doneGroup.leave() }
        )

        XCTAssertEqual(job1Started.wait(timeout: .now() + 5), .success)

        // Pre-cancel job2 while job1 holds inferenceQueue.
        token2.cancel()

        doneGroup.enter()
        worker.enqueueSynthesis(
            text: "job2",
            cancellationToken: token2,
            onSynthesisStarted: { startedOrder.withLock { $0.append("job2") } },
            onChunkReady: { _ in },
            completion: { result in
                if case .failure(let err) = result {
                    job2Error.withLock { $0 = err }
                }
                doneGroup.leave()
            }
        )

        doneGroup.enter()
        worker.enqueueSynthesis(
            text: "job3",
            cancellationToken: token3,
            onSynthesisStarted: { startedOrder.withLock { $0.append("job3") } },
            onChunkReady: { _ in },
            completion: { _ in doneGroup.leave() }
        )

        releaseJob1.signal()
        XCTAssertEqual(doneGroup.wait(timeout: .now() + 5), .success)

        XCTAssertEqual(startedOrder.withLock { $0 }, ["job1", "job3"])
        XCTAssertEqual(job2Error.withLock { $0 as? GSVError }, .cancelled)
    }

    // MARK: - 7. shutdownAndDrain()

    func testShutdownAndDrainCleansUpAndRejectsSubsequentJobs() async throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            maxResidentBuckets: 2,
            retainKVState: true
        )
        tempDirs.append(bundleURL)

        let backend = ProbeBackend()
        let monitor = MemoryPressureMonitor(enableSystemSource: false)
        let manager = MemoryBudgetManager<ProbeBackend>(policy: manifest.memoryPolicy, monitor: monitor)
        let pipeline = ProbePipeline(manifest: manifest, bundleURL: bundleURL, backend: backend, memoryManager: manager)
        let worker = SerialSynthesisWorker(pipeline: pipeline)

        let semArtifact = try XCTUnwrap(manifest.artifacts["semantic"])
        try manager.withPinnedBucket(
            stageID: "semantic_step",
            artifact: semArtifact,
            bundleURL: bundleURL,
            functionName: "step",
            computeUnits: .cpuAndGPU,
            backend: backend,
            residency: .pinnedBase
        ) { _ in }
        try manager.withPinnedKVState(
            artifact: semArtifact,
            bundleURL: bundleURL,
            capacity: 1024,
            dtype: .fp16,
            backend: backend
        ) { _ in }
        try await worker.preloadVoice()

        let voiceEntry = try XCTUnwrap(manifest.voices.prompts[manifest.voices.defaultVoice])
        try FileManager.default.removeItem(at: bundleURL.appendingPathComponent(voiceEntry.path, isDirectory: false))

        let backgroundQueue = DispatchQueue(label: "com.gsvkit.test.bg")
        let bgFinished = Atomic<Bool>(false)
        backgroundQueue.async {
            Thread.sleep(forTimeInterval: 0.02)
            bgFinished.store(true, ordering: .releasing)
        }
        pipeline.setDrainHandler {
            backgroundQueue.sync {}
        }

        await worker.shutdownAndDrain()

        XCTAssertTrue(bgFinished.load(ordering: .acquiring))
        XCTAssertEqual(pipeline.drainCount, 1)
        XCTAssertEqual(manager.residentBucketCount(), 0)
        XCTAssertFalse(manager.metricsSnapshot().hasResidentKVState)
        XCTAssertEqual(backend.purgeCount, 1)
        XCTAssertThrowsError(try pipeline.voiceStore.loadPrompt())

        let startedAfterShutdown = Atomic<Bool>(false)
        do {
            _ = try await worker.synthesize(
                text: "rejected",
                onSynthesisStarted: { startedAfterShutdown.store(true, ordering: .releasing) }
            )
            XCTFail("Expected GSVError.cancelled after shutdownAndDrain()")
        } catch let error as GSVError {
            XCTAssertEqual(error, .cancelled)
        }
        XCTAssertFalse(startedAfterShutdown.load(ordering: .acquiring))
    }

    // MARK: - 8. SynthesisResult.truncatedSegmentCount & hitMaxStepsWithoutEOS

    func testSynthesisResultTruncatedSegmentCountPropagation() async throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle()
        tempDirs.append(bundleURL)

        let backend = ProbeBackend()
        let monitor = MemoryPressureMonitor(enableSystemSource: false)
        let manager = MemoryBudgetManager<ProbeBackend>(policy: manifest.memoryPolicy, monitor: monitor)
        let pipeline = ProbePipeline(manifest: manifest, bundleURL: bundleURL, backend: backend, memoryManager: manager)
        let worker = SerialSynthesisWorker(pipeline: pipeline)

        let normalResult = try await worker.synthesize(text: "seg1|seg2")
        XCTAssertEqual(normalResult.segmentCount, 2)
        XCTAssertEqual(normalResult.truncatedSegmentCount, 0)
        XCTAssertFalse(normalResult.hitMaxStepsWithoutEOS)

        pipeline.setTruncateEverySegment(true)
        let truncatedResult = try await worker.synthesize(text: "seg1|seg2")
        XCTAssertEqual(truncatedResult.segmentCount, 2)
        XCTAssertEqual(truncatedResult.truncatedSegmentCount, 2)
        XCTAssertTrue(truncatedResult.hitMaxStepsWithoutEOS)
    }
}

import Foundation
import os

/// Cache key identifying one compiled bucket function inside a specific pipeline stage.
public struct BucketCacheKey: Hashable, Sendable {
    public let stageID: String
    public let functionName: String

    /// Create a bucket cache key.
    ///
    /// - Parameters:
    ///   - stageID: Logical pipeline stage identifier (e.g. `"semantic"`, `"acoustic"`, `"encoder"`).
    ///   - functionName: Resolved physical function name inside the artifact (e.g. `"flow_256"`).
    public init(stageID: String, functionName: String) {
        self.stageID = stageID
        self.functionName = functionName
    }
}

/// Snapshot of ``MemoryBudgetManager`` residency, cache hits, evictions, and reclamation counters.
public struct MemoryBudgetMetrics: Sendable, Equatable {
    public let residentBucketCount: Int
    public let pinnedBucketCount: Int
    public let hitCount: Int
    public let missCount: Int
    public let evictionCount: Int
    public let pressureDrainCount: Int
    public let prewarmSkippedCount: Int
    public let hasResidentKVState: Bool
}

/// Coordinates per-stage LRU bucket residency, active-bucket pinning, `os_proc_available_memory()`
/// prewarm gating, KV state lifecycle, and safe-point pressure reclamation.
public final class MemoryBudgetManager<Backend: InferenceBackend>: @unchecked Sendable {
    private struct CacheEntry {
        let key: BucketCacheKey
        let function: Backend.Function
        var lastUsedTick: UInt64
        var pinCount: Int
    }

    private struct State {
        var entries: [BucketCacheKey: CacheEntry] = [:]
        var accessTick: UInt64 = 0
        var kvState: Backend.State?
        var kvPinCount: Int = 0
        var pendingKVRelease: Bool = false
        var pendingReleaseAll: Bool = false
        var prewarmCancelled: Bool = false

        var hitCount: Int = 0
        var missCount: Int = 0
        var evictionCount: Int = 0
        var pressureDrainCount: Int = 0
        var prewarmSkippedCount: Int = 0
    }

    public let policy: VoiceBundleManifest.MemoryPolicySpec
    public let monitor: MemoryPressureMonitor

    private let lock: OSAllocatedUnfairLock<State>

    /// Create a budget manager governed by the manifest's `memory_policy` and a ``MemoryPressureMonitor``.
    ///
    /// - Parameters:
    ///   - policy: Decoded `MemoryPolicySpec` from `bundle_manifest.json`.
    ///   - monitor: Atomic memory pressure & headroom monitor (creates a default one if omitted).
    public init(
        policy: VoiceBundleManifest.MemoryPolicySpec,
        monitor: MemoryPressureMonitor = MemoryPressureMonitor()
    ) {
        self.policy = policy
        self.monitor = monitor
        self.lock = OSAllocatedUnfairLock(initialState: State())
    }

    /// Execute `body` inside an Objective-C `autoreleasepool` so bridged backend temporaries
    /// (such as `MLMultiArray` or `MLFeatureProvider` instances) are freed immediately per step.
    ///
    /// - Parameters:
    ///   - body: Synchronous step or window closure.
    /// - Returns: Value produced by `body`.
    @inlinable
    public static func withAutoreleasePool<Result>(_ body: () throws -> Result) rethrows -> Result {
        try autoreleasepool {
            try body()
        }
    }

    /// Check whether sufficient memory headroom exists to prewarm the next predicted bucket.
    ///
    /// Evaluates `policy.prewarm.enabled`, checks for pending pressure flags, and compares
    /// `monitor.availableMemoryBytes()` (backed by `os_proc_available_memory()` on iOS) against
    /// `policy.prewarm.minAvailableMB` plus `requiredBytes`.
    ///
    /// - Parameters:
    ///   - requiredBytes: Optional estimated size of the bucket function about to be loaded.
    /// - Returns: `true` if prewarming is permitted, `false` otherwise.
    public func canPrewarmNextBucket(requiredBytes: Int = 0) -> Bool {
        guard policy.prewarm.enabled else {
            recordPrewarmSkipped()
            return false
        }
        guard !monitor.hasPendingPressure else {
            recordPrewarmSkipped()
            return false
        }
        let cancelled = lock.withLock { $0.prewarmCancelled || $0.pendingReleaseAll }
        if cancelled {
            recordPrewarmSkipped()
            return false
        }
        let minMB = UInt64(max(0, policy.prewarm.minAvailableMB ?? 0))
        let thresholdBytes = minMB * 1024 * 1024 + UInt64(max(0, requiredBytes))
        let available = monitor.availableMemoryBytes()
        if available < thresholdBytes {
            recordPrewarmSkipped()
            return false
        }
        return true
    }

    /// Forward an explicit UIKit/AppKit memory warning to the underlying monitor.
    public func handleMemoryWarning() {
        monitor.handleMemoryWarning()
    }

    /// Forward a critical memory warning to the underlying monitor.
    public func handleCriticalMemoryWarning() {
        monitor.handleCriticalMemoryWarning()
    }

    /// Forward an application background transition to the underlying monitor.
    public func handleDidEnterBackground() {
        monitor.handleDidEnterBackground()
    }

    /// Reset transient `prewarmCancelled` / `pendingReleaseAll` flags when starting a new utterance.
    public func beginUtterance() {
        lock.withLock { state in
            state.prewarmCancelled = false
            state.pendingReleaseAll = false
        }
    }

    /// Pin and execute `body` with a cached or freshly loaded bucket function, enforcing
    /// per-stage `max_resident_buckets` LRU eviction only across idle (`pinCount == 0`) entries.
    ///
    /// - Parameters:
    ///   - stageID: Pipeline stage identifier owning this bucket table.
    ///   - artifact: Artifact metadata from `bundle_manifest.json`.
    ///   - bundleURL: Root directory of the `.gsvbundle`.
    ///   - functionName: Resolved physical function name inside `artifact`.
    ///   - computeUnits: Target compute unit preference.
    ///   - backend: Concrete ``InferenceBackend`` instance.
    ///   - body: Closure executed while the bucket function is pinned and protected from eviction.
    /// - Returns: Value produced by `body`.
    /// - Throws: Backend load errors or any error thrown by `body`.
    public func withPinnedBucket<Result>(
        stageID: String,
        artifact: VoiceBundleManifest.ArtifactSpec,
        bundleURL: URL,
        functionName: String,
        computeUnits: ComputeUnitPreference,
        backend: Backend,
        _ body: (Backend.Function) throws -> Result
    ) throws -> Result {
        let key = BucketCacheKey(stageID: stageID, functionName: functionName)
        let function = try acquireAndPin(
            key: key,
            artifact: artifact,
            bundleURL: bundleURL,
            computeUnits: computeUnits,
            backend: backend
        )
        defer {
            unpin(key: key)
        }
        return try body(function)
    }

    /// Attempt to prewarm a bucket function into the LRU cache as an unpinned idle entry
    /// if `canPrewarmNextBucket(requiredBytes:)` passes.
    ///
    /// - Parameters:
    ///   - stageID: Pipeline stage identifier.
    ///   - artifact: Artifact metadata.
    ///   - bundleURL: Bundle root URL.
    ///   - functionName: Resolved bucket function name.
    ///   - computeUnits: Compute unit preference.
    ///   - backend: Concrete backend used to load the function.
    ///   - estimatedBytes: Optional byte estimate for the prewarm headroom gate.
    /// - Returns: `true` if loaded or already resident, `false` if skipped by policy/headroom.
    /// - Throws: Backend load errors if loading starts and fails.
    @discardableResult
    public func prewarmBucketIfPermitted(
        stageID: String,
        artifact: VoiceBundleManifest.ArtifactSpec,
        bundleURL: URL,
        functionName: String,
        computeUnits: ComputeUnitPreference,
        backend: Backend,
        estimatedBytes: Int = 0
    ) throws -> Bool {
        let key = BucketCacheKey(stageID: stageID, functionName: functionName)
        let alreadyResident = lock.withLock { $0.entries[key] != nil }
        if alreadyResident {
            return true
        }
        guard canPrewarmNextBucket(requiredBytes: estimatedBytes) else {
            return false
        }
        let loaded = try backend.loadFunction(
            artifact: artifact,
            bundleURL: bundleURL,
            functionName: functionName,
            computeUnits: computeUnits
        )
        lock.withLock { state in
            if state.prewarmCancelled || state.pendingReleaseAll {
                return
            }
            if state.entries[key] == nil {
                state.accessTick &+= 1
                state.entries[key] = CacheEntry(
                    key: key,
                    function: loaded,
                    lastUsedTick: state.accessTick,
                    pinCount: 0
                )
                evictOverflowIdleBucketsLocked(stageID: stageID, state: &state)
            }
        }
        return true
    }

    /// Borrow and pin a stateful KV cache handle for the duration of `body`.
    ///
    /// Reuses the retained KV state across utterances when `policy.kvState.retainBetweenUtterances`
    /// is `true`, resetting sequence position via `state.reset()`.
    ///
    /// - Parameters:
    ///   - artifact: Semantic artifact metadata.
    ///   - bundleURL: Bundle root URL.
    ///   - capacity: KV sequence capacity.
    ///   - dtype: KV state element precision.
    ///   - backend: Concrete backend used to create fresh state handles.
    ///   - body: Closure executed while KV state is pinned against pressure eviction.
    /// - Returns: Value produced by `body`.
    /// - Throws: Backend state creation/reset errors or errors thrown by `body`.
    public func withPinnedKVState<Result>(
        artifact: VoiceBundleManifest.ArtifactSpec,
        bundleURL: URL,
        capacity: Int,
        dtype: StateDType,
        backend: Backend,
        _ body: (Backend.State) throws -> Result
    ) throws -> Result {
        let existingOrNil: Backend.State? = lock.withLock { state in
            if let existing = state.kvState, !existing.isReleased {
                state.kvPinCount += 1
                return existing
            }
            return nil
        }

        let kvState: Backend.State
        if let existing = existingOrNil {
            do {
                try existing.reset()
                kvState = existing
            } catch {
                unpinKVState()
                throw error
            }
        } else {
            let created = try backend.makeState(
                artifact: artifact,
                bundleURL: bundleURL,
                capacity: capacity,
                dtype: dtype
            )
            lock.withLock { state in
                state.kvState = created
                state.kvPinCount += 1
                state.pendingKVRelease = false
            }
            kvState = created
        }

        defer {
            unpinKVState()
        }
        return try body(kvState)
    }

    /// Release cached KV state at the end of an utterance when `retain_between_utterances` is `false`.
    public func finishUtteranceKVLifecycle() {
        let toRelease: Backend.State? = lock.withLock { state in
            guard !policy.kvState.retainBetweenUtterances || state.pendingKVRelease else {
                return nil
            }
            guard state.kvPinCount == 0 else {
                state.pendingKVRelease = true
                return nil
            }
            let s = state.kvState
            state.kvState = nil
            state.pendingKVRelease = false
            return s
        }
        try? toRelease?.release()
    }

    /// Hot-path safe-point check combining atomic pressure observation and reclamation.
    ///
    /// When no pressure event is pending, this performs a single atomic load and returns immediately
    /// without acquiring any lock.
    ///
    /// - Parameters:
    ///   - scratchPool: Optional ``ScratchBufferPool`` eligible for `shrink_scratch`.
    ///   - cancellationToken: Optional ``GSVCancellationToken`` cancelled on `release_all_models`.
    /// - Throws: ``GSVError.modelUnloadedOnMemoryPressure`` if `release_all_models` fires.
    @inlinable
    public func checkPressureAndDrainIfNeeded(
        scratchPool: ScratchBufferPool? = nil,
        cancellationToken: GSVCancellationToken? = nil
    ) throws {
        guard monitor.hasPendingPressure else { return }
        try drainPendingPressure(scratchPool: scratchPool, cancellationToken: cancellationToken)
    }

    /// Consume pending pressure events and execute the ordered actions declared in `policy.pressureResponse`.
    ///
    /// - Parameters:
    ///   - scratchPool: Optional ``ScratchBufferPool`` to shrink when `shrink_scratch` is configured.
    ///   - cancellationToken: Optional ``GSVCancellationToken`` cancelled if `release_all_models` triggers.
    /// - Throws: ``GSVError.modelUnloadedOnMemoryPressure`` if `release_all_models` executes.
    public func drainPendingPressure(
        scratchPool: ScratchBufferPool? = nil,
        cancellationToken: GSVCancellationToken? = nil
    ) throws {
        let events = monitor.consumePendingEvents()
        guard events.highestLevel != .none else { return }

        var actions: [PressureAction] = []
        if events.hasWarning {
            actions.append(contentsOf: policy.pressureResponse.warning)
        }
        if events.hasBackground {
            actions.append(contentsOf: policy.pressureResponse.background ?? policy.pressureResponse.warning)
        }
        if events.hasCritical {
            actions.append(contentsOf: policy.pressureResponse.critical)
        }

        // Deduplicate while preserving the first-seen priority order outside the lock closure.
        var seenActions: Set<PressureAction> = []
        var uniqueActions: [PressureAction] = []
        uniqueActions.reserveCapacity(actions.count)
        for action in actions where seenActions.insert(action).inserted {
            uniqueActions.append(action)
        }
        let orderedActions = uniqueActions

        let outcome = lock.withLock { (state: inout State) -> (shouldThrowUnloaded: Bool, kvToRelease: Backend.State?, shouldShrinkScratch: Bool) in
            state.pressureDrainCount += 1
            var shouldThrowUnloaded = false
            var kvToRelease: Backend.State?
            var shouldShrinkScratch = false

            for action in orderedActions {
                switch action {
                case .cancelPrewarm:
                    state.prewarmCancelled = true
                case .evictIdleBuckets:
                    evictAllIdleBucketsLocked(state: &state)
                case .shrinkScratch:
                    shouldShrinkScratch = true
                case .releaseKVState:
                    if state.kvPinCount == 0 {
                        if let existing = state.kvState {
                            kvToRelease = existing
                            state.kvState = nil
                        }
                        state.pendingKVRelease = false
                    } else {
                        state.pendingKVRelease = true
                    }
                case .releaseAllModels:
                    state.prewarmCancelled = true
                    state.pendingReleaseAll = true
                    evictAllIdleBucketsLocked(state: &state)
                    if state.kvPinCount == 0 {
                        if let existing = state.kvState {
                            kvToRelease = existing
                            state.kvState = nil
                        }
                        state.pendingKVRelease = false
                    } else {
                        state.pendingKVRelease = true
                    }
                    shouldShrinkScratch = true
                    shouldThrowUnloaded = true
                }
            }
            return (shouldThrowUnloaded, kvToRelease, shouldShrinkScratch)
        }

        if outcome.shouldShrinkScratch {
            scratchPool?.shrink()
        }
        try? outcome.kvToRelease?.release()

        if outcome.shouldThrowUnloaded {
            cancellationToken?.cancel()
            throw GSVError.modelUnloadedOnMemoryPressure
        }
    }

    /// Check whether a specific bucket function is currently resident in the LRU cache.
    ///
    /// - Parameters:
    ///   - stageID: Pipeline stage identifier.
    ///   - functionName: Resolved physical function name.
    /// - Returns: `true` if cached, `false` otherwise.
    public func isResident(stageID: String, functionName: String) -> Bool {
        let key = BucketCacheKey(stageID: stageID, functionName: functionName)
        return lock.withLock { $0.entries[key] != nil }
    }

    /// Return current residency, hit/miss, eviction, and KV state telemetry counters.
    ///
    /// - Returns: Snapshot ``MemoryBudgetMetrics``.
    public func metricsSnapshot() -> MemoryBudgetMetrics {
        lock.withLock { state in
            let pinnedCount = state.entries.values.reduce(0) { $0 + ($1.pinCount > 0 ? 1 : 0) }
            return MemoryBudgetMetrics(
                residentBucketCount: state.entries.count,
                pinnedBucketCount: pinnedCount,
                hitCount: state.hitCount,
                missCount: state.missCount,
                evictionCount: state.evictionCount,
                pressureDrainCount: state.pressureDrainCount,
                prewarmSkippedCount: state.prewarmSkippedCount,
                hasResidentKVState: state.kvState != nil
            )
        }
    }

    /// Return the number of currently resident bucket functions for a single stage or across all stages.
    ///
    /// - Parameters:
    ///   - stageID: Optional stage filter; `nil` counts all stages.
    /// - Returns: Number of resident cached functions.
    public func residentBucketCount(forStage stageID: String? = nil) -> Int {
        lock.withLock { state in
            guard let stageID else { return state.entries.count }
            return state.entries.keys.reduce(0) { $0 + ($1.stageID == stageID ? 1 : 0) }
        }
    }

    // MARK: - Private Cache Helpers

    private func acquireAndPin(
        key: BucketCacheKey,
        artifact: VoiceBundleManifest.ArtifactSpec,
        bundleURL: URL,
        computeUnits: ComputeUnitPreference,
        backend: Backend
    ) throws -> Backend.Function {
        if let cached = lock.withLock({ (state: inout State) -> Backend.Function? in
            guard var entry = state.entries[key] else {
                state.missCount += 1
                return nil
            }
            state.hitCount += 1
            state.accessTick &+= 1
            entry.lastUsedTick = state.accessTick
            entry.pinCount += 1
            state.entries[key] = entry
            return entry.function
        }) {
            return cached
        }

        let loaded = try backend.loadFunction(
            artifact: artifact,
            bundleURL: bundleURL,
            functionName: key.functionName,
            computeUnits: computeUnits
        )

        return lock.withLock { state in
            if var existing = state.entries[key] {
                state.accessTick &+= 1
                existing.lastUsedTick = state.accessTick
                existing.pinCount += 1
                state.entries[key] = existing
                return existing.function
            }
            state.accessTick &+= 1
            state.entries[key] = CacheEntry(
                key: key,
                function: loaded,
                lastUsedTick: state.accessTick,
                pinCount: 1
            )
            evictOverflowIdleBucketsLocked(stageID: key.stageID, state: &state)
            return loaded
        }
    }

    private func unpin(key: BucketCacheKey) {
        lock.withLock { state in
            guard var entry = state.entries[key] else { return }
            entry.pinCount = max(0, entry.pinCount - 1)
            state.entries[key] = entry
            if entry.pinCount == 0 && state.pendingReleaseAll {
                state.entries.removeValue(forKey: key)
                state.evictionCount += 1
            } else {
                evictOverflowIdleBucketsLocked(stageID: key.stageID, state: &state)
            }
        }
    }

    private func unpinKVState() {
        let toRelease: Backend.State? = lock.withLock { state in
            state.kvPinCount = max(0, state.kvPinCount - 1)
            if state.kvPinCount == 0 && state.pendingKVRelease {
                let s = state.kvState
                state.kvState = nil
                state.pendingKVRelease = false
                return s
            }
            return nil
        }
        try? toRelease?.release()
    }

    private func evictOverflowIdleBucketsLocked(stageID: String, state: inout State) {
        let limit = max(1, policy.maxResidentBuckets)
        let stageEntries = state.entries.values.filter { $0.key.stageID == stageID }
        guard stageEntries.count > limit else { return }

        // Sort idle entries by oldest `lastUsedTick` first; never evict pinned entries (`pinCount > 0`).
        let idleSorted = stageEntries
            .filter { $0.pinCount == 0 }
            .sorted { $0.lastUsedTick < $1.lastUsedTick }

        var currentCount = stageEntries.count
        for candidate in idleSorted {
            if currentCount <= limit { break }
            if state.entries.removeValue(forKey: candidate.key) != nil {
                state.evictionCount += 1
                currentCount -= 1
            }
        }
    }

    private func evictAllIdleBucketsLocked(state: inout State) {
        let idleKeys = state.entries.values.compactMap { $0.pinCount == 0 ? $0.key : nil }
        for key in idleKeys {
            if state.entries.removeValue(forKey: key) != nil {
                state.evictionCount += 1
            }
        }
    }

    private func recordPrewarmSkipped() {
        lock.withLock { $0.prewarmSkippedCount += 1 }
    }
}

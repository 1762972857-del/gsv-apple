import Dispatch
import Foundation
import os

public struct BucketCacheKey: Hashable, Sendable {
    public let stageID: String
    public let functionName: String

    public init(stageID: String, functionName: String) {
        self.stageID = stageID
        self.functionName = functionName
    }
}

public enum StageResidency: Sendable, Equatable {
    case bucketed
    case pinnedBase
}

public enum CacheEvictionLevel: Sendable, Equatable {
    case softBuckets(releaseKVState: Bool = true)
    case fullUnload
}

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

public final class MemoryBudgetManager<Backend: InferenceBackend>: @unchecked Sendable {
    internal struct PressureDrainOutcome: Sendable {
        let drained: Bool
        let triggeredFullUnload: Bool
        let shouldThrowUnloaded: Bool
    }

    // Per-key single-flight load using a transient serial queue so XNU Turnstile boosts a
    // .utility prewarm thread to .userInitiated when an active utterance joins via `queue.sync {}`,
    // while supporting any number of concurrent waiters safely (unlike single-waiter DispatchWorkItem.wait).
    private final class InFlightLoad: @unchecked Sendable {
        let queue: DispatchQueue
        private let resultLock: OSAllocatedUnfairLock<Result<Backend.Function, Error>?>
        // Accessed exclusively while holding MemoryBudgetManager.lock.
        var wasInstalled: Bool = false

        init(qos: DispatchQoS, load: @escaping @Sendable () -> Result<Backend.Function, Error>) {
            let q = DispatchQueue(label: "com.gsvkit.memory.load", qos: qos)
            let lock = OSAllocatedUnfairLock<Result<Backend.Function, Error>?>(initialState: nil)
            self.queue = q
            self.resultLock = lock
            // Enqueue before publishing InFlightLoad so every subsequent `queue.sync {}` waiter
            // is strictly ordered behind the load block.
            q.async {
                let outcome = load()
                lock.withLock { $0 = outcome }
            }
        }

        func waitForResult() -> Result<Backend.Function, Error>? {
            queue.sync {}
            return resultLock.withLock { $0 }
        }
    }

    private struct CacheEntry {
        let key: BucketCacheKey
        let function: Backend.Function
        var lastUsedTick: UInt64
        var pinCount: Int
        var residency: StageResidency
    }

    private enum PrewarmPlan {
        case alreadyResident
        case aborted
        case waitExisting(InFlightLoad)
        case startNew(InFlightLoad)
    }

    private enum AcquirePlan {
        case hit(Backend.Function)
        case waitExisting(InFlightLoad)
        case startNew(InFlightLoad)
    }

    private struct State {
        var entries: [BucketCacheKey: CacheEntry] = [:]
        var inFlightLoads: [BucketCacheKey: InFlightLoad] = [:]
        var accessTick: UInt64 = 0
        var epoch: UInt64 = 0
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

    public init(
        policy: VoiceBundleManifest.MemoryPolicySpec,
        monitor: MemoryPressureMonitor = MemoryPressureMonitor()
    ) {
        self.policy = policy
        self.monitor = monitor
        self.lock = OSAllocatedUnfairLock(initialState: State())
    }

    public var currentEpoch: UInt64 {
        lock.withLock { $0.epoch }
    }

    @inlinable
    public static func withAutoreleasePool<Result>(_ body: () throws -> Result) rethrows -> Result {
        try autoreleasepool {
            try body()
        }
    }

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

    public func handleMemoryWarning() {
        monitor.handleMemoryWarning()
    }

    public func handleCriticalMemoryWarning() {
        monitor.handleCriticalMemoryWarning()
    }

    public func handleDidEnterBackground() {
        monitor.handleDidEnterBackground()
    }

    public func beginUtterance() {
        lock.withLock { state in
            state.epoch &+= 1
            state.prewarmCancelled = false
            state.pendingReleaseAll = false
        }
    }

    public func withPinnedBucket<Result>(
        stageID: String,
        artifact: VoiceBundleManifest.ArtifactSpec,
        bundleURL: URL,
        functionName: String,
        computeUnits: ComputeUnitPreference,
        backend: Backend,
        residency: StageResidency = .bucketed,
        _ body: (Backend.Function) throws -> Result
    ) throws -> Result {
        let key = BucketCacheKey(stageID: stageID, functionName: functionName)
        let function = try acquireAndPin(
            key: key,
            artifact: artifact,
            bundleURL: bundleURL,
            computeUnits: computeUnits,
            residency: residency,
            backend: backend
        )
        defer {
            unpin(key: key)
        }
        return try body(function)
    }

    @discardableResult
    public func prewarmBucketIfPermitted(
        stageID: String,
        artifact: VoiceBundleManifest.ArtifactSpec,
        bundleURL: URL,
        functionName: String,
        computeUnits: ComputeUnitPreference,
        backend: Backend,
        estimatedBytes: Int = 0,
        residency: StageResidency = .bucketed,
        expectedEpoch: UInt64? = nil,
        shouldAbort: (@Sendable () -> Bool)? = nil
    ) throws -> Bool {
        let startEpoch = expectedEpoch ?? currentEpoch
        if shouldAbort?() == true {
            return false
        }
        if expectedEpoch != nil && currentEpoch != startEpoch {
            return false
        }

        let key = BucketCacheKey(stageID: stageID, functionName: functionName)
        let alreadyResident: Bool = lock.withLock { state in
            guard var existing = state.entries[key] else { return false }
            if residency == .pinnedBase && existing.residency != .pinnedBase {
                existing.residency = .pinnedBase
                state.entries[key] = existing
            }
            return true
        }
        if alreadyResident {
            return true
        }
        guard canPrewarmNextBucket(requiredBytes: estimatedBytes) else {
            return false
        }
        if shouldAbort?() == true {
            return false
        }

        let plan: PrewarmPlan = lock.withLock { state in
            if state.epoch != startEpoch || state.prewarmCancelled || state.pendingReleaseAll {
                return .aborted
            }
            if var existing = state.entries[key] {
                if residency == .pinnedBase && existing.residency != .pinnedBase {
                    existing.residency = .pinnedBase
                    state.entries[key] = existing
                }
                return .alreadyResident
            }
            if let existingLoad = state.inFlightLoads[key] {
                return .waitExisting(existingLoad)
            }
            let newLoad = InFlightLoad(qos: .utility) {
                Result {
                    try backend.loadFunction(
                        artifact: artifact,
                        bundleURL: bundleURL,
                        functionName: functionName,
                        computeUnits: computeUnits
                    )
                }
            }
            state.inFlightLoads[key] = newLoad
            return .startNew(newLoad)
        }

        let inFlight: InFlightLoad
        switch plan {
        case .alreadyResident:
            return true
        case .aborted:
            return false
        case .startNew(let load), .waitExisting(let load):
            inFlight = load
        }

        guard let loadResult = inFlight.waitForResult() else {
            let removed: InFlightLoad? = lock.withLock { state in
                if let current = state.inFlightLoads[key], current === inFlight {
                    return state.inFlightLoads.removeValue(forKey: key)
                }
                return nil
            }
            _ = removed
            throw GSVError.backendFailure("Prewarm load finished without result for \(stageID)/\(functionName)")
        }

        let loaded: Backend.Function
        switch loadResult {
        case .success(let fn):
            loaded = fn
        case .failure(let error):
            let removed: InFlightLoad? = lock.withLock { state in
                if let current = state.inFlightLoads[key], current === inFlight {
                    return state.inFlightLoads.removeValue(forKey: key)
                }
                return nil
            }
            _ = removed
            throw error
        }

        // Evaluate caller abort callback outside the lock to prevent lock-order inversions.
        let abortedNow = shouldAbort?() ?? false
        let commitOutcome: (resident: Bool, evicted: [Backend.Function], removedInFlight: InFlightLoad?) = lock.withLock { state in
            let removedInFlight: InFlightLoad?
            if let current = state.inFlightLoads[key], current === inFlight {
                removedInFlight = state.inFlightLoads.removeValue(forKey: key)
            } else {
                removedInFlight = nil
            }

            if abortedNow || state.epoch != startEpoch || state.prewarmCancelled || state.pendingReleaseAll {
                return (false, [], removedInFlight)
            }

            if var existing = state.entries[key] {
                if residency == .pinnedBase && existing.residency != .pinnedBase {
                    existing.residency = .pinnedBase
                    state.entries[key] = existing
                }
                return (true, [], removedInFlight)
            }

            // If another waiter already installed this InFlightLoad and it was subsequently
            // evicted within the same epoch, do not resurrect it or displace newer buckets.
            if inFlight.wasInstalled {
                return (false, [], removedInFlight)
            }

            var evicted: [Backend.Function] = []
            state.accessTick &+= 1
            state.entries[key] = CacheEntry(
                key: key,
                function: loaded,
                lastUsedTick: state.accessTick,
                pinCount: 0,
                residency: residency
            )
            inFlight.wasInstalled = true
            evictOverflowIdleBucketsLocked(stageID: stageID, state: &state, evicted: &evicted)
            return (state.entries[key] != nil, evicted, removedInFlight)
        }

        // Destroy any evicted/discarded functions and completed InFlightLoad strictly outside lock.
        _ = commitOutcome.evicted
        _ = commitOutcome.removedInFlight
        _ = loaded
        return commitOutcome.resident
    }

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
            let replaced: Backend.State? = lock.withLock { state in
                let old = state.kvState
                state.kvState = created
                state.kvPinCount += 1
                state.pendingKVRelease = false
                return old
            }
            _ = replaced
            kvState = created
        }

        defer {
            unpinKVState()
        }
        return try body(kvState)
    }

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

    public func evictIdleCaches(
        level: CacheEvictionLevel,
        scratchPool: ScratchBufferPool? = nil
    ) {
        let outcome: (evictedFunctions: [Backend.Function], kvToRelease: Backend.State?) = lock.withLock { state in
            state.epoch &+= 1
            state.prewarmCancelled = true

            var evictedFunctions: [Backend.Function] = []
            var kvToRelease: Backend.State?

            switch level {
            case .softBuckets(let releaseKVState):
                evictAllIdleBucketsLocked(state: &state, includePinnedBase: false, evicted: &evictedFunctions)
                if releaseKVState {
                    if state.kvPinCount == 0 {
                        if let existing = state.kvState {
                            kvToRelease = existing
                            state.kvState = nil
                        }
                        state.pendingKVRelease = false
                    } else {
                        state.pendingKVRelease = true
                    }
                }
            case .fullUnload:
                evictAllIdleBucketsLocked(state: &state, includePinnedBase: true, evicted: &evictedFunctions)
                if state.kvPinCount == 0 {
                    if let existing = state.kvState {
                        kvToRelease = existing
                        state.kvState = nil
                    }
                    state.pendingKVRelease = false
                } else {
                    state.pendingKVRelease = true
                }
            }

            return (evictedFunctions, kvToRelease)
        }

        // Release backend functions and KV state strictly outside lock.
        _ = outcome.evictedFunctions
        scratchPool?.shrink()
        try? outcome.kvToRelease?.release()
    }

    @inlinable
    public func checkPressureAndDrainIfNeeded(
        scratchPool: ScratchBufferPool? = nil,
        cancellationToken: GSVCancellationToken? = nil
    ) throws {
        guard monitor.hasPendingPressure else { return }
        try drainPendingPressure(scratchPool: scratchPool, cancellationToken: cancellationToken)
    }

    public func drainPendingPressure(
        scratchPool: ScratchBufferPool? = nil,
        cancellationToken: GSVCancellationToken? = nil
    ) throws {
        _ = try drainPendingPressureInternal(
            scratchPool: scratchPool,
            cancellationToken: cancellationToken,
            throwOnReleaseAll: true
        )
    }

    internal func drainPendingPressureInternal(
        scratchPool: ScratchBufferPool? = nil,
        cancellationToken: GSVCancellationToken? = nil,
        throwOnReleaseAll: Bool
    ) throws -> PressureDrainOutcome {
        let events = monitor.consumePendingEvents()
        guard events.highestLevel != .none else {
            return PressureDrainOutcome(drained: false, triggeredFullUnload: false, shouldThrowUnloaded: false)
        }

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

        var seenActions: Set<PressureAction> = []
        var uniqueActions: [PressureAction] = []
        uniqueActions.reserveCapacity(actions.count)
        for action in actions where seenActions.insert(action).inserted {
            uniqueActions.append(action)
        }
        let orderedActions = uniqueActions
        let includePinnedBase = events.hasCritical || events.hasBackground

        let outcome = lock.withLock { (state: inout State) -> (
            shouldThrowUnloaded: Bool,
            triggeredFullUnload: Bool,
            kvToRelease: Backend.State?,
            shouldShrinkScratch: Bool,
            evictedFunctions: [Backend.Function]
        ) in
            state.pressureDrainCount += 1
            state.epoch &+= 1
            var shouldThrowUnloaded = false
            var triggeredFullUnload = includePinnedBase
            var kvToRelease: Backend.State?
            var shouldShrinkScratch = false
            var evictedFunctions: [Backend.Function] = []

            for action in orderedActions {
                switch action {
                case .cancelPrewarm:
                    state.prewarmCancelled = true
                case .evictIdleBuckets:
                    evictAllIdleBucketsLocked(
                        state: &state,
                        includePinnedBase: includePinnedBase,
                        evicted: &evictedFunctions
                    )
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
                    triggeredFullUnload = true
                    evictAllIdleBucketsLocked(
                        state: &state,
                        includePinnedBase: true,
                        evicted: &evictedFunctions
                    )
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
            return (shouldThrowUnloaded, triggeredFullUnload, kvToRelease, shouldShrinkScratch, evictedFunctions)
        }

        // Destroy all evicted backend functions and release KV state strictly outside lock.
        _ = outcome.evictedFunctions
        if outcome.shouldShrinkScratch {
            scratchPool?.shrink()
        }
        try? outcome.kvToRelease?.release()

        if outcome.shouldThrowUnloaded {
            cancellationToken?.cancel()
            if throwOnReleaseAll {
                throw GSVError.modelUnloadedOnMemoryPressure
            }
        }
        return PressureDrainOutcome(
            drained: true,
            triggeredFullUnload: outcome.triggeredFullUnload,
            shouldThrowUnloaded: outcome.shouldThrowUnloaded
        )
    }

    public func isResident(stageID: String, functionName: String) -> Bool {
        let key = BucketCacheKey(stageID: stageID, functionName: functionName)
        return lock.withLock { $0.entries[key] != nil }
    }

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
        residency: StageResidency,
        backend: Backend
    ) throws -> Backend.Function {
        let plan: AcquirePlan = lock.withLock { state in
            if var entry = state.entries[key] {
                state.hitCount += 1
                state.accessTick &+= 1
                entry.lastUsedTick = state.accessTick
                entry.pinCount += 1
                if residency == .pinnedBase {
                    entry.residency = .pinnedBase
                }
                state.entries[key] = entry
                return .hit(entry.function)
            }

            state.missCount += 1
            if let existingLoad = state.inFlightLoads[key] {
                return .waitExisting(existingLoad)
            }

            let newLoad = InFlightLoad(qos: .userInitiated) {
                Result {
                    try backend.loadFunction(
                        artifact: artifact,
                        bundleURL: bundleURL,
                        functionName: key.functionName,
                        computeUnits: computeUnits
                    )
                }
            }
            state.inFlightLoads[key] = newLoad
            return .startNew(newLoad)
        }

        let inFlight: InFlightLoad
        switch plan {
        case .hit(let cached):
            return cached
        case .startNew(let load), .waitExisting(let load):
            inFlight = load
        }

        guard let loadResult = inFlight.waitForResult() else {
            let removed: InFlightLoad? = lock.withLock { state in
                if let current = state.inFlightLoads[key], current === inFlight {
                    return state.inFlightLoads.removeValue(forKey: key)
                }
                return nil
            }
            _ = removed
            throw GSVError.backendFailure("In-flight load finished without result for \(key.stageID)/\(key.functionName)")
        }

        let loaded: Backend.Function
        switch loadResult {
        case .success(let fn):
            loaded = fn
        case .failure(let error):
            let removed: InFlightLoad? = lock.withLock { state in
                if let current = state.inFlightLoads[key], current === inFlight {
                    return state.inFlightLoads.removeValue(forKey: key)
                }
                return nil
            }
            _ = removed
            throw error
        }

        let installOutcome: (function: Backend.Function, evicted: [Backend.Function], removedInFlight: InFlightLoad?) = lock.withLock { state in
            let removedInFlight: InFlightLoad?
            if let current = state.inFlightLoads[key], current === inFlight {
                removedInFlight = state.inFlightLoads.removeValue(forKey: key)
            } else {
                removedInFlight = nil
            }

            var evicted: [Backend.Function] = []
            if var existing = state.entries[key] {
                state.accessTick &+= 1
                existing.lastUsedTick = state.accessTick
                existing.pinCount += 1
                if residency == .pinnedBase {
                    existing.residency = .pinnedBase
                }
                state.entries[key] = existing
                return (existing.function, evicted, removedInFlight)
            }

            state.accessTick &+= 1
            state.entries[key] = CacheEntry(
                key: key,
                function: loaded,
                lastUsedTick: state.accessTick,
                pinCount: 1,
                residency: residency
            )
            inFlight.wasInstalled = true
            evictOverflowIdleBucketsLocked(stageID: key.stageID, state: &state, evicted: &evicted)
            return (loaded, evicted, removedInFlight)
        }

        _ = installOutcome.evicted
        _ = installOutcome.removedInFlight
        return installOutcome.function
    }

    private func unpin(key: BucketCacheKey) {
        let evicted: [Backend.Function] = lock.withLock { state in
            guard var entry = state.entries[key] else { return [] }
            entry.pinCount = max(0, entry.pinCount - 1)
            state.entries[key] = entry
            var removed: [Backend.Function] = []
            if entry.pinCount == 0 && state.pendingReleaseAll {
                if let gone = state.entries.removeValue(forKey: key) {
                    state.evictionCount += 1
                    removed.append(gone.function)
                }
            } else {
                evictOverflowIdleBucketsLocked(stageID: key.stageID, state: &state, evicted: &removed)
            }
            return removed
        }
        _ = evicted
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

    private func evictOverflowIdleBucketsLocked(
        stageID: String,
        state: inout State,
        evicted: inout [Backend.Function]
    ) {
        let limit = max(1, policy.maxResidentBuckets)
        var bucketedCount = 0
        var idleCandidates: [(key: BucketCacheKey, lastUsedTick: UInt64)] = []
        for entry in state.entries.values where entry.key.stageID == stageID && entry.residency == .bucketed {
            bucketedCount += 1
            if entry.pinCount == 0 {
                idleCandidates.append((entry.key, entry.lastUsedTick))
            }
        }
        guard bucketedCount > limit, !idleCandidates.isEmpty else { return }

        // Evict oldest idle bucketed entries first; never evict pinned or pinnedBase entries.
        idleCandidates.sort { $0.lastUsedTick < $1.lastUsedTick }
        for candidate in idleCandidates {
            if bucketedCount <= limit { break }
            if let removed = state.entries.removeValue(forKey: candidate.key) {
                evicted.append(removed.function)
                state.evictionCount += 1
                bucketedCount -= 1
            }
        }
    }

    private func evictAllIdleBucketsLocked(
        state: inout State,
        includePinnedBase: Bool,
        evicted: inout [Backend.Function]
    ) {
        let idleKeys = state.entries.values.compactMap { entry -> BucketCacheKey? in
            guard entry.pinCount == 0 else { return nil }
            if !includePinnedBase && entry.residency == .pinnedBase {
                return nil
            }
            return entry.key
        }
        for key in idleKeys {
            if let removed = state.entries.removeValue(forKey: key) {
                evicted.append(removed.function)
                state.evictionCount += 1
            }
        }
    }

    private func recordPrewarmSkipped() {
        lock.withLock { $0.prewarmSkippedCount += 1 }
    }
}

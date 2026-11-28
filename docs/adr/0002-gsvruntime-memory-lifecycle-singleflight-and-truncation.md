# ADR-0002: GSVRuntime Memory Lifecycle, Two-Tier Eviction, Single-Flight Loading, and Truncation Observability

- Status: Accepted (2026-11-28)
- Scope: Immutable Swift base (`GSVRuntime`), per `AGENTS.md` §2.5

## Context

Source-level lifecycle, capacity, and concurrency audits of `GSVKit` uncovered runtime memory, concurrency, and observability gaps in `GSVRuntime` that downstream plugins or host apps cannot safely work around:

1. **Jetsam footprint alignment and idle reclamation**: `MemoryPressureMonitor.currentResidentMemoryBytes()` reported `MACH_TASK_BASIC_INFO.resident_size` (which overcounts clean read-only `mmap` pages) instead of iOS Jetsam's `TASK_VM_INFO.phys_footprint`. In addition, because pressure flags were only polled at safe points during active synthesis, memory warnings or app-background transitions arriving while idle reclaimed zero cached buckets or KV state.
2. **Lock-held model destruction and single-tier eviction**: Dropping evicted `Backend.Function` / `Backend.State` instances inside `OSAllocatedUnfairLock` risks blocking lock waiters on backend teardown IPC. Meanwhile, single-tier eviction could not keep low-cost base stages warm across soft memory warnings while releasing transient bucketed models and large dirty KV state.
3. **Prewarm writeback pollution and concurrent duplicate loads**: Background prewarm tasks could finish after a new utterance started or after cache eviction and write stale buckets back into the resident cache. Concurrent prewarm and inference loads for the same `BucketCacheKey` could load the same artifact twice, while naive semaphore/condition waits risk `.utility` -> `.userInitiated` priority inversion or blocking disjoint buckets on misprediction.
4. **Bundle switching, synthesis start observability, and truncation visibility**: Host apps switching voice bundles need deterministic teardown of background prewarm work, cached prompts, and backend temp caches before unlinking memory-mapped files. Callers also need to distinguish queued wait time from active compute start (`onSynthesisStarted`) and detect when generation exhausts `maxSteps` without emitting EOS instead of silently returning truncated audio.

## Decision

Extend `GSVRuntime` additively with family- and backend-agnostic contracts while keeping all existing APIs and default behaviors source-compatible:

1. **`MemoryPressureMonitor`**:
   - Switch `currentResidentMemoryBytes()` to `TASK_VM_INFO` (`task_vm_info_data_t.phys_footprint`) while keeping the signature unchanged.
   - Add deregisterable rising-edge hooks `addRisingEdgeHandler(_ handler: @escaping @Sendable () -> Void) -> UUID` and `removeRisingEdgeHandler(_ id: UUID)` backed by a leaf `OSAllocatedUnfairLock`.
   - In `recordPendingFlag(_:)`, invoke snapshot handlers strictly outside the lock and only on `0 -> non-zero` transitions of `pendingFlags` (preserving zero hot-path overhead on `hasPendingPressure`).

2. **`MemoryBudgetManager`**:
   - Add `StageResidency` (`.bucketed`, `.pinnedBase`) and `CacheEvictionLevel` (`.softBuckets(releaseKVState: Bool = true)`, `.fullUnload`).
   - Extend `withPinnedBucket(..., residency: StageResidency = .bucketed, _ body: ...)` and `prewarmBucketIfPermitted(..., estimatedBytes: Int = 0, residency: StageResidency = .bucketed, expectedEpoch: UInt64? = nil, shouldAbort: (@Sendable () -> Bool)? = nil)` with backward-compatible defaults.
   - Maintain a monotonic `epoch: UInt64` exposed via `currentEpoch` and incremented in `beginUtterance()`, `drainPendingPressure(...)`, and `evictIdleCaches(level:scratchPool:)`. Prewarm writes check `state.epoch == startEpoch`, cancellation/release flags, and `shouldAbort?()`; stale or aborted results are dropped outside the lock without populating `entries`.
   - Enforce out-of-lock destruction across every cache and KV eviction path: collect removed `Backend.Function` and `Backend.State?` values inside `OSAllocatedUnfairLock` and destroy them strictly after releasing the lock.
   - Deduplicate concurrent loads per `BucketCacheKey` using a transient serial `DispatchQueue` + `queue.sync {}` barrier (never `DispatchSemaphore`, `NSCondition`, or single-waiter `DispatchWorkItem.wait()`), allowing XNU Turnstile priority inheritance when `.userInitiated` inference joins a `.utility` prewarm load with unlimited concurrent waiters while keeping disjoint keys completely non-blocking.
   - Add `evictIdleCaches(level: CacheEvictionLevel, scratchPool: ScratchBufferPool? = nil)` and align `drainPendingPressure` to two-tier reclamation: warning pressure evicts idle `.bucketed` entries while retaining `.pinnedBase`; critical, background, or `.fullUnload` evicts all idle entries (including `.pinnedBase`) and releases unpinned KV state.

3. **`VoicePromptStore`, `InferenceBackend`, and `ModelFamilyPipeline`**:
   - Add `VoicePromptStore.clearCache()`, clearing cached mapped prompt entries under `cacheLock` and releasing them outside the lock.
   - Add `InferenceBackend.purgeExpiredCaches()` with a default empty implementation in `extension InferenceBackend`.
   - Add `ModelFamilyPipeline.drainBackgroundWork()` with a default empty implementation in `extension ModelFamilyPipeline`.

4. **`SerialSynthesisWorker` and Truncation Observability**:
   - Register a `[weak self]` rising-edge handler on `pipeline.memoryManager.monitor` in `init` (removed in `deinit`) that dispatches onto `inferenceQueue` to drain pending pressure while idle; when critical or background pressure triggers a full unload, also call `pipeline.voiceStore.clearCache()` and `pipeline.backend.purgeExpiredCaches()`.
   - Add `evictIdleCaches(level: CacheEvictionLevel) async` and `shutdownAndDrain() async`. Once `shutdownAndDrain()` begins, mark the worker shut down so subsequent `enqueueSynthesis` calls fail immediately with `GSVError.cancelled` without firing `onSynthesisStarted`, then drain `pipeline.drainBackgroundWork()`, execute `.fullUnload`, clear `voiceStore`, and call `backend.purgeExpiredCaches()`.
   - Add optional `onSynthesisStarted: (@Sendable () -> Void)? = nil` to `enqueueSynthesis(...)` (before `onChunkReady`) and `synthesize(...)` (placed after `onChunkReady` to preserve Swift SE-0286 trailing-closure matching for existing callers), invoked on `inferenceQueue` only after `cancellationToken.throwIfCancelled()` succeeds and `memoryManager.beginUtterance()` runs.
   - Add `truncatedSegmentCount: Int` to `SynthesisContext` and `SynthesisResult` (default `0` in `init`) plus `hitMaxStepsWithoutEOS: Bool { truncatedSegmentCount > 0 }`, propagated by `SerialSynthesisWorker`.

## Schema Version Decision

- **None (0 schema bump)**: All additions are strictly backward-compatible Swift `GSVRuntime` contract extensions. No changes are made to `schemas/voicebundle-1.schema.json` or `schemas/export-policy-1.schema.json`.

## Invariants Preserved

- Zero `CoreML`, `CoreAI`, or `AVFoundation` imports anywhere in `GSVRuntime`.
- 100% family-, backend-, and host-agnostic (no VITS, CFM, character, or host app types or routing).
- Static dispatch over `Backend: InferenceBackend` and zero-allocation per-token decode hot paths remain intact.

## Consequences

- Idle workers reclaim memory promptly on iOS memory warnings and background transitions, and report Jetsam-aligned `phys_footprint`.
- Eviction never drops backend handles inside `OSAllocatedUnfairLock`, eliminating lock-held IPC stalls.
- Prewarm loads cannot pollute caches across utterances or evictions, and concurrent same-key loads coalesce without priority inversion or cross-key blocking.
- Callers can perform safe bundle switches via `shutdownAndDrain()`, distinguish queue wait from active compute via `onSynthesisStarted`, and detect non-EOS truncation via `truncatedSegmentCount` / `hitMaxStepsWithoutEOS`.

## Verification

- Deterministic `GSVKitTests` covering:
  - `phys_footprint` reporting, rising-edge callback firing once per `0 -> non-zero` transition, and idle worker reclamation on warning/background events
  - Two-tier eviction (`.softBuckets` preserving `.pinnedBase` vs `.fullUnload` clearing all stages, `VoicePromptStore`, and backend caches)
  - Out-of-lock destruction proven by re-entering `MemoryBudgetManager` inside a mock function's `deinit` without deadlock
  - Monotonic `epoch` prewarm anti-pollution across utterance boundaries and cache eviction
  - Per-key Single-Flight deduplication, cross-key non-blocking behavior, and error cleanup/retry
  - `onSynthesisStarted` FIFO ordering and suppression on pre-cancelled / post-shutdown jobs
  - `shutdownAndDrain()` draining background work and rejecting subsequent jobs
  - `SynthesisResult.truncatedSegmentCount` and `hitMaxStepsWithoutEOS`
- Strict Swift 6 compilation (`-warnings-as-errors`) and iOS package/app builds (`generic/platform=iOS`).

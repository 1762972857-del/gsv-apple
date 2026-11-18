import Foundation
import os

/// Thread-safe cooperative cancellation token shared across inference safe points,
/// prewarm tasks, bounded streaming backpressure waits, and audio playback.
///
/// Native backend prediction calls cannot be aborted mid-kernel by `Task.cancel()`,
/// so `GSVRuntime` polls ``throwIfCancelled()`` at millisecond-scale safe points
/// (every GPT step, ODE step, vocoder window, and between stages) alongside
/// `MemoryPressureMonitor` checks.
public final class GSVCancellationToken: @unchecked Sendable {
    private struct State: Sendable {
        var cancelled: Bool = false
        var handlers: [UUID: @Sendable () -> Void] = [:]
    }

    // `OSAllocatedUnfairLock` (from `<os/lock.h>` Swift overlay, macOS 13+ / iOS 16+)
    // provides low-overhead mutual exclusion without Objective-C runtime dispatch.
    private let stateLock = OSAllocatedUnfairLock(initialState: State())

    /// Create a fresh, uncancelled cooperative cancellation token.
    public init() {}

    /// Whether ``cancel()`` has been invoked on this token.
    public var isCancelled: Bool {
        stateLock.withLock { $0.cancelled }
    }

    /// Mark the token as cancelled and invoke all registered wake-up observers outside the lock.
    public func cancel() {
        let callbacks: [@Sendable () -> Void] = stateLock.withLock { state in
            if state.cancelled {
                return []
            }
            state.cancelled = true
            let pending = Array(state.handlers.values)
            state.handlers.removeAll(keepingCapacity: false)
            return pending
        }

        // Invoke observers outside `stateLock` so waiters (e.g. `NSCondition`) never hit lock-order inversion.
        for callback in callbacks {
            callback()
        }
    }

    /// Throw ``GSVError.cancelled`` if cancellation has been requested.
    ///
    /// - Throws: ``GSVError.cancelled`` when ``isCancelled`` is `true`.
    @inlinable
    public func throwIfCancelled() throws {
        if isCancelled {
            throw GSVError.cancelled
        }
    }

    /// Register a wake-up closure executed once when ``cancel()`` fires (or immediately if already cancelled).
    ///
    /// - Parameters:
    ///   - handler: Sendable wake-up closure invoked outside the internal lock.
    /// - Returns: Opaque observer identifier to pass to ``removeCancellationHandler(_:)``.
    @discardableResult
    public func addCancellationHandler(_ handler: @escaping @Sendable () -> Void) -> UUID {
        let id = UUID()
        let runImmediately: Bool = stateLock.withLock { state in
            if state.cancelled {
                return true
            }
            state.handlers[id] = handler
            return false
        }
        if runImmediately {
            handler()
        }
        return id
    }

    /// Remove a previously registered cancellation observer.
    ///
    /// - Parameters:
    ///   - id: Observer identifier returned by ``addCancellationHandler(_:)``.
    public func removeCancellationHandler(_ id: UUID) {
        stateLock.withLock { state in
            _ = state.handlers.removeValue(forKey: id)
        }
    }
}

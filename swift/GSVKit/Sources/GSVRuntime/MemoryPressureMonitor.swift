import Darwin
import Dispatch
import Foundation
import os
import Synchronization

/// Discrete memory pressure severity levels tracked atomically by ``MemoryPressureMonitor``.
public enum MemoryPressureLevel: Int, Sendable, Comparable {
    case none = 0
    case warning = 1
    case background = 2
    case critical = 3

    /// Strict severity ordering (`none < warning < background < critical`).
    public static func < (lhs: MemoryPressureLevel, rhs: MemoryPressureLevel) -> Bool {
        lhs.rawValue < rhs.rawValue
    }
}

/// Lock-free atomic memory pressure monitor backed by `DispatchSource.makeMemoryPressureSource`
/// and `os_proc_available_memory()` headroom queries (with macOS fallback).
///
/// Design rule:
/// - Pressure callbacks run on a dedicated utility queue and **only** set lock-free atomic flag bits.
/// - Actual model eviction, KV release, and scratch shrinking execute deterministically at safe checkpoints
///   on the serial inference queue alongside ``GSVCancellationToken`` checks.
public final class MemoryPressureMonitor: @unchecked Sendable {
    private enum FlagBits {
        static let warning: UInt8 = 1 << 0
        static let background: UInt8 = 1 << 1
        static let critical: UInt8 = 1 << 2
    }

    @usableFromInline
    internal let pendingFlags = Atomic<UInt8>(0)
    private let risingEdgeHandlers = OSAllocatedUnfairLock<[UUID: @Sendable () -> Void]>(initialState: [:])
    private let monitorQueue: DispatchQueue
    private let pressureSource: any DispatchSourceMemoryPressure
    private let availableMemoryOverride: (@Sendable () -> UInt64)?

    /// Create and activate a system memory pressure monitor.
    ///
    /// `DispatchSource.makeMemoryPressureSource(eventMask:queue:)` registers a kernel dispatch source
    /// that wakes `queue` when Jetsam/macOS VM crosses `.warning` or `.critical` thresholds.
    ///
    /// - Parameters:
    ///   - enableSystemSource: Whether to resume the system `DispatchSourceMemoryPressure` (default `true`).
    ///   - availableMemoryOverride: Optional deterministic memory headroom provider (in bytes) for unit tests.
    public init(
        enableSystemSource: Bool = true,
        availableMemoryOverride: (@Sendable () -> UInt64)? = nil
    ) {
        self.monitorQueue = DispatchQueue(
            label: "com.gsvkit.memory.pressure",
            qos: .utility
        )
        self.availableMemoryOverride = availableMemoryOverride

        let source = DispatchSource.makeMemoryPressureSource(
            eventMask: [.warning, .critical],
            queue: monitorQueue
        )
        self.pressureSource = source

        source.setEventHandler { [weak self, weak source] in
            guard let self, let source else { return }
            let data = source.data
            if data.contains(.critical) {
                self.recordPendingFlag(FlagBits.critical)
            } else if data.contains(.warning) {
                self.recordPendingFlag(FlagBits.warning)
            }
        }
        if enableSystemSource {
            source.resume()
        } else {
            // DispatchSources must be resumed before deallocation to avoid a libdispatch trap.
            source.cancel()
            source.resume()
        }
    }

    deinit {
        pressureSource.cancel()
    }

    /// Record a host UIKit/AppKit memory warning without running reclamation directly on the caller thread.
    public func handleMemoryWarning() {
        recordPendingFlag(FlagBits.warning)
    }

    /// Record a critical memory warning for safe-point handling.
    public func handleCriticalMemoryWarning() {
        recordPendingFlag(FlagBits.critical)
    }

    /// Record that the host application entered the background (`UIApplication.didEnterBackgroundNotification`).
    public func handleDidEnterBackground() {
        recordPendingFlag(FlagBits.background)
    }

    /// Inject a simulated pressure event for deterministic unit testing.
    ///
    /// - Parameters:
    ///   - level: Simulated ``MemoryPressureLevel``.
    public func simulatePressure(_ level: MemoryPressureLevel) {
        switch level {
        case .none:
            _ = pendingFlags.exchange(0, ordering: .acquiringAndReleasing)
        case .warning:
            recordPendingFlag(FlagBits.warning)
        case .background:
            recordPendingFlag(FlagBits.background)
        case .critical:
            recordPendingFlag(FlagBits.critical)
        }
    }

    /// Lock-free peek at whether any memory pressure event is pending (hot-path safe).
    ///
    /// - Returns: `true` if any warning, background, or critical flag bit is currently set.
    @inlinable
    public var hasPendingPressure: Bool {
        pendingFlags.load(ordering: .acquiring) != 0
    }

    /// Atomically read and clear all pending pressure flags, returning the highest pending level
    /// as well as individual level flags.
    ///
    /// - Returns: Tuple `(highestLevel, hasWarning, hasBackground, hasCritical)`.
    public func consumePendingEvents() -> (
        highestLevel: MemoryPressureLevel,
        hasWarning: Bool,
        hasBackground: Bool,
        hasCritical: Bool
    ) {
        let raw = pendingFlags.exchange(0, ordering: .acquiringAndReleasing)
        guard raw != 0 else {
            return (.none, false, false, false)
        }
        let hasWarning = (raw & FlagBits.warning) != 0
        let hasBackground = (raw & FlagBits.background) != 0
        let hasCritical = (raw & FlagBits.critical) != 0

        let highest: MemoryPressureLevel
        if hasCritical {
            highest = .critical
        } else if hasBackground {
            highest = .background
        } else {
            highest = .warning
        }
        return (highest, hasWarning, hasBackground, hasCritical)
    }

    /// Query remaining process memory headroom in bytes.
    ///
    /// On iOS, calls Apple's `os_proc_available_memory()` (`<os/proc.h>`), which returns the exact
    /// remaining byte budget before the OS Jetsam daemon terminates the process.
    /// On macOS, falls back to Mach `host_statistics64` free + inactive page counts.
    ///
    /// - Returns: Estimated available memory headroom in bytes.
    public func availableMemoryBytes() -> UInt64 {
        if let override = availableMemoryOverride {
            return override()
        }
        #if os(iOS)
        return UInt64(os_proc_available_memory())
        #else
        return Self.macOSAvailableMemoryBytes()
        #endif
    }

    public func addRisingEdgeHandler(_ handler: @escaping @Sendable () -> Void) -> UUID {
        let id = UUID()
        risingEdgeHandlers.withLock { $0[id] = handler }
        return id
    }

    public func removeRisingEdgeHandler(_ id: UUID) {
        let removed: (@Sendable () -> Void)? = risingEdgeHandlers.withLock { $0.removeValue(forKey: id) }
        _ = removed
    }

    public static func currentResidentMemoryBytes() -> UInt64 {
        // Use TASK_VM_INFO phys_footprint to match iOS Jetsam accounting rather than resident_size.
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size
        )
        let status = withUnsafeMutablePointer(to: &info) { infoPtr in
            infoPtr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { rawPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), rawPtr, &count)
            }
        }
        guard status == KERN_SUCCESS else { return 0 }
        return UInt64(info.phys_footprint)
    }

    private func recordPendingFlag(_ bit: UInt8) {
        let previous = pendingFlags.bitwiseOr(bit, ordering: .acquiringAndReleasing).oldValue
        guard previous == 0 && bit != 0 else { return }
        let handlers = risingEdgeHandlers.withLock { Array($0.values) }
        for handler in handlers {
            handler()
        }
    }

    #if !os(iOS)
    private static func macOSAvailableMemoryBytes() -> UInt64 {
        var vmStats = vm_statistics64()
        var count = mach_msg_type_number_t(
            MemoryLayout<vm_statistics64>.stride / MemoryLayout<integer_t>.stride
        )
        let hostPort = mach_host_self()
        let result = withUnsafeMutablePointer(to: &vmStats) { statsPtr in
            statsPtr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { rawPtr in
                host_statistics64(hostPort, HOST_VM_INFO64, rawPtr, &count)
            }
        }
        if result == KERN_SUCCESS {
            var pageSize: vm_size_t = 0
            host_page_size(hostPort, &pageSize)
            let availablePages = UInt64(vmStats.free_count) + UInt64(vmStats.inactive_count)
            return availablePages * UInt64(pageSize)
        }
        let physical = ProcessInfo.processInfo.physicalMemory
        let resident = currentResidentMemoryBytes()
        return physical > resident ? (physical - resident) : 0
    }
    #endif
}

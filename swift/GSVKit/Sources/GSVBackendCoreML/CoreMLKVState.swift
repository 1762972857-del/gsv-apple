@preconcurrency import CoreML
import Foundation
import GSVRuntime
import os

public final class CoreMLKVState: StateHandle, @unchecked Sendable {
    public let capacity: Int
    public let stateNames: [String]

    private let lock: OSAllocatedUnfairLock<MLState?>

    public init(mlState: MLState, capacity: Int, stateNames: [String]) {
        self.capacity = capacity
        self.stateNames = stateNames
        self.lock = OSAllocatedUnfairLock(initialState: mlState)
    }

    public var isReleased: Bool {
        lock.withLock { $0 == nil }
    }

    internal func activeMLState() throws -> MLState {
        guard let state = lock.withLock({ $0 }) else {
            throw GSVError.backendFailure("Attempted to use a released CoreMLKVState")
        }
        return state
    }

    public func reset() throws {
        let state = try activeMLState()
        for name in stateNames {
            state.withMultiArray(for: name) { multiArray in
                multiArray.withUnsafeMutableBytes { rawBuf, _ in
                    if let base = rawBuf.baseAddress, rawBuf.count > 0 {
                        memset(base, 0, rawBuf.count)
                    }
                }
            }
        }
    }

    public func release() throws {
        lock.withLock { $0 = nil }
    }
}

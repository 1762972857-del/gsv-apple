import Foundation
import GSVRuntime
import os

/// Deterministic pure-Swift `TensorHandle` owned by ``MockBackend``.
public final class MockTensor: TensorHandle, @unchecked Sendable {
    public let shape: [Int]
    public let dtype: TensorDType
    public let byteCount: Int

    internal var floatStorage: [Float]
    internal var int32Storage: [Int32]

    /// Create a mock tensor storage backing the given `shape` and `dtype`.
    ///
    /// - Parameters:
    ///   - shape: Static tensor dimensions.
    ///   - dtype: Element data type (`.float32` or `.int32` / `.int64` / `.float16`).
    internal init(shape: [Int], dtype: TensorDType) {
        self.shape = shape
        self.dtype = dtype
        let count = max(0, shape.reduce(1, *))
        self.byteCount = count * dtype.byteSize
        switch dtype {
        case .int32, .int64:
            self.floatStorage = []
            self.int32Storage = [Int32](repeating: 0, count: count)
        case .float32, .float16:
            self.floatStorage = [Float](repeating: 0, count: count)
            self.int32Storage = []
        }
    }
}

/// Deterministic `StateHandle` simulating mutable stateful KV cache behavior.
public final class MockKVState: StateHandle, @unchecked Sendable {
    public let capacity: Int
    private let lock = OSAllocatedUnfairLock(initialState: StateData())
    private let onReset: @Sendable () -> Void
    private let onRelease: @Sendable () -> Void

    private struct StateData: Sendable {
        var stepCount: Int = 0
        var isReleased: Bool = false
    }

    /// Create a mock KV state handle.
    ///
    /// - Parameters:
    ///   - capacity: Maximum KV sequence length.
    ///   - onReset: Telemetry callback executed on `reset()`.
    ///   - onRelease: Telemetry callback executed on `release()`.
    internal init(
        capacity: Int,
        onReset: @escaping @Sendable () -> Void,
        onRelease: @escaping @Sendable () -> Void
    ) {
        self.capacity = capacity
        self.onReset = onReset
        self.onRelease = onRelease
    }

    /// Whether `release()` has been called.
    public var isReleased: Bool {
        lock.withLock { $0.isReleased }
    }

    /// Current simulated sequence step position inside the KV cache.
    public var currentStepCount: Int {
        lock.withLock { $0.stepCount }
    }

    internal func advance(by delta: Int) {
        lock.withLock { $0.stepCount += delta }
    }

    /// Reset KV sequence position to 0 without freeing the state object.
    public func reset() throws {
        lock.withLock {
            $0.stepCount = 0
        }
        onReset()
    }

    /// Mark state released and record telemetry.
    public func release() throws {
        let shouldNotify: Bool = lock.withLock {
            if $0.isReleased { return false }
            $0.isReleased = true
            return true
        }
        if shouldNotify {
            onRelease()
        }
    }
}

/// Deterministic compiled function handle tracking eviction/deallocation via ARC lifetime.
public final class MockCompiledFunction: CompiledFunction, @unchecked Sendable {
    public typealias Tensor = MockTensor
    public typealias State = MockKVState

    public let functionName: String
    public let estimatedMemoryBytes: Int

    private enum Role: Sendable {
        case prefill(vocabSize: Int)
        case step(vocabSize: Int, eosToken: Int, targetTokens: Int)
        case acoustic(channels: Int, framesPerCode: Int)
        case vocoder(hopSamples: Int, receptiveFieldFrames: Int)
    }

    private final class LifetimeToken: @unchecked Sendable {
        let onDeinit: @Sendable () -> Void
        init(onDeinit: @escaping @Sendable () -> Void) {
            self.onDeinit = onDeinit
        }
        deinit {
            onDeinit()
        }
    }

    private let role: Role
    private let lifetimeToken: LifetimeToken
    private let onInvoke: @Sendable (String) -> Void

    internal init(
        functionName: String,
        estimatedMemoryBytes: Int,
        vocabSize: Int,
        eosToken: Int,
        targetSemanticTokens: Int,
        latentChannels: Int,
        framesPerCode: Int,
        hopSamples: Int,
        receptiveFieldFrames: Int,
        onInvoke: @escaping @Sendable (String) -> Void,
        onDeinit: @escaping @Sendable () -> Void
    ) {
        self.functionName = functionName
        self.estimatedMemoryBytes = estimatedMemoryBytes
        self.onInvoke = onInvoke
        self.lifetimeToken = LifetimeToken(onDeinit: onDeinit)

        if functionName.hasPrefix("prefill_") {
            self.role = .prefill(vocabSize: vocabSize)
        } else if functionName == "step" {
            self.role = .step(vocabSize: vocabSize, eosToken: eosToken, targetTokens: targetSemanticTokens)
        } else if functionName.hasPrefix("prior_") || functionName.hasPrefix("flow_") || functionName.hasPrefix("encode_") {
            self.role = .acoustic(channels: latentChannels, framesPerCode: framesPerCode)
        } else {
            self.role = .vocoder(hopSamples: hopSamples, receptiveFieldFrames: receptiveFieldFrames)
        }
    }

    /// Execute deterministic mock inference, mutating `outputs` in place without allocating output arrays.
    ///
    /// - Parameters:
    ///   - inputs: Borrowed preallocated input tensors.
    ///   - state: Optional stateful KV cache (`prefill_*` / `step`).
    ///   - outputs: Preallocated output tensors mutated in place.
    /// - Throws: ``GSVError.invalidTensorShape`` if `outputs` does not match expected counts/shapes.
    public func invoke(inputs: borrowing [MockTensor], state: MockKVState?, outputs: inout [MockTensor]) throws {
        onInvoke(functionName)
        switch role {
        case .prefill(let vocabSize):
            guard let out = outputs.first, out.floatStorage.count >= vocabSize else {
                throw GSVError.invalidTensorShape("Mock prefill output buffer smaller than vocabSize \(vocabSize)")
            }
            let promptLen = inputs.first?.int32Storage.count ?? 4
            state?.advance(by: promptLen)
            Self.fillDeterministicLogits(into: &out.floatStorage, count: vocabSize, step: 0, eosToken: vocabSize - 1, triggerEOS: false)

        case .step(let vocabSize, let eosToken, let targetTokens):
            guard let out = outputs.first, out.floatStorage.count >= vocabSize else {
                throw GSVError.invalidTensorShape("Mock step output buffer smaller than vocabSize \(vocabSize)")
            }
            let currentStep = state?.currentStepCount ?? 0
            state?.advance(by: 1)
            let triggerEOS = currentStep >= targetTokens
            Self.fillDeterministicLogits(
                into: &out.floatStorage,
                count: vocabSize,
                step: currentStep,
                eosToken: eosToken,
                triggerEOS: triggerEOS
            )

        case .acoustic(let channels, _):
            guard let codeInput = inputs.first, let out = outputs.first else {
                throw GSVError.invalidTensorShape("Mock acoustic stage expects input and output tensors")
            }
            guard out.shape.count == 3, out.shape[1] == channels else {
                throw GSVError.invalidTensorShape("Expected [1, \(channels), T] acoustic output, got \(out.shape)")
            }
            let totalFrames = out.shape[2]
            let codeCount = max(1, codeInput.int32Storage.count)
            // Fill [1, C, T_frames] deterministically from semantic token IDs.
            for c in 0..<channels {
                for f in 0..<totalFrames {
                    let codeVal = Float(codeInput.int32Storage[f % codeCount] % 97) / 97.0
                    let val = 0.25 + 0.5 * sin(Float(f + 1) * 0.13 + Float(c) * 0.37 + codeVal)
                    out.floatStorage[c * totalFrames + f] = val
                }
            }

        case .vocoder(let hopSamples, let rf):
            guard let latent = inputs.first, let out = outputs.first else {
                throw GSVError.invalidTensorShape("Mock vocoder expects latent input and PCM output tensors")
            }
            guard latent.shape.count == 3 else {
                throw GSVError.invalidTensorShape("Expected [1, C, W] vocoder input, got \(latent.shape)")
            }
            let channels = latent.shape[1]
            let frameCount = latent.shape[2]
            let requiredSamples = frameCount * hopSamples
            guard out.floatStorage.count >= requiredSamples else {
                throw GSVError.invalidTensorShape("Vocoder output buffer \(out.floatStorage.count) < \(requiredSamples)")
            }

            // Shift-invariant finite-receptive-field FIR + continuous-phase sine synthesis:
            // Each output frame `f` depends strictly on input frames `[f - rf ... f + rf]`,
            // guaranteeing exact mathematical equivalence between windowed slices (with halo >= rf)
            // and whole-utterance synthesis.
            for f in 0..<frameCount {
                var weightedSum: Float = 0.0
                var weightTotal: Float = 0.0
                for d in (-rf)...rf {
                    let neighbor = f + d
                    let w = 1.0 / Float(1 + abs(d))
                    weightTotal += w
                    if neighbor >= 0 && neighbor < frameCount {
                        var channelMean: Float = 0.0
                        for c in 0..<channels {
                            channelMean += latent.floatStorage[c * frameCount + neighbor]
                        }
                        channelMean /= Float(max(1, channels))
                        weightedSum += w * channelMean
                    }
                }
                let envelope = max(-0.85, min(0.85, weightedSum / max(1.0, weightTotal)))
                let baseSample = f * hopSamples
                for s in 0..<hopSamples {
                    // 2 full cycles per frame ensures phase continuity across every frame boundary.
                    let phase = 2.0 * Float.pi * 2.0 * Float(s) / Float(hopSamples)
                    out.floatStorage[baseSample + s] = envelope * sin(phase)
                }
            }
        }
    }

    private static func fillDeterministicLogits(
        into storage: inout [Float],
        count: Int,
        step: Int,
        eosToken: Int,
        triggerEOS: Bool
    ) {
        for idx in 0..<count {
            storage[idx] = -4.0 + Float((idx + step) % 13) * 0.1
        }
        if triggerEOS && eosToken >= 0 && eosToken < count {
            storage[eosToken] = 12.0
        } else {
            let peakA = (step * 37 + 5) % max(1, min(count - 1, eosToken))
            let peakB = (peakA + 17) % max(1, min(count - 1, eosToken))
            storage[peakA] = 8.5
            storage[peakB] = 6.2
        }
    }
}

/// Telemetry counters recorded by ``MockBackend`` for residency, eviction, and allocation assertions.
public struct MockBackendTelemetry: Sendable, Equatable {
    public let loadCount: Int
    public let deallocatedCount: Int
    public let invokeCount: Int
    public let tensorAllocationCount: Int
    public let stateCreationCount: Int
    public let stateResetCount: Int
    public let stateReleaseCount: Int
    public let loadedFunctions: [String]
    public let invokedFunctions: [String]
}

/// Deterministic pure-Swift ``InferenceBackend`` for unit testing `GSVRuntime` and `GSVAudio`
/// without Core ML, Core AI, or real model weights.
public final class MockBackend: InferenceBackend, @unchecked Sendable {
    public typealias Tensor = MockTensor
    public typealias State = MockKVState
    public typealias Function = MockCompiledFunction

    public static let backendID: BackendID = .coreml
    public static let capabilities: BackendCapabilities = [.statefulKV, .multifunction, .outputBackings]

    private struct Metrics: Sendable {
        var loadCount: Int = 0
        var deallocatedCount: Int = 0
        var invokeCount: Int = 0
        var tensorAllocationCount: Int = 0
        var stateCreationCount: Int = 0
        var stateResetCount: Int = 0
        var stateReleaseCount: Int = 0
        var loadedFunctions: [String] = []
        var invokedFunctions: [String] = []
    }

    private let metricsLock = OSAllocatedUnfairLock(initialState: Metrics())
    private let vocabSize: Int
    private let eosToken: Int
    private let targetSemanticTokens: Int
    private let latentChannels: Int
    private let framesPerCode: Int
    private let hopSamples: Int
    private let receptiveFieldFrames: Int
    private let onInvokeHook: (@Sendable (String) -> Void)?

    /// Create a configurable deterministic mock inference backend.
    ///
    /// - Parameters:
    ///   - vocabSize: Semantic logit vector size (default `1025`).
    ///   - eosToken: EOS token ID (default `1024`).
    ///   - targetSemanticTokens: Step count after which `step` emits EOS (default `16`).
    ///   - latentChannels: Channel count for acoustic/vocoder tensors (default `8`).
    ///   - framesPerCode: Frame multiplier per semantic code (default `2`).
    ///   - hopSamples: Samples per frame produced by the mock vocoder.
    ///   - receptiveFieldFrames: One-sided FIR receptive field of the mock vocoder.
    ///   - onInvokeHook: Optional synchronous hook executed on every `CompiledFunction.invoke` call.
    public init(
        vocabSize: Int = 1025,
        eosToken: Int = 1024,
        targetSemanticTokens: Int = 16,
        latentChannels: Int = 8,
        framesPerCode: Int = 2,
        hopSamples: Int = 640,
        receptiveFieldFrames: Int = 11,
        onInvokeHook: (@Sendable (String) -> Void)? = nil
    ) {
        self.vocabSize = vocabSize
        self.eosToken = eosToken
        self.targetSemanticTokens = targetSemanticTokens
        self.latentChannels = latentChannels
        self.framesPerCode = framesPerCode
        self.hopSamples = hopSamples
        self.receptiveFieldFrames = receptiveFieldFrames
        self.onInvokeHook = onInvokeHook
    }

    /// Snapshot current backend load/eviction/invocation telemetry.
    public func telemetrySnapshot() -> MockBackendTelemetry {
        metricsLock.withLock { m in
            MockBackendTelemetry(
                loadCount: m.loadCount,
                deallocatedCount: m.deallocatedCount,
                invokeCount: m.invokeCount,
                tensorAllocationCount: m.tensorAllocationCount,
                stateCreationCount: m.stateCreationCount,
                stateResetCount: m.stateResetCount,
                stateReleaseCount: m.stateReleaseCount,
                loadedFunctions: m.loadedFunctions,
                invokedFunctions: m.invokedFunctions
            )
        }
    }

    /// Load a deterministic mock compiled function.
    public func loadFunction(
        artifact: VoiceBundleManifest.ArtifactSpec,
        bundleURL: URL,
        functionName: String,
        computeUnits: ComputeUnitPreference
    ) throws -> MockCompiledFunction {
        _ = bundleURL
        _ = computeUnits
        metricsLock.withLock { m in
            m.loadCount += 1
            m.loadedFunctions.append(functionName)
        }
        return MockCompiledFunction(
            functionName: functionName,
            estimatedMemoryBytes: max(1024, artifact.bytes),
            vocabSize: vocabSize,
            eosToken: eosToken,
            targetSemanticTokens: targetSemanticTokens,
            latentChannels: latentChannels,
            framesPerCode: framesPerCode,
            hopSamples: hopSamples,
            receptiveFieldFrames: receptiveFieldFrames,
            onInvoke: { [weak self] name in
                self?.metricsLock.withLock { m in
                    m.invokeCount += 1
                    m.invokedFunctions.append(name)
                }
                self?.onInvokeHook?(name)
            },
            onDeinit: { [weak self] in
                self?.metricsLock.withLock { m in
                    m.deallocatedCount += 1
                }
            }
        )
    }

    /// Allocate a deterministic mock KV state handle.
    public func makeState(
        artifact: VoiceBundleManifest.ArtifactSpec,
        bundleURL: URL,
        capacity: Int,
        dtype: StateDType
    ) throws -> MockKVState {
        _ = artifact
        _ = bundleURL
        _ = dtype
        metricsLock.withLock { $0.stateCreationCount += 1 }
        return MockKVState(
            capacity: capacity,
            onReset: { [weak self] in
                self?.metricsLock.withLock { $0.stateResetCount += 1 }
            },
            onRelease: { [weak self] in
                self?.metricsLock.withLock { $0.stateReleaseCount += 1 }
            }
        )
    }

    /// Allocate a mock tensor with static `shape` and `dtype`.
    public func makeTensor(shape: [Int], dtype: TensorDType) throws -> MockTensor {
        guard !shape.isEmpty, !shape.contains(where: { $0 < 0 }) else {
            throw GSVError.invalidTensorShape("Invalid mock tensor shape \(shape)")
        }
        metricsLock.withLock { $0.tensorAllocationCount += 1 }
        return MockTensor(shape: shape, dtype: dtype)
    }

    /// Create a mock tensor initialized from host storage.
    public func makeTensorWrappingHostBuffer(
        shape: [Int],
        dtype: TensorDType,
        baseAddress: UnsafeMutableRawPointer,
        byteCount: Int
    ) throws -> MockTensor {
        let tensor = try makeTensor(shape: shape, dtype: dtype)
        let copyBytes = min(byteCount, tensor.byteCount)
        switch dtype {
        case .int32, .int64:
            tensor.int32Storage.withUnsafeMutableBytes { dst in
                if let dstBase = dst.baseAddress {
                    memcpy(dstBase, baseAddress, copyBytes)
                }
            }
        case .float32, .float16:
            tensor.floatStorage.withUnsafeMutableBytes { dst in
                if let dstBase = dst.baseAddress {
                    memcpy(dstBase, baseAddress, copyBytes)
                }
            }
        }
        return tensor
    }

    /// Copy `Int32` values into an existing `MockTensor` in place.
    public func writeInt32(_ source: UnsafeBufferPointer<Int32>, into tensor: inout MockTensor) throws {
        guard tensor.dtype == .int32 else {
            throw GSVError.invalidTensorShape("Expected int32 tensor, got \(tensor.dtype.rawValue)")
        }
        guard source.count <= tensor.int32Storage.count else {
            throw GSVError.invalidTensorShape("Source count \(source.count) exceeds capacity \(tensor.int32Storage.count)")
        }
        for i in 0..<source.count {
            tensor.int32Storage[i] = source[i]
        }
    }

    /// Copy `Float` values into an existing `MockTensor` in place.
    public func writeFloat32(_ source: UnsafeBufferPointer<Float>, into tensor: inout MockTensor) throws {
        guard tensor.dtype == .float32 else {
            throw GSVError.invalidTensorShape("Expected float32 tensor, got \(tensor.dtype.rawValue)")
        }
        guard source.count <= tensor.floatStorage.count else {
            throw GSVError.invalidTensorShape("Source count \(source.count) exceeds capacity \(tensor.floatStorage.count)")
        }
        for i in 0..<source.count {
            tensor.floatStorage[i] = source[i]
        }
    }

    /// Read `Float` values out of a `MockTensor` into a preallocated host buffer.
    public func readFloat32(from tensor: MockTensor, into destination: UnsafeMutableBufferPointer<Float>) throws -> Int {
        guard tensor.dtype == .float32 else {
            throw GSVError.invalidTensorShape("Expected float32 tensor, got \(tensor.dtype.rawValue)")
        }
        let count = min(tensor.floatStorage.count, destination.count)
        for i in 0..<count {
            destination[i] = tensor.floatStorage[i]
        }
        return count
    }

    /// Slice a `[startFrame ..< startFrame + frameCount]` window along `axis` with zero-padding out of bounds.
    public func copyFrameWindow(
        from source: MockTensor,
        axis: Int,
        startFrame: Int,
        frameCount: Int,
        into destination: inout MockTensor
    ) throws {
        guard source.shape.count == 3, destination.shape.count == 3, axis == 2 else {
            throw GSVError.invalidTensorShape("Mock copyFrameWindow expects rank-3 [1, C, T] tensors with axis == 2")
        }
        let channels = source.shape[1]
        let srcFrames = source.shape[2]
        guard destination.shape[1] == channels, destination.shape[2] == frameCount else {
            throw GSVError.invalidTensorShape("Destination shape \(destination.shape) incompatible with [1, \(channels), \(frameCount)]")
        }

        // [1, C, T_src] -> [1, C, W]: copy valid interior frames and zero-pad halo frames outside [0, T_src).
        for c in 0..<channels {
            let srcRow = c * srcFrames
            let dstRow = c * frameCount
            for localFrame in 0..<frameCount {
                let globalFrame = startFrame + localFrame
                if globalFrame >= 0 && globalFrame < srcFrames {
                    destination.floatStorage[dstRow + localFrame] = source.floatStorage[srcRow + globalFrame]
                } else {
                    destination.floatStorage[dstRow + localFrame] = 0.0
                }
            }
        }
    }
}

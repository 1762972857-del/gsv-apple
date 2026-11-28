import Foundation

/// Capability flags advertised by an ``InferenceBackend`` implementation and checked
/// against `manifest.backend.required_capabilities` before any model is loaded.
public struct BackendCapabilities: OptionSet, Sendable, Hashable {
    public let rawValue: UInt32

    /// Create a capability bitmask from a raw integer value.
    ///
    /// - Parameters:
    ///   - rawValue: Raw `UInt32` bitmask.
    public init(rawValue: UInt32) {
        self.rawValue = rawValue
    }

    /// Supports in-place mutable KV state across autoregressive decode steps (`MLState` / mutable `NDArray`).
    public static let statefulKV = BackendCapabilities(rawValue: 1 << 0)
    /// Supports multiple named functions inside one compiled model artifact (`MLModelConfiguration.functionName`).
    public static let multifunction = BackendCapabilities(rawValue: 1 << 1)
    /// Supports writing outputs directly into caller-owned preallocated buffers (`MLPredictionOptions.outputBackings`).
    public static let outputBackings = BackendCapabilities(rawValue: 1 << 2)
    /// Supports zero-copy output buffer views (`outputViews`).
    public static let zeroCopyOutputs = BackendCapabilities(rawValue: 1 << 3)

    /// Convert manifest ``BackendCapabilityFlag`` entries into a ``BackendCapabilities`` bitmask.
    ///
    /// - Parameters:
    ///   - flags: Capability flags decoded from `bundle_manifest.json`.
    public init(flags: [BackendCapabilityFlag]) {
        var mask: BackendCapabilities = []
        for flag in flags {
            switch flag {
            case .statefulKV: mask.insert(.statefulKV)
            case .multifunction: mask.insert(.multifunction)
            case .outputBackings: mask.insert(.outputBackings)
            case .zeroCopyOutputs: mask.insert(.zeroCopyOutputs)
            }
        }
        self = mask
    }

    /// Return human-readable names for every capability in `required` that is absent from `self`.
    ///
    /// - Parameters:
    ///   - required: Capability bitmask demanded by the manifest.
    /// - Returns: Array of missing capability string identifiers (empty when compatible).
    public func missingNames(for required: BackendCapabilities) -> [String] {
        let missing = required.subtracting(self)
        guard !missing.isEmpty else { return [] }
        var names: [String] = []
        if missing.contains(.statefulKV) { names.append(BackendCapabilityFlag.statefulKV.rawValue) }
        if missing.contains(.multifunction) { names.append(BackendCapabilityFlag.multifunction.rawValue) }
        if missing.contains(.outputBackings) { names.append(BackendCapabilityFlag.outputBackings.rawValue) }
        if missing.contains(.zeroCopyOutputs) { names.append(BackendCapabilityFlag.zeroCopyOutputs.rawValue) }
        return names
    }
}

/// Opaque backend-owned tensor storage passed across pipeline stages without host copying.
///
/// Only the sampling logits vector and the final synthesized PCM samples are copied to host CPU memory.
public protocol TensorHandle: Sendable {
    /// Current tensor dimensions (e.g. `[1, 192, 160]`).
    var shape: [Int] { get }
    /// Scalar element data type.
    var dtype: TensorDType { get }
    /// Total backing storage size in bytes.
    var byteCount: Int { get }
}

/// Opaque backend-owned mutable state handle (e.g. stateful GPT KV cache).
public protocol StateHandle: Sendable {
    /// Maximum sequence capacity supported by this state buffer.
    var capacity: Int { get }
    /// Whether the underlying backend state has been explicitly released.
    var isReleased: Bool { get }
    /// Clear sequence state back to step 0 without reallocating backing memory when possible.
    func reset() throws
    /// Release underlying backend state memory immediately.
    func release() throws
}

/// A single compiled, ready-to-execute function loaded from a model artifact.
public protocol CompiledFunction: Sendable {
    associatedtype Tensor: TensorHandle
    associatedtype State: StateHandle

    /// Physical function name inside the artifact (e.g. `prefill_256`, `step`, `flow_128`).
    var functionName: String { get }
    /// Estimated resident memory footprint in bytes for ``MemoryBudgetManager`` accounting.
    var estimatedMemoryBytes: Int { get }

    /// Execute synchronous inference using preallocated input and output tensor handles.
    ///
    /// Callers reuse `inputs` and `outputs` handles across loop iterations so no tensor wrappers
    /// are allocated inside per-token, per-ODE-step, or per-window loops.
    ///
    /// - Parameters:
    ///   - inputs: Borrowed array of backend-owned input tensors in model input order.
    ///   - state: Optional mutable state handle (e.g. KV cache for GPT `prefill` / `step`).
    ///   - outputs: Preallocated output tensor handles written in place (`outputBackings` / `outputViews`).
    /// - Throws: ``GSVError.backendFailure`` or ``GSVError.invalidTensorShape``.
    func invoke(inputs: borrowing [Tensor], state: State?, outputs: inout [Tensor]) throws
}

/// Backend abstraction separating `GSVRuntime` from Core ML and Core AI frameworks.
///
/// Pipelines are generic over `Backend: InferenceBackend` so the Swift compiler generates
/// statically specialized machine code per backend with zero existential (`any`) boxing on hot paths.
public protocol InferenceBackend: Sendable {
    associatedtype Tensor: TensorHandle
    associatedtype State: StateHandle
    associatedtype Function: CompiledFunction where Function.Tensor == Tensor, Function.State == State

    /// Canonical backend identifier (`coreml` or `coreai`).
    static var backendID: BackendID { get }
    /// Hardware and runtime capabilities supported by this backend implementation.
    static var capabilities: BackendCapabilities { get }

    /// Load and specialize one physical function from a bundle artifact.
    ///
    /// - Parameters:
    ///   - artifact: Artifact metadata from `bundle_manifest.json`.
    ///   - bundleURL: Root directory of the `.gsvbundle`.
    ///   - functionName: Resolved physical function name inside the artifact.
    ///   - computeUnits: Target compute preference declared for this artifact.
    /// - Returns: Loaded ``Function`` ready for inference.
    /// - Throws: ``GSVError.backendFailure`` if loading or specialization fails.
    func loadFunction(
        artifact: VoiceBundleManifest.ArtifactSpec,
        bundleURL: URL,
        functionName: String,
        computeUnits: ComputeUnitPreference
    ) throws -> Function

    /// Allocate a mutable stateful KV cache handle for an artifact that declares `state`.
    ///
    /// - Parameters:
    ///   - artifact: Artifact metadata from `bundle_manifest.json`.
    ///   - bundleURL: Root directory of the `.gsvbundle`.
    ///   - capacity: Maximum KV sequence length from `artifact.state.kv_capacity`.
    ///   - dtype: KV state element precision (`fp16` or `fp32`).
    /// - Returns: Fresh ``State`` handle.
    /// - Throws: ``GSVError.backendFailure`` if state creation fails.
    func makeState(
        artifact: VoiceBundleManifest.ArtifactSpec,
        bundleURL: URL,
        capacity: Int,
        dtype: StateDType
    ) throws -> State

    /// Allocate a backend-owned tensor with the requested static shape and dtype.
    ///
    /// - Parameters:
    ///   - shape: Tensor dimension sizes.
    ///   - dtype: Scalar element data type.
    /// - Returns: Newly allocated ``Tensor`` handle.
    /// - Throws: ``GSVError.invalidTensorShape`` or ``GSVError.backendFailure``.
    func makeTensor(shape: [Int], dtype: TensorDType) throws -> Tensor

    /// Wrap a caller-owned host buffer as a zero-copy backend tensor when supported.
    ///
    /// On Core ML this corresponds to `MLMultiArray(dataPointer:shape:dataType:strides:deallocator:)`.
    /// Backends that cannot alias arbitrary host pointers may copy into a backend buffer instead.
    ///
    /// - Parameters:
    ///   - shape: Tensor dimension sizes.
    ///   - dtype: Scalar element data type.
    ///   - baseAddress: Pointer to caller-owned storage that outlives tensor use.
    ///   - byteCount: Exact byte capacity at `baseAddress`.
    /// - Returns: Backend ``Tensor`` handle backed by or initialized from `baseAddress`.
    /// - Throws: ``GSVError.invalidTensorShape`` or ``GSVError.backendFailure``.
    func makeTensorWrappingHostBuffer(
        shape: [Int],
        dtype: TensorDType,
        baseAddress: UnsafeMutableRawPointer,
        byteCount: Int
    ) throws -> Tensor

    /// Copy `Int32` values into an existing backend tensor in place without reallocating the handle.
    ///
    /// - Parameters:
    ///   - source: Contiguous `Int32` buffer whose count must not exceed `tensor` element capacity.
    ///   - tensor: Destination backend tensor mutated in place.
    /// - Throws: ``GSVError.invalidTensorShape`` if counts or dtypes are incompatible.
    func writeInt32(_ source: UnsafeBufferPointer<Int32>, into tensor: inout Tensor) throws

    /// Copy `Float` (`float32`) values into an existing backend tensor in place without reallocating the handle.
    ///
    /// - Parameters:
    ///   - source: Contiguous `Float` buffer whose count must not exceed `tensor` element capacity.
    ///   - tensor: Destination backend tensor mutated in place.
    /// - Throws: ``GSVError.invalidTensorShape`` if counts or dtypes are incompatible.
    func writeFloat32(_ source: UnsafeBufferPointer<Float>, into tensor: inout Tensor) throws

    /// Read `Float` (`float32`) values from a backend tensor into a preallocated host buffer.
    ///
    /// Used strictly at host boundaries (sampling logits and final PCM audio).
    ///
    /// - Parameters:
    ///   - tensor: Source backend tensor.
    ///   - destination: Preallocated host `UnsafeMutableBufferPointer<Float>`.
    /// - Returns: Number of float elements written into `destination`.
    /// - Throws: ``GSVError.invalidTensorShape`` if `destination.count` is too small or dtype mismatches.
    func readFloat32(from tensor: Tensor, into destination: UnsafeMutableBufferPointer<Float>) throws -> Int

    /// Extract a frame window `[startFrame ..< startFrame + frameCount]` along `axis` from a backend-owned
    /// `source` tensor into a preallocated `destination` window tensor, zero-padding indices outside
    /// `[0 ..< source.shape[axis])`.
    ///
    /// Keeps inter-stage acoustic/mel tensors backend-owned while preparing fixed `W`-frame vocoder windows.
    ///
    /// - Parameters:
    ///   - source: Backend-owned sequence tensor (e.g. `[1, C, T_total]`).
    ///   - axis: Frame axis index (e.g. `2` for `[1, C, T]`).
    ///   - startFrame: Signed starting frame index (may be negative for left halo padding).
    ///   - frameCount: Exact window width `W` (equal to `destination.shape[axis]`).
    ///   - destination: Preallocated window tensor mutated in place.
    /// - Throws: ``GSVError.invalidTensorShape`` on incompatible tensor shapes or axes.
    func copyFrameWindow(
        from source: Tensor,
        axis: Int,
        startFrame: Int,
        frameCount: Int,
        into destination: inout Tensor
    ) throws

    func purgeExpiredCaches()
}

public extension InferenceBackend {
    func purgeExpiredCaches() {}
}

/// Validates that a concrete ``InferenceBackend`` satisfies a manifest's backend and capability requirements.
public enum BackendValidator {
    /// Verify `Backend.backendID` and `Backend.capabilities` against `manifest.backend`.
    ///
    /// - Parameters:
    ///   - manifest: Validated ``VoiceBundleManifest``.
    ///   - backendType: Concrete ``InferenceBackend`` type selected by the host.
    /// - Throws: ``GSVError.incompatibleBackend`` or ``GSVError.missingCapabilities``.
    public static func validateCompatibility<Backend: InferenceBackend>(
        manifest: VoiceBundleManifest,
        backendType: Backend.Type
    ) throws {
        if manifest.backend.id != Backend.backendID {
            throw GSVError.incompatibleBackend(
                expected: manifest.backend.id.rawValue,
                actual: Backend.backendID.rawValue
            )
        }
        if let requiredFlags = manifest.backend.requiredCapabilities, !requiredFlags.isEmpty {
            let required = BackendCapabilities(flags: requiredFlags)
            let missing = Backend.capabilities.missingNames(for: required)
            if !missing.isEmpty {
                throw GSVError.missingCapabilities(required: missing)
            }
        }
    }
}

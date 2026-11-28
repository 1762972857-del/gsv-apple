import Foundation
import GSVRuntime
import os

final class VITSMockTensor: TensorHandle, @unchecked Sendable {
    let shape: [Int]
    let dtype: TensorDType
    let byteCount: Int

    var floatStorage: UnsafeMutableBufferPointer<Float>
    var int32Storage: UnsafeMutableBufferPointer<Int32>

    init(shape: [Int], dtype: TensorDType) {
        self.shape = shape
        self.dtype = dtype
        let count = max(0, shape.reduce(1, *))
        self.byteCount = count * dtype.byteSize
        switch dtype {
        case .int32, .int64:
            self.floatStorage = UnsafeMutableBufferPointer<Float>(start: nil, count: 0)
            self.int32Storage = UnsafeMutableBufferPointer<Int32>.allocate(capacity: count)
            if let base = self.int32Storage.baseAddress {
                memset(base, 0, count * MemoryLayout<Int32>.stride)
            }
        case .float32, .float16:
            self.floatStorage = UnsafeMutableBufferPointer<Float>.allocate(capacity: count)
            if let base = self.floatStorage.baseAddress {
                memset(base, 0, count * MemoryLayout<Float>.stride)
            }
            self.int32Storage = UnsafeMutableBufferPointer<Int32>(start: nil, count: 0)
        }
    }

    deinit {
        if floatStorage.baseAddress != nil {
            floatStorage.deallocate()
        }
        if int32Storage.baseAddress != nil {
            int32Storage.deallocate()
        }
    }
}

final class VITSMockKVState: StateHandle, @unchecked Sendable {
    let capacity: Int
    private let lock = OSAllocatedUnfairLock(initialState: StateData())
    private let onReset: @Sendable () -> Void
    private let onRelease: @Sendable () -> Void

    private struct StateData: Sendable {
        var stepCount: Int = 0
        var isReleased: Bool = false
    }

    init(
        capacity: Int,
        onReset: @escaping @Sendable () -> Void,
        onRelease: @escaping @Sendable () -> Void
    ) {
        self.capacity = capacity
        self.onReset = onReset
        self.onRelease = onRelease
    }

    var isReleased: Bool {
        lock.withLock { $0.isReleased }
    }

    var currentStepCount: Int {
        lock.withLock { $0.stepCount }
    }

    func setStepCount(_ value: Int) {
        lock.withLock { $0.stepCount = value }
    }

    func advanceStep() -> Int {
        lock.withLock { data in
            let current = data.stepCount
            data.stepCount += 1
            return current
        }
    }

    func reset() throws {
        lock.withLock { $0.stepCount = 0 }
        onReset()
    }

    func release() throws {
        let notify = lock.withLock { data -> Bool in
            if data.isReleased { return false }
            data.isReleased = true
            return true
        }
        if notify {
            onRelease()
        }
    }
}

struct CapturedPrefillInputs: Sendable {
    let bucket: Int
    let tokenIDs: [Int32]
    let posIDs: [Int32]
    let isAudio: [Float]
    let attentionBias: [Float]
    let logitPos: Int32
}

struct CapturedStepCall: Sendable, Equatable {
    let token: Int32
    let audioPos: Int32
    let cachePos: Int32
}

struct CapturedFlowNoise: Sendable {
    let channels: Int
    let frameCap: Int
    let validFrames: Int
    let hasNonZeroInValid: Bool
    let allZeroInTail: Bool
}

struct VITSMockTelemetry: Sendable {
    let loadCount: Int
    let deallocatedCount: Int
    let loadedFunctions: [String]
    let lifecycleEvents: [String]
    let invokedFunctions: [String]
    let prefillCalls: [CapturedPrefillInputs]
    let stepCalls: [CapturedStepCall]
    let flowNoiseChecks: [CapturedFlowNoise]
    let vocoderMasks: [[Float]]
    let stateCreationCount: Int
    let stateResetCount: Int
    let stateReleaseCount: Int
}

final class VITSMockFunction: CompiledFunction, @unchecked Sendable {
    typealias Tensor = VITSMockTensor
    typealias State = VITSMockKVState

    let functionName: String
    let estimatedMemoryBytes: Int

    private enum Role: Sendable {
        case prefill(bucket: Int, vocabSize: Int, eosToken: Int)
        case step(vocabSize: Int, eosToken: Int, targetTokens: Int)
        case prior(bucket: Int, interChannels: Int, framesPerCode: Int)
        case flow(bucket: Int, interChannels: Int, framesPerCode: Int)
        case vocoder(hopSamples: Int, receptiveFieldFrames: Int, injectNonFinite: Bool)
    }

    private final class LifetimeToken: @unchecked Sendable {
        let onDeinit: @Sendable () -> Void
        init(onDeinit: @escaping @Sendable () -> Void) { self.onDeinit = onDeinit }
        deinit { onDeinit() }
    }

    private let role: Role
    private let recordHistory: Bool
    private let lifetimeToken: LifetimeToken
    private unowned let owner: VITSMockBackend

    init(
        functionName: String,
        estimatedMemoryBytes: Int,
        vocabSize: Int,
        eosToken: Int,
        targetSemanticTokens: Int,
        interChannels: Int,
        framesPerCode: Int,
        hopSamples: Int,
        receptiveFieldFrames: Int,
        injectNonFiniteVocoder: Bool,
        recordHistory: Bool,
        owner: VITSMockBackend,
        onDeinit: @escaping @Sendable () -> Void
    ) {
        self.functionName = functionName
        self.estimatedMemoryBytes = estimatedMemoryBytes
        self.recordHistory = recordHistory
        self.owner = owner
        self.lifetimeToken = LifetimeToken(onDeinit: onDeinit)

        if functionName.hasPrefix("prefill_"), let b = Int(functionName.dropFirst("prefill_".count)) {
            self.role = .prefill(bucket: b, vocabSize: vocabSize, eosToken: eosToken)
        } else if functionName == "step" {
            self.role = .step(vocabSize: vocabSize, eosToken: eosToken, targetTokens: targetSemanticTokens)
        } else if functionName.hasPrefix("prior_"), let b = Int(functionName.dropFirst("prior_".count)) {
            self.role = .prior(bucket: b, interChannels: interChannels, framesPerCode: framesPerCode)
        } else if functionName.hasPrefix("flow_"), let b = Int(functionName.dropFirst("flow_".count)) {
            self.role = .flow(bucket: b, interChannels: interChannels, framesPerCode: framesPerCode)
        } else {
            self.role = .vocoder(
                hopSamples: hopSamples,
                receptiveFieldFrames: receptiveFieldFrames,
                injectNonFinite: injectNonFiniteVocoder
            )
        }
    }

    func invoke(inputs: borrowing [VITSMockTensor], state: VITSMockKVState?, outputs: inout [VITSMockTensor]) throws {
        if recordHistory {
            owner.recordInvoke(functionName)
        }

        switch role {
        case .prefill(let bucket, let vocabSize, let eosToken):
            guard inputs.count == 5, state != nil, let out = outputs.first else {
                throw GSVError.invalidTensorShape("prefill expects 5 inputs, state, and 1 output")
            }
            guard inputs[0].shape == [1, bucket],
                  inputs[1].shape == [1, bucket],
                  inputs[2].shape == [1, bucket],
                  inputs[3].shape == [1, 1, bucket, bucket],
                  inputs[4].shape == [1],
                  out.floatStorage.count >= vocabSize else {
                throw GSVError.invalidTensorShape("prefill input/output shape mismatch for bucket \(bucket)")
            }
            if recordHistory {
                owner.recordPrefill(
                    CapturedPrefillInputs(
                        bucket: bucket,
                        tokenIDs: Array(inputs[0].int32Storage),
                        posIDs: Array(inputs[1].int32Storage),
                        isAudio: Array(inputs[2].floatStorage),
                        attentionBias: Array(inputs[3].floatStorage),
                        logitPos: inputs[4].int32Storage[0]
                    )
                )
            }
            state?.setStepCount(0)
            Self.fillDeterministicLogits(
                into: out.floatStorage,
                count: vocabSize,
                step: 0,
                eosToken: eosToken,
                triggerEOS: false
            )

        case .step(let vocabSize, let eosToken, let targetTokens):
            guard inputs.count == 3, let kv = state, let out = outputs.first else {
                throw GSVError.invalidTensorShape("step expects 3 inputs, state, and 1 output")
            }
            guard inputs[0].shape == [1, 1],
                  inputs[1].shape == [1],
                  inputs[2].shape == [1],
                  out.floatStorage.count >= vocabSize else {
                throw GSVError.invalidTensorShape("step input/output shape mismatch")
            }
            let stepIdx = kv.advanceStep()
            owner.fireStepHook(stepIdx)
            if recordHistory {
                owner.recordStep(
                    CapturedStepCall(
                        token: inputs[0].int32Storage[0],
                        audioPos: inputs[1].int32Storage[0],
                        cachePos: inputs[2].int32Storage[0]
                    )
                )
            }
            let triggerEOS = (stepIdx + 1) >= targetTokens
            Self.fillDeterministicLogits(
                into: out.floatStorage,
                count: vocabSize,
                step: stepIdx + 1,
                eosToken: eosToken,
                triggerEOS: triggerEOS
            )

        case .prior(let bucket, let interChannels, let framesPerCode):
            owner.firePriorInvokeHook()
            guard inputs.count == 5 else {
                throw GSVError.invalidTensorShape("prior expects 5 inputs, got \(inputs.count)")
            }
            let frameCap = bucket * framesPerCode
            guard inputs[0].shape == [1, 1, bucket],
                  inputs[1].shape == [1, bucket],
                  inputs[2].shape.count == 3,
                  inputs[3].shape == [1],
                  inputs[4].shape == [1] else {
                throw GSVError.invalidTensorShape("prior input shape mismatch for bucket \(bucket)")
            }
            if outputs.isEmpty {
                outputs = [
                    VITSMockTensor(shape: [1, interChannels, frameCap], dtype: .float32),
                    VITSMockTensor(shape: [1, interChannels, frameCap], dtype: .float32),
                    VITSMockTensor(shape: [1, 1, frameCap], dtype: .float32),
                ]
            }
            guard outputs.count == 3,
                  outputs[0].shape == [1, interChannels, frameCap],
                  outputs[1].shape == [1, interChannels, frameCap],
                  outputs[2].shape == [1, 1, frameCap] else {
                throw GSVError.invalidTensorShape("prior output shape mismatch")
            }
            let validCodes = Int(inputs[3].int32Storage[0])
            let validFrames = min(frameCap, max(0, validCodes * framesPerCode))
            let meanBuf = outputs[0].floatStorage
            let logScaleBuf = outputs[1].floatStorage
            let maskBuf = outputs[2].floatStorage

            for f in 0..<frameCap {
                maskBuf[f] = (f < validFrames) ? 1.0 : 0.0
            }
            for c in 0..<interChannels {
                let row = c * frameCap
                for f in 0..<frameCap {
                    if f < validFrames {
                        let codeVal = Float(inputs[0].int32Storage[f / framesPerCode] % 97) / 97.0
                        meanBuf[row + f] = 0.2 + 0.4 * sin(Float(f + 1) * 0.13 + Float(c) * 0.29 + codeVal)
                        logScaleBuf[row + f] = -1.0
                    } else {
                        meanBuf[row + f] = 0.0
                        logScaleBuf[row + f] = 0.0
                    }
                }
            }

        case .flow(let bucket, let interChannels, let framesPerCode):
            guard inputs.count == 5 else {
                throw GSVError.invalidTensorShape("flow expects 5 inputs, got \(inputs.count)")
            }
            let frameCap = bucket * framesPerCode
            guard inputs[0].shape == [1, interChannels, frameCap],
                  inputs[1].shape == [1, interChannels, frameCap],
                  inputs[2].shape == [1, interChannels, frameCap],
                  inputs[3].shape == [1, 1, frameCap],
                  inputs[4].shape.count == 3 else {
                throw GSVError.invalidTensorShape("flow input shape mismatch for bucket \(bucket)")
            }
            if outputs.isEmpty {
                outputs = [VITSMockTensor(shape: [1, interChannels, frameCap], dtype: .float32)]
            }
            guard let out = outputs.first, out.shape == [1, interChannels, frameCap] else {
                throw GSVError.invalidTensorShape("flow output shape mismatch")
            }
            let meanBuf = inputs[0].floatStorage
            let noiseBuf = inputs[2].floatStorage
            let maskBuf = inputs[3].floatStorage
            let outBuf = out.floatStorage

            var validFrames = 0
            for f in 0..<frameCap where maskBuf[f] > 0.5 {
                validFrames = f + 1
            }

            if recordHistory {
                var hasNonZeroInValid = false
                var allZeroInTail = true
                for c in 0..<interChannels {
                    let row = c * frameCap
                    for f in 0..<validFrames where noiseBuf[row + f] != 0.0 {
                        hasNonZeroInValid = true
                    }
                    for f in validFrames..<frameCap where noiseBuf[row + f] != 0.0 {
                        allZeroInTail = false
                    }
                }
                owner.recordFlowNoise(
                    CapturedFlowNoise(
                        channels: interChannels,
                        frameCap: frameCap,
                        validFrames: validFrames,
                        hasNonZeroInValid: hasNonZeroInValid,
                        allZeroInTail: allZeroInTail
                    )
                )
            }

            for c in 0..<interChannels {
                let row = c * frameCap
                for f in 0..<frameCap {
                    let m = maskBuf[f]
                    outBuf[row + f] = (meanBuf[row + f] + 0.05 * noiseBuf[row + f]) * m
                }
            }

        case .vocoder(let hopSamples, let rf, let injectNonFinite):
            guard inputs.count == 3, let out = outputs.first else {
                throw GSVError.invalidTensorShape("vocoder expects 3 inputs (latent, mask, ge) and 1 output")
            }
            let latent = inputs[0]
            let mask = inputs[1]
            let ge = inputs[2]
            guard latent.shape.count == 3,
                  mask.shape == [1, 1, latent.shape[2]],
                  ge.shape.count == 3 else {
                throw GSVError.invalidTensorShape("vocoder input shape mismatch")
            }
            let channels = latent.shape[1]
            let frameCount = latent.shape[2]
            let requiredSamples = frameCount * hopSamples
            guard out.floatStorage.count >= requiredSamples else {
                throw GSVError.invalidTensorShape("vocoder output buffer too small")
            }
            if recordHistory {
                owner.recordVocoderMask(Array(mask.floatStorage))
            }

            let latBuf = latent.floatStorage
            let maskBuf = mask.floatStorage
            let outBuf = out.floatStorage
            for f in 0..<frameCount {
                var weightedSum: Float = 0.0
                var weightTotal: Float = 0.0
                for d in (-rf)...rf {
                    let neighbor = f + d
                    let w = 1.0 / Float(1 + abs(d))
                    weightTotal += w
                    if neighbor >= 0 && neighbor < frameCount && maskBuf[neighbor] > 0.5 {
                        var chMean: Float = 0.0
                        for c in 0..<channels {
                            chMean += latBuf[c * frameCount + neighbor]
                        }
                        chMean /= Float(max(1, channels))
                        weightedSum += w * chMean
                    }
                }
                let envelope = max(-0.85, min(0.85, weightedSum / max(1.0, weightTotal))) * maskBuf[f]
                let baseSample = f * hopSamples
                for s in 0..<hopSamples {
                    let phase = 2.0 * Float.pi * 2.0 * Float(s) / Float(hopSamples)
                    outBuf[baseSample + s] = envelope * sin(phase)
                }
            }
            if injectNonFinite && requiredSamples > 0 {
                var targetFrame = 0
                for f in 0..<frameCount where maskBuf[f] > 0.5 {
                    targetFrame = f
                    break
                }
                outBuf[targetFrame * hopSamples] = Float.nan
            }
        }
    }

    private static func fillDeterministicLogits(
        into storage: UnsafeMutableBufferPointer<Float>,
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
            let ceiling = max(1, min(count - 1, eosToken))
            let peakA = (step * 37 + 5) % ceiling
            let peakB = (peakA + 17) % ceiling
            storage[peakA] = 8.5
            storage[peakB] = 6.2
        }
    }
}

final class VITSMockBackend: InferenceBackend, @unchecked Sendable {
    typealias Tensor = VITSMockTensor
    typealias State = VITSMockKVState
    typealias Function = VITSMockFunction

    static let backendID: BackendID = .coreml
    static let capabilities: BackendCapabilities = [.statefulKV, .multifunction, .outputBackings]

    private struct Metrics: Sendable {
        var loadCount = 0
        var deallocatedCount = 0
        var loadedFunctions: [String] = []
        var lifecycleEvents: [String] = []
        var invokedFunctions: [String] = []
        var prefillCalls: [CapturedPrefillInputs] = []
        var stepCalls: [CapturedStepCall] = []
        var flowNoiseChecks: [CapturedFlowNoise] = []
        var vocoderMasks: [[Float]] = []
        var stateCreationCount = 0
        var stateResetCount = 0
        var stateReleaseCount = 0
    }

    private let lock = OSAllocatedUnfairLock(initialState: Metrics())
    private let vocabSize: Int
    private let eosToken: Int
    private let targetSemanticTokens: Int
    private let interChannels: Int
    private let framesPerCode: Int
    private let hopSamples: Int
    private let receptiveFieldFrames: Int
    private let injectNonFiniteVocoder: Bool
    private let recordHistory: Bool
    private let onStepHook: (@Sendable (Int) -> Void)?
    private let onPriorInvokeHook: (@Sendable () -> Void)?

    init(
        vocabSize: Int = 1025,
        eosToken: Int = 1024,
        targetSemanticTokens: Int = 18,
        interChannels: Int = 16,
        framesPerCode: Int = 2,
        hopSamples: Int = 640,
        receptiveFieldFrames: Int = 11,
        injectNonFiniteVocoder: Bool = false,
        recordHistory: Bool = true,
        onStepHook: (@Sendable (Int) -> Void)? = nil,
        onPriorInvokeHook: (@Sendable () -> Void)? = nil
    ) {
        self.vocabSize = vocabSize
        self.eosToken = eosToken
        self.targetSemanticTokens = targetSemanticTokens
        self.interChannels = interChannels
        self.framesPerCode = framesPerCode
        self.hopSamples = hopSamples
        self.receptiveFieldFrames = receptiveFieldFrames
        self.injectNonFiniteVocoder = injectNonFiniteVocoder
        self.recordHistory = recordHistory
        self.onStepHook = onStepHook
        self.onPriorInvokeHook = onPriorInvokeHook
    }

    func telemetrySnapshot() -> VITSMockTelemetry {
        lock.withLock { m in
            VITSMockTelemetry(
                loadCount: m.loadCount,
                deallocatedCount: m.deallocatedCount,
                loadedFunctions: m.loadedFunctions,
                lifecycleEvents: m.lifecycleEvents,
                invokedFunctions: m.invokedFunctions,
                prefillCalls: m.prefillCalls,
                stepCalls: m.stepCalls,
                flowNoiseChecks: m.flowNoiseChecks,
                vocoderMasks: m.vocoderMasks,
                stateCreationCount: m.stateCreationCount,
                stateResetCount: m.stateResetCount,
                stateReleaseCount: m.stateReleaseCount
            )
        }
    }

    func fireStepHook(_ stepIdx: Int) {
        onStepHook?(stepIdx)
    }

    func firePriorInvokeHook() {
        onPriorInvokeHook?()
    }

    func recordInvoke(_ fn: String) {
        lock.withLock { $0.invokedFunctions.append(fn) }
    }

    func recordPrefill(_ call: CapturedPrefillInputs) {
        lock.withLock { $0.prefillCalls.append(call) }
    }

    func recordStep(_ call: CapturedStepCall) {
        lock.withLock { $0.stepCalls.append(call) }
    }

    func recordFlowNoise(_ check: CapturedFlowNoise) {
        lock.withLock { $0.flowNoiseChecks.append(check) }
    }

    func recordVocoderMask(_ mask: [Float]) {
        lock.withLock { $0.vocoderMasks.append(mask) }
    }

    func loadFunction(
        artifact: VoiceBundleManifest.ArtifactSpec,
        bundleURL: URL,
        functionName: String,
        computeUnits: ComputeUnitPreference
    ) throws -> VITSMockFunction {
        _ = bundleURL
        _ = computeUnits
        if recordHistory {
            lock.withLock { m in
                m.loadCount += 1
                m.loadedFunctions.append(functionName)
                m.lifecycleEvents.append("load:\(functionName)")
            }
        }
        return VITSMockFunction(
            functionName: functionName,
            estimatedMemoryBytes: max(1024, artifact.bytes),
            vocabSize: vocabSize,
            eosToken: eosToken,
            targetSemanticTokens: targetSemanticTokens,
            interChannels: interChannels,
            framesPerCode: framesPerCode,
            hopSamples: hopSamples,
            receptiveFieldFrames: receptiveFieldFrames,
            injectNonFiniteVocoder: injectNonFiniteVocoder,
            recordHistory: recordHistory,
            owner: self,
            onDeinit: { [weak self] in
                self?.lock.withLock { $0.deallocatedCount += 1 }
            }
        )
    }

    func makeState(
        artifact: VoiceBundleManifest.ArtifactSpec,
        bundleURL: URL,
        capacity: Int,
        dtype: StateDType
    ) throws -> VITSMockKVState {
        _ = artifact
        _ = bundleURL
        _ = dtype
        if recordHistory {
            lock.withLock { m in
                m.stateCreationCount += 1
                m.lifecycleEvents.append("makeState")
            }
        }
        return VITSMockKVState(
            capacity: capacity,
            onReset: { [weak self] in
                self?.lock.withLock { $0.stateResetCount += 1 }
            },
            onRelease: { [weak self] in
                self?.lock.withLock { $0.stateReleaseCount += 1 }
            }
        )
    }

    func makeTensor(shape: [Int], dtype: TensorDType) throws -> VITSMockTensor {
        guard !shape.isEmpty, !shape.contains(where: { $0 < 0 }) else {
            throw GSVError.invalidTensorShape("Invalid tensor shape \(shape)")
        }
        return VITSMockTensor(shape: shape, dtype: dtype)
    }

    func makeTensorWrappingHostBuffer(
        shape: [Int],
        dtype: TensorDType,
        baseAddress: UnsafeMutableRawPointer,
        byteCount: Int
    ) throws -> VITSMockTensor {
        let tensor = try makeTensor(shape: shape, dtype: dtype)
        let copyBytes = min(byteCount, tensor.byteCount)
        switch dtype {
        case .int32, .int64:
            if let dst = tensor.int32Storage.baseAddress {
                memcpy(dst, baseAddress, copyBytes)
            }
        case .float32, .float16:
            if let dst = tensor.floatStorage.baseAddress {
                memcpy(dst, baseAddress, copyBytes)
            }
        }
        return tensor
    }

    func writeInt32(_ source: UnsafeBufferPointer<Int32>, into tensor: inout VITSMockTensor) throws {
        guard tensor.dtype == .int32 else {
            throw GSVError.invalidTensorShape("Expected int32 tensor")
        }
        guard source.count <= tensor.int32Storage.count else {
            throw GSVError.invalidTensorShape("writeInt32 overflow")
        }
        if let src = source.baseAddress, let dst = tensor.int32Storage.baseAddress, source.count > 0 {
            dst.update(from: src, count: source.count)
        }
    }

    func writeFloat32(_ source: UnsafeBufferPointer<Float>, into tensor: inout VITSMockTensor) throws {
        guard tensor.dtype == .float32 else {
            throw GSVError.invalidTensorShape("Expected float32 tensor")
        }
        guard source.count <= tensor.floatStorage.count else {
            throw GSVError.invalidTensorShape("writeFloat32 overflow")
        }
        if let src = source.baseAddress, let dst = tensor.floatStorage.baseAddress, source.count > 0 {
            dst.update(from: src, count: source.count)
        }
    }

    func readFloat32(from tensor: VITSMockTensor, into destination: UnsafeMutableBufferPointer<Float>) throws -> Int {
        guard tensor.dtype == .float32 else {
            throw GSVError.invalidTensorShape("Expected float32 tensor")
        }
        let count = min(tensor.floatStorage.count, destination.count)
        if let src = tensor.floatStorage.baseAddress, let dst = destination.baseAddress, count > 0 {
            dst.update(from: src, count: count)
        }
        return count
    }

    func copyFrameWindow(
        from source: VITSMockTensor,
        axis: Int,
        startFrame: Int,
        frameCount: Int,
        into destination: inout VITSMockTensor
    ) throws {
        guard source.shape.count == 3, destination.shape.count == 3, axis == 2 else {
            throw GSVError.invalidTensorShape("copyFrameWindow expects rank-3 [1, C, T] with axis == 2")
        }
        let channels = source.shape[1]
        let srcFrames = source.shape[2]
        guard destination.shape[1] == channels, destination.shape[2] == frameCount else {
            throw GSVError.invalidTensorShape("Destination shape mismatch")
        }
        let srcBuf = source.floatStorage
        let dstBuf = destination.floatStorage
        for c in 0..<channels {
            let srcRow = c * srcFrames
            let dstRow = c * frameCount
            for localFrame in 0..<frameCount {
                let globalFrame = startFrame + localFrame
                if globalFrame >= 0 && globalFrame < srcFrames {
                    dstBuf[dstRow + localFrame] = srcBuf[srcRow + globalFrame]
                } else {
                    dstBuf[dstRow + localFrame] = 0.0
                }
            }
        }
    }
}

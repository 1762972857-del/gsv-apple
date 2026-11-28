@preconcurrency import CoreML
import Foundation
import GSVRuntime
import os

public final class CoreMLBackend: InferenceBackend, @unchecked Sendable {
    public typealias Tensor = CoreMLTensor
    public typealias State = CoreMLKVState
    public typealias Function = CoreMLCompiledFunction

    public static var backendID: BackendID { .coreml }
    public static var capabilities: BackendCapabilities { [.statefulKV, .multifunction, .outputBackings] }

    private final class WeakStateModelEntry: @unchecked Sendable {
        weak var model: MLModel?
        let stateNames: [String]

        init(model: MLModel, stateNames: [String]) {
            self.model = model
            self.stateNames = stateNames
        }
    }

    private final class InFlightCompilation: @unchecked Sendable {
        private let queue: DispatchQueue
        private let resultBox: OSAllocatedUnfairLock<Result<URL, any Error>?>

        init(work: @escaping @Sendable () -> Result<URL, any Error>) {
            let serialQueue = DispatchQueue(label: "com.gsvkit.coreml.compile.\(UUID().uuidString)")
            let box = OSAllocatedUnfairLock<Result<URL, any Error>?>(initialState: nil)
            self.queue = serialQueue
            self.resultBox = box
            // Enqueue before exposing to waiters so every waiter's queue.sync {} barrier
            // waits behind the single compilation with XNU Turnstile QoS inheritance.
            serialQueue.async {
                let outcome = work()
                box.withLock { $0 = outcome }
            }
        }

        func wait() -> Result<URL, any Error>? {
            queue.sync {}
            return resultBox.withLock { $0 }
        }
    }

    private struct CacheState {
        var compiledPackages: [String: URL] = [:]
        var inFlightCompilations: [String: InFlightCompilation] = [:]
        var ownedTempDirectories: [URL] = []
        var stateModels: [String: WeakStateModelEntry] = [:]
        var packageCompilationCount: Int = 0
    }

    private let cacheLock = OSAllocatedUnfairLock(initialState: CacheState())
    private let packageCompiler: @Sendable (URL) throws -> URL

    public init() {
        self.packageCompiler = Self.compileModelSync
    }

    internal init(packageCompiler: @escaping @Sendable (URL) throws -> URL) {
        self.packageCompiler = packageCompiler
    }

    deinit {
        let dirs = cacheLock.withLock { $0.ownedTempDirectories }
        let fm = FileManager.default
        for dir in dirs {
            try? fm.removeItem(at: dir)
        }
    }

    public func purgeExpiredCaches() {
        cacheLock.withLock { state in
            Self.pruneDeadStateModelsLocked(&state)
        }
    }

    internal var liveStateModelCacheCountForTesting: Int {
        cacheLock.withLock { state in
            state.stateModels.values.reduce(0) { $0 + ($1.model != nil ? 1 : 0) }
        }
    }

    internal var packageCompilationCountForTesting: Int {
        cacheLock.withLock { $0.packageCompilationCount }
    }

    internal var inFlightCompilationCountForTesting: Int {
        cacheLock.withLock { $0.inFlightCompilations.count }
    }

    public static func mlComputeUnits(for preference: ComputeUnitPreference) -> MLComputeUnits {
        switch preference {
        case .cpuOnly:
            return .cpuOnly
        case .cpuAndGPU:
            return .cpuAndGPU
        case .cpuAndNeuralEngine:
            return .cpuAndNeuralEngine
        case .all:
            return .all
        }
    }

    public func loadFunction(
        artifact: VoiceBundleManifest.ArtifactSpec,
        bundleURL: URL,
        functionName: String,
        computeUnits: ComputeUnitPreference
    ) throws -> CoreMLCompiledFunction {
        let resolved = try resolveCompiledArtifactURL(artifact: artifact, bundleURL: bundleURL)
        let schema = try CoreMLMetadataParser.parse(
            compiledModelURL: resolved.compiledURL,
            sourcePackageURL: resolved.sourcePackageURL,
            requestedFunctionName: functionName
        )

        let config = MLModelConfiguration()
        config.computeUnits = Self.mlComputeUnits(for: computeUnits)
        if let resolvedName = schema.resolvedFunctionName {
            config.functionName = resolvedName
        }

        let model: MLModel
        do {
            model = try autoreleasepool {
                try MLModel(contentsOf: resolved.compiledURL, configuration: config)
            }
        } catch {
            throw GSVError.backendFailure(
                "Failed to load Core ML model '\(artifact.path)' function '\(functionName)': \(error.localizedDescription)"
            )
        }

        try validateDescription(model.modelDescription, against: schema, functionName: functionName)

        if !schema.stateNames.isEmpty || (artifact.state != nil && !model.modelDescription.stateDescriptionsByName.isEmpty) {
            let stateNames = schema.stateNames.isEmpty
                ? model.modelDescription.stateDescriptionsByName.keys.sorted()
                : schema.stateNames
            let cacheKey = resolved.compiledURL.standardizedFileURL.path
            cacheLock.withLock { state in
                Self.pruneDeadStateModelsLocked(&state)
                if state.stateModels[cacheKey]?.model == nil {
                    state.stateModels[cacheKey] = WeakStateModelEntry(model: model, stateNames: stateNames)
                }
            }
        }

        return CoreMLCompiledFunction(
            model: model,
            functionName: functionName,
            estimatedMemoryBytes: max(1024, artifact.bytes),
            inputNames: schema.inputNames,
            outputNames: schema.outputNames,
            stateNames: schema.stateNames
        )
    }

    public func makeState(
        artifact: VoiceBundleManifest.ArtifactSpec,
        bundleURL: URL,
        capacity: Int,
        dtype: StateDType
    ) throws -> CoreMLKVState {
        _ = dtype
        let resolved = try resolveCompiledArtifactURL(artifact: artifact, bundleURL: bundleURL)
        let cacheKey = resolved.compiledURL.standardizedFileURL.path

        let cached: (model: MLModel, stateNames: [String])? = cacheLock.withLock { state in
            Self.pruneDeadStateModelsLocked(&state)
            guard let entry = state.stateModels[cacheKey], let liveModel = entry.model else {
                return nil
            }
            return (liveModel, entry.stateNames)
        }
        if let cached {
            let mlState = autoreleasepool { cached.model.makeState() }
            return CoreMLKVState(mlState: mlState, capacity: capacity, stateNames: cached.stateNames)
        }

        // Transient load inside autoreleasepool so ARC frees MLModel immediately when no function retains it.
        return try autoreleasepool {
            let preferredFn = artifact.functions?.contains("step") == true ? "step" : artifact.functions?.first
            let stateInfo = try CoreMLMetadataParser.parseDefaultStateSchema(
                compiledModelURL: resolved.compiledURL,
                sourcePackageURL: resolved.sourcePackageURL,
                preferredFunctionName: preferredFn
            )
            let config = MLModelConfiguration()
            config.computeUnits = Self.mlComputeUnits(for: artifact.computeUnits)
            if let fnName = stateInfo.functionName {
                config.functionName = fnName
            }
            let model: MLModel
            do {
                model = try MLModel(contentsOf: resolved.compiledURL, configuration: config)
            } catch {
                throw GSVError.backendFailure(
                    "Failed to load Core ML model for state creation '\(artifact.path)': \(error.localizedDescription)"
                )
            }
            let descStateKeys = Set(model.modelDescription.stateDescriptionsByName.keys)
            let stateNames = stateInfo.stateNames.isEmpty ? descStateKeys.sorted() : stateInfo.stateNames
            for name in stateNames where !descStateKeys.contains(name) {
                throw GSVError.backendFailure("Core ML state '\(name)' missing from model description in '\(artifact.path)'")
            }
            let selected: (model: MLModel, stateNames: [String]) = cacheLock.withLock { state in
                Self.pruneDeadStateModelsLocked(&state)
                if let existing = state.stateModels[cacheKey], let liveModel = existing.model {
                    return (liveModel, existing.stateNames)
                }
                state.stateModels[cacheKey] = WeakStateModelEntry(model: model, stateNames: stateNames)
                return (model, stateNames)
            }
            let mlState = selected.model.makeState()
            return CoreMLKVState(mlState: mlState, capacity: capacity, stateNames: selected.stateNames)
        }
    }

    public func makeTensor(shape: [Int], dtype: TensorDType) throws -> CoreMLTensor {
        _ = try CoreMLTensor.validatedElementCount(for: shape)
        let mlType = try CoreMLTensor.mlDataType(for: dtype)
        let nsShape = shape.map { NSNumber(value: $0) }
        let array: MLMultiArray
        do {
            array = try MLMultiArray(shape: nsShape, dataType: mlType)
        } catch {
            throw GSVError.backendFailure("Failed to allocate MLMultiArray \(shape) (\(dtype.rawValue)): \(error.localizedDescription)")
        }
        return CoreMLTensor(multiArray: array, dtype: dtype)
    }

    public func makeTensorWrappingHostBuffer(
        shape: [Int],
        dtype: TensorDType,
        baseAddress: UnsafeMutableRawPointer,
        byteCount: Int
    ) throws -> CoreMLTensor {
        let elementCount = try CoreMLTensor.validatedElementCount(for: shape)
        let requiredBytes = elementCount * dtype.byteSize
        guard byteCount >= requiredBytes else {
            throw GSVError.invalidTensorShape("Host buffer byteCount \(byteCount) < required \(requiredBytes) for \(shape) \(dtype.rawValue)")
        }
        let mlType = try CoreMLTensor.mlDataType(for: dtype)
        let nsShape = shape.map { NSNumber(value: $0) }
        let nsStrides = CoreMLTensor.cContiguousStrides(for: shape).map { NSNumber(value: $0) }
        let array: MLMultiArray
        do {
            array = try MLMultiArray(
                dataPointer: baseAddress,
                shape: nsShape,
                dataType: mlType,
                strides: nsStrides,
                deallocator: nil
            )
        } catch {
            throw GSVError.backendFailure("Failed to wrap host buffer as MLMultiArray \(shape): \(error.localizedDescription)")
        }
        return CoreMLTensor(multiArray: array, dtype: dtype)
    }

    public func writeInt32(_ source: UnsafeBufferPointer<Int32>, into tensor: inout CoreMLTensor) throws {
        try CoreMLTensor.writeInt32(source, into: tensor)
    }

    public func writeFloat32(_ source: UnsafeBufferPointer<Float>, into tensor: inout CoreMLTensor) throws {
        try CoreMLTensor.writeFloat32(source, into: tensor)
    }

    public func readFloat32(from tensor: CoreMLTensor, into destination: UnsafeMutableBufferPointer<Float>) throws -> Int {
        try CoreMLTensor.readFloat32(from: tensor, into: destination)
    }

    public func copyFrameWindow(
        from source: CoreMLTensor,
        axis: Int,
        startFrame: Int,
        frameCount: Int,
        into destination: inout CoreMLTensor
    ) throws {
        try CoreMLTensor.copyFrameWindow(
            from: source,
            axis: axis,
            startFrame: startFrame,
            frameCount: frameCount,
            into: destination
        )
    }

    // MARK: - Artifact Compilation & Validation

    private func resolveCompiledArtifactURL(
        artifact: VoiceBundleManifest.ArtifactSpec,
        bundleURL: URL
    ) throws -> (compiledURL: URL, sourcePackageURL: URL?) {
        let artifactURL = bundleURL.appendingPathComponent(artifact.path).standardizedFileURL
        guard FileManager.default.fileExists(atPath: artifactURL.path) else {
            throw GSVError.backendFailure("Core ML artifact not found at \(artifactURL.path)")
        }

        switch artifact.format {
        case .mlmodelc:
            return (artifactURL, nil)

        case .mlpackage:
            let key = artifactURL.path
            enum Lookup {
                case hit(URL)
                case wait(InFlightCompilation)
            }

            let lookup: Lookup = cacheLock.withLock { state in
                if let cached = state.compiledPackages[key] {
                    if FileManager.default.fileExists(atPath: cached.path) {
                        return .hit(cached)
                    }
                    state.compiledPackages.removeValue(forKey: key)
                }
                if let existing = state.inFlightCompilations[key] {
                    return .wait(existing)
                }
                let inFlight = InFlightCompilation {
                    self.compileAndStagePackage(at: artifactURL, cacheKey: key)
                }
                state.inFlightCompilations[key] = inFlight
                return .wait(inFlight)
            }

            switch lookup {
            case .hit(let cached):
                return (cached, artifactURL)
            case .wait(let inFlight):
                guard let outcome = inFlight.wait() else {
                    throw GSVError.backendFailure(
                        "Core ML compilation returned no result for '\(artifactURL.lastPathComponent)'"
                    )
                }
                switch outcome {
                case .success(let finalURL):
                    return (finalURL, artifactURL)
                case .failure(let error):
                    throw error
                }
            }

        case .aimodel, .aimodelc:
            throw GSVError.backendFailure("CoreMLBackend does not support artifact format '\(artifact.format.rawValue)'")
        }
    }

    private func compileAndStagePackage(at artifactURL: URL, cacheKey: String) -> Result<URL, any Error> {
        cacheLock.withLock { $0.packageCompilationCount += 1 }
        do {
            let compiledTempURL = try packageCompiler(artifactURL)
            let stagingDir = FileManager.default.temporaryDirectory
                .appendingPathComponent("gsv-coreml-cache-\(UUID().uuidString)", isDirectory: true)
            let stableURL = stagingDir.appendingPathComponent(compiledTempURL.lastPathComponent, isDirectory: true)
            do {
                try FileManager.default.createDirectory(at: stagingDir, withIntermediateDirectories: true)
                try FileManager.default.moveItem(at: compiledTempURL, to: stableURL)
            } catch {
                try? FileManager.default.removeItem(at: compiledTempURL)
                try? FileManager.default.removeItem(at: stagingDir)
                throw GSVError.backendFailure("Failed to stage compiled Core ML package: \(error.localizedDescription)")
            }
            let finalURL = cacheLock.withLock { state -> URL in
                defer { state.inFlightCompilations.removeValue(forKey: cacheKey) }
                if let existing = state.compiledPackages[cacheKey],
                   FileManager.default.fileExists(atPath: existing.path) {
                    try? FileManager.default.removeItem(at: stagingDir)
                    return existing
                }
                state.compiledPackages[cacheKey] = stableURL
                state.ownedTempDirectories.append(stagingDir)
                return stableURL
            }
            return .success(finalURL)
        } catch {
            cacheLock.withLock { state in
                _ = state.inFlightCompilations.removeValue(forKey: cacheKey)
            }
            return .failure(error)
        }
    }

    private static func compileModelSync(at packageURL: URL) throws -> URL {
        let semaphore = DispatchSemaphore(value: 0)
        let box = OSAllocatedUnfairLock<Result<URL, any Error>?>(initialState: nil)
        MLModel.compileModel(at: packageURL) { result in
            box.withLock { $0 = result }
            semaphore.signal()
        }
        semaphore.wait()
        guard let result = box.withLock({ $0 }) else {
            throw GSVError.backendFailure("Core ML compilation returned no result for \(packageURL.lastPathComponent)")
        }
        switch result {
        case .success(let url):
            return url
        case .failure(let error):
            throw GSVError.backendFailure("Core ML compilation failed for '\(packageURL.lastPathComponent)': \(error.localizedDescription)")
        }
    }

    private func validateDescription(
        _ description: MLModelDescription,
        against schema: CoreMLFunctionSchema,
        functionName: String
    ) throws {
        let modelInputs = Set(description.inputDescriptionsByName.keys)
        let schemaInputs = Set(schema.inputNames)
        if modelInputs != schemaInputs {
            throw GSVError.backendFailure(
                "Input schema mismatch for '\(functionName)': metadata=\(schema.inputNames), modelDescription=\(modelInputs.sorted())"
            )
        }

        let modelOutputs = Set(description.outputDescriptionsByName.keys)
        let schemaOutputs = Set(schema.outputNames)
        if modelOutputs != schemaOutputs {
            throw GSVError.backendFailure(
                "Output schema mismatch for '\(functionName)': metadata=\(schema.outputNames), modelDescription=\(modelOutputs.sorted())"
            )
        }

        let modelStates = Set(description.stateDescriptionsByName.keys)
        let schemaStates = Set(schema.stateNames)
        if modelStates != schemaStates {
            throw GSVError.backendFailure(
                "State schema mismatch for '\(functionName)': metadata=\(schema.stateNames), modelDescription=\(modelStates.sorted())"
            )
        }
    }

    private static func pruneDeadStateModelsLocked(_ state: inout CacheState) {
        state.stateModels = state.stateModels.filter { $0.value.model != nil }
    }
}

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

    private struct CacheState {
        var compiledPackages: [String: URL] = [:]
        var ownedTempDirectories: [URL] = []
        var stateModels: [String: (model: MLModel, stateNames: [String])] = [:]
    }

    private let cacheLock = OSAllocatedUnfairLock(initialState: CacheState())

    public init() {}

    deinit {
        let dirs = cacheLock.withLock { $0.ownedTempDirectories }
        let fm = FileManager.default
        for dir in dirs {
            try? fm.removeItem(at: dir)
        }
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
            model = try MLModel(contentsOf: resolved.compiledURL, configuration: config)
        } catch {
            throw GSVError.backendFailure(
                "Failed to load Core ML model '\(artifact.path)' function '\(functionName)': \(error.localizedDescription)"
            )
        }

        try validateDescription(model.modelDescription, against: schema, functionName: functionName)

        if !schema.stateNames.isEmpty {
            let cacheKey = resolved.compiledURL.standardizedFileURL.path
            cacheLock.withLock { state in
                if state.stateModels[cacheKey] == nil {
                    state.stateModels[cacheKey] = (model, schema.stateNames)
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

        let cached: (model: MLModel, stateNames: [String])? = cacheLock.withLock { $0.stateModels[cacheKey] }
        let entry: (model: MLModel, stateNames: [String])
        if let cached {
            entry = cached
        } else {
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
            entry = cacheLock.withLock { state in
                if let existing = state.stateModels[cacheKey] {
                    return existing
                }
                state.stateModels[cacheKey] = (model, stateNames)
                return (model, stateNames)
            }
        }

        let mlState = entry.model.makeState()
        return CoreMLKVState(mlState: mlState, capacity: capacity, stateNames: entry.stateNames)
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
            if let cached = cacheLock.withLock({ $0.compiledPackages[key] }),
               FileManager.default.fileExists(atPath: cached.path) {
                return (cached, artifactURL)
            }
            let compiledTempURL = try Self.compileModelSync(at: artifactURL)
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
            let finalURL = cacheLock.withLock { state in
                if let existing = state.compiledPackages[key],
                   FileManager.default.fileExists(atPath: existing.path) {
                    try? FileManager.default.removeItem(at: stagingDir)
                    return existing
                }
                state.compiledPackages[key] = stableURL
                state.ownedTempDirectories.append(stagingDir)
                return stableURL
            }
            return (finalURL, artifactURL)

        case .aimodel, .aimodelc:
            throw GSVError.backendFailure("CoreMLBackend does not support artifact format '\(artifact.format.rawValue)'")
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
}

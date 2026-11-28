@preconcurrency import CoreML
import Foundation
import GSVRuntime
import os

internal final class IndexedFeatureProvider: NSObject, MLFeatureProvider {
    let featureNames: Set<String>

    private let nameToIndex: [String: Int]
    private var slots: [MLFeatureValue?]

    init(orderedNames: [String]) {
        self.featureNames = Set(orderedNames)
        var map: [String: Int] = [:]
        map.reserveCapacity(orderedNames.count)
        for (idx, name) in orderedNames.enumerated() {
            map[name] = idx
        }
        self.nameToIndex = map
        self.slots = [MLFeatureValue?](repeating: nil, count: orderedNames.count)
        super.init()
    }

    @inline(__always)
    func setFeatureValue(_ value: MLFeatureValue, at index: Int) {
        slots[index] = value
    }

    func clearSlots() {
        for i in 0..<slots.count {
            slots[i] = nil
        }
    }

    var nonNilSlotCount: Int {
        slots.reduce(0) { $0 + ($1 != nil ? 1 : 0) }
    }

    func featureValue(for featureName: String) -> MLFeatureValue? {
        guard let idx = nameToIndex[featureName] else { return nil }
        return slots[idx]
    }
}

public final class CoreMLCompiledFunction: CompiledFunction, @unchecked Sendable {
    public typealias Tensor = CoreMLTensor
    public typealias State = CoreMLKVState

    private struct OutputConstraintSpec {
        let dataType: MLMultiArrayDataType?
        let staticShape: [Int]?
    }

    public let functionName: String
    public let estimatedMemoryBytes: Int
    public let inputNames: [String]
    public let outputNames: [String]
    public let stateNames: [String]

    private let model: MLModel
    private let outputConstraints: [OutputConstraintSpec]
    private let executionLock = OSAllocatedUnfairLock()
    private let provider: IndexedFeatureProvider
    private let options: MLPredictionOptions

    internal var retainedInputSlotCountForTesting: Int {
        executionLock.lock()
        defer { executionLock.unlock() }
        return provider.nonNilSlotCount
    }

    internal var boundOutputBackingCountForTesting: Int {
        executionLock.lock()
        defer { executionLock.unlock() }
        return options.outputBackings.count
    }

    internal init(
        model: MLModel,
        functionName: String,
        estimatedMemoryBytes: Int,
        inputNames: [String],
        outputNames: [String],
        stateNames: [String]
    ) {
        self.model = model
        self.functionName = functionName
        self.estimatedMemoryBytes = estimatedMemoryBytes
        self.inputNames = inputNames
        self.outputNames = outputNames
        self.stateNames = stateNames

        let outDescs = model.modelDescription.outputDescriptionsByName
        self.outputConstraints = outputNames.map { name in
            guard let constraint = outDescs[name]?.multiArrayConstraint else {
                return OutputConstraintSpec(dataType: nil, staticShape: nil)
            }
            let shape = constraint.shape.map(\.intValue)
            let isStatic = !shape.isEmpty && constraint.shapeConstraint.type == .unspecified
            return OutputConstraintSpec(
                dataType: constraint.dataType,
                staticShape: isStatic ? shape : nil
            )
        }

        self.provider = IndexedFeatureProvider(orderedNames: inputNames)
        self.options = MLPredictionOptions()
    }

    public func invoke(
        inputs: borrowing [CoreMLTensor],
        state: CoreMLKVState?,
        outputs: inout [CoreMLTensor]
    ) throws {
        guard inputs.count == inputNames.count else {
            throw GSVError.invalidTensorShape(
                "Function '\(functionName)' expects \(inputNames.count) inputs (\(inputNames)), got \(inputs.count)"
            )
        }
        let mlState: MLState?
        if let state {
            mlState = try state.activeMLState()
        } else if !stateNames.isEmpty {
            throw GSVError.backendFailure("Stateful Core ML function '\(functionName)' requires a StateHandle")
        } else {
            mlState = nil
        }

        let populateOutputs = outputs.isEmpty
        if !populateOutputs && outputs.count != outputNames.count {
            throw GSVError.invalidTensorShape(
                "Function '\(functionName)' expects \(outputNames.count) outputs (\(outputNames)), got \(outputs.count)"
            )
        }

        // Explicit lock/unlock avoids @Sendable closure captures of `borrowing` inputs / `inout` outputs.
        executionLock.lock()
        defer { executionLock.unlock() }

        for i in 0..<inputs.count {
            provider.setFeatureValue(inputs[i].featureValue, at: i)
        }

        try autoreleasepool {
            defer {
                // Clear slots and outputBackings inside the autoreleasepool before unlocking so
                // caller-owned MLMultiArray buffers are never retained after invoke returns.
                provider.clearSlots()
                options.outputBackings = [:]
            }

            if !populateOutputs {
                var backings: [String: Any] = [:]
                backings.reserveCapacity(outputs.count)
                for i in 0..<outputs.count {
                    let array = outputs[i].multiArray
                    let constraint = outputConstraints[i]
                    let dtypeMatches = constraint.dataType == nil || constraint.dataType == array.dataType
                    let shapeMatches = constraint.staticShape == nil || constraint.staticShape == outputs[i].shape
                    if dtypeMatches && shapeMatches {
                        backings[outputNames[i]] = array
                    }
                }
                options.outputBackings = backings
            }

            let result: any MLFeatureProvider
            do {
                if let mlState {
                    result = try model.prediction(from: provider, using: mlState, options: options)
                } else {
                    result = try model.prediction(from: provider, options: options)
                }
            } catch {
                throw GSVError.backendFailure("Core ML prediction failed in '\(functionName)': \(error.localizedDescription)")
            }

            if populateOutputs {
                outputs.reserveCapacity(outputNames.count)
                for name in outputNames {
                    guard let array = result.featureValue(for: name)?.multiArrayValue else {
                        throw GSVError.backendFailure("Core ML output '\(name)' missing or not an MLMultiArray in '\(functionName)'")
                    }
                    outputs.append(try CoreMLTensor(multiArray: array))
                }
            } else {
                for i in 0..<outputNames.count {
                    let name = outputNames[i]
                    guard let returned = result.featureValue(for: name)?.multiArrayValue else {
                        throw GSVError.backendFailure("Core ML output '\(name)' missing or not an MLMultiArray in '\(functionName)'")
                    }
                    if returned !== outputs[i].multiArray {
                        try CoreMLTensor.copyAllElements(from: returned, into: outputs[i])
                    }
                }
            }
        }
    }
}

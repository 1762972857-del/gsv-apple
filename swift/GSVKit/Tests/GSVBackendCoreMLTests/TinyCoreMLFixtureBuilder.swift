import Foundation

enum TinyCoreMLFixtureBuilder {
    private static let arrayTypeFloat32: UInt64 = 65568
    private static let arrayTypeFloat16: UInt64 = 65552
    private static let milTypeFloat32: UInt64 = 11
    private static let milTypeFloat16: UInt64 = 10

    static func writeSingleFunctionAddPackage(at packageURL: URL) throws {
        let modelBytes = buildSingleAddModelProto()
        try writeMLPackage(modelBytes: modelBytes, at: packageURL)
    }

    static func writeStatefulMultifunctionPackage(at packageURL: URL) throws {
        let modelBytes = buildStatefulMultifunctionProto()
        try writeMLPackage(modelBytes: modelBytes, at: packageURL)
    }

    private static func writeMLPackage(modelBytes: Data, at packageURL: URL) throws {
        let fm = FileManager.default
        let dataDir = packageURL.appendingPathComponent("Data/com.apple.CoreML", isDirectory: true)
        let weightsDir = dataDir.appendingPathComponent("weights", isDirectory: true)
        try fm.createDirectory(at: weightsDir, withIntermediateDirectories: true)
        try modelBytes.write(to: dataDir.appendingPathComponent("model.mlmodel"))

        let manifest = """
        {
            "fileFormatVersion": "1.0.0",
            "itemInfoEntries": {
                "B33E0807-CAD6-4F42-B8F9-702E12746562": {
                    "author": "com.apple.CoreML",
                    "description": "CoreML Model Weights",
                    "name": "weights",
                    "path": "com.apple.CoreML/weights"
                },
                "F17267AB-8E54-464F-AC39-9EB557101E64": {
                    "author": "com.apple.CoreML",
                    "description": "CoreML Model Specification",
                    "name": "model.mlmodel",
                    "path": "com.apple.CoreML/model.mlmodel"
                }
            },
            "rootModelIdentifier": "F17267AB-8E54-464F-AC39-9EB557101E64"
        }
        """
        try Data(manifest.utf8).write(to: packageURL.appendingPathComponent("Manifest.json"))
    }

    // MARK: - Protobuf Builders

    private static func buildSingleAddModelProto() -> Data {
        let shape: [UInt64] = [1, 4]
        var desc = Data()
        // Intentionally non-alphabetical input order ("z_lhs", "a_rhs") to verify metadata.json ordering.
        appendMessage(&desc, field: 1, payload: featureDescription(name: "z_lhs", shape: shape, arrayType: arrayTypeFloat32))
        appendMessage(&desc, field: 1, payload: featureDescription(name: "a_rhs", shape: shape, arrayType: arrayTypeFloat32))
        appendMessage(&desc, field: 10, payload: featureDescription(name: "sum_out", shape: shape, arrayType: arrayTypeFloat32))

        let addOp = milOperation(
            type: "add",
            inputs: [("x", "z_lhs"), ("y", "a_rhs")],
            outputs: [milNamedTensor(name: "sum_out", shape: shape, milType: milTypeFloat32)]
        )
        let block = milBlock(outputs: ["sum_out"], operations: [addOp])
        let fn = milFunction(
            inputs: [
                milNamedTensor(name: "z_lhs", shape: shape, milType: milTypeFloat32),
                milNamedTensor(name: "a_rhs", shape: shape, milType: milTypeFloat32),
            ],
            opset: "CoreML8",
            block: block
        )

        var program = Data()
        appendVarint(&program, field: 1, value: 1)
        appendMapEntry(&program, field: 2, key: "main", value: fn)

        var model = Data()
        appendVarint(&model, field: 1, value: 9)
        appendMessage(&model, field: 2, payload: desc)
        appendMessage(&model, field: 502, payload: program)
        return model
    }

    private static func buildStatefulMultifunctionProto() -> Data {
        let shape: [UInt64] = [1, 4]

        var fnAccumDesc = Data()
        appendString(&fnAccumDesc, field: 1, value: "fn_accum")
        appendMessage(&fnAccumDesc, field: 2, payload: featureDescription(name: "x_in", shape: shape, arrayType: arrayTypeFloat16))
        appendMessage(&fnAccumDesc, field: 3, payload: featureDescription(name: "y_accum", shape: shape, arrayType: arrayTypeFloat16))
        appendMessage(&fnAccumDesc, field: 6, payload: stateFeatureDescription(name: "k_cache", shape: shape, arrayType: arrayTypeFloat16))

        var fnScaleDesc = Data()
        appendString(&fnScaleDesc, field: 1, value: "fn_scale")
        appendMessage(&fnScaleDesc, field: 2, payload: featureDescription(name: "scale_in", shape: shape, arrayType: arrayTypeFloat16))
        appendMessage(&fnScaleDesc, field: 3, payload: featureDescription(name: "y_scale", shape: shape, arrayType: arrayTypeFloat16))
        appendMessage(&fnScaleDesc, field: 6, payload: stateFeatureDescription(name: "k_cache", shape: shape, arrayType: arrayTypeFloat16))

        var desc = Data()
        appendMessage(&desc, field: 20, payload: fnAccumDesc)
        appendMessage(&desc, field: 20, payload: fnScaleDesc)
        appendString(&desc, field: 21, value: "fn_accum")

        // fn_accum: read k_cache -> add(x_in, prev) -> write k_cache -> return y_accum
        let accumOps = [
            milOperation(
                type: "read_state",
                inputs: [("input", "k_cache")],
                outputs: [milNamedTensor(name: "prev", shape: shape, milType: milTypeFloat16)]
            ),
            milOperation(
                type: "add",
                inputs: [("x", "x_in"), ("y", "prev")],
                outputs: [milNamedTensor(name: "y_accum", shape: shape, milType: milTypeFloat16)]
            ),
            milOperation(
                type: "write_state",
                inputs: [("input", "k_cache"), ("data", "y_accum")],
                outputs: []
            ),
        ]
        let fnAccum = milFunction(
            inputs: [
                milNamedTensor(name: "x_in", shape: shape, milType: milTypeFloat16),
                milNamedState(name: "k_cache", shape: shape, milType: milTypeFloat16),
            ],
            opset: "CoreML8",
            block: milBlock(outputs: ["y_accum"], operations: accumOps)
        )

        // fn_scale: read k_cache -> mul(scale_in, cur) -> return y_scale
        let scaleOps = [
            milOperation(
                type: "read_state",
                inputs: [("input", "k_cache")],
                outputs: [milNamedTensor(name: "cur", shape: shape, milType: milTypeFloat16)]
            ),
            milOperation(
                type: "mul",
                inputs: [("x", "scale_in"), ("y", "cur")],
                outputs: [milNamedTensor(name: "y_scale", shape: shape, milType: milTypeFloat16)]
            ),
        ]
        let fnScale = milFunction(
            inputs: [
                milNamedTensor(name: "scale_in", shape: shape, milType: milTypeFloat16),
                milNamedState(name: "k_cache", shape: shape, milType: milTypeFloat16),
            ],
            opset: "CoreML8",
            block: milBlock(outputs: ["y_scale"], operations: scaleOps)
        )

        var program = Data()
        appendVarint(&program, field: 1, value: 1)
        appendMapEntry(&program, field: 2, key: "fn_accum", value: fnAccum)
        appendMapEntry(&program, field: 2, key: "fn_scale", value: fnScale)

        var model = Data()
        appendVarint(&model, field: 1, value: 9)
        appendMessage(&model, field: 2, payload: desc)
        appendMessage(&model, field: 502, payload: program)
        return model
    }

    private static func arrayFeatureType(shape: [UInt64], arrayType: UInt64) -> Data {
        var arr = Data()
        for dim in shape {
            appendVarint(&arr, field: 1, value: dim)
        }
        appendVarint(&arr, field: 2, value: arrayType)
        return arr
    }

    private static func featureDescription(name: String, shape: [UInt64], arrayType: UInt64) -> Data {
        var ftype = Data()
        appendMessage(&ftype, field: 5, payload: arrayFeatureType(shape: shape, arrayType: arrayType))
        var desc = Data()
        appendString(&desc, field: 1, value: name)
        appendMessage(&desc, field: 3, payload: ftype)
        return desc
    }

    private static func stateFeatureDescription(name: String, shape: [UInt64], arrayType: UInt64) -> Data {
        var st = Data()
        appendMessage(&st, field: 1, payload: arrayFeatureType(shape: shape, arrayType: arrayType))
        var ftype = Data()
        appendMessage(&ftype, field: 8, payload: st)
        var desc = Data()
        appendString(&desc, field: 1, value: name)
        appendMessage(&desc, field: 3, payload: ftype)
        return desc
    }

    private static func milTensorValueType(shape: [UInt64], milType: UInt64) -> Data {
        var tensor = Data()
        appendVarint(&tensor, field: 1, value: milType)
        appendVarint(&tensor, field: 2, value: UInt64(shape.count))
        for dim in shape {
            var constDim = Data()
            appendVarint(&constDim, field: 1, value: dim)
            var dimMsg = Data()
            appendMessage(&dimMsg, field: 1, payload: constDim)
            appendMessage(&tensor, field: 3, payload: dimMsg)
        }
        var vt = Data()
        appendMessage(&vt, field: 1, payload: tensor)
        return vt
    }

    private static func milNamedTensor(name: String, shape: [UInt64], milType: UInt64) -> Data {
        var nvt = Data()
        appendString(&nvt, field: 1, value: name)
        appendMessage(&nvt, field: 2, payload: milTensorValueType(shape: shape, milType: milType))
        return nvt
    }

    private static func milNamedState(name: String, shape: [UInt64], milType: UInt64) -> Data {
        var st = Data()
        appendMessage(&st, field: 1, payload: milTensorValueType(shape: shape, milType: milType))
        var vt = Data()
        appendMessage(&vt, field: 5, payload: st)
        var nvt = Data()
        appendString(&nvt, field: 1, value: name)
        appendMessage(&nvt, field: 2, payload: vt)
        return nvt
    }

    private static func milOperation(type: String, inputs: [(String, String)], outputs: [Data]) -> Data {
        var op = Data()
        appendString(&op, field: 1, value: type)
        for (paramName, argName) in inputs {
            var binding = Data()
            appendString(&binding, field: 1, value: argName)
            var arg = Data()
            appendMessage(&arg, field: 1, payload: binding)
            appendMapEntry(&op, field: 2, key: paramName, value: arg)
        }
        for out in outputs {
            appendMessage(&op, field: 3, payload: out)
        }
        return op
    }

    private static func milBlock(outputs: [String], operations: [Data]) -> Data {
        var block = Data()
        for out in outputs {
            appendString(&block, field: 2, value: out)
        }
        for op in operations {
            appendMessage(&block, field: 3, payload: op)
        }
        return block
    }

    private static func milFunction(inputs: [Data], opset: String, block: Data) -> Data {
        var fn = Data()
        for inp in inputs {
            appendMessage(&fn, field: 1, payload: inp)
        }
        appendString(&fn, field: 2, value: opset)
        appendMapEntry(&fn, field: 3, key: opset, value: block)
        return fn
    }

    private static func appendRawVarint(_ data: inout Data, _ value: UInt64) {
        var v = value
        while v >= 0x80 {
            data.append(UInt8((v & 0x7F) | 0x80))
            v >>= 7
        }
        data.append(UInt8(v))
    }

    private static func appendVarint(_ data: inout Data, field: UInt64, value: UInt64) {
        appendRawVarint(&data, (field << 3) | 0)
        appendRawVarint(&data, value)
    }

    private static func appendMessage(_ data: inout Data, field: UInt64, payload: Data) {
        appendRawVarint(&data, (field << 3) | 2)
        appendRawVarint(&data, UInt64(payload.count))
        data.append(payload)
    }

    private static func appendString(_ data: inout Data, field: UInt64, value: String) {
        appendMessage(&data, field: field, payload: Data(value.utf8))
    }

    private static func appendMapEntry(_ data: inout Data, field: UInt64, key: String, value: Data) {
        var entry = Data()
        appendString(&entry, field: 1, value: key)
        appendMessage(&entry, field: 2, payload: value)
        appendMessage(&data, field: field, payload: entry)
    }
}

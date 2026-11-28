@preconcurrency import CoreML
import Foundation
@testable import GSVBackendCoreML
import GSVRuntime
import os
import XCTest

final class GSVBackendCoreMLTests: XCTestCase {
    private let backend = CoreMLBackend()

    private func makeTempDirectory() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("gsv-coreml-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock {
            try? FileManager.default.removeItem(at: dir)
        }
        return dir
    }

    private func makeArtifactSpec(
        path: String,
        format: ArtifactFormat,
        computeUnits: ComputeUnitPreference = .cpuOnly,
        functions: [String]? = nil
    ) throws -> VoiceBundleManifest.ArtifactSpec {
        var dict: [String: Any] = [
            "path": path,
            "format": format.rawValue,
            "sha256": String(repeating: "0", count: 64),
            "bytes": 4096,
            "precision": WeightPrecision.fp32.rawValue,
            "compute_units": computeUnits.rawValue,
        ]
        if let functions {
            dict["functions"] = functions
        }
        let data = try JSONSerialization.data(withJSONObject: dict)
        return try JSONDecoder().decode(VoiceBundleManifest.ArtifactSpec.self, from: data)
    }

    // MARK: - Backend Metadata & Capabilities

    func testBackendIdentityAndComputeUnitMapping() {
        XCTAssertEqual(CoreMLBackend.backendID, .coreml)
        XCTAssertEqual(CoreMLBackend.capabilities, [.statefulKV, .multifunction, .outputBackings])
        XCTAssertEqual(CoreMLBackend.mlComputeUnits(for: .cpuOnly), .cpuOnly)
        XCTAssertEqual(CoreMLBackend.mlComputeUnits(for: .cpuAndGPU), .cpuAndGPU)
        XCTAssertEqual(CoreMLBackend.mlComputeUnits(for: .cpuAndNeuralEngine), .cpuAndNeuralEngine)
        XCTAssertEqual(CoreMLBackend.mlComputeUnits(for: .all), .all)
    }

    // MARK: - CoreMLTensor Stride-Aware Read/Write

    func testContiguousInt32AndFloat32RoundTrip() throws {
        var i32 = try backend.makeTensor(shape: [1, 6], dtype: .int32)
        XCTAssertEqual(i32.shape, [1, 6])
        XCTAssertEqual(i32.dtype, .int32)
        XCTAssertTrue(i32.isCContiguous)
        XCTAssertEqual(i32.byteCount, 6 * 4)

        let intValues: [Int32] = [10, -20, 30, 40]
        try intValues.withUnsafeBufferPointer { buf in
            try backend.writeInt32(buf, into: &i32)
        }
        i32.multiArray.withUnsafeBytes { raw in
            let ptr = raw.baseAddress!.assumingMemoryBound(to: Int32.self)
            for i in 0..<intValues.count {
                XCTAssertEqual(ptr[i], intValues[i])
            }
        }

        var f32 = try backend.makeTensor(shape: [2, 3], dtype: .float32)
        let floats: [Float] = [1.5, -2.25, 0.0, 4.75, -8.5, 16.125]
        try floats.withUnsafeBufferPointer { buf in
            try backend.writeFloat32(buf, into: &f32)
        }
        var out = [Float](repeating: 0, count: 6)
        let count = try out.withUnsafeMutableBufferPointer { dst in
            try backend.readFloat32(from: f32, into: dst)
        }
        XCTAssertEqual(count, 6)
        XCTAssertEqual(out, floats)

        XCTAssertThrowsError(try backend.makeTensor(shape: [1, 4], dtype: .int64))
    }

    func testNonContiguousPaddedStridesReadWriteAndFloat16Widening() throws {
        // Padded row-aligned Float32 tensor: shape [1, 3, 4], strides [64, 16, 1]
        let paddedF32Array = MLMultiArray(shape: [1, 3, 4], dataType: .float32, strides: [64, 16, 1])
        let sentinelF32: Float = -999.0
        paddedF32Array.withUnsafeMutableBytes { raw, _ in
            let ptr = raw.baseAddress!.assumingMemoryBound(to: Float.self)
            for i in 0..<(raw.count / MemoryLayout<Float>.stride) {
                ptr[i] = sentinelF32
            }
        }
        var paddedF32 = try CoreMLTensor(multiArray: paddedF32Array)
        XCTAssertFalse(paddedF32.isCContiguous)
        XCTAssertEqual(paddedF32.strides, [64, 16, 1])

        let expectedF32: [Float] = (0..<12).map { Float($0) * 0.5 - 2.0 }
        try expectedF32.withUnsafeBufferPointer { buf in
            try backend.writeFloat32(buf, into: &paddedF32)
        }
        // Verify padding lanes were never overwritten.
        paddedF32.multiArray.withUnsafeBytes { raw in
            let ptr = raw.baseAddress!.assumingMemoryBound(to: Float.self)
            XCTAssertEqual(ptr[4], sentinelF32)
            XCTAssertEqual(ptr[15], sentinelF32)
            XCTAssertEqual(ptr[16], expectedF32[4])
            XCTAssertEqual(ptr[32 + 3], expectedF32[11])
        }
        var readBackF32 = [Float](repeating: 0, count: 12)
        let readCount = try readBackF32.withUnsafeMutableBufferPointer { dst in
            try backend.readFloat32(from: paddedF32, into: dst)
        }
        XCTAssertEqual(readCount, 12)
        XCTAssertEqual(readBackF32, expectedF32)

        // Non-unit inner stride Float16 tensor: shape [2, 3], strides [12, 2]
        let paddedF16Array = MLMultiArray(shape: [2, 3], dataType: .float16, strides: [12, 2])
        var paddedF16 = try CoreMLTensor(multiArray: paddedF16Array)
        XCTAssertFalse(paddedF16.isCContiguous)
        XCTAssertEqual(paddedF16.dtype, .float16)

        let expectedF16: [Float] = [0.5, -1.25, 3.5, 0.0, -4.75, 12.25]
        try expectedF16.withUnsafeBufferPointer { buf in
            try backend.writeFloat32(buf, into: &paddedF16)
        }
        var widened = [Float](repeating: 0, count: 6)
        let widenedCount = try widened.withUnsafeMutableBufferPointer { dst in
            try backend.readFloat32(from: paddedF16, into: dst)
        }
        XCTAssertEqual(widenedCount, 6)
        for i in 0..<expectedF16.count {
            XCTAssertEqual(widened[i], expectedF16[i], accuracy: 1e-3)
        }

        // Non-contiguous Int32 tensor with partial prefix write: shape [2, 4], strides [8, 1]
        let paddedI32Array = MLMultiArray(shape: [2, 4], dataType: .int32, strides: [8, 1])
        var paddedI32 = try CoreMLTensor(multiArray: paddedI32Array)
        let prefix: [Int32] = [1, 2, 3, 4, 5]
        try prefix.withUnsafeBufferPointer { buf in
            try backend.writeInt32(buf, into: &paddedI32)
        }
        paddedI32.multiArray.withUnsafeBytes { raw in
            let ptr = raw.baseAddress!.assumingMemoryBound(to: Int32.self)
            XCTAssertEqual(ptr[0], 1)
            XCTAssertEqual(ptr[3], 4)
            XCTAssertEqual(ptr[8], 5)
        }
    }

    func testCopyFrameWindowAxis2ContiguousPaddedAndCrossPrecision() throws {
        // Source [1, 2, 5] with padded row stride [64, 16, 1]
        let srcArr = MLMultiArray(shape: [1, 2, 5], dataType: .float32, strides: [64, 16, 1])
        var src = try CoreMLTensor(multiArray: srcArr)
        let srcVals: [Float] = [
            1, 2, 3, 4, 5,       // channel 0
            10, 20, 30, 40, 50,  // channel 1
        ]
        try srcVals.withUnsafeBufferPointer { try backend.writeFloat32($0, into: &src) }

        // Destination [1, 2, 4] with padded stride [32, 8, 1]
        let dstArr = MLMultiArray(shape: [1, 2, 4], dataType: .float32, strides: [32, 8, 1])
        var dst = try CoreMLTensor(multiArray: dstArr)

        // Left halo (startFrame = -2): [0, 0, 1, 2] and [0, 0, 10, 20]
        try backend.copyFrameWindow(from: src, axis: 2, startFrame: -2, frameCount: 4, into: &dst)
        var out = [Float](repeating: -1, count: 8)
        _ = try out.withUnsafeMutableBufferPointer { try backend.readFloat32(from: dst, into: $0) }
        XCTAssertEqual(out, [0, 0, 1, 2, 0, 0, 10, 20])

        // Right halo (startFrame = 3): [4, 5, 0, 0] and [40, 50, 0, 0]
        try backend.copyFrameWindow(from: src, axis: 2, startFrame: 3, frameCount: 4, into: &dst)
        _ = try out.withUnsafeMutableBufferPointer { try backend.readFloat32(from: dst, into: $0) }
        XCTAssertEqual(out, [4, 5, 0, 0, 40, 50, 0, 0])

        // Fully out of bounds (startFrame = 10): all zeros
        try backend.copyFrameWindow(from: src, axis: 2, startFrame: 10, frameCount: 4, into: &dst)
        _ = try out.withUnsafeMutableBufferPointer { try backend.readFloat32(from: dst, into: $0) }
        XCTAssertEqual(out, [0, 0, 0, 0, 0, 0, 0, 0])

        // Cross-precision copy: Float16 source -> Float32 destination
        var srcF16 = try backend.makeTensor(shape: [1, 2, 5], dtype: .float16)
        try srcVals.withUnsafeBufferPointer { try backend.writeFloat32($0, into: &srcF16) }
        var dstF32 = try backend.makeTensor(shape: [1, 2, 4], dtype: .float32)
        try backend.copyFrameWindow(from: srcF16, axis: 2, startFrame: 1, frameCount: 4, into: &dstF32)
        _ = try out.withUnsafeMutableBufferPointer { try backend.readFloat32(from: dstF32, into: $0) }
        XCTAssertEqual(out, [2, 3, 4, 5, 20, 30, 40, 50])
    }

    func testMakeTensorWrappingHostBufferZeroCopyMutation() throws {
        var hostBuffer: [Float] = [1.0, 2.0, 3.0, 4.0]
        try hostBuffer.withUnsafeMutableBytes { raw in
            var wrapped = try backend.makeTensorWrappingHostBuffer(
                shape: [1, 4],
                dtype: .float32,
                baseAddress: raw.baseAddress!,
                byteCount: raw.count
            )
            XCTAssertTrue(wrapped.isCContiguous)
            XCTAssertEqual(wrapped.byteCount, 16)

            // Host write is visible directly through wrapped tensor.
            raw.baseAddress!.assumingMemoryBound(to: Float.self)[2] = 42.5
            var readBuf = [Float](repeating: 0, count: 4)
            _ = try readBuf.withUnsafeMutableBufferPointer { try backend.readFloat32(from: wrapped, into: $0) }
            XCTAssertEqual(readBuf, [1.0, 2.0, 42.5, 4.0])

            // Tensor write mutates host buffer in place with zero copy.
            let updated: [Float] = [9.0, 8.0, 7.0, 6.0]
            try updated.withUnsafeBufferPointer { try backend.writeFloat32($0, into: &wrapped) }
            let ptr = raw.baseAddress!.assumingMemoryBound(to: Float.self)
            XCTAssertEqual(ptr[0], 9.0)
            XCTAssertEqual(ptr[1], 8.0)
            XCTAssertEqual(ptr[2], 7.0)
            XCTAssertEqual(ptr[3], 6.0)

            // Insufficient byteCount throws invalidTensorShape.
            XCTAssertThrowsError(
                try backend.makeTensorWrappingHostBuffer(
                    shape: [1, 4],
                    dtype: .float32,
                    baseAddress: raw.baseAddress!,
                    byteCount: 8
                )
            )
        }
    }

    // MARK: - metadata.json Ordered Schema Parser

    func testMetadataParserSingleAndMultifunction() throws {
        let singleJSON = """
        [
          {
            "inputSchema": [
              { "name": "z_latent" },
              { "name": "a_mask" }
            ],
            "outputSchema": [
              { "name": "pcm_wave" }
            ],
            "stateSchema": []
          }
        ]
        """
        let singleSchema = try CoreMLMetadataParser.parse(
            metadataData: Data(singleJSON.utf8),
            requestedFunctionName: "main"
        )
        XCTAssertFalse(singleSchema.isMultifunction)
        XCTAssertNil(singleSchema.resolvedFunctionName)
        XCTAssertEqual(singleSchema.inputNames, ["z_latent", "a_mask"])
        XCTAssertEqual(singleSchema.outputNames, ["pcm_wave"])
        XCTAssertEqual(singleSchema.stateNames, [])

        let multiJSON = """
        [
          {
            "defaultFunctionName": "prefill_64",
            "functions": [
              {
                "name": "prefill_64",
                "inputSchema": [
                  { "name": "token_ids" },
                  { "name": "pos_ids" },
                  { "name": "is_audio" },
                  { "name": "attention_bias" },
                  { "name": "logit_pos" }
                ],
                "outputSchema": [
                  { "name": "logits" }
                ],
                "stateSchema": [
                  { "name": "k_cache" },
                  { "name": "v_cache" }
                ]
              },
              {
                "name": "step",
                "inputSchema": [
                  { "name": "token" },
                  { "name": "audio_pos" },
                  { "name": "cache_pos" }
                ],
                "outputSchema": [
                  { "name": "logits" }
                ],
                "stateSchema": [
                  { "name": "k_cache" },
                  { "name": "v_cache" }
                ]
              }
            ]
          }
        ]
        """
        let stepSchema = try CoreMLMetadataParser.parse(
            metadataData: Data(multiJSON.utf8),
            requestedFunctionName: "step"
        )
        XCTAssertTrue(stepSchema.isMultifunction)
        XCTAssertEqual(stepSchema.resolvedFunctionName, "step")
        XCTAssertEqual(stepSchema.inputNames, ["token", "audio_pos", "cache_pos"])
        XCTAssertEqual(stepSchema.outputNames, ["logits"])
        XCTAssertEqual(stepSchema.stateNames, ["k_cache", "v_cache"])

        XCTAssertThrowsError(
            try CoreMLMetadataParser.parse(
                metadataData: Data(multiJSON.utf8),
                requestedFunctionName: "nonexistent"
            )
        )

        let defaultState = try CoreMLMetadataParser.parseDefaultStateSchema(
            metadataData: Data(multiJSON.utf8),
            preferredFunctionName: "step"
        )
        XCTAssertEqual(defaultState.functionName, "step")
        XCTAssertEqual(defaultState.stateNames, ["k_cache", "v_cache"])
    }

    // MARK: - Real Core ML Execution Smoke Tests

    func testRealCoreMLSingleFunctionOutputBackingsAndDynamicDiscovery() throws {
        let dir = try makeTempDirectory()
        let pkgURL = dir.appendingPathComponent("add.mlpackage", isDirectory: true)
        try TinyCoreMLFixtureBuilder.writeSingleFunctionAddPackage(at: pkgURL)

        let artifact = try makeArtifactSpec(path: "add.mlpackage", format: .mlpackage, computeUnits: .cpuOnly)
        let fn = try backend.loadFunction(
            artifact: artifact,
            bundleURL: dir,
            functionName: "main",
            computeUnits: .cpuOnly
        )
        XCTAssertEqual(fn.inputNames, ["z_lhs", "a_rhs"])
        XCTAssertEqual(fn.outputNames, ["sum_out"])
        XCTAssertEqual(fn.stateNames, [])

        var lhs = try backend.makeTensor(shape: [1, 4], dtype: .float32)
        var rhs = try backend.makeTensor(shape: [1, 4], dtype: .float32)
        try [Float](arrayLiteral: 1.0, 2.0, 3.0, 4.0).withUnsafeBufferPointer { try backend.writeFloat32($0, into: &lhs) }
        try [Float](arrayLiteral: 10.0, 20.0, 30.0, 40.0).withUnsafeBufferPointer { try backend.writeFloat32($0, into: &rhs) }

        // 1. Dynamic output discovery when `outputs` starts empty.
        var discoveredOutputs: [CoreMLTensor] = []
        try fn.invoke(inputs: [lhs, rhs], state: nil, outputs: &discoveredOutputs)
        XCTAssertEqual(discoveredOutputs.count, 1)
        XCTAssertEqual(discoveredOutputs[0].shape, [1, 4])
        var readBuf = [Float](repeating: 0, count: 4)
        _ = try readBuf.withUnsafeMutableBufferPointer { try backend.readFloat32(from: discoveredOutputs[0], into: $0) }
        XCTAssertEqual(readBuf, [11.0, 22.0, 33.0, 44.0])

        // 2. Preallocated `outputBackings` reused across multiple calls.
        let backingTensor = try backend.makeTensor(shape: [1, 4], dtype: .float32)
        var reusedOutputs = [backingTensor]
        for step in 1...4 {
            let s = Float(step)
            try [s, s + 1, s + 2, s + 3].withUnsafeBufferPointer { try backend.writeFloat32($0, into: &lhs) }
            try fn.invoke(inputs: [lhs, rhs], state: nil, outputs: &reusedOutputs)
            XCTAssertTrue(reusedOutputs[0] === backingTensor)
            _ = try readBuf.withUnsafeMutableBufferPointer { try backend.readFloat32(from: backingTensor, into: $0) }
            XCTAssertEqual(readBuf, [10 + s, 21 + s, 32 + s, 43 + s])
        }

        // 3. Fallback stride-aware copy when caller preallocates FP16 output for FP32 model.
        let fp16Out = try backend.makeTensor(shape: [1, 4], dtype: .float16)
        var mixedOutputs = [fp16Out]
        try [Float](arrayLiteral: 0.5, 1.5, 2.5, 3.5).withUnsafeBufferPointer { try backend.writeFloat32($0, into: &lhs) }
        try fn.invoke(inputs: [lhs, rhs], state: nil, outputs: &mixedOutputs)
        _ = try readBuf.withUnsafeMutableBufferPointer { try backend.readFloat32(from: fp16Out, into: $0) }
        XCTAssertEqual(readBuf, [10.5, 21.5, 32.5, 43.5])
    }

    #if os(macOS)
    func testRealCoreMLCompiledMLModelCDirectLoadWithMetadataJSON() throws {
        let dir = try makeTempDirectory()
        let pkgURL = dir.appendingPathComponent("add_direct.mlpackage", isDirectory: true)
        try TinyCoreMLFixtureBuilder.writeSingleFunctionAddPackage(at: pkgURL)

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
        proc.arguments = ["coremlcompiler", "compile", pkgURL.path, dir.path]
        proc.standardOutput = Pipe()
        proc.standardError = Pipe()
        try proc.run()
        proc.waitUntilExit()
        guard proc.terminationStatus == 0 else {
            throw XCTSkip("coremlcompiler unavailable in this environment")
        }

        let mlmodelcURL = dir.appendingPathComponent("add_direct.mlmodelc", isDirectory: true)
        XCTAssertTrue(FileManager.default.fileExists(atPath: mlmodelcURL.appendingPathComponent("metadata.json").path))

        let artifact = try makeArtifactSpec(path: "add_direct.mlmodelc", format: .mlmodelc, computeUnits: .cpuOnly)
        let fn = try backend.loadFunction(
            artifact: artifact,
            bundleURL: dir,
            functionName: "main",
            computeUnits: .cpuOnly
        )
        XCTAssertEqual(fn.inputNames, ["z_lhs", "a_rhs"])
        XCTAssertEqual(fn.outputNames, ["sum_out"])

        var lhs = try backend.makeTensor(shape: [1, 4], dtype: .float32)
        var rhs = try backend.makeTensor(shape: [1, 4], dtype: .float32)
        try [Float](arrayLiteral: 2, 4, 6, 8).withUnsafeBufferPointer { try backend.writeFloat32($0, into: &lhs) }
        try [Float](arrayLiteral: 1, 1, 1, 1).withUnsafeBufferPointer { try backend.writeFloat32($0, into: &rhs) }
        var outputs = [try backend.makeTensor(shape: [1, 4], dtype: .float32)]
        try fn.invoke(inputs: [lhs, rhs], state: nil, outputs: &outputs)

        var readBuf = [Float](repeating: 0, count: 4)
        _ = try readBuf.withUnsafeMutableBufferPointer { try backend.readFloat32(from: outputs[0], into: $0) }
        XCTAssertEqual(readBuf, [3, 5, 7, 9])
    }
    #endif

    func testRealCoreMLMultifunctionStatefulKVResetAndRelease() throws {
        let dir = try makeTempDirectory()
        let pkgURL = dir.appendingPathComponent("stateful.mlpackage", isDirectory: true)
        try TinyCoreMLFixtureBuilder.writeStatefulMultifunctionPackage(at: pkgURL)

        let artifact = try makeArtifactSpec(
            path: "stateful.mlpackage",
            format: .mlpackage,
            computeUnits: .cpuOnly,
            functions: ["fn_accum", "fn_scale"]
        )
        let fnAccum = try backend.loadFunction(
            artifact: artifact,
            bundleURL: dir,
            functionName: "fn_accum",
            computeUnits: .cpuOnly
        )
        let fnScale = try backend.loadFunction(
            artifact: artifact,
            bundleURL: dir,
            functionName: "fn_scale",
            computeUnits: .cpuOnly
        )
        XCTAssertEqual(fnAccum.stateNames, ["k_cache"])
        XCTAssertEqual(fnScale.stateNames, ["k_cache"])

        let kvState = try backend.makeState(artifact: artifact, bundleURL: dir, capacity: 16, dtype: .fp16)
        XCTAssertEqual(kvState.capacity, 16)
        XCTAssertEqual(kvState.stateNames, ["k_cache"])
        XCTAssertFalse(kvState.isReleased)

        var xIn = try backend.makeTensor(shape: [1, 4], dtype: .float16)
        var outBuf = [try backend.makeTensor(shape: [1, 4], dtype: .float16)]
        var readBuf = [Float](repeating: 0, count: 4)

        // Step 1: 0 + [1, 2, 3, 4] = [1, 2, 3, 4]
        try [Float](arrayLiteral: 1, 2, 3, 4).withUnsafeBufferPointer { try backend.writeFloat32($0, into: &xIn) }
        try fnAccum.invoke(inputs: [xIn], state: kvState, outputs: &outBuf)
        _ = try readBuf.withUnsafeMutableBufferPointer { try backend.readFloat32(from: outBuf[0], into: $0) }
        XCTAssertEqual(readBuf, [1, 2, 3, 4])

        // Step 2: [1, 2, 3, 4] + [0.5, 1, 1.5, 2] = [1.5, 3, 4.5, 6]
        try [Float](arrayLiteral: 0.5, 1.0, 1.5, 2.0).withUnsafeBufferPointer { try backend.writeFloat32($0, into: &xIn) }
        try fnAccum.invoke(inputs: [xIn], state: kvState, outputs: &outBuf)
        _ = try readBuf.withUnsafeMutableBufferPointer { try backend.readFloat32(from: outBuf[0], into: $0) }
        XCTAssertEqual(readBuf, [1.5, 3.0, 4.5, 6.0])

        // Cross-function read of shared state: [2, 2, 2, 2] * [1.5, 3, 4.5, 6] = [3, 6, 9, 12]
        try [Float](arrayLiteral: 2, 2, 2, 2).withUnsafeBufferPointer { try backend.writeFloat32($0, into: &xIn) }
        try fnScale.invoke(inputs: [xIn], state: kvState, outputs: &outBuf)
        _ = try readBuf.withUnsafeMutableBufferPointer { try backend.readFloat32(from: outBuf[0], into: $0) }
        XCTAssertEqual(readBuf, [3.0, 6.0, 9.0, 12.0])

        // Reset zeroes state in place; next accum starts from 0 again.
        try kvState.reset()
        try [Float](arrayLiteral: 1, 2, 3, 4).withUnsafeBufferPointer { try backend.writeFloat32($0, into: &xIn) }
        try fnAccum.invoke(inputs: [xIn], state: kvState, outputs: &outBuf)
        _ = try readBuf.withUnsafeMutableBufferPointer { try backend.readFloat32(from: outBuf[0], into: $0) }
        XCTAssertEqual(readBuf, [1, 2, 3, 4])

        // Release drops underlying MLState and rejects subsequent use.
        try kvState.release()
        XCTAssertTrue(kvState.isReleased)
        XCTAssertThrowsError(try kvState.reset())
        XCTAssertThrowsError(try fnAccum.invoke(inputs: [xIn], state: kvState, outputs: &outBuf))
    }

    #if os(macOS)
    func testRealCoreMLStatefulWeakCacheReclamationAndPreloadedState() throws {
        let dir = try makeTempDirectory()
        let pkgURL = dir.appendingPathComponent("stateful_weak.mlpackage", isDirectory: true)
        try TinyCoreMLFixtureBuilder.writeStatefulMultifunctionPackage(at: pkgURL)

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
        proc.arguments = ["coremlcompiler", "compile", pkgURL.path, dir.path]
        proc.standardOutput = Pipe()
        proc.standardError = Pipe()
        try proc.run()
        proc.waitUntilExit()
        guard proc.terminationStatus == 0 else {
            throw XCTSkip("coremlcompiler unavailable in this environment")
        }

        let artifactDict: [String: Any] = [
            "path": "stateful_weak.mlmodelc",
            "format": ArtifactFormat.mlmodelc.rawValue,
            "sha256": String(repeating: "0", count: 64),
            "bytes": 4096,
            "precision": WeightPrecision.fp16.rawValue,
            "compute_units": ComputeUnitPreference.cpuOnly.rawValue,
            "functions": ["fn_accum", "fn_scale"],
            "state": [
                "kv_capacity": 16,
                "dtype": StateDType.fp16.rawValue,
                "bytes": 1024,
            ],
        ]
        let artifact = try JSONDecoder().decode(
            VoiceBundleManifest.ArtifactSpec.self,
            from: JSONSerialization.data(withJSONObject: artifactDict)
        )

        let policyDict: [String: Any] = [
            "max_resident_buckets": 2,
            "prewarm": ["enabled": false, "strategy": "none"],
            "kv_state": ["retain_between_utterances": false],
            "scratch_pool_max_mb": 8,
            "pressure_response": [
                "warning": ["cancel_prewarm", "evict_idle_buckets"],
                "critical": [
                    "cancel_prewarm",
                    "evict_idle_buckets",
                    "shrink_scratch",
                    "release_kv_state",
                    "release_all_models",
                ],
            ],
        ]
        let policy = try JSONDecoder().decode(
            VoiceBundleManifest.MemoryPolicySpec.self,
            from: JSONSerialization.data(withJSONObject: policyDict)
        )

        let localBackend = CoreMLBackend()
        let monitor = MemoryPressureMonitor(enableSystemSource: false)
        let memoryManager = MemoryBudgetManager<CoreMLBackend>(policy: policy, monitor: monitor)

        // (a) makeState before any function is loaded frees its transient MLModel immediately,
        // yet the returned MLState still works when passed to a loaded stateful function.
        let preloadedState = try localBackend.makeState(artifact: artifact, bundleURL: dir, capacity: 16, dtype: .fp16)
        XCTAssertEqual(localBackend.liveStateModelCacheCountForTesting, 0)
        localBackend.purgeExpiredCaches()
        XCTAssertEqual(localBackend.liveStateModelCacheCountForTesting, 0)

        var xIn = try localBackend.makeTensor(shape: [1, 4], dtype: .float16)
        var outBuf = [try localBackend.makeTensor(shape: [1, 4], dtype: .float16)]
        var readBuf = [Float](repeating: 0, count: 4)
        try [Float](arrayLiteral: 1, 2, 3, 4).withUnsafeBufferPointer { try localBackend.writeFloat32($0, into: &xIn) }

        try autoreleasepool {
            try memoryManager.withPinnedBucket(
                stageID: "semantic",
                artifact: artifact,
                bundleURL: dir,
                functionName: "fn_accum",
                computeUnits: .cpuOnly,
                backend: localBackend
            ) { fnAccum in
                try fnAccum.invoke(inputs: [xIn], state: preloadedState, outputs: &outBuf)
                _ = try readBuf.withUnsafeMutableBufferPointer { try localBackend.readFloat32(from: outBuf[0], into: $0) }
                XCTAssertEqual(readBuf, [1, 2, 3, 4])

                try fnAccum.invoke(inputs: [xIn], state: preloadedState, outputs: &outBuf)
                _ = try readBuf.withUnsafeMutableBufferPointer { try localBackend.readFloat32(from: outBuf[0], into: $0) }
                XCTAssertEqual(readBuf, [2, 4, 6, 8])
            }
        }

        // (b) While MemoryBudgetManager retains fn_accum, weak cache points to that resident MLModel.
        XCTAssertTrue(memoryManager.isResident(stageID: "semantic", functionName: "fn_accum"))
        XCTAssertEqual(localBackend.liveStateModelCacheCountForTesting, 1)

        let reusedState = try localBackend.makeState(artifact: artifact, bundleURL: dir, capacity: 16, dtype: .fp16)
        XCTAssertEqual(localBackend.liveStateModelCacheCountForTesting, 1)
        try preloadedState.release()
        try reusedState.release()

        // Critical memory pressure with release_all_models drops all cached MLModel references to 0.
        monitor.simulatePressure(.critical)
        XCTAssertThrowsError(try autoreleasepool { try memoryManager.drainPendingPressure() }) { err in
            XCTAssertEqual(err as? GSVError, .modelUnloadedOnMemoryPressure)
        }
        XCTAssertEqual(memoryManager.residentBucketCount(), 0)
        XCTAssertEqual(localBackend.liveStateModelCacheCountForTesting, 0)
        localBackend.purgeExpiredCaches()
        XCTAssertEqual(localBackend.liveStateModelCacheCountForTesting, 0)
    }
    #endif

    func testMetadataProtoParserOverflowSafeLengthAndSkipChecks() throws {
        func encodeVarint(_ value: UInt64) -> [UInt8] {
            var v = value
            var out: [UInt8] = []
            repeat {
                var byte = UInt8(v & 0x7F)
                v >>= 7
                if v != 0 { byte |= 0x80 }
                out.append(byte)
            } while v != 0
            return out
        }

        func fieldTag(field: UInt64, wire: UInt64) -> [UInt8] {
            encodeVarint((field << 3) | wire)
        }

        func delimited(field: UInt64, payload: [UInt8]) -> [UInt8] {
            fieldTag(field: field, wire: 2) + encodeVarint(UInt64(payload.count)) + payload
        }

        let dir = try makeTempDirectory()
        let emptyCompiledDir = dir.appendingPathComponent("empty.mlmodelc", isDirectory: true)
        let pkgDir = dir.appendingPathComponent("malformed.mlpackage", isDirectory: true)
        let specDir = pkgDir.appendingPathComponent("Data/com.apple.CoreML", isDirectory: true)
        try FileManager.default.createDirectory(at: emptyCompiledDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: specDir, withIntermediateDirectories: true)
        let specURL = specDir.appendingPathComponent("model.mlmodel")

        let overflowLengths: [UInt64] = [
            UInt64.max,
            UInt64(Int.max) + 1,
            UInt64(Int.max),
        ]

        var malformedCases: [(name: String, bytes: [UInt8])] = []

        for len in overflowLengths {
            let lenBytes = encodeVarint(len)
            // Target ModelDescription (field 2, wire 2)
            malformedCases.append((
                "modelDescription_len_\(len)",
                fieldTag(field: 2, wire: 2) + lenBytes + [0x00]
            ))
            // Skipped delimited field (field 99, wire 2)
            malformedCases.append((
                "skipDelimited_len_\(len)",
                fieldTag(field: 99, wire: 2) + lenBytes + [0x00]
            ))
            // Nested ModelDescription input feature (field 1, wire 2)
            let badDescPayload = fieldTag(field: 1, wire: 2) + lenBytes
            malformedCases.append((
                "descriptionField_len_\(len)",
                delimited(field: 2, payload: badDescPayload)
            ))
            // Nested FunctionDescription name (field 20 -> field 1, wire 2)
            let badFnPayload = fieldTag(field: 1, wire: 2) + lenBytes
            malformedCases.append((
                "functionField_len_\(len)",
                delimited(field: 2, payload: delimited(field: 20, payload: badFnPayload))
            ))
            // Nested FeatureDescription name (field 1 -> field 1, wire 2)
            let badFeaturePayload = fieldTag(field: 1, wire: 2) + lenBytes
            malformedCases.append((
                "featureName_len_\(len)",
                delimited(field: 2, payload: delimited(field: 1, payload: badFeaturePayload))
            ))
        }

        // Truncated 64-bit (wire 1) and 32-bit (wire 5) skipped fields
        malformedCases.append(("skipWire1_truncated", fieldTag(field: 5, wire: 1) + [1, 2, 3, 4]))
        malformedCases.append(("skipWire5_truncated", fieldTag(field: 5, wire: 5) + [1, 2]))
        // Overlong 10th-byte varint (> 0x01 at shift 63)
        malformedCases.append((
            "overlongVarint_10thByte",
            fieldTag(field: 2, wire: 2) + [UInt8](repeating: 0x80, count: 9) + [0x02]
        ))

        for testCase in malformedCases {
            try Data(testCase.bytes).write(to: specURL)
            XCTAssertThrowsError(
                try CoreMLMetadataParser.parse(
                    compiledModelURL: emptyCompiledDir,
                    sourcePackageURL: pkgDir,
                    requestedFunctionName: "main"
                ),
                "Case '\(testCase.name)' should fail cleanly"
            ) { err in
                guard case GSVError.backendFailure = err else {
                    XCTFail("Case '\(testCase.name)' expected GSVError.backendFailure, got \(err)")
                    return
                }
            }
            XCTAssertThrowsError(
                try CoreMLMetadataParser.parseDefaultStateSchema(
                    compiledModelURL: emptyCompiledDir,
                    sourcePackageURL: pkgDir,
                    preferredFunctionName: "main"
                ),
                "State schema case '\(testCase.name)' should fail cleanly"
            ) { err in
                guard case GSVError.backendFailure = err else {
                    XCTFail("State schema case '\(testCase.name)' expected GSVError.backendFailure, got \(err)")
                    return
                }
            }
        }
    }

    func testCompiledFunctionDoesNotRetainInputOrOutputBuffersAfterInvoke() throws {
        // 1. IndexedFeatureProvider.clearSlots() drops MLMultiArray references immediately.
        let provider = IndexedFeatureProvider(orderedNames: ["a", "b"])
        weak var weakSlotArray: MLMultiArray?
        try autoreleasepool {
            let tensor = try backend.makeTensor(shape: [1, 4], dtype: .float32)
            weakSlotArray = tensor.multiArray
            provider.setFeatureValue(tensor.featureValue, at: 0)
            XCTAssertEqual(provider.nonNilSlotCount, 1)
            provider.clearSlots()
            XCTAssertEqual(provider.nonNilSlotCount, 0)
        }
        XCTAssertNil(weakSlotArray, "IndexedFeatureProvider.clearSlots() must drop MLMultiArray immediately")

        // 2. Real CoreMLCompiledFunction clears provider slots & options.outputBackings in defer.
        let dir = try makeTempDirectory()
        let pkgURL = dir.appendingPathComponent("add_release.mlpackage", isDirectory: true)
        try TinyCoreMLFixtureBuilder.writeSingleFunctionAddPackage(at: pkgURL)

        let artifact = try makeArtifactSpec(path: "add_release.mlpackage", format: .mlpackage, computeUnits: .cpuOnly)
        var fn: CoreMLCompiledFunction? = try backend.loadFunction(
            artifact: artifact,
            bundleURL: dir,
            functionName: "main",
            computeUnits: .cpuOnly
        )

        weak var weakLhsArray: MLMultiArray?
        weak var weakRhsArray: MLMultiArray?
        weak var weakOutArray: MLMultiArray?

        // Preallocated outputBackings invoke.
        try autoreleasepool {
            var lhs = try backend.makeTensor(shape: [1, 4], dtype: .float32)
            var rhs = try backend.makeTensor(shape: [1, 4], dtype: .float32)
            let out = try backend.makeTensor(shape: [1, 4], dtype: .float32)
            weakLhsArray = lhs.multiArray
            weakRhsArray = rhs.multiArray
            weakOutArray = out.multiArray

            try [Float](arrayLiteral: 1, 2, 3, 4).withUnsafeBufferPointer { try backend.writeFloat32($0, into: &lhs) }
            try [Float](arrayLiteral: 5, 6, 7, 8).withUnsafeBufferPointer { try backend.writeFloat32($0, into: &rhs) }

            var outputs = [out]
            try fn!.invoke(inputs: [lhs, rhs], state: nil, outputs: &outputs)

            var readBuf = [Float](repeating: 0, count: 4)
            _ = try readBuf.withUnsafeMutableBufferPointer { try backend.readFloat32(from: outputs[0], into: $0) }
            XCTAssertEqual(readBuf, [6, 8, 10, 12])
        }

        XCTAssertEqual(fn!.retainedInputSlotCountForTesting, 0, "provider slots must be cleared after invoke")
        XCTAssertEqual(fn!.boundOutputBackingCountForTesting, 0, "options.outputBackings must be cleared after invoke")

        // Subsequent dynamic invoke replaces Core ML's internal E5RT last-bound buffers and confirms
        // CoreMLCompiledFunction itself holds zero lingering references to the first call's I/O arrays.
        weak var weakDynamicLhs: MLMultiArray?
        weak var weakDynamicRhs: MLMultiArray?
        try autoreleasepool {
            var lhs = try backend.makeTensor(shape: [1, 4], dtype: .float32)
            var rhs = try backend.makeTensor(shape: [1, 4], dtype: .float32)
            weakDynamicLhs = lhs.multiArray
            weakDynamicRhs = rhs.multiArray
            try [Float](arrayLiteral: 2, 2, 2, 2).withUnsafeBufferPointer { try backend.writeFloat32($0, into: &lhs) }
            try [Float](arrayLiteral: 3, 3, 3, 3).withUnsafeBufferPointer { try backend.writeFloat32($0, into: &rhs) }

            var discovered: [CoreMLTensor] = []
            try fn!.invoke(inputs: [lhs, rhs], state: nil, outputs: &discovered)
            var readBuf = [Float](repeating: 0, count: 4)
            _ = try readBuf.withUnsafeMutableBufferPointer { try backend.readFloat32(from: discovered[0], into: $0) }
            XCTAssertEqual(readBuf, [5, 5, 5, 5])
        }

        XCTAssertEqual(fn!.retainedInputSlotCountForTesting, 0)
        XCTAssertEqual(fn!.boundOutputBackingCountForTesting, 0)
        XCTAssertNil(weakLhsArray, "First invoke input[0] MLMultiArray must not remain retained")
        XCTAssertNil(weakRhsArray, "First invoke input[1] MLMultiArray must not remain retained")
        XCTAssertNil(weakOutArray, "First invoke outputBacking MLMultiArray must not remain retained")

        // Dropping the compiled function releases Core ML's internal E5RT buffer references too.
        autoreleasepool {
            fn = nil
        }
        XCTAssertNil(weakDynamicLhs)
        XCTAssertNil(weakDynamicRhs)
    }

    func testMLPackageSingleFlightConcurrentCompilationAndRetryAfterFailure() throws {
        let dir = try makeTempDirectory()
        let pkgURL = dir.appendingPathComponent("singleflight.mlpackage", isDirectory: true)
        try TinyCoreMLFixtureBuilder.writeSingleFunctionAddPackage(at: pkgURL)
        let artifact = try makeArtifactSpec(path: "singleflight.mlpackage", format: .mlpackage, computeUnits: .cpuOnly)

        // Part A: Deterministic Single-Flight with simulated failure -> in-flight cleanup -> retry succeeds once.
        let enteredFirst = DispatchSemaphore(value: 0)
        let releaseFirst = DispatchSemaphore(value: 0)
        let enteredSecond = DispatchSemaphore(value: 0)
        let releaseSecond = DispatchSemaphore(value: 0)
        let attemptLock = OSAllocatedUnfairLock(initialState: 0)

        let hookedBackend = CoreMLBackend { packageURL in
            let attempt = attemptLock.withLock { count -> Int in
                count += 1
                return count
            }
            if attempt == 1 {
                enteredFirst.signal()
                _ = releaseFirst.wait(timeout: .now() + 5.0)
                throw GSVError.backendFailure("simulated transient compile failure")
            }
            enteredSecond.signal()
            _ = releaseSecond.wait(timeout: .now() + 5.0)
            let sem = DispatchSemaphore(value: 0)
            let box = OSAllocatedUnfairLock<Result<URL, any Error>?>(initialState: nil)
            MLModel.compileModel(at: packageURL) { res in
                box.withLock { $0 = res }
                sem.signal()
            }
            sem.wait()
            return try box.withLock { $0 }!.get()
        }

        let utilityQueue = DispatchQueue(label: "com.gsvkit.test.sf.utility", qos: .utility)
        let highQueue = DispatchQueue(label: "com.gsvkit.test.sf.high", qos: .userInitiated)

        // Round 1: Two concurrent callers share the failing compilation and both observe the error.
        let failGroup = DispatchGroup()
        let failResults = OSAllocatedUnfairLock(initialState: [Bool]())
        failGroup.enter()
        utilityQueue.async {
            do {
                _ = try hookedBackend.loadFunction(artifact: artifact, bundleURL: dir, functionName: "main", computeUnits: .cpuOnly)
                failResults.withLock { $0.append(true) }
            } catch {
                failResults.withLock { $0.append(false) }
            }
            failGroup.leave()
        }
        XCTAssertEqual(enteredFirst.wait(timeout: .now() + 5.0), .success)
        failGroup.enter()
        highQueue.async {
            do {
                _ = try hookedBackend.loadFunction(artifact: artifact, bundleURL: dir, functionName: "main", computeUnits: .cpuOnly)
                failResults.withLock { $0.append(true) }
            } catch {
                failResults.withLock { $0.append(false) }
            }
            failGroup.leave()
        }
        // Let the second caller join the in-flight entry before releasing the failure.
        Thread.sleep(forTimeInterval: 0.05)
        releaseFirst.signal()
        XCTAssertEqual(failGroup.wait(timeout: .now() + 10.0), .success)
        XCTAssertEqual(failResults.withLock { $0 }, [false, false])
        XCTAssertEqual(hookedBackend.packageCompilationCountForTesting, 1)
        XCTAssertEqual(hookedBackend.inFlightCompilationCountForTesting, 0)

        // Round 2: Retry after failure succeeds cleanly with Single-Flight coalescing both concurrent callers.
        let retryGroup = DispatchGroup()
        let retryResults = OSAllocatedUnfairLock(initialState: [Bool]())
        retryGroup.enter()
        utilityQueue.async {
            do {
                let fn = try hookedBackend.loadFunction(artifact: artifact, bundleURL: dir, functionName: "main", computeUnits: .cpuOnly)
                retryResults.withLock { $0.append(fn.outputNames == ["sum_out"]) }
            } catch {
                retryResults.withLock { $0.append(false) }
            }
            retryGroup.leave()
        }
        XCTAssertEqual(enteredSecond.wait(timeout: .now() + 5.0), .success)
        retryGroup.enter()
        highQueue.async {
            do {
                let fn = try hookedBackend.loadFunction(artifact: artifact, bundleURL: dir, functionName: "main", computeUnits: .cpuOnly)
                retryResults.withLock { $0.append(fn.outputNames == ["sum_out"]) }
            } catch {
                retryResults.withLock { $0.append(false) }
            }
            retryGroup.leave()
        }
        Thread.sleep(forTimeInterval: 0.05)
        releaseSecond.signal()
        XCTAssertEqual(retryGroup.wait(timeout: .now() + 15.0), .success)
        XCTAssertEqual(retryResults.withLock { $0 }, [true, true])
        XCTAssertEqual(hookedBackend.packageCompilationCountForTesting, 2)
        XCTAssertEqual(hookedBackend.inFlightCompilationCountForTesting, 0)

        // Cached hit does not recompile.
        _ = try hookedBackend.loadFunction(artifact: artifact, bundleURL: dir, functionName: "main", computeUnits: .cpuOnly)
        XCTAssertEqual(hookedBackend.packageCompilationCountForTesting, 2)

        // Part B: Real default CoreMLBackend under 4-way concurrent load compiles once.
        let realBackend = CoreMLBackend()
        let concurrentGroup = DispatchGroup()
        let concurrentErrors = OSAllocatedUnfairLock(initialState: [String]())
        let concurrentQueue = DispatchQueue(label: "com.gsvkit.test.sf.concurrent", attributes: .concurrent)
        for _ in 0..<4 {
            concurrentGroup.enter()
            concurrentQueue.async {
                do {
                    _ = try realBackend.loadFunction(artifact: artifact, bundleURL: dir, functionName: "main", computeUnits: .cpuOnly)
                } catch {
                    concurrentErrors.withLock { $0.append(error.localizedDescription) }
                }
                concurrentGroup.leave()
            }
        }
        XCTAssertEqual(concurrentGroup.wait(timeout: .now() + 15.0), .success)
        XCTAssertTrue(concurrentErrors.withLock { $0.isEmpty })
        XCTAssertEqual(realBackend.packageCompilationCountForTesting, 1)
        XCTAssertEqual(realBackend.inFlightCompilationCountForTesting, 0)
    }

    func testOptionalRealBundleSmoke() throws {
        guard let bundlePath = ProcessInfo.processInfo.environment["GSV_REAL_BUNDLE"], !bundlePath.isEmpty else {
            throw XCTSkip("Set GSV_REAL_BUNDLE to run real .gsvbundle Core ML smoke validation")
        }
        let bundleURL = URL(fileURLWithPath: bundlePath, isDirectory: true)
        let manifest = try VoiceBundleManifest.load(from: bundleURL)
        try BackendValidator.validateCompatibility(manifest: manifest, backendType: CoreMLBackend.self)
        let vocoderName = manifest.pipeline.vocoder.artifact
        guard let artifact = manifest.artifacts[vocoderName] else {
            XCTFail("Missing vocoder artifact '\(vocoderName)'")
            return
        }
        let fn = try backend.loadFunction(
            artifact: artifact,
            bundleURL: bundleURL,
            functionName: manifest.pipeline.vocoder.function ?? "main",
            computeUnits: artifact.computeUnits
        )
        XCTAssertFalse(fn.inputNames.isEmpty)
        XCTAssertFalse(fn.outputNames.isEmpty)
    }
}

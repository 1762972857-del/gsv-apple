@preconcurrency import CoreML
import Foundation
import GSVRuntime

public final class CoreMLTensor: TensorHandle, @unchecked Sendable {
    public let multiArray: MLMultiArray
    public let shape: [Int]
    public let dtype: TensorDType
    public let byteCount: Int
    public let strides: [Int]
    public let isCContiguous: Bool
    public let elementCount: Int

    internal let featureValue: MLFeatureValue

    public init(multiArray: MLMultiArray) throws {
        let dtype = try Self.tensorDType(for: multiArray.dataType)
        let shape = multiArray.shape.map(\.intValue)
        let strides = multiArray.strides.map(\.intValue)
        let elementCount = shape.isEmpty ? 0 : shape.reduce(1, *)
        let contiguous = Self.computeIsCContiguous(shape: shape, strides: strides)
        let spanElements = Self.computeBackingSpanElements(shape: shape, strides: strides, elementCount: elementCount, isCContiguous: contiguous)

        self.multiArray = multiArray
        self.shape = shape
        self.dtype = dtype
        self.strides = strides
        self.elementCount = elementCount
        self.isCContiguous = contiguous
        self.byteCount = spanElements * dtype.byteSize
        self.featureValue = MLFeatureValue(multiArray: multiArray)
    }

    internal init(multiArray: MLMultiArray, dtype: TensorDType) {
        let shape = multiArray.shape.map(\.intValue)
        let strides = multiArray.strides.map(\.intValue)
        let elementCount = shape.isEmpty ? 0 : shape.reduce(1, *)
        let contiguous = Self.computeIsCContiguous(shape: shape, strides: strides)
        let spanElements = Self.computeBackingSpanElements(shape: shape, strides: strides, elementCount: elementCount, isCContiguous: contiguous)

        self.multiArray = multiArray
        self.shape = shape
        self.dtype = dtype
        self.strides = strides
        self.elementCount = elementCount
        self.isCContiguous = contiguous
        self.byteCount = spanElements * dtype.byteSize
        self.featureValue = MLFeatureValue(multiArray: multiArray)
    }

    public static func mlDataType(for dtype: TensorDType) throws -> MLMultiArrayDataType {
        switch dtype {
        case .int32:
            return .int32
        case .float16:
            return .float16
        case .float32:
            return .float32
        case .int64:
            throw GSVError.invalidTensorShape("Core ML MLMultiArray does not support int64 tensors")
        }
    }

    public static func tensorDType(for dataType: MLMultiArrayDataType) throws -> TensorDType {
        switch dataType {
        case .int32:
            return .int32
        case .float16:
            return .float16
        case .float32:
            return .float32
        default:
            throw GSVError.invalidTensorShape("Unsupported MLMultiArrayDataType rawValue=\(dataType.rawValue)")
        }
    }

    public static func cContiguousStrides(for shape: [Int]) -> [Int] {
        guard !shape.isEmpty else { return [] }
        var result = [Int](repeating: 1, count: shape.count)
        var running = 1
        for i in stride(from: shape.count - 1, through: 0, by: -1) {
            result[i] = running
            running *= max(1, shape[i])
        }
        return result
    }

    public static func computeIsCContiguous(shape: [Int], strides: [Int]) -> Bool {
        guard shape.count == strides.count else { return false }
        if shape.contains(0) { return true }
        var expected = 1
        for i in stride(from: shape.count - 1, through: 0, by: -1) {
            let dim = shape[i]
            if dim > 1 {
                if strides[i] != expected {
                    return false
                }
                expected *= dim
            }
        }
        return true
    }

    private static func computeBackingSpanElements(
        shape: [Int],
        strides: [Int],
        elementCount: Int,
        isCContiguous: Bool
    ) -> Int {
        guard elementCount > 0 else { return 0 }
        if isCContiguous { return elementCount }
        var maxIndex = 0
        for i in 0..<shape.count {
            maxIndex += max(0, shape[i] - 1) * strides[i]
        }
        return maxIndex + 1
    }

    internal static func validatedElementCount(for shape: [Int]) throws -> Int {
        guard !shape.isEmpty else {
            throw GSVError.invalidTensorShape("Tensor shape must not be empty")
        }
        var total = 1
        for dim in shape {
            guard dim > 0 else {
                throw GSVError.invalidTensorShape("Core ML tensor dimensions must be positive, got \(shape)")
            }
            let (next, overflow) = total.multipliedReportingOverflow(by: dim)
            guard !overflow else {
                throw GSVError.invalidTensorShape("Tensor shape overflows element count: \(shape)")
            }
            total = next
        }
        return total
    }

    // MARK: - Stride-Aware Host Transfers

    internal static func writeInt32(_ source: UnsafeBufferPointer<Int32>, into tensor: CoreMLTensor) throws {
        guard tensor.dtype == .int32 else {
            throw GSVError.invalidTensorShape("Expected int32 tensor, got \(tensor.dtype.rawValue)")
        }
        guard source.count <= tensor.elementCount else {
            throw GSVError.invalidTensorShape("Source Int32 count \(source.count) exceeds tensor capacity \(tensor.elementCount)")
        }
        let count = source.count
        guard count > 0, let srcBase = source.baseAddress else { return }

        let shape = tensor.shape
        tensor.multiArray.withUnsafeMutableBytes { rawBuf, runtimeStrides in
            guard let dstRaw = rawBuf.baseAddress else { return }
            let dst = dstRaw.assumingMemoryBound(to: Int32.self)
            if Self.computeIsCContiguous(shape: shape, strides: runtimeStrides) {
                memcpy(dst, srcBase, count * MemoryLayout<Int32>.stride)
            } else {
                Self.scatter(from: srcBase, count: count, into: dst, shape: shape, strides: runtimeStrides)
            }
        }
    }

    internal static func writeFloat32(_ source: UnsafeBufferPointer<Float>, into tensor: CoreMLTensor) throws {
        guard tensor.dtype == .float32 || tensor.dtype == .float16 else {
            throw GSVError.invalidTensorShape("Expected float32 or float16 tensor, got \(tensor.dtype.rawValue)")
        }
        guard source.count <= tensor.elementCount else {
            throw GSVError.invalidTensorShape("Source Float count \(source.count) exceeds tensor capacity \(tensor.elementCount)")
        }
        let count = source.count
        guard count > 0, let srcBase = source.baseAddress else { return }

        let shape = tensor.shape
        let dtype = tensor.dtype
        tensor.multiArray.withUnsafeMutableBytes { rawBuf, runtimeStrides in
            guard let dstRaw = rawBuf.baseAddress else { return }
            let contiguous = Self.computeIsCContiguous(shape: shape, strides: runtimeStrides)
            switch dtype {
            case .float32:
                let dst = dstRaw.assumingMemoryBound(to: Float.self)
                if contiguous {
                    memcpy(dst, srcBase, count * MemoryLayout<Float>.stride)
                } else {
                    Self.scatter(from: srcBase, count: count, into: dst, shape: shape, strides: runtimeStrides)
                }
            case .float16:
                let dst = dstRaw.assumingMemoryBound(to: UInt16.self)
                if contiguous {
                    for i in 0..<count {
                        dst[i] = Self.float32ToHalfBits(srcBase[i])
                    }
                } else {
                    Self.scatterFloat32ToHalf(from: srcBase, count: count, into: dst, shape: shape, strides: runtimeStrides)
                }
            default:
                break
            }
        }
    }

    internal static func readFloat32(from tensor: CoreMLTensor, into destination: UnsafeMutableBufferPointer<Float>) throws -> Int {
        guard tensor.dtype == .float32 || tensor.dtype == .float16 else {
            throw GSVError.invalidTensorShape("Expected float32 or float16 tensor, got \(tensor.dtype.rawValue)")
        }
        let count = tensor.elementCount
        guard destination.count >= count else {
            throw GSVError.invalidTensorShape("Destination Float buffer \(destination.count) smaller than tensor count \(count)")
        }
        guard count > 0, let dstBase = destination.baseAddress else { return 0 }

        let shape = tensor.shape
        let strides = tensor.strides
        let contiguous = tensor.isCContiguous
        let dtype = tensor.dtype

        tensor.multiArray.withUnsafeBytes { rawBuf in
            guard let srcRaw = rawBuf.baseAddress else { return }
            switch dtype {
            case .float32:
                let src = srcRaw.assumingMemoryBound(to: Float.self)
                if contiguous {
                    memcpy(dstBase, src, count * MemoryLayout<Float>.stride)
                } else {
                    Self.gather(from: src, count: count, into: dstBase, shape: shape, strides: strides)
                }
            case .float16:
                let src = srcRaw.assumingMemoryBound(to: UInt16.self)
                if contiguous {
                    for i in 0..<count {
                        dstBase[i] = Self.halfBitsToFloat32(src[i])
                    }
                } else {
                    Self.gatherHalfToFloat32(from: src, count: count, into: dstBase, shape: shape, strides: strides)
                }
            default:
                break
            }
        }
        return count
    }

    internal static func copyFrameWindow(
        from source: CoreMLTensor,
        axis: Int,
        startFrame: Int,
        frameCount: Int,
        into destination: CoreMLTensor
    ) throws {
        let rank = source.shape.count
        guard destination.shape.count == rank else {
            throw GSVError.invalidTensorShape("Source rank \(rank) != destination rank \(destination.shape.count)")
        }
        guard axis >= 0 && axis < rank else {
            throw GSVError.invalidTensorShape("Axis \(axis) out of bounds for rank \(rank)")
        }
        guard frameCount > 0 && destination.shape[axis] == frameCount else {
            throw GSVError.invalidTensorShape("Destination axis \(axis) size \(destination.shape[axis]) != frameCount \(frameCount)")
        }
        for d in 0..<rank where d != axis {
            guard source.shape[d] == destination.shape[d] else {
                throw GSVError.invalidTensorShape("Shape mismatch at axis \(d): source \(source.shape) vs destination \(destination.shape)")
            }
        }
        let sameDType = source.dtype == destination.dtype
        let bothFloat = (source.dtype == .float32 || source.dtype == .float16) &&
                        (destination.dtype == .float32 || destination.dtype == .float16)
        guard sameDType || bothFloat else {
            throw GSVError.invalidTensorShape("Incompatible dtypes for copyFrameWindow: \(source.dtype.rawValue) -> \(destination.dtype.rawValue)")
        }

        let srcFrames = source.shape[axis]
        let validLocalStart = max(0, -startFrame)
        let validLocalEnd = min(frameCount, srcFrames - startFrame)
        let leftPad = min(frameCount, validLocalStart)
        let validCount = max(0, validLocalEnd - validLocalStart)
        let rightPadStart = max(0, validLocalEnd)
        let rightPad = max(0, frameCount - rightPadStart)
        let srcCopyStart = startFrame + validLocalStart

        let srcShape = source.shape
        let srcStrides = source.strides
        let srcDType = source.dtype
        let dstDType = destination.dtype

        source.multiArray.withUnsafeBytes { srcRawBuf in
            destination.multiArray.withUnsafeMutableBytes { dstRawBuf, dstStrides in
                guard let srcBase = srcRawBuf.baseAddress, let dstBase = dstRawBuf.baseAddress else { return }
                let srcAxisStride = srcStrides[axis]
                let dstAxisStride = dstStrides[axis]

                func copySlice(srcOffset: Int, dstOffset: Int) {
                    if sameDType && srcAxisStride == 1 && dstAxisStride == 1 {
                        let elemBytes = srcDType.byteSize
                        let dstSlice = dstBase.advanced(by: dstOffset * elemBytes)
                        if leftPad > 0 {
                            memset(dstSlice, 0, leftPad * elemBytes)
                        }
                        if validCount > 0 {
                            let srcSlice = srcBase.advanced(by: (srcOffset + srcCopyStart) * elemBytes)
                            memcpy(dstSlice.advanced(by: validLocalStart * elemBytes), srcSlice, validCount * elemBytes)
                        }
                        if rightPad > 0 {
                            memset(dstSlice.advanced(by: rightPadStart * elemBytes), 0, rightPad * elemBytes)
                        }
                        return
                    }

                    switch (srcDType, dstDType) {
                    case (.float32, .float32):
                        let s = srcBase.assumingMemoryBound(to: Float.self)
                        let d = dstBase.assumingMemoryBound(to: Float.self)
                        for f in 0..<leftPad { d[dstOffset + f * dstAxisStride] = 0 }
                        for i in 0..<validCount {
                            d[dstOffset + (validLocalStart + i) * dstAxisStride] = s[srcOffset + (srcCopyStart + i) * srcAxisStride]
                        }
                        for f in rightPadStart..<frameCount { d[dstOffset + f * dstAxisStride] = 0 }

                    case (.float16, .float16):
                        let s = srcBase.assumingMemoryBound(to: UInt16.self)
                        let d = dstBase.assumingMemoryBound(to: UInt16.self)
                        for f in 0..<leftPad { d[dstOffset + f * dstAxisStride] = 0 }
                        for i in 0..<validCount {
                            d[dstOffset + (validLocalStart + i) * dstAxisStride] = s[srcOffset + (srcCopyStart + i) * srcAxisStride]
                        }
                        for f in rightPadStart..<frameCount { d[dstOffset + f * dstAxisStride] = 0 }

                    case (.int32, .int32):
                        let s = srcBase.assumingMemoryBound(to: Int32.self)
                        let d = dstBase.assumingMemoryBound(to: Int32.self)
                        for f in 0..<leftPad { d[dstOffset + f * dstAxisStride] = 0 }
                        for i in 0..<validCount {
                            d[dstOffset + (validLocalStart + i) * dstAxisStride] = s[srcOffset + (srcCopyStart + i) * srcAxisStride]
                        }
                        for f in rightPadStart..<frameCount { d[dstOffset + f * dstAxisStride] = 0 }

                    case (.float16, .float32):
                        let s = srcBase.assumingMemoryBound(to: UInt16.self)
                        let d = dstBase.assumingMemoryBound(to: Float.self)
                        for f in 0..<leftPad { d[dstOffset + f * dstAxisStride] = 0 }
                        for i in 0..<validCount {
                            d[dstOffset + (validLocalStart + i) * dstAxisStride] = Self.halfBitsToFloat32(s[srcOffset + (srcCopyStart + i) * srcAxisStride])
                        }
                        for f in rightPadStart..<frameCount { d[dstOffset + f * dstAxisStride] = 0 }

                    case (.float32, .float16):
                        let s = srcBase.assumingMemoryBound(to: Float.self)
                        let d = dstBase.assumingMemoryBound(to: UInt16.self)
                        for f in 0..<leftPad { d[dstOffset + f * dstAxisStride] = 0 }
                        for i in 0..<validCount {
                            d[dstOffset + (validLocalStart + i) * dstAxisStride] = Self.float32ToHalfBits(s[srcOffset + (srcCopyStart + i) * srcAxisStride])
                        }
                        for f in rightPadStart..<frameCount { d[dstOffset + f * dstAxisStride] = 0 }

                    default:
                        break
                    }
                }

                // Fast specialization for common [B, C, T] axis == 2 layout.
                if rank == 3 && axis == 2 {
                    let d0 = srcShape[0]
                    let d1 = srcShape[1]
                    let s0 = srcStrides[0], s1 = srcStrides[1]
                    let t0 = dstStrides[0], t1 = dstStrides[1]
                    for b in 0..<d0 {
                        let sb = b * s0
                        let db = b * t0
                        for c in 0..<d1 {
                            copySlice(srcOffset: sb + c * s1, dstOffset: db + c * t1)
                        }
                    }
                    return
                }

                // Generic zero-heap odometer over all axes except `axis`.
                let outerCount = rank - 1
                if outerCount == 0 {
                    copySlice(srcOffset: 0, dstOffset: 0)
                    return
                }
                withUnsafeTemporaryAllocation(of: Int.self, capacity: outerCount) { coords in
                    coords.initialize(repeating: 0)
                    defer { coords.deinitialize() }
                    var outerAxes = [Int]()
                    outerAxes.reserveCapacity(outerCount)
                    for d in 0..<rank where d != axis { outerAxes.append(d) }

                    var srcOff = 0
                    var dstOff = 0
                    while true {
                        copySlice(srcOffset: srcOff, dstOffset: dstOff)
                        var idx = outerCount - 1
                        while idx >= 0 {
                            let dimAxis = outerAxes[idx]
                            coords[idx] += 1
                            srcOff += srcStrides[dimAxis]
                            dstOff += dstStrides[dimAxis]
                            if coords[idx] < srcShape[dimAxis] {
                                break
                            }
                            srcOff -= coords[idx] * srcStrides[dimAxis]
                            dstOff -= coords[idx] * dstStrides[dimAxis]
                            coords[idx] = 0
                            idx -= 1
                        }
                        if idx < 0 { break }
                    }
                }
            }
        }
    }

    internal static func copyAllElements(from source: MLMultiArray, into destination: CoreMLTensor) throws {
        let srcShape = source.shape.map(\.intValue)
        guard srcShape == destination.shape else {
            throw GSVError.invalidTensorShape("Core ML returned output shape \(srcShape) != preallocated \(destination.shape)")
        }
        let srcDType = try Self.tensorDType(for: source.dataType)
        let dstDType = destination.dtype
        let sameDType = srcDType == dstDType
        let bothFloat = (srcDType == .float32 || srcDType == .float16) &&
                        (dstDType == .float32 || dstDType == .float16)
        guard sameDType || bothFloat else {
            throw GSVError.invalidTensorShape("Core ML output dtype \(srcDType.rawValue) incompatible with \(dstDType.rawValue)")
        }

        let count = destination.elementCount
        guard count > 0 else { return }
        let srcStrides = source.strides.map(\.intValue)
        let srcContiguous = Self.computeIsCContiguous(shape: srcShape, strides: srcStrides)

        source.withUnsafeBytes { srcRawBuf in
            destination.multiArray.withUnsafeMutableBytes { dstRawBuf, dstStrides in
                guard let srcBase = srcRawBuf.baseAddress, let dstBase = dstRawBuf.baseAddress else { return }
                let dstContiguous = Self.computeIsCContiguous(shape: srcShape, strides: dstStrides)

                if sameDType && srcContiguous && dstContiguous {
                    memcpy(dstBase, srcBase, count * srcDType.byteSize)
                    return
                }

                Self.iterateAllCoordinates(shape: srcShape, srcStrides: srcStrides, dstStrides: dstStrides) { sOff, dOff in
                    switch (srcDType, dstDType) {
                    case (.float32, .float32):
                        dstBase.assumingMemoryBound(to: Float.self)[dOff] = srcBase.assumingMemoryBound(to: Float.self)[sOff]
                    case (.int32, .int32):
                        dstBase.assumingMemoryBound(to: Int32.self)[dOff] = srcBase.assumingMemoryBound(to: Int32.self)[sOff]
                    case (.float16, .float16):
                        dstBase.assumingMemoryBound(to: UInt16.self)[dOff] = srcBase.assumingMemoryBound(to: UInt16.self)[sOff]
                    case (.float16, .float32):
                        dstBase.assumingMemoryBound(to: Float.self)[dOff] = Self.halfBitsToFloat32(srcBase.assumingMemoryBound(to: UInt16.self)[sOff])
                    case (.float32, .float16):
                        dstBase.assumingMemoryBound(to: UInt16.self)[dOff] = Self.float32ToHalfBits(srcBase.assumingMemoryBound(to: Float.self)[sOff])
                    default:
                        break
                    }
                }
            }
        }
    }

    // MARK: - Zero-Allocation Stride Kernels

    private static func scatter<T>(
        from src: UnsafePointer<T>,
        count: Int,
        into dst: UnsafeMutablePointer<T>,
        shape: [Int],
        strides: [Int]
    ) {
        var written = 0
        iteratePrefixCoordinates(shape: shape, strides: strides, count: count) { dstOff in
            dst[dstOff] = src[written]
            written += 1
        }
    }

    private static func scatterFloat32ToHalf(
        from src: UnsafePointer<Float>,
        count: Int,
        into dst: UnsafeMutablePointer<UInt16>,
        shape: [Int],
        strides: [Int]
    ) {
        var written = 0
        iteratePrefixCoordinates(shape: shape, strides: strides, count: count) { dstOff in
            dst[dstOff] = float32ToHalfBits(src[written])
            written += 1
        }
    }

    private static func gather<T>(
        from src: UnsafePointer<T>,
        count: Int,
        into dst: UnsafeMutablePointer<T>,
        shape: [Int],
        strides: [Int]
    ) {
        var read = 0
        iteratePrefixCoordinates(shape: shape, strides: strides, count: count) { srcOff in
            dst[read] = src[srcOff]
            read += 1
        }
    }

    private static func gatherHalfToFloat32(
        from src: UnsafePointer<UInt16>,
        count: Int,
        into dst: UnsafeMutablePointer<Float>,
        shape: [Int],
        strides: [Int]
    ) {
        var read = 0
        iteratePrefixCoordinates(shape: shape, strides: strides, count: count) { srcOff in
            dst[read] = halfBitsToFloat32(src[srcOff])
            read += 1
        }
    }

    private static func iteratePrefixCoordinates(
        shape: [Int],
        strides: [Int],
        count: Int,
        _ body: (Int) -> Void
    ) {
        let rank = shape.count
        var remaining = count
        if remaining <= 0 { return }

        switch rank {
        case 1:
            let s0 = strides[0]
            for i0 in 0..<min(shape[0], remaining) {
                body(i0 * s0)
            }
        case 2:
            let d0 = shape[0], d1 = shape[1]
            let s0 = strides[0], s1 = strides[1]
            for i0 in 0..<d0 {
                let o0 = i0 * s0
                for i1 in 0..<d1 {
                    body(o0 + i1 * s1)
                    remaining -= 1
                    if remaining == 0 { return }
                }
            }
        case 3:
            let d0 = shape[0], d1 = shape[1], d2 = shape[2]
            let s0 = strides[0], s1 = strides[1], s2 = strides[2]
            for i0 in 0..<d0 {
                let o0 = i0 * s0
                for i1 in 0..<d1 {
                    let o1 = o0 + i1 * s1
                    for i2 in 0..<d2 {
                        body(o1 + i2 * s2)
                        remaining -= 1
                        if remaining == 0 { return }
                    }
                }
            }
        case 4:
            let d0 = shape[0], d1 = shape[1], d2 = shape[2], d3 = shape[3]
            let s0 = strides[0], s1 = strides[1], s2 = strides[2], s3 = strides[3]
            for i0 in 0..<d0 {
                let o0 = i0 * s0
                for i1 in 0..<d1 {
                    let o1 = o0 + i1 * s1
                    for i2 in 0..<d2 {
                        let o2 = o1 + i2 * s2
                        for i3 in 0..<d3 {
                            body(o2 + i3 * s3)
                            remaining -= 1
                            if remaining == 0 { return }
                        }
                    }
                }
            }
        default:
            withUnsafeTemporaryAllocation(of: Int.self, capacity: rank) { coords in
                coords.initialize(repeating: 0)
                defer { coords.deinitialize() }
                var offset = 0
                while remaining > 0 {
                    body(offset)
                    remaining -= 1
                    if remaining == 0 { break }
                    var axis = rank - 1
                    while axis >= 0 {
                        coords[axis] += 1
                        offset += strides[axis]
                        if coords[axis] < shape[axis] { break }
                        offset -= coords[axis] * strides[axis]
                        coords[axis] = 0
                        axis -= 1
                    }
                    if axis < 0 { break }
                }
            }
        }
    }

    private static func iterateAllCoordinates(
        shape: [Int],
        srcStrides: [Int],
        dstStrides: [Int],
        _ body: (Int, Int) -> Void
    ) {
        let rank = shape.count
        withUnsafeTemporaryAllocation(of: Int.self, capacity: rank) { coords in
            coords.initialize(repeating: 0)
            defer { coords.deinitialize() }
            var srcOff = 0
            var dstOff = 0
            while true {
                body(srcOff, dstOff)
                var axis = rank - 1
                while axis >= 0 {
                    coords[axis] += 1
                    srcOff += srcStrides[axis]
                    dstOff += dstStrides[axis]
                    if coords[axis] < shape[axis] { break }
                    srcOff -= coords[axis] * srcStrides[axis]
                    dstOff -= coords[axis] * dstStrides[axis]
                    coords[axis] = 0
                    axis -= 1
                }
                if axis < 0 { break }
            }
        }
    }

    @inline(__always)
    internal static func halfBitsToFloat32(_ bits: UInt16) -> Float {
        #if arch(arm64)
        return Float(Float16(bitPattern: bits))
        #else
        let sign = UInt32(bits & 0x8000) << 16
        let exp = Int((bits >> 10) & 0x1F)
        let frac = UInt32(bits & 0x03FF)
        if exp == 0 {
            if frac == 0 { return Float(bitPattern: sign) }
            var f = frac
            var e = -14
            while (f & 0x0400) == 0 {
                f <<= 1
                e -= 1
            }
            f &= 0x03FF
            let fExp = UInt32(e + 127) << 23
            return Float(bitPattern: sign | fExp | (f << 13))
        }
        if exp == 31 {
            return Float(bitPattern: sign | 0x7F80_0000 | (frac << 13))
        }
        let fExp = UInt32(exp - 15 + 127) << 23
        return Float(bitPattern: sign | fExp | (frac << 13))
        #endif
    }

    @inline(__always)
    internal static func float32ToHalfBits(_ value: Float) -> UInt16 {
        #if arch(arm64)
        return Float16(value).bitPattern
        #else
        let bits = value.bitPattern
        let sign = UInt16((bits >> 16) & 0x8000)
        let exp = Int((bits >> 23) & 0xFF) - 127 + 15
        let frac = bits & 0x007F_FFFF
        if exp <= 0 {
            if exp < -10 { return sign }
            let m = (frac | 0x0080_0000) >> UInt32(14 - exp)
            return sign | UInt16(m)
        }
        if exp >= 31 {
            return sign | 0x7C00 | (frac != 0 ? 0x0200 : 0)
        }
        return sign | UInt16(exp << 10) | UInt16(frac >> 13)
        #endif
    }
}

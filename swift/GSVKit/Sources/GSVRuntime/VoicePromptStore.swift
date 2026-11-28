import CryptoKit
import Foundation
import os

/// Descriptor for a single tensor packed inside a memory-mapped `.bin` ``VoicePrompt``.
public struct VoiceTensorDescriptor: Sendable, Equatable {
    public let name: String
    public let dtype: TensorDType
    public let shape: [Int]
    public let offset: Int
    public let byteLength: Int

    /// Total scalar element count implied by `shape`.
    @inlinable
    public var elementCount: Int {
        shape.reduce(1, *)
    }
}

/// Zero-copy, memory-mapped reference voice prompt loaded from `voices/<name>.bin`.
///
/// Underlying bytes remain backed by a read-only `Data(..., options: .mappedIfSafe)`
/// virtual memory mapping so reference tensors do not duplicate dirty heap pages.
public struct VoicePrompt: Sendable {
    public let name: String
    public let language: String?
    public let descriptors: [String: VoiceTensorDescriptor]
    @usableFromInline
    internal let mappedData: Data

    /// Initialize a validated memory-mapped voice prompt.
    ///
    /// - Parameters:
    ///   - name: Free-form voice identifier from `manifest.voices.prompts`.
    ///   - language: Optional ISO language tag declared by the prompt entry.
    ///   - mappedData: Memory-mapped `.bin` blob covering all declared tensor slices.
    ///   - descriptors: Validated tensor slice metadata keyed by tensor name.
    internal init(
        name: String,
        language: String?,
        mappedData: Data,
        descriptors: [String: VoiceTensorDescriptor]
    ) {
        self.name = name
        self.language = language
        self.mappedData = mappedData
        self.descriptors = descriptors
    }

    /// Return the descriptor for a named tensor if present.
    ///
    /// - Parameters:
    ///   - tensorName: Tensor key declared in `voices.prompts.<name>.tensors`.
    /// - Returns: Matching ``VoiceTensorDescriptor`` or `nil`.
    @inlinable
    public func descriptor(for tensorName: String) -> VoiceTensorDescriptor? {
        descriptors[tensorName]
    }

    /// Borrow raw read-only bytes of a packed tensor directly from the memory-mapped `.bin` file.
    ///
    /// - Parameters:
    ///   - tensorName: Tensor key to read.
    ///   - body: Closure receiving the sliced `UnsafeRawBufferPointer` and its ``VoiceTensorDescriptor``.
    /// - Returns: Value produced by `body`.
    /// - Throws: ``GSVError.voicePromptIntegrityFailed`` if the tensor is missing or out of bounds.
    @inlinable
    public func withTensorBytes<Result>(
        _ tensorName: String,
        _ body: (UnsafeRawBufferPointer, VoiceTensorDescriptor) throws -> Result
    ) throws -> Result {
        guard let desc = descriptors[tensorName] else {
            throw GSVError.voicePromptIntegrityFailed("Missing tensor '\(tensorName)' in voice '\(name)'")
        }
        let end = desc.offset + desc.byteLength
        guard desc.offset >= 0, end <= mappedData.count else {
            throw GSVError.voicePromptIntegrityFailed(
                "Tensor '\(tensorName)' slice [\(desc.offset)..<\(end)] exceeds mapped file size \(mappedData.count)"
            )
        }
        return try mappedData.withUnsafeBytes { rawBuffer in
            let base = rawBuffer.baseAddress?.advanced(by: desc.offset)
            let slice = UnsafeRawBufferPointer(start: base, count: desc.byteLength)
            return try body(slice, desc)
        }
    }

    /// Borrow typed `Int32` elements of a packed tensor directly from the mapped file without heap copying
    /// when byte alignment permits.
    ///
    /// - Parameters:
    ///   - tensorName: Tensor key whose `dtype` must be `.int32`.
    ///   - body: Closure receiving `UnsafeBufferPointer<Int32>` and the tensor's `shape`.
    /// - Returns: Value produced by `body`.
    /// - Throws: ``GSVError.voicePromptIntegrityFailed`` on missing tensor, dtype mismatch, or bad bounds.
    @inlinable
    public func withInt32Tensor<Result>(
        _ tensorName: String,
        _ body: (UnsafeBufferPointer<Int32>, [Int]) throws -> Result
    ) throws -> Result {
        try withTensorBytes(tensorName) { rawSlice, desc in
            guard desc.dtype == .int32 else {
                throw GSVError.voicePromptIntegrityFailed(
                    "Tensor '\(tensorName)' has dtype '\(desc.dtype.rawValue)', expected 'int32'"
                )
            }
            let count = desc.elementCount
            guard let base = rawSlice.baseAddress else {
                return try body(UnsafeBufferPointer<Int32>(start: nil, count: 0), desc.shape)
            }
            if Int(bitPattern: base) % MemoryLayout<Int32>.alignment == 0 {
                let typed = UnsafeBufferPointer(
                    start: base.assumingMemoryBound(to: Int32.self),
                    count: count
                )
                return try body(typed, desc.shape)
            }
            // Safe fallback only when a bundle author packed an offset not divisible by 4 bytes.
            var alignedCopy = [Int32](repeating: 0, count: count)
            alignedCopy.withUnsafeMutableBytes { dst in
                dst.copyMemory(from: rawSlice)
            }
            return try alignedCopy.withUnsafeBufferPointer { typed in
                try body(typed, desc.shape)
            }
        }
    }

    /// Borrow typed `Float` (`float32`) elements of a packed tensor directly from the mapped file
    /// without heap copying when byte alignment permits.
    ///
    /// - Parameters:
    ///   - tensorName: Tensor key whose `dtype` must be `.float32`.
    ///   - body: Closure receiving `UnsafeBufferPointer<Float>` and the tensor's `shape`.
    /// - Returns: Value produced by `body`.
    /// - Throws: ``GSVError.voicePromptIntegrityFailed`` on missing tensor, dtype mismatch, or bad bounds.
    @inlinable
    public func withFloat32Tensor<Result>(
        _ tensorName: String,
        _ body: (UnsafeBufferPointer<Float>, [Int]) throws -> Result
    ) throws -> Result {
        try withTensorBytes(tensorName) { rawSlice, desc in
            guard desc.dtype == .float32 else {
                throw GSVError.voicePromptIntegrityFailed(
                    "Tensor '\(tensorName)' has dtype '\(desc.dtype.rawValue)', expected 'float32'"
                )
            }
            let count = desc.elementCount
            guard let base = rawSlice.baseAddress else {
                return try body(UnsafeBufferPointer<Float>(start: nil, count: 0), desc.shape)
            }
            if Int(bitPattern: base) % MemoryLayout<Float>.alignment == 0 {
                let typed = UnsafeBufferPointer(
                    start: base.assumingMemoryBound(to: Float.self),
                    count: count
                )
                return try body(typed, desc.shape)
            }
            // Safe fallback only when a bundle author packed an offset not divisible by 4 bytes.
            var alignedCopy = [Float](repeating: 0, count: count)
            alignedCopy.withUnsafeMutableBytes { dst in
                dst.copyMemory(from: rawSlice)
            }
            return try alignedCopy.withUnsafeBufferPointer { typed in
                try body(typed, desc.shape)
            }
        }
    }
}

/// Thread-safe loader and cache for memory-mapped `.bin` ``VoicePrompt`` blobs inside a VoiceBundle.
public final class VoicePromptStore: @unchecked Sendable {
    public let bundleURL: URL
    public let manifest: VoiceBundleManifest

    private let cacheLock = OSAllocatedUnfairLock(initialState: [String: VoicePrompt]())

    /// Create a prompt store bound to a validated ``VoiceBundleManifest`` directory.
    ///
    /// - Parameters:
    ///   - bundleURL: Root directory of the `.gsvbundle` outside any git repository.
    ///   - manifest: Validated ``VoiceBundleManifest``.
    public init(bundleURL: URL, manifest: VoiceBundleManifest) {
        self.bundleURL = bundleURL.standardizedFileURL
        self.manifest = manifest
    }

    /// Load and verify a named voice prompt using memory-mapped I/O (`Data.ReadingOptions.mappedIfSafe`).
    ///
    /// `Data(contentsOf:options: .mappedIfSafe)` maps the read-only `.bin` file into virtual address space
    /// instead of eagerly allocating dirty heap memory, allowing the OS to page out unused tensor pages under pressure.
    ///
    /// - Parameters:
    ///   - voiceName: Voice identifier from `manifest.voices.prompts`, or `nil` for `manifest.voices.defaultVoice`.
    ///   - verifySHA256: Whether to verify the full file SHA-256 digest before returning (default `true`).
    /// - Returns: Cached or newly mapped ``VoicePrompt``.
    /// - Throws: ``GSVError.voiceNotFound`` or ``GSVError.voicePromptIntegrityFailed``.
    public func loadPrompt(named voiceName: String? = nil, verifySHA256: Bool = true) throws -> VoicePrompt {
        let resolvedName = voiceName ?? manifest.voices.defaultVoice
        if let cached = cacheLock.withLock({ $0[resolvedName] }) {
            return cached
        }

        guard let entry = manifest.voices.prompts[resolvedName] else {
            throw GSVError.voiceNotFound(resolvedName)
        }

        let fileURL = bundleURL.appendingPathComponent(entry.path, isDirectory: false).standardizedFileURL
        let data: Data
        do {
            // `.mappedIfSafe` uses read-only mmap on local APFS/HFS+ files, avoiding heap duplication.
            data = try Data(contentsOf: fileURL, options: [.mappedIfSafe])
        } catch {
            throw GSVError.voicePromptIntegrityFailed(
                "Unable to map voice prompt '\(resolvedName)' at '\(entry.path)': \(error.localizedDescription)"
            )
        }

        guard data.count == entry.bytes else {
            throw GSVError.voicePromptIntegrityFailed(
                "Voice '\(resolvedName)' byte count mismatch: expected \(entry.bytes), got \(data.count)"
            )
        }

        if verifySHA256 {
            let digest = SHA256.hash(data: data)
            let actualHex = digest.map { String(format: "%02x", $0) }.joined()
            guard actualHex == entry.sha256 else {
                throw GSVError.voicePromptIntegrityFailed(
                    "Voice '\(resolvedName)' SHA-256 mismatch: expected \(entry.sha256), got \(actualHex)"
                )
            }
        }

        var descriptors: [String: VoiceTensorDescriptor] = [:]
        descriptors.reserveCapacity(entry.tensors.count)
        for (tensorName, slice) in entry.tensors {
            let end = slice.offset + slice.byteLength
            guard slice.offset >= 0, slice.byteLength >= 0, end <= data.count else {
                throw GSVError.voicePromptIntegrityFailed(
                    "Tensor '\(tensorName)' in voice '\(resolvedName)' exceeds file size \(data.count)"
                )
            }
            let expectedBytes = slice.shape.reduce(1, *) * slice.dtype.byteSize
            guard slice.byteLength == expectedBytes else {
                throw GSVError.voicePromptIntegrityFailed(
                    "Tensor '\(tensorName)' in voice '\(resolvedName)' byteLength \(slice.byteLength) != \(expectedBytes)"
                )
            }
            descriptors[tensorName] = VoiceTensorDescriptor(
                name: tensorName,
                dtype: slice.dtype,
                shape: slice.shape,
                offset: slice.offset,
                byteLength: slice.byteLength
            )
        }

        let prompt = VoicePrompt(
            name: resolvedName,
            language: entry.language,
            mappedData: data,
            descriptors: descriptors
        )
        return cacheLock.withLock { cache in
            if let existing = cache[resolvedName] {
                return existing
            }
            cache[resolvedName] = prompt
            return prompt
        }
    }

    public func clearCache() {
        // Move storage out of the lock so mapped Data handles are released outside cacheLock.
        let evicted: [String: VoicePrompt] = cacheLock.withLock { cache in
            var drained: [String: VoicePrompt] = [:]
            swap(&drained, &cache)
            return drained
        }
        _ = evicted
    }
}

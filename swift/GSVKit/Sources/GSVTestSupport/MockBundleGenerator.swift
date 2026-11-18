import CryptoKit
import Foundation
import GSVRuntime

/// Creates valid temporary `.gsvbundle` directories with synthetic voice `.bin` blobs
/// strictly outside the git repository for unit testing.
public enum MockBundleGenerator {
    /// Generate a valid temporary `.gsvbundle` directory containing `bundle_manifest.json`
    /// and a packed little-endian `voices/default.bin` file with real SHA-256 digests.
    ///
    /// - Parameters:
    ///   - sampleRate: Output PCM sample rate (`24_000`, `32_000`, `48_000`, etc.).
    ///   - hopSamples: Samples per acoustic/latent frame.
    ///   - coreFrames: Vocoder core window width in frames.
    ///   - haloFrames: Vocoder one-sided halo width in frames.
    ///   - receptiveFieldFrames: One-sided vocoder receptive field in frames.
    ///   - maxResidentBuckets: LRU bucket residency limit (`1...8`).
    ///   - prewarmEnabled: Whether background bucket prewarm is enabled.
    ///   - prewarmMinAvailableMB: Minimum available memory headroom in MiB for prewarming.
    ///   - retainKVState: Whether stateful KV cache persists between utterances.
    ///   - pressureCriticalActions: Ordered actions executed on critical memory pressure.
    /// - Returns: Tuple `(bundleURL, manifest)` pointing to the temporary directory.
    /// - Throws: File I/O or manifest validation errors.
    public static func createTemporaryVITSBundle(
        sampleRate: Int = 32_000,
        hopSamples: Int = 640,
        coreFrames: Int = 128,
        haloFrames: Int = 16,
        receptiveFieldFrames: Int = 11,
        maxResidentBuckets: Int = 2,
        prewarmEnabled: Bool = true,
        prewarmMinAvailableMB: Int = 400,
        retainKVState: Bool = true,
        pressureCriticalActions: [String] = [
            "cancel_prewarm",
            "evict_idle_buckets",
            "shrink_scratch",
            "release_kv_state",
        ]
    ) throws -> (bundleURL: URL, manifest: VoiceBundleManifest) {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("gsvkit-test-bundle-\(UUID().uuidString)", isDirectory: true)
        let voicesDir = root.appendingPathComponent("voices", isDirectory: true)
        try FileManager.default.createDirectory(at: voicesDir, withIntermediateDirectories: true)

        // Pack 4 synthetic tensors into `voices/default.bin`:
        // - prompt_phone_ids: int32[4]   (16 bytes)
        // - prompt_codes:     int32[1,4] (16 bytes)
        // - ge:               float32[1,4,1] (16 bytes)
        // - ge_text:          float32[1,4,1] (16 bytes)
        var blob = Data()
        let phoneIDs: [Int32] = [10, 21, 32, 43]
        let promptCodes: [Int32] = [101, 202, 303, 404]
        let ge: [Float] = [0.1, 0.2, 0.3, 0.4]
        let geText: [Float] = [-0.1, -0.2, -0.3, -0.4]

        let phoneOffset = blob.count
        appendLittleEndian(phoneIDs, to: &blob)
        let codesOffset = blob.count
        appendLittleEndian(promptCodes, to: &blob)
        let geOffset = blob.count
        appendLittleEndian(ge, to: &blob)
        let geTextOffset = blob.count
        appendLittleEndian(geText, to: &blob)

        let voiceFileURL = voicesDir.appendingPathComponent("default.bin", isDirectory: false)
        try blob.write(to: voiceFileURL)
        let voiceSHA256 = SHA256.hash(data: blob).map { String(format: "%02x", $0) }.joined()
        let zeroDigest = String(repeating: "0", count: 64)
        let windowFrames = coreFrames + 2 * haloFrames

        let manifestDict: [String: Any] = [
            "schema": "gsv-voicebundle/1.0",
            "requires_runtime": "0.1.0",
            "bundle_id": "mock-vits-voice",
            "family": [
                "id": "gsv-vits",
                "variant": "v2ProPlus",
                "config_version": 1,
            ],
            "audio": [
                "sample_rate": sampleRate,
                "channels": 1,
                "sample_format": "float32",
            ],
            "frontend": [
                "id": "ja-openjtalk",
                "symbol_set": "gsv-symbols-v2",
            ],
            "backend": [
                "id": "coreml",
                "min_os": [
                    "iOS": "18.0",
                    "macOS": "15.0",
                ],
                "required_capabilities": [
                    "stateful_kv",
                    "multifunction",
                ],
            ],
            "artifacts": [
                "semantic": [
                    "path": "models/semantic.mlmodelc",
                    "format": "mlmodelc",
                    "sha256": zeroDigest,
                    "bytes": 4096,
                    "precision": "fp16",
                    "compute_units": "cpu_and_gpu",
                    "functions": ["prefill_256", "prefill_384", "step"],
                    "state": [
                        "kv_capacity": 1024,
                        "dtype": "fp16",
                        "bytes": 1024,
                    ],
                ],
                "acoustic": [
                    "path": "models/acoustic.mlmodelc",
                    "format": "mlmodelc",
                    "sha256": zeroDigest,
                    "bytes": 4096,
                    "precision": "fp16",
                    "compute_units": "cpu_and_gpu",
                    "functions": ["prior_96", "prior_128", "prior_256", "flow_96", "flow_128", "flow_256"],
                ],
                "vocoder": [
                    "path": "models/vocoder.mlmodelc",
                    "format": "mlmodelc",
                    "sha256": zeroDigest,
                    "bytes": 4096,
                    "precision": "fp16",
                    "compute_units": "all",
                    "functions": ["vocoder"],
                ],
            ],
            "pipeline": [
                "semantic": [
                    "artifact": "semantic",
                    "prefill_buckets": [256, 384],
                    "functions": [
                        "prefill": "prefill_{B}",
                        "step": "step",
                    ],
                    "vocab_size": 1025,
                    "eos_token": 1024,
                    "max_new_tokens": 64,
                    "sampler_defaults": [
                        "top_k": 15,
                        "top_p": 1.0,
                        "temperature": 1.0,
                        "repetition_penalty": 1.35,
                    ],
                ],
                "acoustic": [
                    "artifact": "acoustic",
                    "buckets": [96, 128, 256],
                    "functions": [
                        "prior": "prior_{B}",
                        "flow": "flow_{B}",
                    ],
                    "bucket_key": "max_codes_phones",
                    "latent_frames_per_code": 2,
                ],
                "vocoder": [
                    "artifact": "vocoder",
                    "function": "vocoder",
                    "input": "latent",
                    "hop_samples": hopSamples,
                    "receptive_field_frames": receptiveFieldFrames,
                    "window": [
                        "frames": windowFrames,
                        "core": coreFrames,
                        "halo": haloFrames,
                    ],
                ],
            ],
            "voices": [
                "default_voice": "default",
                "tensor_schema": [
                    "prompt_phone_ids": "int32[P]",
                    "prompt_codes": "int32[1,T]",
                    "ge": "float32[1,4,1]",
                    "ge_text": "float32[1,4,1]",
                ],
                "prompts": [
                    "default": [
                        "path": "voices/default.bin",
                        "sha256": voiceSHA256,
                        "bytes": blob.count,
                        "language": "ja",
                        "tensors": [
                            "prompt_phone_ids": [
                                "dtype": "int32",
                                "shape": [4],
                                "offset": phoneOffset,
                                "byte_length": 16,
                            ],
                            "prompt_codes": [
                                "dtype": "int32",
                                "shape": [1, 4],
                                "offset": codesOffset,
                                "byte_length": 16,
                            ],
                            "ge": [
                                "dtype": "float32",
                                "shape": [1, 4, 1],
                                "offset": geOffset,
                                "byte_length": 16,
                            ],
                            "ge_text": [
                                "dtype": "float32",
                                "shape": [1, 4, 1],
                                "offset": geTextOffset,
                                "byte_length": 16,
                            ],
                        ],
                    ],
                ],
            ],
            "memory_policy": [
                "max_resident_buckets": maxResidentBuckets,
                "prewarm": [
                    "enabled": prewarmEnabled,
                    "strategy": prewarmEnabled ? "predicted_bucket" : "none",
                    "min_available_mb": prewarmMinAvailableMB,
                ],
                "kv_state": [
                    "retain_between_utterances": retainKVState,
                ],
                "scratch_pool_max_mb": 16,
                "pressure_response": [
                    "warning": ["cancel_prewarm", "evict_idle_buckets", "shrink_scratch"],
                    "critical": pressureCriticalActions,
                    "background": ["cancel_prewarm", "evict_idle_buckets", "release_kv_state"],
                ],
            ],
            "resolved_policy": [
                "policy_version": 1,
                "profile": "balanced_dialogue",
                "policy_sha256": zeroDigest,
                "buckets": [
                    "strategy": "fixed",
                    "semantic_prefill": [256, 384],
                    "acoustic": [96, 128, 256],
                ],
                "vocoder_window": [
                    "core_frames": coreFrames,
                    "halo_frames": haloFrames,
                    "safety_margin_frames": max(0, haloFrames - receptiveFieldFrames),
                ],
                "precision": [
                    "semantic": "fp16",
                    "acoustic": "fp16",
                    "vocoder": "fp16",
                ],
                "compute_units": [
                    "semantic": "cpu_and_gpu",
                    "acoustic": "cpu_and_gpu",
                    "vocoder": "all",
                ],
            ],
            "quality_gate": [
                "numeric": ["status": "pass"],
                "ear_review": "pending",
            ],
            "provenance": [
                "tool_version": "gsv-apple 0.1.0",
                "created_at": "2026-11-18T00:00:00Z",
                "source_sha256": [
                    "gpt": zeroDigest,
                    "sovits": zeroDigest,
                ],
            ],
        ]

        let jsonData = try JSONSerialization.data(withJSONObject: manifestDict, options: [.prettyPrinted, .sortedKeys])
        let manifestURL = root.appendingPathComponent("bundle_manifest.json", isDirectory: false)
        try jsonData.write(to: manifestURL)
        let manifest = try VoiceBundleManifest.load(from: manifestURL)
        return (root, manifest)
    }

    private static func appendLittleEndian(_ values: [Int32], to data: inout Data) {
        for v in values {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
    }

    private static func appendLittleEndian(_ values: [Float], to data: inout Data) {
        for v in values {
            var bits = v.bitPattern.littleEndian
            withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
        }
    }
}

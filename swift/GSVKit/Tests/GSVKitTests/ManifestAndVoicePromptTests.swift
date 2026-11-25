import CryptoKit
import Foundation
import GSVRuntime
import GSVTestSupport
import XCTest

final class ManifestAndVoicePromptTests: XCTestCase {
    private var tempDirs: [URL] = []

    override func tearDown() {
        for dir in tempDirs {
            try? FileManager.default.removeItem(at: dir)
        }
        tempDirs.removeAll()
        super.tearDown()
    }

    func testValidVITSManifestAndMappedVoicePromptLoading() throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            sampleRate: 32_000,
            hopSamples: 640,
            coreFrames: 128,
            haloFrames: 16,
            receptiveFieldFrames: 11
        )
        tempDirs.append(bundleURL)

        XCTAssertEqual(manifest.family.id, .gsvVITS)
        XCTAssertEqual(manifest.audio.sampleRate, 32_000)

        let store = VoicePromptStore(bundleURL: bundleURL, manifest: manifest)
        let prompt = try store.loadPrompt()
        XCTAssertEqual(prompt.name, "default")
        XCTAssertEqual(prompt.language, "ja")

        try prompt.withInt32Tensor("prompt_phone_ids") { buf, shape in
            XCTAssertEqual(shape, [4])
            XCTAssertEqual(Array(buf), [10, 21, 32, 43])
        }
        try prompt.withInt32Tensor("prompt_codes") { buf, shape in
            XCTAssertEqual(shape, [1, 4])
            XCTAssertEqual(Array(buf), [101, 202, 303, 404])
        }
        try prompt.withFloat32Tensor("ge") { buf, shape in
            XCTAssertEqual(shape, [1, 4, 1])
            XCTAssertEqual(buf[0], 0.1, accuracy: 1e-6)
            XCTAssertEqual(buf[3], 0.4, accuracy: 1e-6)
        }

        // Verify SHA-256 integrity rejection when the mapped file is modified.
        let voiceURL = bundleURL.appendingPathComponent("voices/default.bin")
        var tampered = try Data(contentsOf: voiceURL)
        tampered[0] ^= 0xFF
        try tampered.write(to: voiceURL)

        store.clearCache()
        XCTAssertThrowsError(try store.loadPrompt(verifySHA256: true)) { err in
            guard case GSVError.voicePromptIntegrityFailed = err else {
                XCTFail("Expected voicePromptIntegrityFailed, got \(err)")
                return
            }
        }
        XCTAssertThrowsError(try store.loadPrompt(named: "nonexistent")) { err in
            XCTAssertEqual(err as? GSVError, .voiceNotFound("nonexistent"))
        }
    }

    func testValidCFMManifestAndMinorSchemaCompatibility() throws {
        let (bundleURL, _) = try MockBundleGenerator.createTemporaryVITSBundle()
        tempDirs.append(bundleURL)

        let zeroDigest = String(repeating: "0", count: 64)
        let cfmJSON: [String: Any] = [
            "schema": "gsv-voicebundle/1.3",
            "requires_runtime": "0.1.0",
            "bundle_id": "mock-cfm-voice",
            "x-experimental-note": ["ignored": true],
            "family": [
                "id": "gsv-cfm",
                "variant": "v4",
                "config_version": 1,
            ],
            "audio": [
                "sample_rate": 48_000,
                "channels": 1,
                "sample_format": "float32",
            ],
            "frontend": [
                "id": "ja-openjtalk",
                "symbol_set": "gsv-symbols-v2",
            ],
            "backend": [
                "id": "coreai",
                "min_os": ["iOS": "27.0"],
            ],
            "artifacts": [
                "semantic": [
                    "path": "models/semantic.aimodel",
                    "format": "aimodel",
                    "sha256": zeroDigest,
                    "bytes": 100,
                    "precision": "fp16",
                    "compute_units": "cpu_and_gpu",
                    "functions": ["prefill_256", "step"],
                ],
                "encoder": [
                    "path": "models/encoder.aimodel",
                    "format": "aimodel",
                    "sha256": zeroDigest,
                    "bytes": 100,
                    "precision": "fp16",
                    "compute_units": "cpu_and_gpu",
                    "functions": ["encode_128", "encode_256"],
                ],
                "cfm": [
                    "path": "models/cfm.aimodel",
                    "format": "aimodel",
                    "sha256": zeroDigest,
                    "bytes": 100,
                    "precision": "fp16",
                    "compute_units": "cpu_and_gpu",
                    "functions": ["step"],
                ],
                "vocoder": [
                    "path": "models/vocoder.aimodel",
                    "format": "aimodel",
                    "sha256": zeroDigest,
                    "bytes": 100,
                    "precision": "fp16",
                    "compute_units": "all",
                ],
            ],
            "pipeline": [
                "semantic": [
                    "artifact": "semantic",
                    "prefill_buckets": [256],
                    "functions": ["prefill": "prefill_{B}", "step": "step"],
                    "eos_token": 1024,
                    "max_new_tokens": 100,
                    "sampler_defaults": ["top_k": 15, "top_p": 1.0, "temperature": 1.0],
                ],
                "encoder": [
                    "artifact": "encoder",
                    "buckets": [128, 256],
                    "function": "encode_{B}",
                    "bucket_key": "mel_frames",
                    "mel_frames_per_code": 4.0,
                ],
                "cfm": [
                    "artifact": "cfm",
                    "function": "step",
                    "solver": "euler",
                    "loop": "host",
                    "steps": ["default": 8, "min": 4, "max": 32],
                    "chunk_frames": 256,
                    "overlap_frames": 16,
                    "prompt_frames": 64,
                    "mel_bins": 100,
                ],
                "vocoder": [
                    "artifact": "vocoder",
                    "input": "mel",
                    "hop_samples": 480,
                    "receptive_field_frames": 12,
                    "window": ["frames": 160, "core": 128, "halo": 16],
                ],
            ],
            "voices": [
                "default_voice": "default",
                "tensor_schema": [
                    "prompt_phone_ids": "int32[P]",
                    "ref_mel": "float32[1,100,Tm]",
                ],
                "prompts": [
                    "default": [
                        "path": "voices/default.bin",
                        "sha256": zeroDigest,
                        "bytes": 816,
                        "tensors": [
                            "prompt_phone_ids": [
                                "dtype": "int32",
                                "shape": [4],
                                "offset": 0,
                                "byte_length": 16,
                            ],
                            "ref_mel": [
                                "dtype": "float32",
                                "shape": [1, 100, 2],
                                "offset": 16,
                                "byte_length": 800,
                            ],
                        ],
                    ],
                ],
            ],
            "memory_policy": [
                "max_resident_buckets": 2,
                "prewarm": ["enabled": true, "strategy": "predicted_bucket", "min_available_mb": 300],
                "kv_state": ["retain_between_utterances": true],
                "pressure_response": [
                    "warning": ["cancel_prewarm", "evict_idle_buckets"],
                    "critical": ["cancel_prewarm", "evict_idle_buckets", "release_kv_state"],
                ],
            ],
            "resolved_policy": [
                "policy_version": 1,
                "profile": "balanced_dialogue",
                "policy_sha256": zeroDigest,
                "buckets": ["strategy": "fixed"],
                "vocoder_window": ["core_frames": 128, "halo_frames": 16, "safety_margin_frames": 4],
                "precision": ["semantic": "fp16", "vocoder": "fp16"],
                "compute_units": ["semantic": "cpu_and_gpu", "vocoder": "all"],
            ],
            "quality_gate": [
                "numeric": ["status": "pass"],
                "ear_review": "pending",
            ],
            "provenance": [
                "tool_version": "gsv-apple 0.1.0",
                "created_at": "2026-11-18T00:00:00Z",
                "source_sha256": ["gpt": zeroDigest],
            ],
        ]

        let data = try JSONSerialization.data(withJSONObject: cfmJSON)
        let manifest = try VoiceBundleManifest.decodeAndValidate(from: data)
        XCTAssertEqual(manifest.family.id, .gsvCFM)
        XCTAssertEqual(manifest.audio.sampleRate, 48_000)

        // Core ML MockBackend must reject a Core AI manifest at load time.
        XCTAssertThrowsError(try BackendValidator.validateCompatibility(manifest: manifest, backendType: MockBackend.self)) { err in
            XCTAssertEqual(err as? GSVError, .incompatibleBackend(expected: "coreai", actual: "coreml"))
        }
    }

    func testSemanticValidationRejectsContractViolations() throws {
        let (bundleURL, _) = try MockBundleGenerator.createTemporaryVITSBundle()
        tempDirs.append(bundleURL)
        let manifestURL = bundleURL.appendingPathComponent("bundle_manifest.json")
        let baseRaw = try Data(contentsOf: manifestURL)

        func mutatedJSON(_ mutate: (inout [String: Any]) -> Void) throws -> Data {
            var obj = try XCTUnwrap(JSONSerialization.jsonObject(with: baseRaw) as? [String: Any])
            mutate(&obj)
            return try JSONSerialization.data(withJSONObject: obj)
        }

        // 1. Unknown major schema version rejected.
        let badSchema = try mutatedJSON { $0["schema"] = "gsv-voicebundle/2.0" }
        XCTAssertThrowsError(try VoiceBundleManifest.decodeAndValidate(from: badSchema))

        // 2. Path traversal in relpath rejected.
        let badRelpath = try mutatedJSON { root in
            var artifacts = root["artifacts"] as! [String: Any]
            var voc = artifacts["vocoder"] as! [String: Any]
            voc["path"] = "../outside.mlmodelc"
            artifacts["vocoder"] = voc
            root["artifacts"] = artifacts
        }
        XCTAssertThrowsError(try VoiceBundleManifest.decodeAndValidate(from: badRelpath))

        // 3. Invalid vocoder window equation (halo < receptive_field_frames) rejected.
        let badWindow = try mutatedJSON { root in
            var pipeline = root["pipeline"] as! [String: Any]
            var voc = pipeline["vocoder"] as! [String: Any]
            voc["window"] = ["frames": 136, "core": 128, "halo": 4]
            pipeline["vocoder"] = voc
            root["pipeline"] = pipeline
        }
        XCTAssertThrowsError(try VoiceBundleManifest.decodeAndValidate(from: badWindow))

        // 4. Non-ascending buckets rejected.
        let badBuckets = try mutatedJSON { root in
            var pipeline = root["pipeline"] as! [String: Any]
            var acoustic = pipeline["acoustic"] as! [String: Any]
            acoustic["buckets"] = [128, 96, 256]
            pipeline["acoustic"] = acoustic
            root["pipeline"] = pipeline
        }
        XCTAssertThrowsError(try VoiceBundleManifest.decodeAndValidate(from: badBuckets))

        // 5. Frontend mismatch rejected.
        let validManifest = try VoiceBundleManifest.decodeAndValidate(from: baseRaw)
        let wrongFrontend = MockTextFrontend(frontendID: "ja-openjtalk", symbolSet: "wrong-symbols")
        XCTAssertThrowsError(try FrontendValidator.validateCompatibility(manifest: validManifest, frontend: wrongFrontend))

        // 6. Unknown top-level key (without 'x-') rejected; 'x-' accepted.
        let badTopKey = try mutatedJSON { $0["routes"] = ["normal": "default"] }
        XCTAssertThrowsError(try VoiceBundleManifest.decodeAndValidate(from: badTopKey))
        let validExtKey = try mutatedJSON { $0["x-custom"] = ["ok": 1] }
        XCTAssertNoThrow(try VoiceBundleManifest.decodeAndValidate(from: validExtKey))

        // 7. Unknown provenance key rejected.
        let badProv = try mutatedJSON { root in
            var prov = root["provenance"] as! [String: Any]
            prov["checkpoint_path"] = "hidden.ckpt"
            root["provenance"] = prov
        }
        XCTAssertThrowsError(try VoiceBundleManifest.decodeAndValidate(from: badProv))

        // 8. Trailing newline in sha256 rejected.
        let badNewlineHash = try mutatedJSON { root in
            var artifacts = root["artifacts"] as! [String: Any]
            var voc = artifacts["vocoder"] as! [String: Any]
            voc["sha256"] = String(repeating: "0", count: 64) + "\n"
            artifacts["vocoder"] = voc
            root["artifacts"] = artifacts
        }
        XCTAssertThrowsError(try VoiceBundleManifest.decodeAndValidate(from: badNewlineHash))

        // 9. kv_capacity < max(prefill_buckets) rejected.
        let badKV = try mutatedJSON { root in
            var artifacts = root["artifacts"] as! [String: Any]
            var sem = artifacts["semantic"] as! [String: Any]
            var state = sem["state"] as! [String: Any]
            state["kv_capacity"] = 128
            sem["state"] = state
            artifacts["semantic"] = sem
            root["artifacts"] = artifacts
        }
        XCTAssertThrowsError(try VoiceBundleManifest.decodeAndValidate(from: badKV))

        // 10. {B} inside single-function vocoder.function rejected.
        let badSingleFn = try mutatedJSON { root in
            var pipeline = root["pipeline"] as! [String: Any]
            var voc = pipeline["vocoder"] as! [String: Any]
            voc["function"] = "vocoder_{B}"
            pipeline["vocoder"] = voc
            root["pipeline"] = pipeline
        }
        XCTAssertThrowsError(try VoiceBundleManifest.decodeAndValidate(from: badSingleFn))

        // 11. specialization on mlmodelc rejected; mixed precision without fp32_ops rejected.
        let badSpec = try mutatedJSON { root in
            var artifacts = root["artifacts"] as! [String: Any]
            var voc = artifacts["vocoder"] as! [String: Any]
            voc["specialization"] = ["architecture": "arm64", "preferred_compute": "gpu"]
            artifacts["vocoder"] = voc
            root["artifacts"] = artifacts
        }
        XCTAssertThrowsError(try VoiceBundleManifest.decodeAndValidate(from: badSpec))

        let badMixed = try mutatedJSON { root in
            var artifacts = root["artifacts"] as! [String: Any]
            var voc = artifacts["vocoder"] as! [String: Any]
            voc["precision"] = "mixed"
            voc["quantization"] = ["method": "linear", "nbits": 8]
            artifacts["vocoder"] = voc
            root["artifacts"] = artifacts
        }
        XCTAssertThrowsError(try VoiceBundleManifest.decodeAndValidate(from: badMixed))

        // 12. Out-of-order corpus_stats quantiles rejected.
        let badStats = try mutatedJSON { root in
            var rp = root["resolved_policy"] as! [String: Any]
            var buckets = rp["buckets"] as! [String: Any]
            buckets["corpus_stats"] = ["lines": 100, "p50": 50.0, "p95": 40.0, "p99": 90.0]
            rp["buckets"] = buckets
            root["resolved_policy"] = rp
        }
        XCTAssertThrowsError(try VoiceBundleManifest.decodeAndValidate(from: badStats))
    }

    func testMalformedAndCorruptedVoiceBundleLoading() throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            sampleRate: 32_000,
            hopSamples: 640,
            coreFrames: 128,
            haloFrames: 16,
            receptiveFieldFrames: 11
        )
        tempDirs.append(bundleURL)
        let manifestURL = bundleURL.appendingPathComponent("bundle_manifest.json")
        let baseRaw = try Data(contentsOf: manifestURL)

        func mutatedJSON(_ mutate: (inout [String: Any]) -> Void) throws -> Data {
            var obj = try XCTUnwrap(JSONSerialization.jsonObject(with: baseRaw) as? [String: Any])
            mutate(&obj)
            return try JSONSerialization.data(withJSONObject: obj)
        }

        // Bad JSON syntax rejected with manifestDecodeFailed.
        let malformedJSON = Data("{\"schema\": \"gsv-voicebundle/1.0\", broken".utf8)
        XCTAssertThrowsError(try VoiceBundleManifest.decodeAndValidate(from: malformedJSON)) { err in
            guard case GSVError.manifestDecodeFailed = err else {
                XCTFail("Expected manifestDecodeFailed, got \(err)")
                return
            }
        }

        // Cross-field violation: halo < receptive_field_frames and mismatched frames equation.
        let badHalo = try mutatedJSON { root in
            var pipeline = root["pipeline"] as! [String: Any]
            var voc = pipeline["vocoder"] as! [String: Any]
            voc["receptive_field_frames"] = 20
            voc["window"] = ["frames": 160, "core": 128, "halo": 16]
            pipeline["vocoder"] = voc
            root["pipeline"] = pipeline
        }
        XCTAssertThrowsError(try VoiceBundleManifest.decodeAndValidate(from: badHalo)) { err in
            guard case GSVError.manifestValidationFailed = err else {
                XCTFail("Expected manifestValidationFailed, got \(err)")
                return
            }
        }

        // Unsorted / duplicate prefill buckets rejected.
        let dupBuckets = try mutatedJSON { root in
            var pipeline = root["pipeline"] as! [String: Any]
            var sem = pipeline["semantic"] as! [String: Any]
            sem["prefill_buckets"] = [256, 256]
            pipeline["semantic"] = sem
            root["pipeline"] = pipeline
        }
        XCTAssertThrowsError(try VoiceBundleManifest.decodeAndValidate(from: dupBuckets))

        // Path traversal `../` in voice prompt path rejected.
        let badVoiceRelpath = try mutatedJSON { root in
            var voices = root["voices"] as! [String: Any]
            var prompts = voices["prompts"] as! [String: Any]
            var def = prompts["default"] as! [String: Any]
            def["path"] = "../escape/default.bin"
            prompts["default"] = def
            voices["prompts"] = prompts
            root["voices"] = voices
        }
        XCTAssertThrowsError(try VoiceBundleManifest.decodeAndValidate(from: badVoiceRelpath))

        // Tensor slice extending beyond declared voice file byte size rejected.
        let truncatedTensorRange = try mutatedJSON { root in
            var voices = root["voices"] as! [String: Any]
            var prompts = voices["prompts"] as! [String: Any]
            var def = prompts["default"] as! [String: Any]
            var tensors = def["tensors"] as! [String: Any]
            var ge = tensors["ge"] as! [String: Any]
            ge["offset"] = 56
            ge["byte_length"] = 16
            tensors["ge"] = ge
            def["tensors"] = tensors
            prompts["default"] = def
            voices["prompts"] = prompts
            root["voices"] = voices
        }
        XCTAssertThrowsError(try VoiceBundleManifest.decodeAndValidate(from: truncatedTensorRange))

        // Truncated `.bin` file on disk rejected by VoicePromptStore.
        let voiceURL = bundleURL.appendingPathComponent("voices/default.bin")
        let originalBlob = try Data(contentsOf: voiceURL)
        try originalBlob.prefix(originalBlob.count - 8).write(to: voiceURL)

        let store = VoicePromptStore(bundleURL: bundleURL, manifest: manifest)
        XCTAssertThrowsError(try store.loadPrompt(verifySHA256: false)) { err in
            guard case GSVError.voicePromptIntegrityFailed = err else {
                XCTFail("Expected voicePromptIntegrityFailed for truncated file, got \(err)")
                return
            }
        }

        // SHA-256 mismatch with matching byte length rejected.
        var flipped = originalBlob
        flipped[flipped.count - 1] ^= 0x01
        try flipped.write(to: voiceURL)
        store.clearCache()
        XCTAssertThrowsError(try store.loadPrompt(verifySHA256: true)) { err in
            guard case GSVError.voicePromptIntegrityFailed = err else {
                XCTFail("Expected voicePromptIntegrityFailed for sha256 mismatch, got \(err)")
                return
            }
        }

        // Missing voice `.bin` file rejected.
        try FileManager.default.removeItem(at: voiceURL)
        store.clearCache()
        XCTAssertThrowsError(try store.loadPrompt(verifySHA256: true)) { err in
            guard case GSVError.voicePromptIntegrityFailed = err else {
                XCTFail("Expected voicePromptIntegrityFailed for missing voice file, got \(err)")
                return
            }
        }
    }
}

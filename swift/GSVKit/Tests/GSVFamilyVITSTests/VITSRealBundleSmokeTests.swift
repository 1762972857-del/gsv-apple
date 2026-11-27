import Foundation
import GSVBackendCoreML
import GSVFamilyVITS
import GSVRuntime
import XCTest

final class VITSRealBundleSmokeTests: XCTestCase {
    private struct FixedPhonesFrontend: TextFrontend {
        let frontendID: String
        let symbolSet: String
        let phones: [Int32]

        func process(text: String) throws -> [FrontendSegment] {
            [FrontendSegment(phoneIDs: phones, text: text, language: "ja")]
        }
    }

    func testRealCoreMLVITSBundleEndToEnd() async throws {
        guard let rawPath = ProcessInfo.processInfo.environment["GSV_REAL_BUNDLE"], !rawPath.isEmpty else {
            throw XCTSkip("Set GSV_REAL_BUNDLE to run opt-in real Core ML VITS bundle smoke test")
        }

        let bundleURL = URL(fileURLWithPath: rawPath, isDirectory: true)
        let manifestURL = bundleURL.appendingPathComponent("bundle_manifest.json", isDirectory: false)
        let manifest = try VoiceBundleManifest.load(from: manifestURL)
        XCTAssertEqual(manifest.family.id, .gsvVITS)

        let voiceStore = VoicePromptStore(bundleURL: bundleURL, manifest: manifest)
        let defaultVoice = try voiceStore.loadPrompt()
        let samplePhones: [Int32] = try defaultVoice.withInt32Tensor("prompt_phone_ids") { buf, _ in
            let count = min(24, buf.count)
            return Array(buf[0..<count])
        }
        XCTAssertFalse(samplePhones.isEmpty)

        let frontend = FixedPhonesFrontend(
            frontendID: manifest.frontend.id,
            symbolSet: manifest.frontend.symbolSet,
            phones: samplePhones
        )
        let backend = CoreMLBackend()
        let pipeline = try VITSPipeline(
            manifest: manifest,
            bundleURL: bundleURL,
            backend: backend,
            frontend: frontend,
            voiceStore: voiceStore
        )
        let worker = SerialSynthesisWorker(pipeline: pipeline)

        final class Collector: @unchecked Sendable {
            var samples: [Float] = []
            var chunkCount = 0
            var firstChunkNs: UInt64?
        }

        func runOnce(label: String, seed: UInt64) async throws {
            let collector = Collector()
            let t0 = DispatchTime.now().uptimeNanoseconds

            let result = try await worker.synthesize(
                text: "real-bundle-\(label)",
                seed: seed,
                noiseSeed: seed
            ) { chunk in
                if collector.firstChunkNs == nil {
                    collector.firstChunkNs = DispatchTime.now().uptimeNanoseconds
                }
                XCTAssertEqual(chunk.sampleRate, manifest.audio.sampleRate)
                XCTAssertTrue(chunk.samples.allSatisfy(\.isFinite))
                collector.chunkCount += 1
                collector.samples.append(contentsOf: chunk.samples)
            }

            let ttfaMs = collector.firstChunkNs.map { Double($0 - t0) / 1_000_000.0 } ?? 0.0
            XCTAssertGreaterThan(result.totalSamples, 0)
            XCTAssertEqual(collector.chunkCount, result.totalChunks)
            XCTAssertEqual(Int64(collector.samples.count), result.totalSamples)

            var sumSq: Double = 0.0
            var peak: Float = 0.0
            for s in collector.samples {
                sumSq += Double(s) * Double(s)
                let a = abs(s)
                if a > peak { peak = a }
            }
            let rms = sqrt(sumSq / Double(max(1, collector.samples.count)))
            XCTAssertGreaterThan(rms, 1e-4, "Synthesized PCM audio must be non-silent (rms=\(rms))")
            XCTAssertLessThanOrEqual(peak, 1.05, "Synthesized PCM peak out of range (peak=\(peak))")

            let hop = manifest.pipeline.vocoder.hopSamples
            let framesPerCode: Int
            if case .vits(let cfg) = manifest.pipeline {
                framesPerCode = cfg.acoustic.latentFramesPerCode
            } else {
                framesPerCode = 2
            }
            let approxCodes = max(1, Int(result.totalSamples) / max(1, hop * framesPerCode))
            let msPerCode = (result.elapsedSeconds * 1000.0) / Double(approxCodes)

            print(
                String(
                    format: "[GSV_REAL_BUNDLE:%@] sr=%d chunks=%d codes=%d samples=%lld dur=%.2fs elapsed=%.3fs ttfa=%.1fms rtf=%.3f total_ms_per_code=%.2f rms=%.4f peak=%.4f",
                    label,
                    result.sampleRate,
                    result.totalChunks,
                    approxCodes,
                    result.totalSamples,
                    result.audioDurationSeconds,
                    result.elapsedSeconds,
                    ttfaMs,
                    result.realTimeFactor,
                    msPerCode,
                    rms,
                    peak
                )
            )
        }

        try await runOnce(label: "cold", seed: 2026)
        try await runOnce(label: "warm", seed: 2027)
    }
}

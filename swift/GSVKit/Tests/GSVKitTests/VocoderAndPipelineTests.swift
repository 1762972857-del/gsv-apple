import Foundation
import GSVRuntime
import GSVTestSupport
import XCTest

final class VocoderAndPipelineTests: XCTestCase {
    private var tempDirs: [URL] = []

    override func tearDown() {
        for dir in tempDirs {
            try? FileManager.default.removeItem(at: dir)
        }
        tempDirs.removeAll()
        super.tearDown()
    }

    func testWindowedVocoderSeamEquivalenceAcross24k32k48k() throws {
        let configs: [(sampleRate: Int, hop: Int, core: Int, halo: Int, rf: Int, totalFrames: Int)] = [
            (24_000, 480, 64, 16, 11, 175),
            (32_000, 640, 128, 16, 11, 293),
            (48_000, 480, 96, 12, 12, 211),
        ]

        for cfg in configs {
            let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
                sampleRate: cfg.sampleRate,
                hopSamples: cfg.hop,
                coreFrames: cfg.core,
                haloFrames: cfg.halo,
                receptiveFieldFrames: cfg.rf
            )
            tempDirs.append(bundleURL)

            let backend = MockBackend(
                hopSamples: cfg.hop,
                receptiveFieldFrames: cfg.rf
            )
            let frontend = MockTextFrontend()
            let memoryManager = MemoryBudgetManager<MockBackend>(policy: manifest.memoryPolicy)
            let pipeline = try MockFamilyPipeline(
                manifest: manifest,
                bundleURL: bundleURL,
                backend: backend,
                frontend: frontend,
                memoryManager: memoryManager
            )

            let (windowed, whole) = try pipeline.compareWindowedVsWholeUtteranceVocoder(totalFrames: cfg.totalFrames)
            XCTAssertEqual(windowed.count, cfg.totalFrames * cfg.hop, "Sample count mismatch at \(cfg.sampleRate) Hz")
            XCTAssertEqual(windowed.count, whole.count, "Length mismatch at \(cfg.sampleRate) Hz")

            var maxAbsDiff: Float = 0.0
            for idx in 0..<windowed.count {
                let diff = abs(windowed[idx] - whole[idx])
                if diff > maxAbsDiff {
                    maxAbsDiff = diff
                }
            }
            XCTAssertLessThan(maxAbsDiff, 1e-6, "Seam mismatch at \(cfg.sampleRate) Hz: \(maxAbsDiff)")
        }
    }

    func testPipelineEndToEndSynthesisAcrossSampleRates() async throws {
        for (sampleRate, hop) in [(24_000, 480), (32_000, 640), (48_000, 480)] {
            let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
                sampleRate: sampleRate,
                hopSamples: hop,
                coreFrames: 16,
                haloFrames: 12,
                receptiveFieldFrames: 11
            )
            tempDirs.append(bundleURL)

            let backend = MockBackend(targetSemanticTokens: 14, hopSamples: hop, receptiveFieldFrames: 11)
            let frontend = MockTextFrontend(phonesPerSegment: 10)
            let memoryManager = MemoryBudgetManager<MockBackend>(policy: manifest.memoryPolicy)
            let pipeline = try MockFamilyPipeline(
                manifest: manifest,
                bundleURL: bundleURL,
                backend: backend,
                frontend: frontend,
                memoryManager: memoryManager
            )
            let worker = SerialSynthesisWorker(pipeline: pipeline)

            final class Collector: @unchecked Sendable {
                var chunks: [AudioChunk] = []
            }
            let collector = Collector()
            let result = try await worker.synthesize(
                text: "segment one|segment two",
                seed: 42,
                noiseSeed: 99
            ) { chunk in
                XCTAssertEqual(chunk.sampleRate, sampleRate)
                collector.chunks.append(chunk)
            }

            XCTAssertEqual(result.sampleRate, sampleRate)
            XCTAssertEqual(result.segmentCount, 2)
            XCTAssertGreaterThan(result.totalSamples, 0)
            XCTAssertEqual(result.totalChunks, collector.chunks.count)
        }
    }
}

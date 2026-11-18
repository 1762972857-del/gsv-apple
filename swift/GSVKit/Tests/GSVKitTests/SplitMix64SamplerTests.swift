import Darwin.malloc
import Foundation
import GSVRuntime
import XCTest

final class SplitMix64SamplerTests: XCTestCase {
    func testDeterminismAndOSEntropySeeding() throws {
        let vocabSize = 1025
        var logits = [Float](repeating: -2.0, count: vocabSize)
        logits[10] = 6.0
        logits[20] = 5.5
        logits[30] = 5.0
        let history: [Int32] = [10, 42]
        let config = SamplerConfig(
            topK: 15,
            topP: 1.0,
            temperature: 1.0,
            repetitionPenalty: 1.35,
            minTokens: 4,
            eosTokenID: 1024
        )
        let poolA = ScratchBufferPool(initialVocabCapacity: vocabSize, initialTopKCapacity: 15)
        let poolB = ScratchBufferPool(initialVocabCapacity: vocabSize, initialTopKCapacity: 15)

        var rngA = SplitMix64RNG(seed: 123456789)
        var rngB = SplitMix64RNG(seed: 123456789)
        for iter in 0..<20 {
            let resA = try SplitMix64Sampler.sampleToken(
                logits: logits,
                history: history,
                iteration: iter,
                config: config,
                scratch: poolA,
                rng: &rngA
            )
            let resB = try SplitMix64Sampler.sampleToken(
                logits: logits,
                history: history,
                iteration: iter,
                config: config,
                scratch: poolB,
                rng: &rngB
            )
            XCTAssertEqual(resA.token, resB.token)
            XCTAssertEqual(resA.finished, resB.finished)
        }
        XCTAssertEqual(rngA.state, rngB.state)

        // OS entropy constructor should yield distinct states.
        let ent1 = SplitMix64RNG(seed: nil)
        let ent2 = SplitMix64RNG(seed: nil)
        XCTAssertNotEqual(ent1.state, ent2.state)
    }

    func testMinTokensEOSSuppressionAndNonFiniteRejection() throws {
        let vocabSize = 64
        var logits = [Float](repeating: -5.0, count: vocabSize)
        logits[63] = 50.0 // Huge EOS logit
        logits[7] = 1.0
        let config = SamplerConfig(
            topK: 5,
            topP: 1.0,
            temperature: 1.0,
            repetitionPenalty: 1.0,
            minTokens: 5,
            eosTokenID: 63
        )
        let pool = ScratchBufferPool(initialVocabCapacity: vocabSize, initialTopKCapacity: 5)
        var rng = SplitMix64RNG(seed: 77)

        for iter in 0..<5 {
            let step = try SplitMix64Sampler.sampleToken(
                logits: logits,
                history: [],
                iteration: iter,
                config: config,
                scratch: pool,
                rng: &rng
            )
            XCTAssertFalse(step.finished, "EOS must be suppressed while iteration \(iter) < minTokens")
            XCTAssertNotEqual(step.token, 63)
        }

        let allowed = try SplitMix64Sampler.sampleToken(
            logits: logits,
            history: [],
            iteration: 5,
            config: config,
            scratch: pool,
            rng: &rng
        )
        XCTAssertTrue(allowed.finished)
        XCTAssertEqual(allowed.token, 63)

        logits[3] = Float.nan
        XCTAssertThrowsError(
            try SplitMix64Sampler.sampleToken(
                logits: logits,
                history: [],
                iteration: 5,
                config: config,
                scratch: pool,
                rng: &rng
            )
        ) { err in
            guard case GSVError.nonFiniteValues = err else {
                XCTFail("Expected nonFiniteValues error, got \(err)")
                return
            }
        }
    }

    func testZeroHeapAllocationsPerSamplingStep() throws {
        let vocabSize = 1025
        var logits = [Float](repeating: -1.0, count: vocabSize)
        for i in 0..<15 {
            logits[i * 17 + 3] = Float(15 - i)
        }
        var history = [Int32](repeating: 0, count: 64)
        for i in 0..<history.count {
            history[i] = Int32((i * 13) % (vocabSize - 1))
        }

        let config = SamplerConfig(
            topK: 15,
            topP: 1.0,
            temperature: 1.0,
            repetitionPenalty: 1.35,
            minTokens: 11,
            eosTokenID: 1024
        )
        let scratch = ScratchBufferPool(initialVocabCapacity: vocabSize, initialTopKCapacity: 15)
        var rng = SplitMix64RNG(seed: 2026)

        try logits.withUnsafeBufferPointer { logitsBuf in
            try history.withUnsafeBufferPointer { historyBuf in
                // Warm up 5 steps outside the measurement window.
                for step in 0..<5 {
                    _ = try SplitMix64Sampler.sampleToken(
                        logits: logitsBuf,
                        history: historyBuf,
                        iteration: step,
                        config: config,
                        scratch: scratch,
                        rng: &rng
                    )
                }

                // Measure total malloc zone allocation delta across 500 sampling iterations.
                var before = malloc_statistics_t()
                malloc_zone_statistics(nil, &before)

                for step in 0..<500 {
                    _ = try SplitMix64Sampler.sampleToken(
                        logits: logitsBuf,
                        history: historyBuf,
                        iteration: step + 5,
                        config: config,
                        scratch: scratch,
                        rng: &rng
                    )
                }

                var after = malloc_statistics_t()
                malloc_zone_statistics(nil, &after)

                XCTAssertLessThanOrEqual(after.blocks_in_use, before.blocks_in_use, "Live heap block count grew during sampler loop")
                XCTAssertEqual(after.size_allocated, before.size_allocated, "Heap bytes were allocated during sampler loop")
            }
        }
    }

    func testTiedUniformLogitsTruncatedToTopKWithZeroAllocations() throws {
        let vocabSize = 1025
        let topK = 15
        // Uniform all-equal logits: tie-breaking in favor of smaller token ID must keep strictly [0 ..< topK].
        let uniformLogits = [Float](repeating: 1.0, count: vocabSize)
        let configTopP = SamplerConfig(
            topK: topK,
            topP: 0.7,
            temperature: 1.0,
            repetitionPenalty: 1.0,
            minTokens: 0,
            eosTokenID: 1024
        )
        let scratch = ScratchBufferPool(initialVocabCapacity: vocabSize, initialTopKCapacity: topK)
        var rng = SplitMix64RNG(seed: 999)

        try uniformLogits.withUnsafeBufferPointer { logitsBuf in
            let emptyHistory = UnsafeBufferPointer<Int32>(start: nil, count: 0)
            // Warm up before malloc measurement.
            for i in 0..<5 {
                let step = try SplitMix64Sampler.sampleToken(
                    logits: logitsBuf,
                    history: emptyHistory,
                    iteration: i,
                    config: configTopP,
                    scratch: scratch,
                    rng: &rng
                )
                XCTAssertLessThan(Int(step.token), topK, "Tied logits must truncate strictly to topK=\(topK)")
            }

            var before = malloc_statistics_t()
            malloc_zone_statistics(nil, &before)

            for i in 0..<250 {
                let step = try SplitMix64Sampler.sampleToken(
                    logits: logitsBuf,
                    history: emptyHistory,
                    iteration: i + 5,
                    config: configTopP,
                    scratch: scratch,
                    rng: &rng
                )
                XCTAssertLessThan(Int(step.token), topK, "Tied logits overflowed topK=\(topK)")
            }

            var after = malloc_statistics_t()
            malloc_zone_statistics(nil, &after)

            XCTAssertLessThanOrEqual(after.blocks_in_use, before.blocks_in_use)
            XCTAssertEqual(after.size_allocated, before.size_allocated)
        }
    }
}

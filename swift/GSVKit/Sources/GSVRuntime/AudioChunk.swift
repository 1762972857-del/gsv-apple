import Foundation

/// Audio PCM chunk emitted by a ``ModelFamilyPipeline`` during streaming synthesis.
///
/// Sample-rate agnostic: carries `sampleRate` from `manifest.audio.sample_rate` so
/// ``AudioStreamPlayer`` never hardcodes `24 kHz`, `32 kHz`, or `48 kHz`.
public struct AudioChunk: Sendable, Equatable {
    public let utteranceID: UUID
    public let index: Int
    public let startSample: Int64
    public let sampleRate: Int
    public let samples: [Float]

    /// Duration of this chunk in seconds (`samples.count / sampleRate`).
    @inlinable
    public var durationSeconds: Double {
        guard sampleRate > 0 else { return 0.0 }
        return Double(samples.count) / Double(sampleRate)
    }

    /// Create an audio PCM chunk.
    ///
    /// - Parameters:
    ///   - utteranceID: Identifier of the utterance owning this chunk.
    ///   - index: Zero-based sequential chunk index within the utterance.
    ///   - startSample: Global sample position at `sampleRate`.
    ///   - sampleRate: Output PCM sample rate in Hz from `manifest.audio.sample_rate`.
    ///   - samples: Mono `Float32` PCM samples.
    public init(
        utteranceID: UUID,
        index: Int,
        startSample: Int64,
        sampleRate: Int,
        samples: [Float]
    ) {
        self.utteranceID = utteranceID
        self.index = index
        self.startSample = startSample
        self.sampleRate = sampleRate
        self.samples = samples
    }
}

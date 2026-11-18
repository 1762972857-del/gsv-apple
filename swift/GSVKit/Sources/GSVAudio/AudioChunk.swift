import AVFoundation
import GSVRuntime

extension AudioChunk {
    /// Convert this mono `Float32` chunk into an `AVAudioPCMBuffer` matching `format`.
    ///
    /// - Parameters:
    ///   - format: Mono `Float32` `AVAudioFormat` configured at `self.sampleRate`.
    /// - Returns: Populated `AVAudioPCMBuffer`.
    /// - Throws: ``GSVRuntime.GSVError.audioFailure`` if format or buffer allocation fails.
    public func makePCMBuffer(format: AVAudioFormat) throws -> AVAudioPCMBuffer {
        let frameCount = AVAudioFrameCount(samples.count)
        guard let pcmBuffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount) else {
            throw GSVError.audioFailure("Failed to allocate AVAudioPCMBuffer for \(samples.count) frames")
        }
        pcmBuffer.frameLength = frameCount
        guard let channelData = pcmBuffer.floatChannelData?[0] else {
            throw GSVError.audioFailure("AVAudioPCMBuffer missing floatChannelData[0]")
        }
        samples.withUnsafeBufferPointer { src in
            guard let base = src.baseAddress else { return }
            channelData.update(from: base, count: samples.count)
        }
        return pcmBuffer
    }
}

import Foundation
import GSVRuntime

public enum VITSAttentionBias {
    public static let maskValue: Float = -10000.0

    @inlinable
    public static func fillPrefillAttentionBias(
        textLength: Int,
        promptLength: Int,
        bucket: Int,
        into destination: UnsafeMutableBufferPointer<Float>
    ) throws {
        let l0 = textLength + promptLength
        guard textLength >= 0, promptLength >= 0, l0 <= bucket, bucket > 0 else {
            throw GSVError.invalidTensorShape(
                "Invalid prefill attention bias dimensions: text=\(textLength), prompt=\(promptLength), bucket=\(bucket)"
            )
        }
        let total = bucket * bucket
        guard destination.count >= total, let base = destination.baseAddress else {
            throw GSVError.invalidTensorShape(
                "Attention bias buffer too small: need \(total), got \(destination.count)"
            )
        }

        for idx in 0..<total {
            base[idx] = maskValue
        }

        for q in 0..<textLength {
            let row = q * bucket
            for k in 0..<textLength {
                base[row + k] = 0.0
            }
        }

        for p in 0..<promptLength {
            let q = textLength + p
            let row = q * bucket
            for k in 0...q {
                base[row + k] = 0.0
            }
        }

        // Padded queries attend to themselves so softmax stays finite (no NaNs).
        for idx in l0..<bucket {
            base[idx * bucket + idx] = 0.0
        }
    }
}

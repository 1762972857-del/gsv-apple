import Foundation

/// Errors thrown by the immutable `GSVRuntime` and `GSVAudio` layers.
public enum GSVError: Error, LocalizedError, Sendable, Equatable {
    /// Synthesis or streaming playback exited cooperatively via ``GSVCancellationToken``.
    case cancelled
    /// Decoding `bundle_manifest.json` failed at the JSON / `Codable` level.
    case manifestDecodeFailed(String)
    /// Cross-field or structural semantic validation of `bundle_manifest.json` failed.
    case manifestValidationFailed([String])
    /// The manifest declares an unsupported schema major version or incompatible runtime requirement.
    case unsupportedSchemaVersion(String)
    /// The loaded `InferenceBackend` does not match `manifest.backend.id`.
    case incompatibleBackend(expected: String, actual: String)
    /// The loaded `InferenceBackend` lacks one or more capabilities required by the manifest.
    case missingCapabilities(required: [String])
    /// The loaded `TextFrontend` symbol set or ID does not match the manifest contract.
    case frontendMismatch(expectedID: String, expectedSymbolSet: String, actualID: String, actualSymbolSet: String)
    /// Requested voice prompt identifier is absent from `manifest.voices.prompts`.
    case voiceNotFound(String)
    /// Memory-mapped voice prompt file failed size, SHA-256, or tensor-offset bounds verification.
    case voicePromptIntegrityFailed(String)
    /// No static bucket in the manifest covers the requested sequence length.
    case bucketNotFound(requestedLength: Int, availableBuckets: [Int])
    /// Tensor dimensions or element counts violate the expected shape contract.
    case invalidTensorShape(String)
    /// Logits or audio samples contained NaN or infinite floating-point values.
    case nonFiniteValues(String)
    /// The sampler received an empty logits buffer.
    case emptyLogits
    /// Critical memory pressure triggered `release_all_models` at a safe checkpoint.
    case modelUnloadedOnMemoryPressure
    /// Backend-specific load or execution failure surfaced through the generic runtime.
    case backendFailure(String)
    /// Audio engine configuration, buffer allocation, or offline manual rendering failed.
    case audioFailure(String)

    /// Human-readable error summary for diagnostics and logging.
    public var errorDescription: String? {
        switch self {
        case .cancelled:
            return "Operation cancelled cooperatively"
        case .manifestDecodeFailed(let detail):
            return "Failed to decode VoiceBundle manifest: \(detail)"
        case .manifestValidationFailed(let issues):
            return "VoiceBundle manifest validation failed: \(issues.joined(separator: "; "))"
        case .unsupportedSchemaVersion(let schema):
            return "Unsupported VoiceBundle schema or runtime version: \(schema)"
        case .incompatibleBackend(let expected, let actual):
            return "Incompatible backend: manifest requires '\(expected)', got '\(actual)'"
        case .missingCapabilities(let required):
            return "Backend is missing required capabilities: \(required.joined(separator: ", "))"
        case .frontendMismatch(let expID, let expSym, let actID, let actSym):
            return "Frontend mismatch: manifest expects (\(expID), \(expSym)), got (\(actID), \(actSym))"
        case .voiceNotFound(let name):
            return "Voice prompt '\(name)' was not found in manifest"
        case .voicePromptIntegrityFailed(let detail):
            return "Voice prompt integrity check failed: \(detail)"
        case .bucketNotFound(let requested, let available):
            return "No static bucket covers length \(requested); available buckets: \(available)"
        case .invalidTensorShape(let detail):
            return "Invalid tensor shape: \(detail)"
        case .nonFiniteValues(let detail):
            return "Non-finite floating-point values encountered: \(detail)"
        case .emptyLogits:
            return "Sampler logits buffer must not be empty"
        case .modelUnloadedOnMemoryPressure:
            return "Models were unloaded at a safe checkpoint due to critical memory pressure"
        case .backendFailure(let detail):
            return "Inference backend error: \(detail)"
        case .audioFailure(let detail):
            return "Audio player error: \(detail)"
        }
    }
}

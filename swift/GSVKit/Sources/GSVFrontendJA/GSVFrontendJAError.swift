import Foundation

public enum GSVFrontendJAError: Error, LocalizedError, Sendable, Equatable {
    case openJTalkNotBuilt
    case dictionaryMissing(String)
    case userDictionaryMissing(String)
    case extractionFailed(String)

    public var errorDescription: String? {
        switch self {
        case .openJTalkNotBuilt:
            return "Native OpenJTalk XCFramework is not linked; run tools/build_openjtalk.sh --install-link."
        case .dictionaryMissing(let path):
            return "OpenJTalk dictionary directory not found: \(path)"
        case .userDictionaryMissing(let path):
            return "OpenJTalk user dictionary file not found: \(path)"
        case .extractionFailed(let message):
            return "OpenJTalk frontend failed: \(message)"
        }
    }
}

import Foundation

/// A single normalized synthesis segment produced by a ``TextFrontend`` plugin.
///
/// Long user text is segmented by the language frontend so each segment fits within the
/// bundle's largest semantic/acoustic bucket without truncation.
public struct FrontendSegment: Sendable, Equatable {
    /// Model-vocabulary phoneme IDs aligned with `manifest.frontend.symbol_set`.
    public let phoneIDs: [Int32]
    /// Normalized segment text corresponding to `phoneIDs`.
    public let text: String
    /// Optional ISO language code for multilingual frontends.
    public let language: String?

    /// Create a frontend segment.
    ///
    /// - Parameters:
    ///   - phoneIDs: Phoneme ID sequence matching the bundle's `symbol_set`.
    ///   - text: Normalized segment text.
    ///   - language: Optional language identifier.
    public init(phoneIDs: [Int32], text: String, language: String? = nil) {
        self.phoneIDs = phoneIDs
        self.text = text
        self.language = language
    }
}

/// Language frontend contract converting raw text into phoneme ID segments.
///
/// Implementations live in plugin targets (e.g. `GSVFrontendJA`) and never import
/// Core ML, Core AI, or playback logic.
public protocol TextFrontend: Sendable {
    /// Frontend plugin identifier matching `manifest.frontend.id` (e.g. `ja-openjtalk`).
    var frontendID: String { get }
    /// Phoneme symbol table version matching `manifest.frontend.symbol_set`.
    var symbolSet: String { get }

    /// Convert raw input text into one or more phoneme-ID segments.
    ///
    /// - Parameters:
    ///   - text: Raw user text to synthesize.
    /// - Returns: Non-empty (or empty for whitespace-only input) array of ``FrontendSegment`` values.
    /// - Throws: Frontend tokenization or dictionary errors.
    func process(text: String) throws -> [FrontendSegment]
}

/// Verifies at load time that a ``TextFrontend`` matches the bundle manifest's symbol contract.
public enum FrontendValidator {
    /// Verify `frontend.frontendID` and `frontend.symbolSet` against `manifest.frontend`.
    ///
    /// - Parameters:
    ///   - manifest: Validated ``VoiceBundleManifest``.
    ///   - frontend: Concrete ``TextFrontend`` plugin instance.
    /// - Throws: ``GSVError.frontendMismatch`` if ID or `symbol_set` differs.
    public static func validateCompatibility<Frontend: TextFrontend>(
        manifest: VoiceBundleManifest,
        frontend: Frontend
    ) throws {
        if frontend.frontendID != manifest.frontend.id || frontend.symbolSet != manifest.frontend.symbolSet {
            throw GSVError.frontendMismatch(
                expectedID: manifest.frontend.id,
                expectedSymbolSet: manifest.frontend.symbolSet,
                actualID: frontend.frontendID,
                actualSymbolSet: frontend.symbolSet
            )
        }
    }
}

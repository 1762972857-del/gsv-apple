import Foundation
import GSVRuntime

public struct JapaneseG2PResult: Sendable, Equatable {
    public let preprocessedText: String
    public let normalizedText: String
    public let rawSymbols: [String]
    public let phoneSymbols: [String]
    public let phoneIDs: [Int32]
}

public final class JapaneseOpenJTalkFrontend: TextFrontend, @unchecked Sendable {
    public let frontendID: String = "ja-openjtalk"
    public let symbolSet: String = "gsv-symbols-v2"

    private let labelProvider: any FullContextLabelProvider
    private let maxTargetPhones: Int
    private let asciiPrepass: Bool
    private let preprocessor = JapaneseTextPreprocessor()
    private let labelParser = FullContextLabelParser()

    public init(
        labelProvider: any FullContextLabelProvider,
        maxTargetPhones: Int = 500,
        asciiPrepass: Bool = true
    ) {
        self.labelProvider = labelProvider
        self.maxTargetPhones = max(1, maxTargetPhones)
        self.asciiPrepass = asciiPrepass
    }

    public convenience init(
        dictionaryURL: URL,
        userDictionaryURL: URL? = nil,
        maxTargetPhones: Int = 500,
        asciiPrepass: Bool = true
    ) throws {
        let provider = try OpenJTalkLabelProvider(
            dictionaryURL: dictionaryURL,
            userDictionaryURL: userDictionaryURL
        )
        self.init(
            labelProvider: provider,
            maxTargetPhones: maxTargetPhones,
            asciiPrepass: asciiPrepass
        )
    }

    public func process(text: String) throws -> [FrontendSegment] {
        let effectiveText = (asciiPrepass && preprocessor.containsHalfWidthASCII(text))
            ? preprocessor.applyASCIIAcronymPrepass(text)
            : text

        let cut0Segments = preprocessor.preprocessSegments(effectiveText, mode: .targetCut0)
        if cut0Segments.isEmpty {
            return []
        }

        var segments: [FrontendSegment] = []
        for segText in cut0Segments {
            let sub = try subsplitIfOversized(segText, limit: maxTargetPhones)
            for item in sub {
                segments.append(
                    FrontendSegment(
                        phoneIDs: item.phoneIDs,
                        text: item.normalizedText,
                        language: "ja"
                    )
                )
            }
        }
        return segments
    }

    public func processSegment(_ preprocessedSegment: String) throws -> JapaneseG2PResult {
        var normText = preprocessor.normalizeJapanese(preprocessedSegment)
        var (rawSymbols, mapped) = try runNormalized(normText)

        // Upstream TextPreprocessor.get_phones_and_bert retries once with leading "." when phones < 6.
        if mapped.ids.count < 6 {
            normText = preprocessor.normalizeJapanese("." + preprocessedSegment)
            (rawSymbols, mapped) = try runNormalized(normText)
        }

        return JapaneseG2PResult(
            preprocessedText: preprocessedSegment,
            normalizedText: normText,
            rawSymbols: rawSymbols,
            phoneSymbols: mapped.symbols,
            phoneIDs: mapped.ids
        )
    }

    private func runNormalized(
        _ normText: String
    ) throws -> (rawSymbols: [String], mapped: (symbols: [String], ids: [Int32])) {
        let (chunks, marks) = preprocessor.splitForOpenJTalk(normText)
        var labelsPerChunk: [[String]] = []
        labelsPerChunk.reserveCapacity(chunks.count)
        for chunk in chunks {
            if chunk.isEmpty {
                labelsPerChunk.append([])
            } else {
                labelsPerChunk.append(try labelProvider.extractFullContextLabels(for: chunk))
            }
        }
        let rawSymbols = try labelParser.parseToRawSymbols(labelsPerChunk: labelsPerChunk, marks: marks)
        let mapped = GSVSymbolsV2.mapSymbols(rawSymbols)
        return (rawSymbols, mapped)
    }

    private func subsplitIfOversized(_ segmentText: String, limit: Int) throws -> [JapaneseG2PResult] {
        let g2p = try processSegment(segmentText)
        if g2p.phoneIDs.count <= limit {
            return [g2p]
        }

        let subLimit = min(limit, 240)
        let delimiterGroups = [
            "\u{3002}\u{FF01}\u{FF1F}!?",
            "\u{3001}\u{FF0C},;\u{FF1B}:\u{FF1A}",
            " \u{3000}\u{FF09})\u{300D}\u{300F}\u{3011}",
        ]

        for delims in delimiterGroups {
            let rawClauses = JapaneseTextPreprocessor.splitKeepingDelimiters(segmentText, delimiters: delims)
            let clauses = JapaneseTextPreprocessor.mergeNonSubstantiveClauses(rawClauses)
            if clauses.count > 1 {
                var result: [JapaneseG2PResult] = []
                var currentText = ""
                for clause in clauses {
                    let candidate = currentText + clause
                    let candG2P = try processSegment(candidate)
                    if candG2P.phoneIDs.count <= subLimit {
                        currentText = candidate
                    } else if !currentText.isEmpty {
                        result.append(contentsOf: try subsplitIfOversized(currentText, limit: subLimit))
                        currentText = clause
                    } else {
                        result.append(contentsOf: try subsplitIfOversized(clause, limit: subLimit))
                        currentText = ""
                    }
                }
                if !currentText.isEmpty {
                    result.append(contentsOf: try subsplitIfOversized(currentText, limit: subLimit))
                }
                return result
            }
        }

        let scalars = Array(segmentText.unicodeScalars)
        if scalars.count <= 1 {
            throw GSVFrontendJAError.extractionFailed(
                "Single character produces \(g2p.phoneIDs.count) phones > maxTargetPhones=\(limit)"
            )
        }
        let splitIndex = JapaneseTextPreprocessor.chooseNaturalSplitIndex(scalars)
        let leftText = String(String.UnicodeScalarView(scalars[0..<splitIndex]))
        let rightText = String(String.UnicodeScalarView(scalars[splitIndex..<scalars.count]))
        let left = try subsplitIfOversized(leftText, limit: subLimit)
        let right = try subsplitIfOversized(rightText, limit: subLimit)
        return left + right
    }
}

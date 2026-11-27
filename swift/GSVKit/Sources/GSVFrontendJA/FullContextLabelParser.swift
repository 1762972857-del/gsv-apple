import Foundation

private struct LabelRegex: @unchecked Sendable {
    let regex: NSRegularExpression
}

public struct FullContextLabelParser: Sendable {
    private static let unvoicedVowels: Set<String> = ["A", "E", "I", "O", "U"]
    private static let missingNumericDefault = -50
    private static let postReplacePhMap: [String: String] = [
        "\u{FF1A}": ",",
        "\u{FF1B}": ",",
        "\u{FF0C}": ",",
        "\u{3002}": ".",
        "\u{FF01}": "!",
        "\u{FF1F}": "?",
        "\n": ".",
        "\u{00B7}": ",",
        "\u{3001}": ",",
        "...": "\u{2026}",
    ]

    private static let regexP3 = LabelRegex(regex: try! NSRegularExpression(pattern: "\\-(.*?)\\+"))
    private static let regexE3 = LabelRegex(regex: try! NSRegularExpression(pattern: "!(\\d+)_"))
    private static let regexA1 = LabelRegex(regex: try! NSRegularExpression(pattern: "/A:([0-9\\-]+)\\+"))
    private static let regexA2 = LabelRegex(regex: try! NSRegularExpression(pattern: "\\+(\\d+)\\+"))
    private static let regexA3 = LabelRegex(regex: try! NSRegularExpression(pattern: "\\+(\\d+)/"))
    private static let regexF1 = LabelRegex(regex: try! NSRegularExpression(pattern: "/F:(\\d+)_"))

    public init() {}

    public func parseSingleChunk(_ labels: [String]) throws -> [String] {
        try parseToRawSymbols(labelsPerChunk: [labels], marks: [])
    }

    public func parseToRawSymbols(labelsPerChunk: [[String]], marks: [String]) throws -> [String] {
        var rawSymbols: [String] = []

        for (idx, chunkLabels) in labelsPerChunk.enumerated() {
            if !chunkLabels.isEmpty {
                let nLabels = chunkLabels.count
                var chunkPhones: [String] = []
                chunkPhones.reserveCapacity(nLabels * 2)

                for pos in 0..<nLabels {
                    let labCurr = chunkLabels[pos]
                    guard var p3 = Self.firstMatchGroup1(Self.regexP3.regex, in: labCurr) else {
                        throw GSVFrontendJAError.extractionFailed("Missing p3 phoneme feature in label: \(labCurr)")
                    }
                    if Self.unvoicedVowels.contains(p3) {
                        p3 = p3.lowercased()
                    }

                    if p3 == "sil" {
                        if pos == 0 {
                            chunkPhones.append("^")
                        } else if pos == nLabels - 1 {
                            let e3 = Self.numericFeature(Self.regexE3.regex, in: labCurr)
                            if e3 == 0 {
                                chunkPhones.append("$")
                            } else if e3 == 1 {
                                chunkPhones.append("?")
                            }
                        }
                        continue
                    }
                    if p3 == "pau" {
                        chunkPhones.append("_")
                        continue
                    }

                    chunkPhones.append(p3)
                    let a1 = Self.numericFeature(Self.regexA1.regex, in: labCurr)
                    let a2 = Self.numericFeature(Self.regexA2.regex, in: labCurr)
                    let a3 = Self.numericFeature(Self.regexA3.regex, in: labCurr)
                    let f1 = Self.numericFeature(Self.regexF1.regex, in: labCurr)
                    let a2Next = pos + 1 < nLabels
                        ? Self.numericFeature(Self.regexA2.regex, in: chunkLabels[pos + 1])
                        : Self.missingNumericDefault

                    if a3 == 1 && a2Next == 1 && "aeiouAEIOUNcl".contains(p3) {
                        chunkPhones.append("#")
                    } else if a1 == 0 && a2Next == a2 + 1 && a2 != f1 {
                        chunkPhones.append("]")
                    } else if a2 == 1 && a2Next == 2 {
                        chunkPhones.append("[")
                    }
                }

                // Drop outer sil boundary markers (^ and $/?) matching upstream pyopenjtalk_g2p_prosody[1:-1].
                if chunkPhones.count >= 2 {
                    rawSymbols.append(contentsOf: chunkPhones[1..<(chunkPhones.count - 1)])
                }
            }

            if idx < marks.count {
                if marks[idx] == " " {
                    continue
                }
                rawSymbols.append(marks[idx].replacingOccurrences(of: " ", with: ""))
            }
        }

        return rawSymbols.map { Self.postReplacePhMap[$0] ?? $0 }
    }

    private static func firstMatchGroup1(_ regex: NSRegularExpression, in text: String) -> String? {
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        guard let match = regex.firstMatch(in: text, range: range), match.numberOfRanges >= 2 else {
            return nil
        }
        let g1 = match.range(at: 1)
        guard g1.location != NSNotFound, let swiftRange = Range(g1, in: text) else {
            return nil
        }
        return String(text[swiftRange])
    }

    private static func numericFeature(_ regex: NSRegularExpression, in text: String) -> Int {
        guard let raw = firstMatchGroup1(regex, in: text), let parsed = Int(raw) else {
            return missingNumericDefault
        }
        return parsed
    }
}

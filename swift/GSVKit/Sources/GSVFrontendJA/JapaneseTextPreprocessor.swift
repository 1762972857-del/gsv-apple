import Foundation

public enum JapanesePreprocessingMode: String, Sendable {
    case targetCut0 = "target_cut0"
    case prompt = "prompt"
}

private struct CompiledRegex: @unchecked Sendable {
    let regex: NSRegularExpression
}

public struct JapaneseTextPreprocessor: Sendable {
    private static let splitsSet: Set<Unicode.Scalar> = [
        "!", ",", ".", ":", "?", "~", "\u{2014}", "\u{2026}",
        "\u{3002}", "\u{FF01}", "\u{FF0C}", "\u{FF1A}", "\u{FF1F}",
    ]
    private static let step1PunctSet: Set<Unicode.Scalar> = [
        "!", ",", "-", ".", "?", "\u{2026}",
    ]
    private static let normPunctSet: Set<Unicode.Scalar> = [
        "!", "?", "\u{2026}", ",", ".", "-",
    ]
    private static let cut0PurePunctSet: Set<Unicode.Scalar> = [
        " ", "!", ",", "-", ".", "?", "\u{2026}",
    ]
    private static let mergeShortThreshold = 5
    private static let splitBigMaxLen = 510
    private static let symbolsToJapanese: [(pattern: String, replacement: String)] = [
        ("\u{FF05}", "\u{30D1}\u{30FC}\u{30BB}\u{30F3}\u{30C8}"),
    ]

    private static let letterKatakana: [Character: String] = [
        "A": "エー", "B": "ビー", "C": "シー", "D": "ディー", "E": "イー",
        "F": "エフ", "G": "ジー", "H": "エイチ", "I": "アイ", "J": "ジェイ",
        "K": "ケイ", "L": "エル", "M": "エム", "N": "エヌ", "O": "オー",
        "P": "ピー", "Q": "キュー", "R": "アール", "S": "エス", "T": "ティー",
        "U": "ユー", "V": "ブイ", "W": "ダブリュー", "X": "エックス", "Y": "ワイ",
        "Z": "ゼット",
    ]

    private static let rawAcronyms: [(pattern: String, katakana: String)] = [
        ("OpenJTalk", "オープンジェイトーク"),
        ("Core ML", "コアエムエル"),
        ("MacBook", "マックブック"),
        ("PyTorch", "パイトーチ"),
        ("watchOS", "ウォッチオーエス"),
        ("CoreML", "コアエムエル"),
        ("iPadOS", "アイパッドオーエス"),
        ("iPhone", "アイフォーン"),
        ("Python", "パイソン"),
        ("ASCII", "アスキー"),
        ("HTTPS", "エイチティーティーピーエス"),
        ("macOS", "マックオーエス"),
        ("Swift", "スウィフト"),
        ("Wi-Fi", "ワイファイ"),
        ("Xcode", "エックスコード"),
        ("HTML", "エイチティーエムエル"),
        ("HTTP", "エイチティーティーピー"),
        ("iPad", "アイパッド"),
        ("JSON", "ジェイソン"),
        ("UUID", "ユーユーアイディー"),
        ("ANE", "エーエヌイー"),
        ("API", "エーピーアイ"),
        ("BGM", "ビージーエム"),
        ("CPU", "シーピーユー"),
        ("CRT", "シーアールティー"),
        ("DVD", "ディーブイディー"),
        ("G2P", "ジーツーピー"),
        ("GHz", "ギガヘルツ"),
        ("GPS", "ジーピーエス"),
        ("GPT", "ジーピーティー"),
        ("GPU", "ジーピーユー"),
        ("IBM", "アイビーエム"),
        ("iOS", "アイオーエス"),
        ("kHz", "キロヘルツ"),
        ("LCD", "エルシーディー"),
        ("LED", "エルイーディー"),
        ("LLM", "エルエルエム"),
        ("MHz", "メガヘルツ"),
        ("NLP", "エヌエルピー"),
        ("NPU", "エヌピーユー"),
        ("PCM", "ピーシーエム"),
        ("RAM", "ラム"),
        ("ROM", "ロム"),
        ("SDK", "エスディーケー"),
        ("SNS", "エスエヌエス"),
        ("SSD", "エスエスディー"),
        ("TTS", "ティーティーエス"),
        ("URL", "ユーアールエル"),
        ("USB", "ユーエスビー"),
        ("UTF", "ユーティーエフ"),
        ("WAV", "ワブ"),
        ("AI", "エーアイ"),
        ("AR", "エーアール"),
        ("CD", "シーディー"),
        ("Hz", "ヘルツ"),
        ("ID", "アイディー"),
        ("IP", "アイピー"),
        ("MR", "エムアール"),
        ("NG", "エヌジー"),
        ("OK", "オーケー"),
        ("OS", "オーエス"),
        ("PC", "ピーシー"),
        ("TV", "ティーブイ"),
        ("UI", "ユーアイ"),
        ("UX", "ユーエックス"),
        ("VR", "ブイアール"),
        ("VS", "ブイエス"),
    ]

    private static let compiledAcronyms: [(regex: CompiledRegex, katakana: String)] = {
        let sorted = rawAcronyms.sorted { lhs, rhs in
            if lhs.pattern.count != rhs.pattern.count {
                return lhs.pattern.count > rhs.pattern.count
            }
            return lhs.pattern.lowercased() < rhs.pattern.lowercased()
        }
        return sorted.map { entry in
            let key = entry.pattern
            let left: String
            if let first = key.unicodeScalars.first {
                if (first.value >= 0x41 && first.value <= 0x5A) || (first.value >= 0x61 && first.value <= 0x7A) {
                    left = "(?<![A-Za-z])"
                } else if first.value >= 0x30 && first.value <= 0x39 {
                    left = "(?<![0-9])"
                } else {
                    left = ""
                }
            } else {
                left = ""
            }

            let right: String
            if let last = key.unicodeScalars.last {
                if (last.value >= 0x41 && last.value <= 0x5A) || (last.value >= 0x61 && last.value <= 0x7A) {
                    right = "(?![A-Za-z])"
                } else if last.value >= 0x30 && last.value <= 0x39 {
                    right = "(?![0-9])"
                } else {
                    right = ""
                }
            } else {
                right = ""
            }

            let escaped = NSRegularExpression.escapedPattern(for: key)
            let regex = try! NSRegularExpression(pattern: "\(left)\(escaped)\(right)", options: [.caseInsensitive])
            return (CompiledRegex(regex: regex), entry.katakana)
        }
    }()

    private static let asciiRunRegex = CompiledRegex(regex: try! NSRegularExpression(pattern: "[A-Za-z]+"))

    public init() {}

    public func containsHalfWidthASCII(_ text: String) -> Bool {
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        return Self.asciiRunRegex.regex.firstMatch(in: text, range: range) != nil
    }

    public func applyASCIIAcronymPrepass(_ text: String) -> String {
        var result = text
        for entry in Self.compiledAcronyms {
            let nsRange = NSRange(result.startIndex..<result.endIndex, in: result)
            let template = NSRegularExpression.escapedTemplate(for: entry.katakana)
            result = entry.regex.regex.stringByReplacingMatches(in: result, range: nsRange, withTemplate: template)
        }

        let fullRange = NSRange(result.startIndex..<result.endIndex, in: result)
        let matches = Self.asciiRunRegex.regex.matches(in: result, range: fullRange)
        if matches.isEmpty {
            return result
        }

        let mutable = NSMutableString(string: result)
        for match in matches.reversed() {
            let token = mutable.substring(with: match.range)
            var spelled = ""
            for ch in token.uppercased() {
                spelled += Self.letterKatakana[ch] ?? String(ch)
            }
            mutable.replaceCharacters(in: match.range, with: spelled)
        }
        return mutable as String
    }

    public func preprocessSegments(_ rawText: String, mode: JapanesePreprocessingMode = .targetCut0) -> [String] {
        if mode == .prompt {
            var text = Self.trimLeadingAndTrailingNewlines(rawText)
            if text.isEmpty {
                return []
            }
            if let last = text.unicodeScalars.last, !Self.splitsSet.contains(last) {
                text.append("\u{3002}")
            }
            return [text]
        }

        var text = Self.replaceConsecutivePunctuation(rawText, punctSet: Self.step1PunctSet)
        text = Self.trimLeadingAndTrailingNewlines(text)
        if text.isEmpty {
            return []
        }

        // Upstream short-prefix rule: prepend U+3002 when the opening clause has fewer than 4 scalars.
        if let first = text.unicodeScalars.first, !Self.splitsSet.contains(first) {
            let firstClause = Self.getFirstClause(text)
            if firstClause.unicodeScalars.count < 4 {
                text = "\u{3002}" + text
            }
        }

        if Self.allScalarsContained(text, in: Self.cut0PurePunctSet) {
            text = "\n"
        }

        while text.contains("\n\n") {
            text = text.replacingOccurrences(of: "\n\n", with: "\n")
        }

        let rawLines = text.components(separatedBy: "\n")
        if rawLines.allSatisfy({ $0 == " " || $0 == "\n" || $0.isEmpty }) {
            return []
        }

        let filtered = rawLines.filter { $0 != " " && !$0.isEmpty }
        let merged = Self.mergeShortTextInArray(filtered, threshold: Self.mergeShortThreshold)

        var segments: [String] = []
        for var seg in merged {
            if seg.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                continue
            }
            if !Self.containsWordCharacters(seg) {
                continue
            }
            if let last = seg.unicodeScalars.last, !Self.splitsSet.contains(last) {
                seg.append("\u{3002}")
            }
            if seg.unicodeScalars.count > Self.splitBigMaxLen {
                segments.append(contentsOf: Self.splitBigText(seg, maxLen: Self.splitBigMaxLen))
            } else {
                segments.append(seg)
            }
        }
        return segments
    }

    public func normalizeJapanese(_ text: String) -> String {
        var collapsed = ""
        collapsed.reserveCapacity(text.count)
        var prevWasSpace = false
        // Collapse runs of ASCII U+0020 while preserving full-width U+3000.
        for scalar in text.unicodeScalars {
            if scalar == " " {
                if !prevWasSpace {
                    collapsed.unicodeScalars.append(scalar)
                    prevWasSpace = true
                }
            } else {
                collapsed.unicodeScalars.append(scalar)
                prevWasSpace = false
            }
        }
        return Self.replaceConsecutivePunctuation(collapsed, punctSet: Self.normPunctSet)
    }

    private static let smallOrProlongedSet: Set<Unicode.Scalar> = Set(
        "\u{3041}\u{3043}\u{3045}\u{3047}\u{3049}\u{3063}\u{3083}\u{3085}\u{3087}\u{308E}\u{30A1}\u{30A3}\u{30A5}\u{30A7}\u{30A9}\u{30C3}\u{30E3}\u{30E5}\u{30E7}\u{30EE}\u{30F5}\u{30F6}\u{30FC}".unicodeScalars
    )
    private static let particleSet: Set<Unicode.Scalar> = Set(
        "\u{306F}\u{304C}\u{3092}\u{306B}\u{3067}\u{3068}\u{306E}\u{3078}\u{3082}\u{3084}".unicodeScalars
    )

    private enum ScalarClass {
        case katakana
        case hiragana
        case kanji
        case digit
        case asciiLetter
        case other
    }

    public func splitForOpenJTalk(_ normText: String) -> (chunks: [String], marks: [String]) {
        var text = normText
        for item in Self.symbolsToJapanese {
            text = text.replacingOccurrences(of: item.pattern, with: item.replacement)
        }
        text = text.lowercased()

        // Keep decimal points inside the chunk (normalizing full-width U+FF0E to ".") so OpenJTalk reads "ten".
        let scalars = Array(text.unicodeScalars)
        var chunks: [String] = []
        var marks: [String] = []
        var current = ""
        for i in 0..<scalars.count {
            let scalar = scalars[i]
            if Self.isJapaneseOrAlnumCharacter(scalar) {
                current.unicodeScalars.append(scalar)
            } else if Self.isDecimalPoint(at: i, in: scalars) {
                current.unicodeScalars.append(".")
            } else {
                chunks.append(current)
                current = ""
                marks.append(String(scalar))
            }
        }
        chunks.append(current)
        return (chunks, marks)
    }

    public static func splitKeepingDelimiters(_ text: String, delimiters: String) -> [String] {
        let delimSet = Set(delimiters.unicodeScalars)
        var clauses: [String] = []
        var buf = ""
        for scalar in text.unicodeScalars {
            buf.unicodeScalars.append(scalar)
            if delimSet.contains(scalar) {
                if !buf.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    clauses.append(buf)
                }
                buf = ""
            }
        }
        if !buf.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            clauses.append(buf)
        }
        return clauses
    }

    public static func mergeNonSubstantiveClauses(_ clauses: [String]) -> [String] {
        var merged: [String] = []
        var pendingPrefix = ""
        for clause in clauses {
            if clause.unicodeScalars.contains(where: { isJapaneseOrAlnumCharacter($0) }) {
                merged.append(pendingPrefix + clause)
                pendingPrefix = ""
            } else if !merged.isEmpty {
                merged[merged.count - 1] += clause
            } else {
                pendingPrefix += clause
            }
        }
        if !pendingPrefix.isEmpty {
            merged.append(pendingPrefix)
        }
        return merged
    }

    public static func isDecimalPoint(at index: Int, in scalars: [Unicode.Scalar]) -> Bool {
        guard index > 0 && index + 1 < scalars.count else {
            return false
        }
        let v = scalars[index].value
        return (v == 0x002E || v == 0xFF0E)
            && isDecimalDigit(scalars[index - 1])
            && isDecimalDigit(scalars[index + 1])
    }

    public static func chooseNaturalSplitIndex(_ scalars: [Unicode.Scalar]) -> Int {
        let count = scalars.count
        if count <= 1 {
            return 0
        }
        let mid = count / 2
        var classes: [ScalarClass] = []
        classes.reserveCapacity(count)
        var firstContent = count
        var lastContent = -1
        for i in 0..<count {
            let cls = classifyScalar(at: i, in: scalars)
            classes.append(cls)
            if cls != .other {
                if firstContent == count {
                    firstContent = i
                }
                lastContent = i
            }
        }

        var tier1a: [Int] = []
        var tier1b: [Int] = []
        var tier2: [Int] = []
        var tier3: [Int] = []
        var tier4NonSmall: [Int] = []

        for i in 1..<count {
            let leftClass = classes[i - 1]
            let rightClass = classes[i]
            let isSmall = smallOrProlongedSet.contains(scalars[i])
            if !isSmall {
                tier4NonSmall.append(i)
            }
            let inAtomicRun = (leftClass == .katakana && rightClass == .katakana)
                || (leftClass == .digit && rightClass == .digit)
                || (leftClass == .asciiLetter && rightClass == .asciiLetter)
                || isSmall
            if inAtomicRun {
                continue
            }
            // Avoid peeling off pure-punctuation/whitespace orphans in natural tiers.
            if !(firstContent < i && i <= lastContent) {
                continue
            }
            if particleSet.contains(scalars[i - 1]) {
                if rightClass == .kanji || rightClass == .katakana || rightClass == .digit || rightClass == .asciiLetter {
                    tier1a.append(i)
                }
                tier1b.append(i)
            }
            if leftClass != rightClass {
                tier2.append(i)
            }
            tier3.append(i)
        }

        func pickClosest(_ candidates: [Int]) -> Int? {
            guard var best = candidates.first else { return nil }
            var bestDist = abs(best - mid)
            for candidate in candidates.dropFirst() {
                let dist = abs(candidate - mid)
                if dist < bestDist || (dist == bestDist && candidate < best) {
                    best = candidate
                    bestDist = dist
                }
            }
            return best
        }

        for tier in [tier1a, tier1b, tier2, tier3, tier4NonSmall] {
            if let chosen = pickClosest(tier) {
                return chosen
            }
        }
        return mid
    }

    private static func isDecimalDigit(_ scalar: Unicode.Scalar) -> Bool {
        let v = scalar.value
        return (v >= 0x30 && v <= 0x39) || (v >= 0xFF10 && v <= 0xFF19)
    }

    private static func classifyScalar(at index: Int, in scalars: [Unicode.Scalar]) -> ScalarClass {
        let scalar = scalars[index]
        let v = scalar.value
        if (v >= 0x30A1 && v <= 0x30FA) || v == 0x30FC || (v >= 0xFF66 && v <= 0xFF9D) {
            return .katakana
        }
        if v >= 0x3041 && v <= 0x3096 {
            return .hiragana
        }
        if v == 0x3005 || (v >= 0x4E00 && v <= 0x9FFF) {
            return .kanji
        }
        if isDecimalDigit(scalar) || isDecimalPoint(at: index, in: scalars) {
            return .digit
        }
        if (v >= 0x41 && v <= 0x5A)
            || (v >= 0x61 && v <= 0x7A)
            || (v >= 0xFF21 && v <= 0xFF3A)
            || (v >= 0xFF41 && v <= 0xFF5A)
        {
            return .asciiLetter
        }
        return .other
    }

    private static func trimLeadingAndTrailingNewlines(_ text: String) -> String {
        let scalars = Array(text.unicodeScalars)
        var start = 0
        var end = scalars.count
        while start < end && scalars[start] == "\n" {
            start += 1
        }
        while end > start && scalars[end - 1] == "\n" {
            end -= 1
        }
        if start == 0 && end == scalars.count {
            return text
        }
        return String(String.UnicodeScalarView(scalars[start..<end]))
    }

    private static func replaceConsecutivePunctuation(_ text: String, punctSet: Set<Unicode.Scalar>) -> String {
        let scalars = Array(text.unicodeScalars)
        var out = String.UnicodeScalarView()
        out.reserveCapacity(scalars.count)
        var inRun = false
        for i in 0..<scalars.count {
            let scalar = scalars[i]
            if !isDecimalPoint(at: i, in: scalars) && punctSet.contains(scalar) {
                if !inRun {
                    out.append(scalar)
                    inRun = true
                }
            } else {
                out.append(scalar)
                inRun = false
            }
        }
        return String(out)
    }

    private static func getFirstClause(_ text: String) -> String {
        let scalars = Array(text.unicodeScalars)
        var prefix = String.UnicodeScalarView()
        for i in 0..<scalars.count {
            let scalar = scalars[i]
            if !isDecimalPoint(at: i, in: scalars) && splitsSet.contains(scalar) {
                break
            }
            prefix.append(scalar)
        }
        return String(prefix).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func allScalarsContained(_ text: String, in allowed: Set<Unicode.Scalar>) -> Bool {
        for scalar in text.unicodeScalars {
            if !allowed.contains(scalar) {
                return false
            }
        }
        return true
    }

    private static func containsWordCharacters(_ text: String) -> Bool {
        for scalar in text.unicodeScalars {
            if CharacterSet.alphanumerics.contains(scalar) || scalar == "_" {
                return true
            }
        }
        return false
    }

    private static func mergeShortTextInArray(_ texts: [String], threshold: Int) -> [String] {
        if texts.count < 2 {
            return texts
        }
        var result: [String] = []
        var acc = ""
        for element in texts {
            acc += element
            if acc.unicodeScalars.count >= threshold {
                result.append(acc)
                acc = ""
            }
        }
        if !acc.isEmpty {
            if result.isEmpty {
                result.append(acc)
            } else {
                result[result.count - 1] += acc
            }
        }
        return result
    }

    private static func splitBigText(_ text: String, maxLen: Int) -> [String] {
        let scalars = Array(text.unicodeScalars)
        var parts: [String] = []
        var buf = String.UnicodeScalarView()
        for i in 0..<scalars.count {
            let scalar = scalars[i]
            if !isDecimalPoint(at: i, in: scalars) && splitsSet.contains(scalar) {
                parts.append(String(buf))
                buf.removeAll(keepingCapacity: true)
                parts.append(String(scalar))
            } else {
                buf.append(scalar)
            }
        }
        parts.append(String(buf))

        var result: [String] = []
        var current = ""
        for part in parts {
            if current.unicodeScalars.count + part.unicodeScalars.count > maxLen {
                if !current.isEmpty {
                    result.append(current)
                }
                current = part
            } else {
                current += part
            }
        }
        if !current.isEmpty {
            result.append(current)
        }
        return result
    }

    private static func isJapaneseOrAlnumCharacter(_ scalar: Unicode.Scalar) -> Bool {
        let v = scalar.value
        if (v >= 0x41 && v <= 0x5A) || (v >= 0x61 && v <= 0x7A) {
            return true
        }
        if CharacterSet.decimalDigits.contains(scalar) {
            return true
        }
        if v == 0x3005 || (v >= 0x3040 && v <= 0x30FF) || (v >= 0x4E00 && v <= 0x9FFF) {
            return true
        }
        if (v >= 0xFF10 && v <= 0xFF19) || (v >= 0xFF21 && v <= 0xFF3A) || (v >= 0xFF41 && v <= 0xFF5A) {
            return true
        }
        return v >= 0xFF66 && v <= 0xFF9D
    }
}

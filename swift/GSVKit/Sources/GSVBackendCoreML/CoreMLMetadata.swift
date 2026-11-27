import Foundation
import GSVRuntime

public struct CoreMLFunctionSchema: Sendable, Equatable {
    public let inputNames: [String]
    public let outputNames: [String]
    public let stateNames: [String]
    public let isMultifunction: Bool
    public let resolvedFunctionName: String?

    public init(
        inputNames: [String],
        outputNames: [String],
        stateNames: [String],
        isMultifunction: Bool,
        resolvedFunctionName: String?
    ) {
        self.inputNames = inputNames
        self.outputNames = outputNames
        self.stateNames = stateNames
        self.isMultifunction = isMultifunction
        self.resolvedFunctionName = resolvedFunctionName
    }
}

public enum CoreMLMetadataParser {
    private struct SchemaFeature: Decodable {
        let name: String
    }

    private struct FunctionEntry: Decodable {
        let name: String
        let inputSchema: [SchemaFeature]?
        let outputSchema: [SchemaFeature]?
        let stateSchema: [SchemaFeature]?
    }

    private struct RootEntry: Decodable {
        let inputSchema: [SchemaFeature]?
        let outputSchema: [SchemaFeature]?
        let stateSchema: [SchemaFeature]?
        let functions: [FunctionEntry]?
        let defaultFunctionName: String?
    }

    private struct ParsedProtoFunction {
        var name: String = ""
        var inputs: [String] = []
        var outputs: [String] = []
        var states: [String] = []
    }

    private struct ParsedProtoDescription {
        var inputs: [String] = []
        var outputs: [String] = []
        var states: [String] = []
        var functions: [ParsedProtoFunction] = []
        var defaultFunctionName: String?
    }

    public static func parse(
        compiledModelURL: URL,
        sourcePackageURL: URL? = nil,
        requestedFunctionName: String
    ) throws -> CoreMLFunctionSchema {
        let metadataURL = compiledModelURL.appendingPathComponent("metadata.json")
        if FileManager.default.fileExists(atPath: metadataURL.path) {
            let data: Data
            do {
                data = try Data(contentsOf: metadataURL)
            } catch {
                throw GSVError.backendFailure("Failed to read Core ML metadata at \(metadataURL.path): \(error.localizedDescription)")
            }
            return try parse(metadataData: data, requestedFunctionName: requestedFunctionName)
        }

        // Runtime MLModel.compileModel(at:) omits metadata.json; read exact ordered schema
        // from the source .mlpackage protobuf ModelDescription when available.
        if let packageURL = sourcePackageURL {
            let specURL = packageURL.appendingPathComponent("Data/com.apple.CoreML/model.mlmodel")
            if FileManager.default.fileExists(atPath: specURL.path) {
                let data = try Data(contentsOf: specURL)
                let desc = try decodeModelDescriptionProto(from: data)
                return try schema(from: desc, requestedFunctionName: requestedFunctionName)
            }
        }

        let milURL = compiledModelURL.appendingPathComponent("model.mil")
        if FileManager.default.fileExists(atPath: milURL.path) {
            let text = try String(contentsOf: milURL, encoding: .utf8)
            return try parseMILProgramSchema(milText: text, requestedFunctionName: requestedFunctionName)
        }

        throw GSVError.backendFailure("Missing metadata.json and model.mil in Core ML artifact at \(compiledModelURL.path)")
    }

    public static func parse(metadataData: Data, requestedFunctionName: String) throws -> CoreMLFunctionSchema {
        let root = try decodeRoot(from: metadataData)

        if let functions = root.functions, !functions.isEmpty {
            guard let matched = functions.first(where: { $0.name == requestedFunctionName }) else {
                let available = functions.map(\.name).joined(separator: ", ")
                throw GSVError.backendFailure(
                    "Function '\(requestedFunctionName)' not declared in Core ML metadata (available: [\(available)])"
                )
            }
            return CoreMLFunctionSchema(
                inputNames: (matched.inputSchema ?? []).map(\.name),
                outputNames: (matched.outputSchema ?? []).map(\.name),
                stateNames: (matched.stateSchema ?? []).map(\.name),
                isMultifunction: true,
                resolvedFunctionName: matched.name
            )
        }

        // Single-function .mlmodelc bundles reject a non-nil MLModelConfiguration.functionName.
        return CoreMLFunctionSchema(
            inputNames: (root.inputSchema ?? []).map(\.name),
            outputNames: (root.outputSchema ?? []).map(\.name),
            stateNames: (root.stateSchema ?? []).map(\.name),
            isMultifunction: false,
            resolvedFunctionName: nil
        )
    }

    public static func parseDefaultStateSchema(
        compiledModelURL: URL,
        sourcePackageURL: URL? = nil,
        preferredFunctionName: String? = nil
    ) throws -> (functionName: String?, stateNames: [String]) {
        let metadataURL = compiledModelURL.appendingPathComponent("metadata.json")
        if FileManager.default.fileExists(atPath: metadataURL.path) {
            let data = try Data(contentsOf: metadataURL)
            return try parseDefaultStateSchema(metadataData: data, preferredFunctionName: preferredFunctionName)
        }

        if let packageURL = sourcePackageURL {
            let specURL = packageURL.appendingPathComponent("Data/com.apple.CoreML/model.mlmodel")
            if FileManager.default.fileExists(atPath: specURL.path) {
                let data = try Data(contentsOf: specURL)
                let desc = try decodeModelDescriptionProto(from: data)
                return defaultStateSchema(from: desc, preferredFunctionName: preferredFunctionName)
            }
        }

        let milURL = compiledModelURL.appendingPathComponent("model.mil")
        if FileManager.default.fileExists(atPath: milURL.path) {
            let text = try String(contentsOf: milURL, encoding: .utf8)
            return try parseDefaultStateFromMIL(milText: text, preferredFunctionName: preferredFunctionName)
        }

        throw GSVError.backendFailure("Missing metadata.json and model.mil in Core ML artifact at \(compiledModelURL.path)")
    }

    public static func parseDefaultStateSchema(
        metadataData: Data,
        preferredFunctionName: String? = nil
    ) throws -> (functionName: String?, stateNames: [String]) {
        let root = try decodeRoot(from: metadataData)

        if let functions = root.functions, !functions.isEmpty {
            let selected: FunctionEntry
            if let preferred = preferredFunctionName,
               let match = functions.first(where: { $0.name == preferred }) {
                selected = match
            } else if let stateful = functions.first(where: { !($0.stateSchema ?? []).isEmpty }) {
                selected = stateful
            } else if let defaultName = root.defaultFunctionName,
                      let match = functions.first(where: { $0.name == defaultName }) {
                selected = match
            } else {
                selected = functions[0]
            }
            return (selected.name, (selected.stateSchema ?? []).map(\.name))
        }

        return (nil, (root.stateSchema ?? []).map(\.name))
    }

    // MARK: - JSON Root Decoder

    private static func decodeRoot(from data: Data) throws -> RootEntry {
        let decoder = JSONDecoder()
        if let list = try? decoder.decode([RootEntry].self, from: data), let first = list.first {
            return first
        }
        if let single = try? decoder.decode(RootEntry.self, from: data) {
            return single
        }
        throw GSVError.backendFailure("Invalid Core ML metadata.json structure")
    }

    // MARK: - Minimal ModelDescription Protobuf Reader (.mlpackage fallback)

    private static func schema(
        from desc: ParsedProtoDescription,
        requestedFunctionName: String
    ) throws -> CoreMLFunctionSchema {
        if !desc.functions.isEmpty {
            guard let matched = desc.functions.first(where: { $0.name == requestedFunctionName }) else {
                let available = desc.functions.map(\.name).joined(separator: ", ")
                throw GSVError.backendFailure(
                    "Function '\(requestedFunctionName)' not declared in Core ML model (available: [\(available)])"
                )
            }
            return CoreMLFunctionSchema(
                inputNames: matched.inputs,
                outputNames: matched.outputs,
                stateNames: matched.states,
                isMultifunction: true,
                resolvedFunctionName: matched.name
            )
        }
        return CoreMLFunctionSchema(
            inputNames: desc.inputs,
            outputNames: desc.outputs,
            stateNames: desc.states,
            isMultifunction: false,
            resolvedFunctionName: nil
        )
    }

    private static func defaultStateSchema(
        from desc: ParsedProtoDescription,
        preferredFunctionName: String?
    ) -> (functionName: String?, stateNames: [String]) {
        if !desc.functions.isEmpty {
            let selected: ParsedProtoFunction
            if let preferred = preferredFunctionName,
               let match = desc.functions.first(where: { $0.name == preferred }) {
                selected = match
            } else if let stateful = desc.functions.first(where: { !$0.states.isEmpty }) {
                selected = stateful
            } else if let defaultName = desc.defaultFunctionName,
                      let match = desc.functions.first(where: { $0.name == defaultName }) {
                selected = match
            } else {
                selected = desc.functions[0]
            }
            return (selected.name, selected.states)
        }
        return (nil, desc.states)
    }

    private static func decodeModelDescriptionProto(from data: Data) throws -> ParsedProtoDescription {
        return try data.withUnsafeBytes { raw in
            let bytes = raw.bindMemory(to: UInt8.self)
            var idx = 0
            while idx < bytes.count {
                let tag = try readVarint(bytes, &idx)
                let field = tag >> 3
                let wire = tag & 0x07
                if field == 2 && wire == 2 {
                    let length = Int(try readVarint(bytes, &idx))
                    guard idx + length <= bytes.count else {
                        throw GSVError.backendFailure("Truncated Core ML ModelDescription protobuf")
                    }
                    let slice = UnsafeBufferPointer(rebasing: bytes[idx..<(idx + length)])
                    return try parseDescriptionMessage(slice)
                }
                try skipField(bytes, &idx, wireType: wire)
            }
            throw GSVError.backendFailure("Core ML model.mlmodel missing ModelDescription")
        }
    }

    private static func parseDescriptionMessage(_ bytes: UnsafeBufferPointer<UInt8>) throws -> ParsedProtoDescription {
        var result = ParsedProtoDescription()
        var idx = 0
        while idx < bytes.count {
            let tag = try readVarint(bytes, &idx)
            let field = tag >> 3
            let wire = tag & 0x07
            guard wire == 2 else {
                try skipField(bytes, &idx, wireType: wire)
                continue
            }
            let length = Int(try readVarint(bytes, &idx))
            guard idx + length <= bytes.count else {
                throw GSVError.backendFailure("Truncated field in Core ML ModelDescription")
            }
            let slice = UnsafeBufferPointer(rebasing: bytes[idx..<(idx + length)])
            idx += length

            switch field {
            case 1:
                if let name = try parseFeatureName(slice) { result.inputs.append(name) }
            case 10:
                if let name = try parseFeatureName(slice) { result.outputs.append(name) }
            case 13:
                if let name = try parseFeatureName(slice) { result.states.append(name) }
            case 20:
                result.functions.append(try parseFunctionDescription(slice))
            case 21:
                result.defaultFunctionName = String(decoding: slice, as: UTF8.self)
            default:
                break
            }
        }
        return result
    }

    private static func parseFunctionDescription(_ bytes: UnsafeBufferPointer<UInt8>) throws -> ParsedProtoFunction {
        var fn = ParsedProtoFunction()
        var idx = 0
        while idx < bytes.count {
            let tag = try readVarint(bytes, &idx)
            let field = tag >> 3
            let wire = tag & 0x07
            guard wire == 2 else {
                try skipField(bytes, &idx, wireType: wire)
                continue
            }
            let length = Int(try readVarint(bytes, &idx))
            guard idx + length <= bytes.count else {
                throw GSVError.backendFailure("Truncated field in Core ML FunctionDescription")
            }
            let slice = UnsafeBufferPointer(rebasing: bytes[idx..<(idx + length)])
            idx += length

            switch field {
            case 1:
                fn.name = String(decoding: slice, as: UTF8.self)
            case 2:
                if let name = try parseFeatureName(slice) { fn.inputs.append(name) }
            case 3:
                if let name = try parseFeatureName(slice) { fn.outputs.append(name) }
            case 6:
                if let name = try parseFeatureName(slice) { fn.states.append(name) }
            default:
                break
            }
        }
        return fn
    }

    private static func parseFeatureName(_ bytes: UnsafeBufferPointer<UInt8>) throws -> String? {
        var idx = 0
        while idx < bytes.count {
            let tag = try readVarint(bytes, &idx)
            let field = tag >> 3
            let wire = tag & 0x07
            if field == 1 && wire == 2 {
                let length = Int(try readVarint(bytes, &idx))
                guard idx + length <= bytes.count else {
                    throw GSVError.backendFailure("Truncated FeatureDescription name")
                }
                let slice = UnsafeBufferPointer(rebasing: bytes[idx..<(idx + length)])
                return String(decoding: slice, as: UTF8.self)
            }
            try skipField(bytes, &idx, wireType: wire)
        }
        return nil
    }

    private static func readVarint(_ bytes: UnsafeBufferPointer<UInt8>, _ idx: inout Int) throws -> UInt64 {
        var result: UInt64 = 0
        var shift: UInt64 = 0
        while idx < bytes.count {
            let b = bytes[idx]
            idx += 1
            result |= UInt64(b & 0x7F) << shift
            if (b & 0x80) == 0 { return result }
            shift += 7
            if shift >= 64 {
                throw GSVError.backendFailure("Malformed varint in Core ML protobuf")
            }
        }
        throw GSVError.backendFailure("Unexpected EOF reading varint in Core ML protobuf")
    }

    private static func skipField(_ bytes: UnsafeBufferPointer<UInt8>, _ idx: inout Int, wireType: UInt64) throws {
        switch wireType {
        case 0:
            _ = try readVarint(bytes, &idx)
        case 1:
            guard idx + 8 <= bytes.count else { throw GSVError.backendFailure("Truncated 64-bit protobuf field") }
            idx += 8
        case 2:
            let len = Int(try readVarint(bytes, &idx))
            guard idx + len <= bytes.count else { throw GSVError.backendFailure("Truncated delimited protobuf field") }
            idx += len
        case 5:
            guard idx + 4 <= bytes.count else { throw GSVError.backendFailure("Truncated 32-bit protobuf field") }
            idx += 4
        default:
            throw GSVError.backendFailure("Unsupported protobuf wire type \(wireType)")
        }
    }

    // MARK: - Minimal model.mil Fallback Parser

    private static func parseMILFunctions(from milText: String) -> [ParsedProtoFunction] {
        let pattern = #"func\s+([A-Za-z0-9_]+)\s*<[^>]*>\s*\(([^)]*)\)\s*\{[\s\S]*?\}\s*->\s*\(([^)]*)\)"#
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return [] }
        let ns = milText as NSString
        let matches = regex.matches(in: milText, range: NSRange(location: 0, length: ns.length))
        var result: [ParsedProtoFunction] = []
        for m in matches where m.numberOfRanges == 4 {
            var fn = ParsedProtoFunction()
            fn.name = ns.substring(with: m.range(at: 1))
            let paramsRaw = ns.substring(with: m.range(at: 2))
            for param in splitTopLevelCommas(paramsRaw) {
                let trimmed = param.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty, let name = trimmed.split(whereSeparator: \.isWhitespace).last else { continue }
                if trimmed.hasPrefix("state<") {
                    fn.states.append(String(name))
                } else {
                    fn.inputs.append(String(name))
                }
            }
            let outsRaw = ns.substring(with: m.range(at: 3))
            for out in outsRaw.split(separator: ",") {
                let trimmed = out.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty { fn.outputs.append(trimmed) }
            }
            result.append(fn)
        }
        return result
    }

    private static func splitTopLevelCommas(_ text: String) -> [String] {
        var parts: [String] = []
        var depth = 0
        var start = text.startIndex
        for idx in text.indices {
            let ch = text[idx]
            if ch == "<" || ch == "[" || ch == "(" { depth += 1 }
            else if ch == ">" || ch == "]" || ch == ")" { depth = max(0, depth - 1) }
            else if ch == "," && depth == 0 {
                parts.append(String(text[start..<idx]))
                start = text.index(after: idx)
            }
        }
        parts.append(String(text[start...]))
        return parts
    }

    private static func parseMILProgramSchema(milText: String, requestedFunctionName: String) throws -> CoreMLFunctionSchema {
        let functions = parseMILFunctions(from: milText)
        guard !functions.isEmpty else {
            throw GSVError.backendFailure("No functions found in Core ML model.mil")
        }
        let isMulti = functions.count > 1 || (functions.count == 1 && functions[0].name != "main")
        if isMulti {
            guard let matched = functions.first(where: { $0.name == requestedFunctionName }) else {
                let available = functions.map(\.name).joined(separator: ", ")
                throw GSVError.backendFailure("Function '\(requestedFunctionName)' not found in model.mil (available: [\(available)])")
            }
            return CoreMLFunctionSchema(
                inputNames: matched.inputs,
                outputNames: matched.outputs,
                stateNames: matched.states,
                isMultifunction: true,
                resolvedFunctionName: matched.name
            )
        }
        let single = functions[0]
        return CoreMLFunctionSchema(
            inputNames: single.inputs,
            outputNames: single.outputs,
            stateNames: single.states,
            isMultifunction: false,
            resolvedFunctionName: nil
        )
    }

    private static func parseDefaultStateFromMIL(
        milText: String,
        preferredFunctionName: String?
    ) throws -> (functionName: String?, stateNames: [String]) {
        let functions = parseMILFunctions(from: milText)
        guard !functions.isEmpty else {
            throw GSVError.backendFailure("No functions found in Core ML model.mil")
        }
        let isMulti = functions.count > 1 || (functions.count == 1 && functions[0].name != "main")
        if !isMulti {
            return (nil, functions[0].states)
        }
        let selected = functions.first(where: { $0.name == preferredFunctionName })
            ?? functions.first(where: { !$0.states.isEmpty })
            ?? functions[0]
        return (selected.name, selected.states)
    }
}

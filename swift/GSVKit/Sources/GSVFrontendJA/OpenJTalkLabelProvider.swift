import Foundation
#if GSV_HAS_OPENJTALK
import COpenJTalk
#endif

public protocol FullContextLabelProvider: Sendable {
    func extractFullContextLabels(for text: String) throws -> [String]
}

public final class OpenJTalkLabelProvider: FullContextLabelProvider, @unchecked Sendable {
    public static var isNativeBackendAvailable: Bool {
        #if GSV_HAS_OPENJTALK
        return true
        #else
        return false
        #endif
    }

    #if GSV_HAS_OPENJTALK
    // Underlying C handle owns an internal std::mutex; ARC guarantees deinit runs with exclusive ownership.
    private let handle: OpaquePointer
    #endif

    public init(dictionaryURL: URL, userDictionaryURL: URL? = nil) throws {
        var isDir: ObjCBool = false
        let dicPath = dictionaryURL.path
        guard FileManager.default.fileExists(atPath: dicPath, isDirectory: &isDir), isDir.boolValue else {
            throw GSVFrontendJAError.dictionaryMissing(dicPath)
        }

        let userPath: String?
        if let userURL = userDictionaryURL {
            var userIsDir: ObjCBool = false
            let path = userURL.path
            guard FileManager.default.fileExists(atPath: path, isDirectory: &userIsDir), !userIsDir.boolValue else {
                throw GSVFrontendJAError.userDictionaryMissing(path)
            }
            userPath = path
        } else {
            userPath = nil
        }

        #if GSV_HAS_OPENJTALK
        var errBuf = [CChar](repeating: 0, count: 512)
        let created: OpaquePointer? = dicPath.withCString { dicCStr in
            if let userPath {
                return userPath.withCString { userCStr in
                    gsv_ojt_create(dicCStr, userCStr, &errBuf, errBuf.count)
                }
            }
            return gsv_ojt_create(dicCStr, nil, &errBuf, errBuf.count)
        }
        guard let validHandle = created else {
            throw GSVFrontendJAError.extractionFailed(Self.decodeCStringBuffer(errBuf))
        }
        self.handle = validHandle
        #else
        _ = userPath
        throw GSVFrontendJAError.openJTalkNotBuilt
        #endif
    }

    #if GSV_HAS_OPENJTALK
    deinit {
        gsv_ojt_destroy(handle)
    }
    #endif

    public func extractFullContextLabels(for text: String) throws -> [String] {
        #if GSV_HAS_OPENJTALK
        var labelList = GSVLabelList(labels: nil, count: 0)
        var errBuf = [CChar](repeating: 0, count: 512)

        let rc = text.withCString { cText in
            gsv_ojt_extract_fullcontext(handle, cText, &labelList, &errBuf, errBuf.count)
        }
        defer {
            gsv_ojt_free_labels(&labelList)
        }

        guard rc == 0 else {
            throw GSVFrontendJAError.extractionFailed(Self.decodeCStringBuffer(errBuf))
        }
        guard let ptr = labelList.labels, labelList.count > 0 else {
            return []
        }

        var result: [String] = []
        result.reserveCapacity(Int(labelList.count))
        for idx in 0..<Int(labelList.count) {
            if let cStr = ptr[idx] {
                result.append(String(cString: cStr))
            }
        }
        return result
        #else
        throw GSVFrontendJAError.openJTalkNotBuilt
        #endif
    }

    #if GSV_HAS_OPENJTALK
    private static func decodeCStringBuffer(_ buffer: [CChar]) -> String {
        let bytes = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
        return bytes.isEmpty ? "unknown error" : String(decoding: bytes, as: UTF8.self)
    }
    #endif
}

import Foundation

enum DemoLanguage: Sendable, Equatable {
    case zhHans
    case ja
    case en

    static var current: DemoLanguage {
        let preferred = Locale.preferredLanguages.first?.lowercased() ?? "en"
        if preferred.hasPrefix("zh") {
            return .zhHans
        }
        if preferred.hasPrefix("ja") {
            return .ja
        }
        return .en
    }

    func pick(zh: String, en: String, ja: String) -> String {
        switch self {
        case .zhHans: return zh
        case .en: return en
        case .ja: return ja
        }
    }
}

struct DemoStrings: Sendable {
    let language: DemoLanguage

    init(language: DemoLanguage = .current) {
        self.language = language
    }

    var voiceInferenceTitle: String {
        language.pick(zh: "语音推理", en: "Voice Inference", ja: "音声推論")
    }

    var sheetNavigationTitle: String {
        language.pick(zh: "GSV-Apple 推理验证", en: "GSV-Apple Verification", ja: "GSV-Apple 推論検証")
    }

    var noBundlePill: String {
        language.pick(zh: "未加载 Bundle", en: "No Bundle", ja: "Bundle 未読込")
    }

    var importBundleAction: String {
        language.pick(zh: "导入 .gsvbundle", en: "Import .gsvbundle", ja: ".gsvbundle を読み込む")
    }

    var stopAction: String {
        language.pick(zh: "停止语音", en: "Stop", ja: "停止")
    }

    var pauseAction: String {
        language.pick(zh: "暂停", en: "Pause", ja: "一時停止")
    }

    var resumeAction: String {
        language.pick(zh: "继续", en: "Resume", ja: "再開")
    }

    var playSelectedAction: String {
        language.pick(zh: "运行当前用例", en: "Run Selected Case", ja: "選択ケースを実行")
    }

    var voiceSelectorHeader: String {
        language.pick(zh: "参考音色（来自 manifest）", en: "Voice Prompts (from manifest)", ja: "リファレンス音声（manifest 由来）")
    }

    var testCasesHeader: String {
        language.pick(zh: "固定日语验证集（点击即推理）", en: "Curated Japanese Probes (Tap to Run)", ja: "固定日本語検証セット（タップで推論）")
    }

    var phaseIdle: String {
        language.pick(zh: "就绪", en: "Ready", ja: "待機中")
    }

    var phaseSynthesizing: String {
        language.pick(zh: "合成首包中", en: "Synthesizing First Packet", ja: "先頭パケット合成中")
    }

    var phaseStreaming: String {
        language.pick(zh: "流式播报中", en: "Streaming Playback", ja: "ストリーミング再生中")
    }

    var phasePaused: String {
        language.pick(zh: "已暂停", en: "Paused", ja: "一時停止中")
    }

    var phaseDraining: String {
        language.pick(zh: "尾音播报中", en: "Draining Tail", ja: "末尾オーディオ再生中")
    }

    var phaseError: String {
        language.pick(zh: "推理错误", en: "Inference Error", ja: "推論エラー")
    }

    var badgeSynthesizing: String {
        language.pick(zh: "合成中", en: "Synth", ja: "合成中")
    }

    var badgePlaying: String {
        language.pick(zh: "播报中", en: "Playing", ja: "再生中")
    }

    var badgePaused: String {
        language.pick(zh: "已暂停", en: "Paused", ja: "停止中")
    }

    var idleTelemetryHint: String {
        language.pick(
            zh: "端侧 Core ML 流式合成 · 点击下方固定用例测量 TTFA / RTF / 物理内存",
            en: "On-device Core ML streaming · Tap a probe below to measure TTFA, RTF & footprint",
            ja: "オンデバイス Core ML 推論 · 下の検証ケースで TTFA / RTF / メモリを計測"
        )
    }

    var noBundleBannerTitle: String {
        language.pick(zh: "尚未加载 .gsvbundle", en: "No .gsvbundle Loaded", ja: ".gsvbundle が読み込まれていません")
    }

    var noBundleBannerDetail: String {
        language.pick(
            zh: "请通过 AirDrop 或“文件”App 将导出的 .gsvbundle 放入本应用文稿目录，或点击下方按钮选择文件夹。",
            en: "AirDrop an exported .gsvbundle into this app's Files folder, or pick a bundle folder below.",
            ja: "エクスポートした .gsvbundle を AirDrop 等で「ファイル」App へ配置するか、下のボタンから選択してください。"
        )
    }

    var openJTalkNotBuiltTitle: String {
        language.pick(zh: "未链接原生 OpenJTalk", en: "Native OpenJTalk Not Built", ja: "OpenJTalk ネイティブ未ビルド")
    }

    var openJTalkNotBuiltDetail: String {
        language.pick(
            zh: "请确认 Xcode 已完成 SwiftPM 远端 OpenJTalk.xcframework 解析（或本地执行 tools/build_openjtalk.sh --install-link 覆盖后彻底重启 Xcode 并 Clean Build），并随包或文稿目录放置 open_jtalk_dic_utf_8-1.11。",
            en: "Ensure SwiftPM resolved the remote OpenJTalk.xcframework (or run optional tools/build_openjtalk.sh --install-link, restart Xcode, and clean build), and provide open_jtalk_dic_utf_8-1.11.",
            ja: "SwiftPM でリモート OpenJTalk.xcframework が解決されていることを確認し（ローカル上書きする場合は tools/build_openjtalk.sh --install-link 実行後に Xcode を再起動してクリーンビルド）、open_jtalk_dic_utf_8-1.11 を配置してください。"
        )
    }

    var dictionaryMissingTitle: String {
        language.pick(zh: "缺少 OpenJTalk 词典目录", en: "OpenJTalk Dictionary Missing", ja: "OpenJTalk 辞書が見つかりません")
    }

    var dictionaryMissingDetail: String {
        language.pick(
            zh: "请将 open_jtalk_dic_utf_8-1.11 放入 <bundle>/frontend/、Bundle 根目录或本应用“文件”文稿目录（可选附带 user.dict）。",
            en: "Place open_jtalk_dic_utf_8-1.11 inside <bundle>/frontend/, the bundle root, or the app's Documents folder (optional user.dict).",
            ja: "open_jtalk_dic_utf_8-1.11 を <bundle>/frontend/、バンドル直下、またはアプリの Documents フォルダに配置してください（user.dict は任意）。"
        )
    }

    func insufficientVoiceHeadroom(voice: String, promptPhones: Int, promptCodes: Int) -> String {
        language.pick(
            zh: "参考音色“\(voice)”（\(promptPhones) 音素 + \(promptCodes) 语义码）超出当前 Bundle 的 prefill 或 KV 容量余量，无法生成目标文本。",
            en: "Voice prompt '\(voice)' (\(promptPhones) phones + \(promptCodes) codes) leaves no prefill or KV generation headroom in this bundle.",
            ja: "リファレンス音声「\(voice)」（\(promptPhones) 音素 + \(promptCodes) コード）が prefill または KV 容量上限を超過しており、生成余白がありません。"
        )
    }
}

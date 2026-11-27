import Foundation

struct CuratedTestCase: Identifiable, Sendable, Equatable {
    let id: String
    let tagZh: String
    let tagEn: String
    let tagJa: String
    let titleZh: String
    let titleEn: String
    let titleJa: String
    let japaneseText: String

    func tag(for language: DemoLanguage) -> String {
        language.pick(zh: tagZh, en: tagEn, ja: tagJa)
    }

    func title(for language: DemoLanguage) -> String {
        language.pick(zh: titleZh, en: titleEn, ja: titleJa)
    }

    static let all: [CuratedTestCase] = [
        CuratedTestCase(
            id: "T1",
            tagZh: "TTFA 探针",
            tagEn: "TTFA Probe",
            tagJa: "TTFA 計測",
            titleZh: "简短问候 · 测量首包延迟与快速唤醒",
            titleEn: "Short Greeting · Measure TTFA & fast cold/warm start",
            titleJa: "短い挨拶 · 初回音声遅延と起動応答を計測",
            japaneseText: "こんにちは。音声合成のテストを開始します。"
        ),
        CuratedTestCase(
            id: "T2",
            tagZh: "日常天气",
            tagEn: "Daily Dialogue",
            tagJa: "日常会話",
            titleZh: "日常播报 · 晴朗天气与午后散步自然度",
            titleEn: "Daily Weather · Routine pacing & conversational flow",
            titleJa: "天気と散歩 · 自然な話速と抑揚の確認",
            japaneseText: "今日は朝からよく晴れていて、午後も穏やかな風が続きます。散歩に出かけるにはちょうど良い天気です。"
        ),
        CuratedTestCase(
            id: "T3",
            tagZh: "数字单位",
            tagEn: "Numbers & Units",
            tagJa: "数値・単位",
            titleZh: "数值与技术单位 · 32000Hz、百分比与小数",
            titleEn: "Numbers & Units · 32000Hz sample rate, percentage & decimal",
            titleJa: "数値と技術単位 · 32000Hz・パーセント・小数点",
            japaneseText: "サンプリング周波数は32000Hz、音声品質スコアは98.5パーセント、処理時間はおよそ0.42秒です。"
        ),
        CuratedTestCase(
            id: "T4",
            tagZh: "促音韵律",
            tagEn: "Prosody & Pitch",
            tagJa: "促音・韻律",
            titleZh: "促音长音与疑问感叹 · 检验停顿与句末语调",
            titleEn: "Geminates & Questions · Long vowels & expressive punctuation",
            titleJa: "促音・長音・疑問文 · 句読点と語尾の抑揚を確認",
            japaneseText: "えっ、本当に端末の中だけで動いているんですか？ネットワークなしでも、はっきり聞こえてすごいですね！"
        ),
        CuratedTestCase(
            id: "T5",
            tagZh: "长句多窗",
            tagEn: "Multi-Window",
            tagJa: "長文マルチ窓",
            titleZh: "长句多窗口拼接 · 验证滑窗声码器连续性与内存峰值",
            titleEn: "Long Multi-Clause · Stress-test sliding vocoder windows & memory",
            titleJa: "長文マルチウィンドウ · 滑窓ボコーダ連続性とメモリ安定性",
            japaneseText: "このテスト文章は、長い発話で複数のスライドウィンドウが途切れなく接続されるかを確認するためのものです。端末上のニューラルエンジンとGPUが協調して波形を生成し、継ぎ目のない自然な音声出力と安定したメモリ使用量を維持できるか検証します。"
        ),
    ]
}

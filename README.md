# gsv-apple

把你自己训练的 **GPT-SoVITS** 声音移植到 **Apple 芯片（Mac / iPhone）上离线运行**的开源工具链和 Swift 运行时 SDK。设计目标是**极致的执行效率**：低首包延迟、低内存、在 iPhone 内存压力下不被系统杀掉。

> [!NOTE]
> 当前状态：**M0 合同与 M2 基线已实现**。仓库已落地装箱单与策略 schema、导出策略预设、零权重守卫与 CI、Python 核心导出基线（`gsv_apple.core`）、Swift 运行时/音频基线（`GSVRuntime` / `GSVAudio`，含 [ADR-0001](docs/adr/0001-gsvaudio-host-session-and-pcm-stream.md)）以及 MIT 许可与第三方声明；M1/M3 插件与真实权重验收持续推进中。

## 组成

| 部分 | 运行在哪里 | 做什么 |
| --- | --- | --- |
| **导出工厂**（Python `gsv_apple`） | Mac | 读取 `.ckpt` / `.pth`，按导出策略转换成 Core ML 或 Core AI 模型，并做"程序尺子 + 耳朵尺子"双重质检 |
| **VoiceBundle**（`bundle_manifest.json`） | 你的磁盘（**永远不进本仓库**） | 工厂与运行时之间唯一的合同，见 [schemas/voicebundle-1.schema.json](schemas/voicebundle-1.schema.json) |
| **运行时 SDK**（Swift `GSVKit`） | iPhone / Mac | 文本 → 音素 → 声音，边算边播；硬件调度与内存回收内置 |

扩展方向：

- **模型家族**：`gsv-vits`（v1 / v2 / v2Pro / v2ProPlus）、`gsv-cfm`（v3 / v4）
- **苹果后端**：`coreml`（iOS 18+）、`coreai`（iOS 27+，实验）
- **语言前端**：`ja-openjtalk`，其他语言后续加入
- **导出策略**：分桶、精度、滑窗、计算单元和内存策略都是配置项，见 [policies/presets/](policies/presets/)

## 先读这两份

1. [docs/architecture.md](docs/architecture.md)：架构蓝图（中文）。讲清"不可动的基线"和"可插拔的插件与配置"的边界，以及硬件调度与内存回收的设计。
2. [AGENTS.md](AGENTS.md)：贡献者和 AI 编程助手必须遵守的规则（英文）。

## 可选的外部集成（不属于本项目）

GSVKit 只负责"把文字变成声音并播放出来"。宿主 App 可以通过 `AudioStreamPlayer` 的 `onPCMChunkScheduled` 回调拿到每个即将播放的 PCM 块（带采样率和样本位置），在自己的工程里实现：

- 波形或频谱可视化；
- 根据音量包络驱动的口型动画（例如 Live2D 等 2D/3D 角色）；
- 情绪或表情路由：把自己的业务标签映射到装箱单里的某个声音提示（`voices`）。

这些功能、相关代码和素材**都不会进入本仓库**。

## 零权重承诺

本仓库**永远不包含**模型权重、编译后的模型、参考音频或特征、词典，以及任何角色或场景素材。我们用五层防护来保证：`.gitignore`、提交前扫描、CI 扫描、导出器拒绝在仓库内输出、测试只用现场生成的随机小权重。详见 [docs/architecture.md](docs/architecture.md) 第 8 节。

## 许可证

本项目采用 MIT 许可证，详见 [LICENSE](LICENSE)。第三方组件（OpenJTalk、naist-jdic、MeCab、hts_engine API）的许可声明与上游边界说明见 [NOTICE](NOTICE)。

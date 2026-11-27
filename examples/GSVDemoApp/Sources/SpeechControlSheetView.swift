import SwiftUI

struct SpeechControlSheetView: View {
    @ObservedObject var speechVM: DemoSpeechViewModel
    let onRequestImportBundle: () -> Void

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    if let issue = speechVM.setupIssue {
                        setupBanner(for: issue)
                    }
                    transportHeaderCard
                    if !speechVM.availableVoices.isEmpty {
                        voicePromptSelector
                    }
                    curatedProbesSection
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 12)
            }
            .navigationTitle(speechVM.strings.sheetNavigationTitle)
            .navigationBarTitleDisplayMode(.inline)
        }
    }

    private func setupBanner(for issue: BundleSetupIssue) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .foregroundStyle(.orange)
                Text(bannerTitle(for: issue))
                    .font(.subheadline.weight(.semibold))
            }

            Text(bannerDetail(for: issue))
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            Button {
                onRequestImportBundle()
            } label: {
                Label(speechVM.strings.importBundleAction, systemImage: "folder.badge.plus")
                    .font(.subheadline.weight(.medium))
            }
            .gsvGlassButton(prominent: true)
            .tint(.cyan)
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .gsvGlassSurface(
            in: RoundedRectangle(cornerRadius: 18, style: .continuous),
            tint: .orange
        )
    }

    private var transportHeaderCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .center, spacing: 10) {
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 6) {
                        Circle()
                            .fill(statusIndicatorColor)
                            .frame(width: 8, height: 8)
                        Text(speechVM.statusLabel)
                            .font(.headline)
                    }

                    if case .error(let detail) = speechVM.phase {
                        Text(detail)
                            .font(.caption)
                            .foregroundStyle(.red)
                            .fixedSize(horizontal: false, vertical: true)
                    } else if let telemetry = speechVM.telemetrySummary {
                        Text(telemetry)
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                    } else {
                        Text(speechVM.strings.idleTelemetryHint)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }

                Spacer(minLength: 6)

                GSVGlassContainer(spacing: 8) {
                    HStack(spacing: 8) {
                        if speechVM.canPauseOrResume {
                            Button {
                                speechVM.togglePauseResume()
                            } label: {
                                Image(systemName: speechVM.phase == .paused ? "play.fill" : "pause.fill")
                                    .font(.body.weight(.semibold))
                                    .frame(width: 38, height: 38)
                            }
                            .gsvGlassButton()
                            .tint(speechVM.phase == .paused ? .cyan : .orange)
                            .accessibilityLabel(
                                speechVM.phase == .paused
                                    ? speechVM.strings.resumeAction
                                    : speechVM.strings.pauseAction
                            )
                        }

                        Button {
                            if speechVM.isActive {
                                speechVM.stop()
                            } else {
                                speechVM.speakSelectedTestCase()
                            }
                        } label: {
                            Image(systemName: speechVM.isActive ? "stop.fill" : "play.fill")
                                .font(.title3.weight(.semibold))
                                .frame(width: 42, height: 42)
                        }
                        .gsvGlassButton(prominent: true)
                        .tint(speechVM.isActive ? .red : .cyan)
                        .disabled(!speechVM.isReadyToSpeak && !speechVM.isActive)
                        .accessibilityLabel(
                            speechVM.isActive
                                ? speechVM.strings.stopAction
                                : speechVM.strings.playSelectedAction
                        )
                    }
                }
            }

            ProgressView(value: speechVM.progress, total: 1.0)
                .progressViewStyle(.linear)
                .tint(speechVM.isStarved ? .orange : .cyan)
        }
        .padding(14)
        .gsvGlassSurface(in: RoundedRectangle(cornerRadius: 20, style: .continuous))
    }

    private var voicePromptSelector: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(speechVM.strings.voiceSelectorHeader)
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
                .padding(.horizontal, 4)

            ScrollView(.horizontal, showsIndicators: false) {
                GSVGlassContainer(spacing: 8) {
                    HStack(spacing: 8) {
                        ForEach(speechVM.availableVoices, id: \.self) { voice in
                            let selected = speechVM.selectedVoice == voice
                            Button {
                                speechVM.selectVoice(voice)
                            } label: {
                                Text(voice)
                                    .font(.subheadline.weight(selected ? .semibold : .regular))
                                    .padding(.horizontal, 14)
                                    .padding(.vertical, 8)
                            }
                            .buttonStyle(.plain)
                            .gsvGlassSurface(
                                in: Capsule(),
                                tint: selected ? .cyan : nil,
                                interactive: true
                            )
                            .foregroundStyle(selected ? .primary : .secondary)
                        }
                    }
                }
            }
        }
    }

    private var curatedProbesSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(speechVM.strings.testCasesHeader)
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
                .padding(.horizontal, 4)

            VStack(spacing: 10) {
                ForEach(CuratedTestCase.all) { testCase in
                    let isSelected = speechVM.selectedTestCaseID == testCase.id
                    let isActive = isSelected && speechVM.isActive

                    Button {
                        speechVM.speak(testCase)
                    } label: {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(spacing: 8) {
                                Text(testCase.id)
                                    .font(.caption2.monospaced().weight(.bold))
                                    .foregroundStyle(.cyan)
                                Text(testCase.tag(for: speechVM.strings.language))
                                    .font(.caption2.weight(.medium))
                                    .foregroundStyle(.secondary)
                                Spacer()
                                if isActive {
                                    Image(systemName: speechVM.phase == .paused ? "pause.circle.fill" : "waveform")
                                        .font(.caption)
                                        .symbolEffect(.variableColor.iterative, isActive: speechVM.isSynthesizingOrPlaying)
                                        .foregroundStyle(speechVM.phase == .paused ? .orange : .cyan)
                                } else if isSelected {
                                    Image(systemName: "checkmark.circle.fill")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                            }

                            Text(testCase.title(for: speechVM.strings.language))
                                .font(.subheadline.weight(.medium))
                                .foregroundStyle(.primary)
                                .multilineTextAlignment(.leading)
                                .frame(maxWidth: .infinity, alignment: .leading)

                            Text(testCase.japaneseText)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .multilineTextAlignment(.leading)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .padding(14)
                    }
                    .buttonStyle(.plain)
                    .gsvGlassSurface(
                        in: RoundedRectangle(cornerRadius: 18, style: .continuous),
                        tint: isActive ? .cyan : nil,
                        interactive: true
                    )
                    .disabled(!speechVM.isReadyToSpeak)
                    .opacity(speechVM.isReadyToSpeak ? 1.0 : 0.65)
                }
            }
        }
    }

    private var statusIndicatorColor: Color {
        switch speechVM.phase {
        case .idle: return .secondary
        case .synthesizingFirstPacket: return .yellow
        case .streamingPlayback: return speechVM.isStarved ? .orange : .green
        case .paused: return .orange
        case .drainingTail: return .cyan
        case .error: return .red
        }
    }

    private func bannerTitle(for issue: BundleSetupIssue) -> String {
        switch issue {
        case .noBundleFound: return speechVM.strings.noBundleBannerTitle
        case .openJTalkNotBuilt: return speechVM.strings.openJTalkNotBuiltTitle
        case .dictionaryMissing: return speechVM.strings.dictionaryMissingTitle
        case .loadFailed: return speechVM.strings.phaseError
        }
    }

    private func bannerDetail(for issue: BundleSetupIssue) -> String {
        switch issue {
        case .noBundleFound: return speechVM.strings.noBundleBannerDetail
        case .openJTalkNotBuilt: return speechVM.strings.openJTalkNotBuiltDetail
        case .dictionaryMissing: return speechVM.strings.dictionaryMissingDetail
        case .loadFailed(let detail): return detail
        }
    }
}

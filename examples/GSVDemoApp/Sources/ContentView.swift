import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @Environment(\.scenePhase) private var scenePhase
    // Root-owned ViewModel so dismissing .sheet never cancels active synthesis or playback.
    @StateObject private var speechVM = DemoSpeechViewModel()
    @State private var isSheetPresented = false
    @State private var isImportingBundle = false

    var body: some View {
        ZStack {
            ASCIIArtBackgroundView(isActive: speechVM.isSynthesizingOrPlaying)

            VStack {
                topStatusBar
                Spacer()
                bottomSpeechTrigger
            }
            .padding(.horizontal, 18)
            .padding(.top, 8)
            .padding(.bottom, 14)
        }
        .onChange(of: scenePhase, initial: false) { _, newPhase in
            speechVM.handleScenePhaseChanged(newPhase)
        }
        .fileImporter(
            isPresented: $isImportingBundle,
            allowedContentTypes: [.folder]
        ) { result in
            speechVM.importBundle(from: result)
        }
        .sheet(isPresented: $isSheetPresented) {
            SpeechControlSheetView(
                speechVM: speechVM,
                onRequestImportBundle: {
                    isSheetPresented = false
                    isImportingBundle = true
                }
            )
            .presentationDetents([.medium, .large])
            .presentationDragIndicator(.visible)
        }
    }

    private var topStatusBar: some View {
        GSVGlassContainer(spacing: 8) {
            HStack(spacing: 8) {
                HStack(spacing: 6) {
                    Image(systemName: "memorychip")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.cyan)
                    Text(memoryBadgeText)
                        .font(.caption2.monospacedDigit().weight(.medium))
                        .foregroundStyle(.primary)
                        .lineLimit(1)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .gsvGlassSurface(in: Capsule())

                Spacer(minLength: 4)

                HStack(spacing: 6) {
                    Circle()
                        .fill(speechVM.isReadyToSpeak ? Color.green : Color.orange)
                        .frame(width: 6, height: 6)
                    Text(bundleBadgeText)
                        .font(.caption2.weight(.medium))
                        .foregroundStyle(.primary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .gsvGlassSurface(in: Capsule())

                Button {
                    isImportingBundle = true
                } label: {
                    Image(systemName: "folder.badge.plus")
                        .font(.caption.weight(.semibold))
                        .frame(width: 28, height: 28)
                }
                .gsvGlassButton()
                .accessibilityLabel(speechVM.strings.importBundleAction)
            }
        }
    }

    private var bottomSpeechTrigger: some View {
        GSVGlassContainer(spacing: 12) {
            HStack(spacing: 10) {
                Button {
                    isSheetPresented = true
                } label: {
                    HStack(spacing: 8) {
                        if speechVM.isSynthesizingOrPlaying {
                            Image(systemName: "waveform")
                                .symbolEffect(.variableColor.iterative, isActive: true)
                                .foregroundStyle(.cyan)
                        } else if speechVM.phase == .paused {
                            Image(systemName: "pause.circle.fill")
                                .foregroundStyle(.orange)
                        } else {
                            Image(systemName: "waveform.and.mic")
                        }

                        Text(speechVM.strings.voiceInferenceTitle)
                            .fontWeight(.semibold)

                        if speechVM.isActive && !isSheetPresented {
                            Text(speechVM.compactBadgeLabel)
                                .font(.caption2.weight(.medium))
                                .foregroundStyle(.secondary)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(.white.opacity(0.12), in: Capsule())
                        }
                    }
                    .padding(.horizontal, 18)
                    .padding(.vertical, 12)
                }
                .gsvGlassButton()
                .accessibilityIdentifier("speechSheetTrigger")

                if speechVM.isActive && !isSheetPresented {
                    Button {
                        speechVM.stop()
                    } label: {
                        Image(systemName: "stop.fill")
                            .frame(width: 40, height: 40)
                    }
                    .gsvGlassButton()
                    .tint(.red)
                    .accessibilityLabel(speechVM.strings.stopAction)
                }
            }
        }
    }

    private var memoryBadgeText: String {
        let foot = speechVM.memorySnapshot.physicalFootprintMiB
        let avail = speechVM.memorySnapshot.availableHeadroomMiB
        if avail >= 1024.0 {
            return String(format: "%.0f MiB · +%.1f GiB", foot, avail / 1024.0)
        }
        return String(format: "%.0f MiB · +%.0f MiB", foot, avail)
    }

    private var bundleBadgeText: String {
        guard let name = speechVM.loadedBundleName else {
            return speechVM.strings.noBundlePill
        }
        if let sr = speechVM.loadedSampleRateHz {
            return "\(name) · \(sr / 1000)k"
        }
        return name
    }
}

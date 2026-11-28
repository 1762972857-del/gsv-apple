import Combine
import Foundation
import GSVBackendCoreML
import GSVFamilyVITS
import GSVFrontendJA
import GSVKit
import os
import SwiftUI
#if canImport(UIKit)
import UIKit
#endif

enum SpeechPhase: Equatable, Sendable {
    case idle
    case synthesizingFirstPacket
    case streamingPlayback
    case paused
    case drainingTail
    case error(String)
}

enum BundleSetupIssue: Equatable, Sendable {
    case noBundleFound
    case openJTalkNotBuilt
    case dictionaryMissing
    case loadFailed(String)
}

@MainActor
final class DemoSpeechViewModel: ObservableObject {
    typealias DemoPipeline = VITSPipeline<CoreMLBackend, AdaptiveJapaneseFrontend>

    @Published private(set) var phase: SpeechPhase = .idle
    @Published private(set) var setupIssue: BundleSetupIssue? = .noBundleFound
    @Published private(set) var isLoadingBundle = false
    @Published private(set) var hasSufficientVoiceHeadroom = false
    @Published private(set) var loadedBundleName: String?
    @Published private(set) var loadedSampleRateHz: Int?
    @Published private(set) var availableVoices: [String] = []
    @Published var selectedVoice: String?
    @Published var selectedTestCaseID: String = CuratedTestCase.all.first?.id ?? "T1"
    @Published private(set) var ttfaMilliseconds: Double?
    @Published private(set) var realTimeFactor: Double?
    @Published private(set) var audioDurationSeconds: Double?
    @Published private(set) var progress: Double = 0.0
    @Published private(set) var isStarved = false
    @Published private(set) var starvationCount = 0
    @Published private(set) var memorySnapshot: MemorySnapshot

    let strings = DemoStrings()

    private let standaloneMemoryMonitor = MemoryPressureMonitor(enableSystemSource: false)
    private var loadedBundleURL: URL?
    private var isRecoverableHeadroomFailure = false
    private var resources: RuntimeResources?
    private var pipeline: DemoPipeline?
    private var coordinator: StreamingSynthesizerCoordinator<DemoPipeline>?
    private var currentMaxTargetPhones: Int?
    private var activeUtteranceID: UUID?
    private var phaseBeforePause: SpeechPhase = .streamingPlayback
    private var synthesisStartNs: UInt64 = 0

    private let lifecycle = LifecycleBag()

    private struct RuntimeResources: Sendable {
        let bundleURL: URL
        let manifest: VoiceBundleManifest
        let frontend: AdaptiveJapaneseFrontend
        let memoryManager: MemoryBudgetManager<CoreMLBackend>
        let worker: SerialSynthesisWorker<DemoPipeline>
    }

    private struct TargetPhoneBudget: Sendable, Equatable {
        let maxTargetPhones: Int
        let promptPhoneCount: Int
        let promptCodeCount: Int
    }

    private struct LoadedRuntime: Sendable {
        let resources: RuntimeResources
        let pipeline: DemoPipeline
        let coordinator: StreamingSynthesizerCoordinator<DemoPipeline>
        let initialVoice: String
        let maxTargetPhones: Int
    }

    init() {
        memorySnapshot = MemoryTelemetry.capture(using: standaloneMemoryMonitor)
        installObservers()
        startMemoryPolling()
        discoverAndLoadInitialBundle()
    }

    deinit {
        lifecycle.cleanup()
    }

    var isReadyToSpeak: Bool {
        coordinator != nil && setupIssue == nil && hasSufficientVoiceHeadroom && !isLoadingBundle
    }

    var isActive: Bool {
        switch phase {
        case .synthesizingFirstPacket, .streamingPlayback, .paused, .drainingTail:
            return true
        case .idle, .error:
            return false
        }
    }

    var isSynthesizingOrPlaying: Bool {
        switch phase {
        case .synthesizingFirstPacket, .streamingPlayback, .drainingTail:
            return true
        case .idle, .paused, .error:
            return false
        }
    }

    var canPauseOrResume: Bool {
        switch phase {
        case .streamingPlayback, .drainingTail, .paused:
            return coordinator != nil
        case .idle, .synthesizingFirstPacket, .error:
            return false
        }
    }

    var statusLabel: String {
        switch phase {
        case .idle: return strings.phaseIdle
        case .synthesizingFirstPacket: return strings.phaseSynthesizing
        case .streamingPlayback: return strings.phaseStreaming
        case .paused: return strings.phasePaused
        case .drainingTail: return strings.phaseDraining
        case .error: return strings.phaseError
        }
    }

    var compactBadgeLabel: String {
        switch phase {
        case .synthesizingFirstPacket: return strings.badgeSynthesizing
        case .paused: return strings.badgePaused
        default: return strings.badgePlaying
        }
    }

    var telemetrySummary: String? {
        var parts: [String] = []
        if let ttfa = ttfaMilliseconds {
            parts.append(String(format: "TTFA %.0f ms", ttfa))
        }
        if let rtf = realTimeFactor, rtf > 0 {
            parts.append(String(format: "RTF %.2fx", rtf))
        }
        if let dur = audioDurationSeconds, dur > 0 {
            parts.append(String(format: "%.2fs", dur))
        }
        if starvationCount > 0 {
            parts.append("Underrun \(starvationCount)")
        }
        guard !parts.isEmpty else { return nil }
        parts.append(String(format: "%.0f MiB", memorySnapshot.physicalFootprintMiB))
        return parts.joined(separator: " · ")
    }

    func selectVoice(_ voice: String) {
        let sameVoice = (selectedVoice == voice)
        selectedVoice = voice
        guard let resources else {
            if !sameVoice, isRecoverableHeadroomFailure, let bundleURL = loadedBundleURL {
                loadBundle(at: bundleURL)
            }
            return
        }
        if sameVoice && hasSufficientVoiceHeadroom {
            return
        }

        let budget = Self.computeTargetPhoneBudget(manifest: resources.manifest, voiceName: voice)
        guard budget.maxTargetPhones >= DemoPipeline.minimumSafeTargetPhones else {
            stop()
            hasSufficientVoiceHeadroom = false
            phase = .error(
                strings.insufficientVoiceHeadroom(
                    voice: voice,
                    promptPhones: budget.promptPhoneCount,
                    promptCodes: budget.promptCodeCount
                )
            )
            return
        }

        if budget.maxTargetPhones != currentMaxTargetPhones {
            // Cancel any queued utterance for the previous voice before widening/changing the frontend limit.
            if isActive {
                stop()
            }
            resources.frontend.updateMaxTargetPhones(budget.maxTargetPhones)
            currentMaxTargetPhones = budget.maxTargetPhones
        }
        hasSufficientVoiceHeadroom = true
        if case .error = phase {
            phase = .idle
        }
    }

    func speak(_ testCase: CuratedTestCase) {
        selectedTestCaseID = testCase.id
        guard hasSufficientVoiceHeadroom, let coordinator else { return }

        let utteranceID = UUID()
        activeUtteranceID = utteranceID
        synthesisStartNs = DispatchTime.now().uptimeNanoseconds
        ttfaMilliseconds = nil
        realTimeFactor = nil
        audioDurationSeconds = nil
        isStarved = false
        starvationCount = 0
        progress = 0.08
        phase = .synthesizingFirstPacket

        coordinator.speak(
            text: testCase.japaneseText,
            voiceName: selectedVoice,
            utteranceID: utteranceID
        )
        startPlaybackPolling()
        refreshMemorySnapshot()
    }

    func speakSelectedTestCase() {
        guard let testCase = CuratedTestCase.all.first(where: { $0.id == selectedTestCaseID })
            ?? CuratedTestCase.all.first else { return }
        speak(testCase)
    }

    func togglePauseResume() {
        guard let coordinator else { return }
        switch phase {
        case .streamingPlayback, .drainingTail:
            phaseBeforePause = phase
            coordinator.player.pause()
            phase = .paused
        case .paused:
            coordinator.player.resume()
            phase = phaseBeforePause
        default:
            break
        }
    }

    func stop() {
        activeUtteranceID = nil
        coordinator?.stop()
        lifecycle.cancelPlaybackPoll()
        isStarved = false
        progress = 0.0
        phase = .idle
        refreshMemorySnapshot()
    }

    func importBundle(from result: Result<URL, Error>) {
        switch result {
        case .failure(let error):
            setupIssue = .loadFailed(error.localizedDescription)
        case .success(let pickedURL):
            let scoped = pickedURL.startAccessingSecurityScopedResource()
            guard let resolvedBundleURL = Self.resolveBundleDirectory(at: pickedURL) else {
                if scoped {
                    pickedURL.stopAccessingSecurityScopedResource()
                }
                resetLoadedBundle(clearMetadata: true)
                lifecycle.replaceSecurityScopedURL(nil)
                setupIssue = .loadFailed("bundle_manifest.json not found in \(pickedURL.lastPathComponent)")
                return
            }
            lifecycle.replaceSecurityScopedURL(scoped ? pickedURL : nil)
            loadBundle(at: resolvedBundleURL)
        }
    }

    func handleScenePhaseChanged(_ scenePhase: ScenePhase) {
        if scenePhase == .background {
            (pipeline?.memoryManager ?? resources?.memoryManager)?.handleDidEnterBackground()
            refreshMemorySnapshot()
        } else if scenePhase == .active {
            refreshMemorySnapshot()
        }
    }

    func handleMemoryWarning() {
        (pipeline?.memoryManager ?? resources?.memoryManager)?.handleMemoryWarning()
        refreshMemorySnapshot()
    }

    private func discoverAndLoadInitialBundle() {
        if let bundleURL = Self.autoDiscoverBundleURL() {
            loadBundle(at: bundleURL)
        } else {
            setupIssue = .noBundleFound
        }
    }

    private func resetLoadedBundle(clearMetadata: Bool) {
        let oldWorker = resources?.worker
        stop()
        lifecycle.cancelLoadTask()
        pipeline = nil
        coordinator = nil
        resources = nil
        currentMaxTargetPhones = nil
        hasSufficientVoiceHeadroom = false
        isRecoverableHeadroomFailure = false
        if let oldWorker {
            Task.detached(priority: .utility) {
                await oldWorker.shutdownAndDrain()
            }
        }
        if clearMetadata {
            loadedBundleURL = nil
            loadedBundleName = nil
            loadedSampleRateHz = nil
            availableVoices = []
            selectedVoice = nil
        }
    }

    private func loadBundle(at bundleURL: URL) {
        let isDifferentBundle = (loadedBundleURL != bundleURL)
        let preferredVoice = selectedVoice

        resetLoadedBundle(clearMetadata: isDifferentBundle)
        loadedBundleURL = bundleURL
        isLoadingBundle = true
        setupIssue = nil

        let task = Task.detached(priority: .userInitiated) { [weak self] in
            if Task.isCancelled { return }
            let outcome: Result<LoadedRuntime, BundleLoadFailure>
            do {
                let manifestURL = bundleURL.appendingPathComponent("bundle_manifest.json")
                let manifest = try VoiceBundleManifest.load(from: manifestURL)
                if Task.isCancelled { return }

                guard OpenJTalkLabelProvider.isNativeBackendAvailable else {
                    outcome = .failure(.missingOpenJTalk(manifest))
                    await Self.deliverLoadOutcome(outcome, for: bundleURL, to: self)
                    return
                }

                guard let dictionaryURL = Self.locateOpenJTalkDictionary(bundleURL: bundleURL) else {
                    outcome = .failure(.missingDictionary(manifest))
                    await Self.deliverLoadOutcome(outcome, for: bundleURL, to: self)
                    return
                }
                let userDictURL = Self.locateUserDictionary(bundleURL: bundleURL)
                let initialVoice: String
                if let preferredVoice, manifest.voices.prompts[preferredVoice] != nil {
                    initialVoice = preferredVoice
                } else {
                    initialVoice = manifest.voices.defaultVoice
                }
                let budget = Self.computeTargetPhoneBudget(manifest: manifest, voiceName: initialVoice)
                guard budget.maxTargetPhones >= DemoPipeline.minimumSafeTargetPhones else {
                    outcome = .failure(.insufficientHeadroom(manifest, initialVoice, budget))
                    await Self.deliverLoadOutcome(outcome, for: bundleURL, to: self)
                    return
                }
                if Task.isCancelled { return }

                let backend = CoreMLBackend()
                let labelProvider = try OpenJTalkLabelProvider(
                    dictionaryURL: dictionaryURL,
                    userDictionaryURL: userDictURL
                )
                if Task.isCancelled { return }

                let frontend = AdaptiveJapaneseFrontend(
                    labelProvider: labelProvider,
                    maxTargetPhones: budget.maxTargetPhones
                )
                let memoryManager = MemoryBudgetManager<CoreMLBackend>(policy: manifest.memoryPolicy)
                let voiceStore = VoicePromptStore(bundleURL: bundleURL, manifest: manifest)
                let pipeline = try VITSPipeline(
                    manifest: manifest,
                    bundleURL: bundleURL,
                    backend: backend,
                    frontend: frontend,
                    memoryManager: memoryManager,
                    voiceStore: voiceStore
                )
                if Task.isCancelled { return }

                let worker = SerialSynthesisWorker(pipeline: pipeline)
                let player = try AudioStreamPlayer(manifest: manifest)
                let coordinator = StreamingSynthesizerCoordinator(worker: worker, player: player)
                let resources = RuntimeResources(
                    bundleURL: bundleURL,
                    manifest: manifest,
                    frontend: frontend,
                    memoryManager: memoryManager,
                    worker: worker
                )
                outcome = .success(
                    LoadedRuntime(
                        resources: resources,
                        pipeline: pipeline,
                        coordinator: coordinator,
                        initialVoice: initialVoice,
                        maxTargetPhones: budget.maxTargetPhones
                    )
                )
            } catch {
                outcome = .failure(.error(error.localizedDescription))
            }
            if Task.isCancelled { return }
            await Self.deliverLoadOutcome(outcome, for: bundleURL, to: self)
        }
        lifecycle.setLoadTask(task)
    }

    nonisolated private static func deliverLoadOutcome(
        _ outcome: Result<LoadedRuntime, BundleLoadFailure>,
        for bundleURL: URL,
        to viewModel: DemoSpeechViewModel?
    ) async {
        await MainActor.run {
            guard let viewModel, !Task.isCancelled, viewModel.loadedBundleURL == bundleURL else { return }
            viewModel.applyLoadOutcome(outcome)
        }
    }

    private func applyLoadOutcome(_ outcome: Result<LoadedRuntime, BundleLoadFailure>) {
        isLoadingBundle = false
        switch outcome {
        case .success(let loaded):
            applyManifestMetadata(loaded.resources.manifest, preferredVoice: loaded.initialVoice)
            resources = loaded.resources
            pipeline = loaded.pipeline
            coordinator = loaded.coordinator
            currentMaxTargetPhones = loaded.maxTargetPhones
            hasSufficientVoiceHeadroom = true
            isRecoverableHeadroomFailure = false
            setupIssue = nil
            wireCoordinatorCallbacks(loaded.coordinator)
            refreshMemorySnapshot()

        case .failure(.missingOpenJTalk(let manifest)):
            applyManifestMetadata(manifest)
            setupIssue = .openJTalkNotBuilt

        case .failure(.missingDictionary(let manifest)):
            applyManifestMetadata(manifest)
            setupIssue = .dictionaryMissing

        case .failure(.insufficientHeadroom(let manifest, let voice, let budget)):
            applyManifestMetadata(manifest, preferredVoice: voice)
            isRecoverableHeadroomFailure = true
            setupIssue = .loadFailed(
                strings.insufficientVoiceHeadroom(
                    voice: voice,
                    promptPhones: budget.promptPhoneCount,
                    promptCodes: budget.promptCodeCount
                )
            )

        case .failure(.error(let detail)):
            setupIssue = .loadFailed(detail)
        }
    }

    private enum BundleLoadFailure: Error {
        case missingOpenJTalk(VoiceBundleManifest)
        case missingDictionary(VoiceBundleManifest)
        case insufficientHeadroom(VoiceBundleManifest, String, TargetPhoneBudget)
        case error(String)
    }

    private func applyManifestMetadata(_ manifest: VoiceBundleManifest, preferredVoice: String? = nil) {
        loadedBundleName = manifest.displayName ?? manifest.bundleID
        loadedSampleRateHz = manifest.audio.sampleRate
        let sortedVoices = manifest.voices.prompts.keys.sorted()
        availableVoices = sortedVoices
        if let preferredVoice, sortedVoices.contains(preferredVoice) {
            selectedVoice = preferredVoice
        } else if let current = selectedVoice, sortedVoices.contains(current) {
            selectedVoice = current
        } else {
            selectedVoice = manifest.voices.defaultVoice
        }
    }

    private func wireCoordinatorCallbacks(_ coordinator: StreamingSynthesizerCoordinator<DemoPipeline>) {
        coordinator.player.onPlaybackStarted = { [weak self] utteranceID in
            let nowNs = DispatchTime.now().uptimeNanoseconds
            Task { @MainActor [weak self] in
                guard let self, self.activeUtteranceID == utteranceID else { return }
                if self.ttfaMilliseconds == nil {
                    self.ttfaMilliseconds = Double(nowNs - self.synthesisStartNs) / 1_000_000.0
                }
                if self.phase == .synthesizingFirstPacket {
                    self.phase = .streamingPlayback
                }
                self.refreshMemorySnapshot()
            }
        }

        coordinator.onStarvationChanged = { [weak self] utteranceID, starved, count in
            Task { @MainActor [weak self] in
                guard let self, self.activeUtteranceID == utteranceID else { return }
                self.isStarved = starved
                self.starvationCount = count
            }
        }

        coordinator.onProducerFinished = { [weak self] utteranceID in
            Task { @MainActor [weak self] in
                guard let self, self.activeUtteranceID == utteranceID else { return }
                if self.phase == .streamingPlayback || self.phase == .synthesizingFirstPacket {
                    self.phase = .drainingTail
                }
            }
        }

        coordinator.onSpeechFinished = { [weak self] utteranceID, result in
            Task { @MainActor [weak self] in
                guard let self, self.activeUtteranceID == utteranceID else { return }
                if let result {
                    self.audioDurationSeconds = result.audioDurationSeconds
                    self.realTimeFactor = result.realTimeFactor
                }
                self.activeUtteranceID = nil
                self.isStarved = false
                self.progress = 1.0
                self.phase = .idle
                self.lifecycle.cancelPlaybackPoll()
                self.refreshMemorySnapshot()
            }
        }

        coordinator.onSpeechCancelled = { [weak self] utteranceID in
            Task { @MainActor [weak self] in
                guard let self, self.activeUtteranceID == utteranceID else { return }
                self.activeUtteranceID = nil
                self.isStarved = false
                self.progress = 0.0
                self.phase = .idle
                self.lifecycle.cancelPlaybackPoll()
                self.refreshMemorySnapshot()
            }
        }

        coordinator.onSpeechFailed = { [weak self] utteranceID, error in
            Task { @MainActor [weak self] in
                guard let self, self.activeUtteranceID == utteranceID else { return }
                self.activeUtteranceID = nil
                self.isStarved = false
                self.phase = .error(error.localizedDescription)
                self.lifecycle.cancelPlaybackPoll()
                self.refreshMemorySnapshot()
            }
        }
    }

    private func installObservers() {
        #if canImport(UIKit)
        let observer = NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.handleMemoryWarning()
            }
        }
        lifecycle.setMemoryWarningObserver(observer)
        #endif
    }

    private func startMemoryPolling() {
        let task = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(1))
                guard let self, !Task.isCancelled else { break }
                self.refreshMemorySnapshot()
            }
        }
        lifecycle.setMemoryPollTask(task)
    }

    private func startPlaybackPolling() {
        let task = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(65))
                guard let self, !Task.isCancelled else { break }
                guard self.isActive else { break }
                if let anchor = self.coordinator?.currentClockAnchor(), anchor.scheduledSamples > 0 {
                    let ratio = Double(anchor.playedSamples) / Double(anchor.scheduledSamples)
                    let clamped = min(max(ratio, 0.08), self.phase == .drainingTail ? 0.99 : 0.95)
                    self.progress = clamped
                    self.audioDurationSeconds = Double(anchor.scheduledSamples) / Double(anchor.sampleRate)
                }
            }
        }
        lifecycle.setPlaybackPollTask(task)
    }

    private func refreshMemorySnapshot() {
        let monitor = (pipeline?.memoryManager ?? resources?.memoryManager)?.monitor ?? standaloneMemoryMonitor
        memorySnapshot = MemoryTelemetry.capture(using: monitor)
    }

    nonisolated private static func autoDiscoverBundleURL() -> URL? {
        let fm = FileManager.default
        if let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first,
           let found = findBundle(in: docs, fileManager: fm) {
            return found
        }
        if let resources = Bundle.main.resourceURL,
           let found = findBundle(in: resources, fileManager: fm) {
            return found
        }
        return nil
    }

    nonisolated private static func resolveBundleDirectory(at url: URL) -> URL? {
        let fm = FileManager.default
        let directManifest = url.appendingPathComponent("bundle_manifest.json")
        if fm.fileExists(atPath: directManifest.path) {
            return url
        }
        return findBundle(in: url, fileManager: fm)
    }

    nonisolated private static func findBundle(in directory: URL, fileManager fm: FileManager) -> URL? {
        guard let entries = try? fm.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else {
            return nil
        }
        let sorted = entries.sorted { $0.lastPathComponent < $1.lastPathComponent }
        for entry in sorted where entry.pathExtension == "gsvbundle" {
            if fm.fileExists(atPath: entry.appendingPathComponent("bundle_manifest.json").path) {
                return entry
            }
        }
        for entry in sorted {
            if fm.fileExists(atPath: entry.appendingPathComponent("bundle_manifest.json").path) {
                return entry
            }
        }
        return nil
    }

    nonisolated private static func locateOpenJTalkDictionary(bundleURL: URL) -> URL? {
        let fm = FileManager.default
        var candidates: [URL] = [
            bundleURL.appendingPathComponent("frontend/open_jtalk_dic_utf_8-1.11"),
            bundleURL.appendingPathComponent("open_jtalk_dic_utf_8-1.11"),
        ]
        if let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first {
            candidates.append(docs.appendingPathComponent("open_jtalk_dic_utf_8-1.11"))
        }
        if let resources = Bundle.main.resourceURL {
            candidates.append(resources.appendingPathComponent("open_jtalk_dic_utf_8-1.11"))
        }
        for dir in candidates {
            var isDir: ObjCBool = false
            if fm.fileExists(atPath: dir.path, isDirectory: &isDir), isDir.boolValue {
                return dir
            }
        }
        return nil
    }

    nonisolated private static func locateUserDictionary(bundleURL: URL) -> URL? {
        let fm = FileManager.default
        var candidates: [URL] = [
            bundleURL.appendingPathComponent("frontend/user.dict"),
            bundleURL.appendingPathComponent("user.dict"),
        ]
        if let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first {
            candidates.append(docs.appendingPathComponent("user.dict"))
        }
        if let resources = Bundle.main.resourceURL {
            candidates.append(resources.appendingPathComponent("user.dict"))
        }
        return candidates.first { fm.fileExists(atPath: $0.path) }
    }

    nonisolated private static func computeTargetPhoneBudget(
        manifest: VoiceBundleManifest,
        voiceName: String?
    ) -> TargetPhoneBudget {
        let promptPhones: Int
        let promptCodes: Int
        if let voiceName, let entry = manifest.voices.prompts[voiceName] {
            promptPhones = tensorElementCount(entry.tensors["prompt_phone_ids"])
            promptCodes = tensorElementCount(entry.tensors["prompt_codes"])
        } else {
            promptPhones = manifest.voices.prompts.values
                .map { tensorElementCount($0.tensors["prompt_phone_ids"]) }
                .max() ?? 0
            promptCodes = manifest.voices.prompts.values
                .map { tensorElementCount($0.tensors["prompt_codes"]) }
                .max() ?? 0
        }

        let computed = DemoPipeline.safeMaxTargetPhones(
            manifest: manifest,
            promptPhoneCount: promptPhones,
            promptCodeCount: promptCodes
        )
        return TargetPhoneBudget(
            maxTargetPhones: computed,
            promptPhoneCount: promptPhones,
            promptCodeCount: promptCodes
        )
    }

    nonisolated private static func tensorElementCount(
        _ slice: VoiceBundleManifest.VoicesSpec.VoicePromptEntry.TensorSliceSpec?
    ) -> Int {
        guard let shape = slice?.shape, !shape.isEmpty else { return 0 }
        return shape.reduce(1) { acc, dim in
            guard dim > 0 else { return 0 }
            return acc * dim
        }
    }
}

final class AdaptiveJapaneseFrontend: TextFrontend, @unchecked Sendable {
    let frontendID = "ja-openjtalk"
    let symbolSet = "gsv-symbols-v2"

    private let labelProvider: OpenJTalkLabelProvider
    private let maxTargetPhonesLock: OSAllocatedUnfairLock<Int>

    init(labelProvider: OpenJTalkLabelProvider, maxTargetPhones: Int) {
        self.labelProvider = labelProvider
        self.maxTargetPhonesLock = OSAllocatedUnfairLock(initialState: max(1, maxTargetPhones))
    }

    func updateMaxTargetPhones(_ value: Int) {
        maxTargetPhonesLock.withLock { $0 = max(1, value) }
    }

    func process(text: String) throws -> [FrontendSegment] {
        let limit = maxTargetPhonesLock.withLock { $0 }
        let frontend = JapaneseOpenJTalkFrontend(
            labelProvider: labelProvider,
            maxTargetPhones: limit
        )
        return try frontend.process(text: text)
    }
}

private struct ObserverBox: @unchecked Sendable {
    let value: NSObjectProtocol
}

private final class LifecycleBag: @unchecked Sendable {
    private struct State: Sendable {
        var loadTask: Task<Void, Never>?
        var memoryPollTask: Task<Void, Never>?
        var playbackPollTask: Task<Void, Never>?
        var securityScopedURL: URL?
        var memoryWarningObserver: ObserverBox?
    }

    private let lock = OSAllocatedUnfairLock(initialState: State())

    func setLoadTask(_ task: Task<Void, Never>) {
        let previous = lock.withLock { state -> Task<Void, Never>? in
            let old = state.loadTask
            state.loadTask = task
            return old
        }
        previous?.cancel()
    }

    func cancelLoadTask() {
        let task = lock.withLock { state -> Task<Void, Never>? in
            let old = state.loadTask
            state.loadTask = nil
            return old
        }
        task?.cancel()
    }

    func setMemoryPollTask(_ task: Task<Void, Never>) {
        let previous = lock.withLock { state -> Task<Void, Never>? in
            let old = state.memoryPollTask
            state.memoryPollTask = task
            return old
        }
        previous?.cancel()
    }

    func setPlaybackPollTask(_ task: Task<Void, Never>) {
        let previous = lock.withLock { state -> Task<Void, Never>? in
            let old = state.playbackPollTask
            state.playbackPollTask = task
            return old
        }
        previous?.cancel()
    }

    func cancelPlaybackPoll() {
        let task = lock.withLock { state -> Task<Void, Never>? in
            let old = state.playbackPollTask
            state.playbackPollTask = nil
            return old
        }
        task?.cancel()
    }

    func replaceSecurityScopedURL(_ url: URL?) {
        let old = lock.withLock { state -> URL? in
            let prev = state.securityScopedURL
            state.securityScopedURL = url
            return prev
        }
        old?.stopAccessingSecurityScopedResource()
    }

    func setMemoryWarningObserver(_ observer: NSObjectProtocol) {
        let box = ObserverBox(value: observer)
        let old = lock.withLock { state -> ObserverBox? in
            let prev = state.memoryWarningObserver
            state.memoryWarningObserver = box
            return prev
        }
        if let old {
            NotificationCenter.default.removeObserver(old.value)
        }
    }

    func cleanup() {
        let snapshot = lock.withLock { state -> State in
            let copy = state
            state = State()
            return copy
        }
        snapshot.loadTask?.cancel()
        snapshot.memoryPollTask?.cancel()
        snapshot.playbackPollTask?.cancel()
        snapshot.securityScopedURL?.stopAccessingSecurityScopedResource()
        if let observer = snapshot.memoryWarningObserver {
            NotificationCenter.default.removeObserver(observer.value)
        }
    }
}

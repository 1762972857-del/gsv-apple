# ADR-0001: GSVAudio Host Audio Session Ownership, Engine Recovery, and Pure PCM Stream

- Status: Accepted (2026-11-24)
- Scope: Immutable Swift base (`GSVAudio`), per `AGENTS.md` §2.5

## Context

`GSVKit` must run cleanly both inside standalone sample apps and embedded inside host apps with existing audio/recording pipelines:

1. **Audio session ownership**: Host apps that already configure and own `AVAudioSession` (e.g., duplex voice capture, call/playback routing, or custom mix policies) cannot allow `GSVAudio` to mutate `AVAudioSession` category, mode, options, or active state.
2. **Engine configuration recovery**: Hardware route changes (Bluetooth connect/disconnect, speaker/headphone switch, sample-rate changes) emit `AVAudioEngineConfigurationChange` and stop the underlying `AVAudioEngine`. `AudioStreamPlayer` needs deterministic, deadlock-free notification handling and explicit recovery without violating its lock discipline.
3. **Pure PCM streaming**: Hosts that mix audio externally, drive custom audio graphs, or run headless/offline pipelines need a first-class streaming PCM API without instantiating `AVAudioEngine` or touching `AVAudioSession`.

## Decision

Extend `GSVAudio` additively while keeping all existing APIs and default behavior intact:

1. **`AudioSessionOwnership` on `AudioStreamPlayer`**:
   - Introduce `AudioSessionOwnership` (`sdkManaged` default vs `hostManaged`) and expose `sessionOwnership: AudioSessionOwnership` on `AudioStreamPlayer` initializers (default `.sdkManaged`, preserving existing standalone behavior).
   - Under `.hostManaged`, `AudioStreamPlayer` skips all `AVAudioSession` category, mode, option, and activation/deactivation mutations.

2. **`AVAudioEngineConfigurationChange` handling and recovery on `AudioStreamPlayer`**:
   - Observe `AVAudioEngineConfigurationChange` and expose `handleEngineConfigurationChange()` and `recoverAudioEngine() throws`.
   - Expose callbacks `onEngineConfigurationChanged` and `onEngineRecoveryFailed` so host apps can observe route/engine resets and handle recovery errors.
   - Preserve the strict lock ordering invariant (`controlLock` before `stateCondition`, never reversed, and never acquiring `controlLock` inside `stateCondition` or `scheduleBuffer` completion callbacks).

3. **`PCMSynthesisStream<Pipeline: ModelFamilyPipeline>` in `GSVAudio`**:
   - Add a generic `PCMSynthesisStream<Pipeline: ModelFamilyPipeline>` wrapping `SerialSynthesisWorker<Pipeline>` and exposing `sampleRate` and `stream(...) -> AsyncThrowingStream<AudioChunk, Error>` with bounded backpressure (`maxBufferedChunks`) and cooperative cancellation.
   - `PCMSynthesisStream` does not import `AVFoundation`, never instantiates `AVAudioEngine`, and never touches `AVAudioSession`, preserving static dispatch over `Pipeline` and zero hardcoded sample rates.

## Schema Version Decision

- **None (0 schema bump)**: This change is strictly an additive Swift `GSVAudio` base API hardening. It is fully backwards-compatible with `voicebundle-1` (`schemas/voicebundle-1.schema.json`) and `export-policy-1` (`schemas/export-policy-1.schema.json`).

## Consequences

- Standalone apps continue to work out of the box with `.sdkManaged` defaults.
- Embedded host apps can opt into `.hostManaged` or consume raw `AudioChunk` streams via `PCMSynthesisStream` without audio-session contention or unnecessary `AVAudioEngine` overhead.
- Engine route resets become recoverable and observable without risking lock-order inversions.

## Verification

- Synthetic Swift unit tests covering:
  - Multi-sample-rate operation at 24 kHz, 32 kHz, and 48 kHz
  - Zero `AVAudioSession` mutations under `.hostManaged`
  - Engine configuration change handling and recovery (success and failure callbacks)
  - `PCMSynthesisStream` bounded backpressure and cooperative cancellation without `AVAudioEngine` / `AVAudioSession` instantiation
  - Concurrent `start` / `stop` stress safety, corrupted bundle rejection, and idle resource reclamation
- Clean iOS target build (`generic/platform=iOS`).

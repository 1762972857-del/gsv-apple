# AGENTS.md -- gsv-apple contributor and agent rules

gsv-apple is an open-source toolkit that ports user-trained GPT-SoVITS voices to
Apple Silicon (Mac export factory) and ships a Swift runtime SDK (`GSVKit`) for
iPhone / Mac. These rules are binding for humans and coding agents. Architecture
background lives in [docs/architecture.md](docs/architecture.md); the contract
lives in [schemas/voicebundle-1.schema.json](schemas/voicebundle-1.schema.json)
and [schemas/export-policy-1.schema.json](schemas/export-policy-1.schema.json).

## 1. Priorities, communication, and agent roles

- **Execution efficiency first**: Never trade Apple Silicon latency, memory, or
  energy for simpler-looking code. Build the fastest, leanest correct design.
- **Chat reporting (no code in chat)**: In normal development updates, report
  only **current progress**, **next steps**, and brief plain-Chinese
  explanations of any **unfamiliar concepts** involved. **Do not paste code
  into chat replies** unless the user explicitly asks for code.
- **Orchestrator stage updates**: Before invoking tools or dispatching a stage
  of work, output a concise stage delta to the user first instead of working
  silently end-to-end, and provide brief mid-flight progress updates during
  long tool or swarm runs (applies to the main agent/orchestrator only;
  subagents/swarm workers keep their default cadence reporting back to the
  orchestrator).
- **Architectural decision questions**: When raising architectural choices to
  the user, illustrate trade-offs with concrete real-world examples, indicate
  which option fits better, and summarize the advantages of each choice.
- **Lean source code**: Do **not** add non-essential API docstrings, redundant
  type annotations, or tutorial-style comments explaining APIs, loops, or
  tensor shapes. Keep comments minimal (in English) and reserve them for
  non-obvious invariants, safety constraints, or compiler/hardware workarounds.
  Commit messages, schema descriptions, and this file remain in English.
- **Orchestrator vs. subagent division of labor**:
  - **Main agent (Architect & Global Orchestrator)**: Responsible only for
    architecture discussion, planning, global orchestration, reviewing worker
    results, and communicating with the user. **Do not personally write or
    modify code unless explicitly instructed by the user.**
  - **Implementation / build / test subagents & swarm workers**: Perform
    implementation, builds, tests, and file edits, pinned by default to
    **`gemini-4-neon-high`** (`Gemini 4 Neon (High)`) unless the user specifies
    another model.
  - **Independent verifier / code-review subagents & swarm workers**: Pinned by
    default to **`gemini-4-neon-xhigh`** (`Gemini 4 Neon (XHigh)`) unless the
    user specifies another model.
- Work in small, verifiable stages (milestones M0-M4). Each stage states what
  was run, what passed, and what remains unverified.

### 1.1 Verifier review discipline

When reviewing backend changes, base every conclusion on the round's diff,
the actual call paths, and externally observable behavior.

1. **State the round's promise.** In one sentence: under which conditions,
   which caller should observe which result. If compatibility or upstream
   alignment is involved, name the compared version, the actual entrypoint,
   and the applicable configuration.
2. **Follow one real request to the end.** Read from the entrypoint to the
   final return value, persisted result, or external side effect. Focus on
   decisions that change the result, operation ordering, and state passed
   across modules. Distinguish stages such as accepted, queued, executed, and
   completed.
3. **Pick the boundaries most likely to overturn the conclusion.** Based on
   the round's changes, dig into the one or two most relevant:
   - Data & algorithms: what happens exactly at the limit? With a non-default
     configuration, is the operation order still equivalent?
   - Concurrency & lifecycle: who holds the state? After cancellation,
     timeout, or switching, can an old task still modify someone else's data?
   - Storage & external calls: if the side effect happened but the success
     response was lost, what does a retry do?
   - Performance: which step does the user actually wait on? Where does the
     measurement start and end? Are cold and warm conditions comparable?
4. **Back conclusions with evidence.** Prefer a small input, event sequence,
   or existing test that distinguishes a correct implementation from a wrong
   one. When it can be run, record the actual observation; a read-only review
   may work it out by hand and mark it as not yet run. A passing normal path
   supports only that path. Performance gains require timing data.
5. **Report by impact.** Each finding states the trigger condition,
   user-visible consequence, source location, and minimal fix direction.
   Separate confirmed defects from hypotheses pending verification. With no
   substantive findings, state the review scope and the most important
   unverified items.

## 2. Immutable Base vs Pluggable Extensions

### 2.1 Immutable Base (changes require the process in 2.5)

| Layer | Modules | Must never import / depend on |
| --- | --- | --- |
| Python base | `gsv_apple.core`: schema + semantic validation, plugin registry, subprocess stage runner, generic planners (buckets, window, precision matrix), two-ruler metrics framework, guard scanner | `torch`, `coremltools`, `coreai_torch`, any `gsv_apple.plugins.*` |
| Swift `GSVRuntime` | manifest decoding; `InferenceBackend` / `ModelFamilyPipeline` / `TextFrontend` protocols; opaque `TensorHandle`; reusable stage runners; zero-allocation sampler; cancellation; serial worker; hardware scheduler; `MemoryBudgetManager` | `CoreML`, `CoreAI`, any family / backend / frontend target |
| Swift `GSVAudio` | `AudioStreamPlayer` (sample-rate agnostic `AVAudioEngine`, cancellable bounded backpressure, `.dataPlayedBack` completion, hardware playback sample clock) and `StreamingSynthesizerCoordinator`, with one optional `onPCMChunkScheduled` callback | same as above |
| Contract | `schemas/*.schema.json`, `docs/contract/` | -- |

Out of scope for gsv-apple: avatar / character rendering, mouth or facial
animation, and expression or emotion routing. Host apps build these on top of
`onPCMChunkScheduled`; do not add such code, types, or assets to this repo.

### 2.2 Pluggable Extensions (four axes)

| Axis | Kind | Examples |
| --- | --- | --- |
| `ModelFamily` | code plugin (Python + Swift) | `gsv-vits` (v1 / v2 / v2Pro / v2ProPlus), `gsv-cfm` (v3 / v4) |
| `AppleBackend` | code plugin (Python + Swift) | `coreml` (iOS 18+), `coreai` (iOS 27+, experimental) |
| `LanguageFrontend` | code plugin (Python + Swift) | `ja-openjtalk` |
| `ExportPolicy` | data only (`policies/presets/*.yaml`, resolved into the manifest) | buckets, vocoder window, precision, compute units, CFM steps, memory policy |

Rules:

- Families are named by architecture, not upstream version number (v2Pro /
  v2ProPlus shipped after v4 yet remain VITS). A new upstream version becomes a
  new `variant` (minor schema bump) only after a real checkpoint is inspected.
- Plugins depend on the base; the base never depends on plugins. Plugins never
  monkeypatch, subclass-to-override, or reach into private base state.
- A family adds Swift code only for family semantics (explicit pipeline,
  bucket key, voice-prompt tensor schema). It never reimplements playback,
  cancellation, scheduling, or memory management.
- Backends own graph capture and compiler passes (`torch.jit.trace` + MIL
  passes + `coremlcompiler` for coreml; `torch.export` + `coreai-build` for
  coreai). Families own the math and must provide control-flow-free,
  static-shape `nn.Module` wrappers usable by both backends.

### 2.3 No hardcoded model facts outside plugins and manifests

Never hardcode in base code: sample rate (24 kHz / 32 kHz / 48 kHz), hop size,
bucket tables, window size / halo, KV capacity, precision, compute units,
model or function file names, tensor names, symbol tables, or voice-prompt
names. These come from `bundle_manifest.json` or the resolved policy.
Voice-prompt names are free-form strings, never Swift enums. Do not encode
constants for unreleased or unverified upstream versions.

### 2.4 Contract changes

Structural rules belong in the JSON Schemas; cross-field rules (e.g.
`window.frames == core + 2 * halo`, `halo >= receptive_field_frames`, ascending
buckets, function templates resolving to declared functions) belong in the
Python semantic validator and the Swift manifest decoder, and both must agree.
Follow the versioning table in the architecture doc.

### 2.5 Changing the base

A base change requires all of: a short ADR in `docs/adr/`, a schema version
decision (patch / minor / major), the full synthetic test suite passing, and
explicit user approval. Prefer adding a plugin or a policy field.

## 3. Runtime performance and memory rules (GSVKit)

- Static dispatch on hot paths: pipelines are generic over
  `Backend: InferenceBackend`; no `any` existentials, type-erased tensors,
  dictionary lookups, or string formatting inside per-token, per-ODE-step, or
  per-window loops. Resolve function names, buckets, and tensor bindings once
  at load time. Mark cross-module hot functions `@inlinable` /
  `@usableFromInline`.
- Zero heap allocations per GPT step in our code: preallocated
  `UnsafeMutableBufferPointer` scratch buffers, Accelerate `vDSP` / `vForce`
  for sampling math, inputs created once and mutated in place, outputs written
  into preallocated buffers (`outputBackings` / `outputViews`). Prove it with
  an allocation-counting test.
- Inter-stage tensors stay backend-owned (`TensorHandle`); copy to host memory
  only for sampling logits and final PCM.
- Wrap every Objective-C-bridged backend call inside loops in
  `autoreleasepool { }`.
- Compute units are per artifact and come from the manifest. Defaults:
  stateful GPT step on `cpu_and_gpu`; static vocoder windows on `all` /
  `cpu_and_neural_engine`.
- `MemoryBudgetManager` is mandatory: LRU bucket cache bounded by
  `max_resident_buckets`, `DispatchSource` memory-pressure monitoring,
  `os_proc_available_memory()` gating of prewarm, scratch-pool shrinking, KV
  state lifecycle. Pressure handlers only set an atomic flag; reclamation runs
  at safe points on the inference queue. Never evict a bucket or state that
  is currently executing.
- Cancellation and pressure checks share the same safe points: every GPT step,
  every ODE step, every vocoder window, and between stages.
- Report performance with numbers (TTFA, RTF, per-step ms, physical memory
  footprint, Jetsam survival) and the device / OS used. "Faster" without a
  measurement is not a result.

## 4. Process isolation (GIL rule)

- PyTorch work (loading checkpoints, golden outputs, graph capture) and native
  Apple runtime work (Core ML / Core AI prediction, compiled-model validation)
  run in separate processes. The base stage runner enforces this; never add
  in-process shortcuts.
- Exchange data through files in a temporary directory outside the repository
  plus a small JSON descriptor.
- Upstream GPT-SoVITS code that may write files runs from a local temporary
  copy pinned to the commit declared by the family plugin. Never modify the
  user's checkpoint directory or upstream checkout.

## 5. Two rulers: numeric parity vs human ear review

- Numeric ruler: fixed inputs (same semantic tokens, same noise) compared
  against PyTorch (max abs error, SNR, 4-16 kHz LSD, KL, Top-1 agreement).
  This proves the conversion is correct.
- Ear ruler: free sampling judged by the user on the blind A/B page. This
  decides whether precision / policy choices are acceptable.
- `quality_gate.ear_review` stays `pending` until the user approves. Always
  distinguish "ran successfully" from "user-reviewed audio quality".

## 6. Zero-Weight and Zero-Host-Path firewall

Absolutely no real model data enters this repository or its history:
checkpoints (`.ckpt`, `.pth`, `.pt`, `.safetensors`), Apple models
(`.mlmodel`, `.mlpackage`, `.mlmodelc`, `.aimodel`, `.aimodelc`), voice-prompt
features (`.bin`, `.npy`), audio (`.wav` and others), dictionaries
(`user.dict`, `naist-jdic`), prebuilt frameworks (`OpenJTalk.xcframework`), or
character / scene assets.

| Layer | Mechanism |
| --- | --- |
| L1 | `.gitignore` extension and directory denylist |
| L2 | pre-commit `tools/guard/scan.py` (stdlib only): magic bytes (zip + `data.pkl`, pickle, safetensors header, RIFF/WAVE, `model.mil`, `coremldata.bin`, protobuf), binary size cap with sha256 allowlist, host-path regex requiring a user segment (e.g. `/Users/<name>/`), LFS filter rejection |
| L3 | CI runs the same scanner on the full tree and every commit in a PR |
| L4 | Exporters refuse any output path inside the git work tree |
| L5 | Tests use only synthetic weights generated at test time |

Rules:

- Never `git add -f` an ignored file. Never add `!` re-include rules for
  weight, audio, feature, dictionary, or asset patterns.
- Never write absolute host paths into tracked files, manifests, committed
  logs, or fixtures. Manifests record sha256 digests, never paths; the schema
  forbids absolute, home-relative, and `..` paths.
- Real-bundle tests are opt-in and local only (e.g. `GSV_REAL_BUNDLE`),
  skipped by default.
- Do not read or reference private workspaces or mounted drives outside this
  repository unless the user explicitly asks for that specific path.

## 7. Synthetic-weight testing

- Each family provides a seeded tiny-model factory that is shape-faithful
  (same kernel sizes, dilations, upsample rates, hop, mask logic) but
  width-shrunk, writing checkpoints in the real on-disk format to a temp dir.
- Required property tests: padding / mask invariance per bucket, window seam
  equivalence with halo >= computed receptive field, zero negative axes after
  the Core ML MIL pass, backend-vs-PyTorch numeric parity, schema golden files
  (examples and presets validate).
- Swift base tests use a deterministic `MockBackend` and run at 24 kHz,
  32 kHz, and 48 kHz. They also cover zero allocations per GPT step, simulated
  memory-pressure events, LRU residency limits, and prewarm gating.

## 8. Efficient inspection and terminal use

- Choose the smallest relevant directory and file type before searching.
  Start with `docs/`, `schemas/`, `policies/`, then the specific plugin.
- Prefer `rg` / `rg --files`. Check `command -v rg` once per session; if it is
  unavailable, use scoped `grep` / `find` and report the missing tool.
- Exclude `.git`, `.venv`, `.build`, outputs, caches, and generated assets.
- Locate symbols first, then read 80-200 lines around them. If output is
  truncated, narrow the query instead of repeating a broad command.
- Use the project virtual environment's Python for installed dependencies;
  system Python only for confirmed standard-library tasks.
- Locate installed packages with `importlib.util.find_spec` or `__file__`; do
  not import scripts with execution side effects just to locate code.
- Use quoted heredocs for multiline Python; reserve `python -c` for short
  expressions.
- Distinguish missing commands, Python errors, and sandbox denials. Do not
  request a sandbox bypass because a command was not found.

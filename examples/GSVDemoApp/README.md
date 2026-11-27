# GSVDemoApp

Minimal open-source iPhone verification harness for `GSVKit` (`CoreMLBackend` + `VITSPipeline` + `JapaneseOpenJTalkFrontend` + `AudioStreamPlayer`).

This app contains **zero** model weights, voice prompts, dictionaries, or prebuilt frameworks. You supply your own exported `.gsvbundle` and OpenJTalk dictionary at runtime on device.

## Features

- Dark obsidian ASCII-art canvas (`gsv` / `apple`) with iOS 26 Liquid Glass controls (`.ultraThinMaterial` fallback on iOS 18–25).
- Live Mach `task_vm_info_data_t.phys_footprint` (actual iOS Jetsam memory footprint in MiB) and `os_proc_available_memory()` headroom telemetry.
- Reproducible 5-case curated Japanese verification set (TTFA probe, daily dialogue, numbers & `32000Hz` units, geminates/questions, and multi-window vocoder stress test) with dynamic voice prompt pills read from `bundle_manifest.json`.
- Real-time TTFA, RTF, duration, buffer underrun counter, linear playback progress, Pause/Resume, and instant preemption/Stop.
- Background and memory-warning forwarding to `MemoryBudgetManager`.

## Setup & Running on iPhone

1. **Build and link native OpenJTalk (`OpenJTalk.xcframework`) BEFORE opening Xcode** from the repository root:

   ```bash
   ./tools/build_openjtalk.sh --install-link --fetch-dict
   ```

   This builds `OpenJTalk.xcframework` into an out-of-repo cache directory, symlinks it into gitignored `swift/GSVKit/Vendor/OpenJTalk.xcframework` (detected by `Package.swift`), clears stale SwiftPM manifest cache entries for `GSVKit`, and downloads + SHA-256 verifies `open_jtalk_dic_utf_8-1.11`. Run `./tools/build_openjtalk.sh --unlink` at any time to remove the local symlink and clear the cached manifest entry.

2. **Open the Xcode project** (after Step 1 finishes):

   ```bash
   open examples/GSVDemoApp/GSVDemoApp.xcodeproj
   ```

3. **Configure signing**:
   - Select the `GSVDemoApp` target -> **Signing & Capabilities**.
   - Pick your Apple ID / Personal Team and set a unique Bundle Identifier if needed.

4. **Build and run on a physical iPhone** (iOS 18.0+).

5. **Transfer a `.gsvbundle` and dictionary to the iPhone**:
   - Export a `.gsvbundle` outside this repository using the `gsv-apple` exporter.
   - Ensure `open_jtalk_dic_utf_8-1.11` (and optional `user.dict`) is placed inside `<bundle>.gsvbundle/frontend/`, `<bundle>.gsvbundle/`, or the app's **Files -> On My iPhone -> GSV Demo** folder.
   - AirDrop the `.gsvbundle` folder to the iPhone and save it to **Files -> On My iPhone -> GSV Demo** (auto-discovered on launch), or tap the folder icon in the top-right corner to pick any `.gsvbundle` directory via the Files picker.

## Troubleshooting

- **"Native OpenJTalk Not Built" after running `--install-link`**: Xcode's **File -> Packages -> Reset Package Caches** does **not** clear SwiftPM's `~/Library/Caches/org.swift.swiftpm/manifests/manifest.db` or Xcode's in-memory package graph. If Xcode was already open before `--install-link`, quit Xcode completely (`Cmd+Q`), re-run `./tools/build_openjtalk.sh --install-link --skip-build` (or delete `~/Library/Caches/org.swift.swiftpm/manifests`), reopen `GSVDemoApp.xcodeproj`, and run a clean build (`Shift+Cmd+K`).

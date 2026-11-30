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

1. **Open the Xcode project** directly from the repository root:

   ```bash
   open examples/GSVDemoApp/GSVDemoApp.xcodeproj
   ```

   SwiftPM automatically downloads and SHA-256 verifies the prebuilt `OpenJTalk.xcframework` from GitHub Releases—no local C/C++ build is required.

2. **Configure signing**:
   - Select the `GSVDemoApp` target -> **Signing & Capabilities**.
   - Pick your Apple ID / Personal Team and set a unique Bundle Identifier if needed.

3. **Build and run on a physical iPhone** (iOS 18.0+).

4. **Transfer a `.gsvbundle` and dictionary to the iPhone**:
   - Export a `.gsvbundle` outside this repository using the `gsv-apple` exporter (run `./tools/build_openjtalk.sh --fetch-dict --skip-build` first on Mac if you have not yet cached `open_jtalk_dic_utf_8-1.11`).
   - Ensure `open_jtalk_dic_utf_8-1.11` (and optional `user.dict`) is placed inside `<bundle>.gsvbundle/frontend/`, `<bundle>.gsvbundle/`, or the app's **Files -> On My iPhone -> GSV Demo** folder.
   - AirDrop the `.gsvbundle` folder to the iPhone and save it to **Files -> On My iPhone -> GSV Demo** (auto-discovered on launch), or tap the folder icon in the top-right corner to pick any `.gsvbundle` directory via the Files picker.

## Optional: Local Source-Build Override for `OpenJTalk.xcframework`

If you want to build `OpenJTalk.xcframework` locally from source (for offline work or modifying the C/C++ bridge), run from the repository root before opening Xcode:

```bash
./tools/build_openjtalk.sh --install-link --fetch-dict
```

This builds `OpenJTalk.xcframework` into an out-of-repo cache directory, symlinks it into gitignored `swift/GSVKit/Vendor/OpenJTalk.xcframework` (automatically preferred by root `Package.swift`), and clears stale SwiftPM manifest cache entries for `GSVKit`. Run `./tools/build_openjtalk.sh --unlink` at any time to remove the local symlink and return to the default GitHub Release binary target.

## Troubleshooting

- **Switching between remote and local `OpenJTalk.xcframework` while Xcode is open**: Xcode's **File -> Packages -> Reset Package Caches** does **not** clear SwiftPM's `~/Library/Caches/org.swift.swiftpm/manifests/manifest.db` or Xcode's in-memory package graph. Quit Xcode completely (`Cmd+Q`), re-run `./tools/build_openjtalk.sh --install-link --skip-build` (or `--unlink`), reopen `GSVDemoApp.xcodeproj`, and run a clean build (`Shift+Cmd+K`).

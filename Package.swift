// swift-tools-version: 6.0
import Foundation
import PackageDescription

let packageDirectory = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
let openJTalkInfoPlistPath = packageDirectory
    .appendingPathComponent("swift/GSVKit/Vendor/OpenJTalk.xcframework/Info.plist")
    .path
let hasOpenJTalk = FileManager.default.fileExists(atPath: openJTalkInfoPlistPath)

var frontendJADependencies: [Target.Dependency] = ["GSVRuntime"]
var frontendJASwiftSettings: [SwiftSetting] = [.swiftLanguageMode(.v6)]
var frontendJALinkerSettings: [LinkerSetting] = []

if hasOpenJTalk {
    frontendJADependencies.append("COpenJTalk")
    frontendJASwiftSettings.append(.define("GSV_HAS_OPENJTALK"))
    frontendJALinkerSettings.append(.linkedLibrary("c++"))
}

var packageTargets: [Target] = [
    .target(
        name: "GSVRuntime",
        dependencies: [],
        path: "swift/GSVKit/Sources/GSVRuntime",
        swiftSettings: [
            .swiftLanguageMode(.v6),
        ]
    ),
    .target(
        name: "GSVAudio",
        dependencies: ["GSVRuntime"],
        path: "swift/GSVKit/Sources/GSVAudio",
        swiftSettings: [
            .swiftLanguageMode(.v6),
        ]
    ),
    .target(
        name: "GSVKit",
        dependencies: ["GSVRuntime", "GSVAudio"],
        path: "swift/GSVKit/Sources/GSVKit",
        swiftSettings: [
            .swiftLanguageMode(.v6),
        ]
    ),
    .target(
        name: "GSVTestSupport",
        dependencies: ["GSVRuntime", "GSVAudio"],
        path: "swift/GSVKit/Sources/GSVTestSupport",
        swiftSettings: [
            .swiftLanguageMode(.v6),
        ]
    ),
    .target(
        name: "GSVBackendCoreML",
        dependencies: ["GSVRuntime"],
        path: "swift/GSVKit/Sources/GSVBackendCoreML",
        swiftSettings: [
            .swiftLanguageMode(.v6),
        ]
    ),
    .target(
        name: "GSVFamilyVITS",
        dependencies: ["GSVRuntime"],
        path: "swift/GSVKit/Sources/GSVFamilyVITS",
        swiftSettings: [
            .swiftLanguageMode(.v6),
        ]
    ),
    .target(
        name: "GSVFrontendJA",
        dependencies: frontendJADependencies,
        path: "swift/GSVKit/Sources/GSVFrontendJA",
        swiftSettings: frontendJASwiftSettings,
        linkerSettings: frontendJALinkerSettings
    ),
    .testTarget(
        name: "GSVKitTests",
        dependencies: ["GSVRuntime", "GSVAudio", "GSVKit", "GSVTestSupport"],
        path: "swift/GSVKit/Tests/GSVKitTests",
        swiftSettings: [
            .swiftLanguageMode(.v6),
        ]
    ),
    .testTarget(
        name: "GSVBackendCoreMLTests",
        dependencies: ["GSVBackendCoreML", "GSVRuntime", "GSVTestSupport"],
        path: "swift/GSVKit/Tests/GSVBackendCoreMLTests",
        swiftSettings: [
            .swiftLanguageMode(.v6),
        ]
    ),
    .testTarget(
        name: "GSVFamilyVITSTests",
        dependencies: ["GSVFamilyVITS", "GSVBackendCoreML", "GSVRuntime", "GSVAudio", "GSVTestSupport"],
        path: "swift/GSVKit/Tests/GSVFamilyVITSTests",
        swiftSettings: [
            .swiftLanguageMode(.v6),
        ]
    ),
    .testTarget(
        name: "GSVFrontendJATests",
        dependencies: ["GSVFrontendJA", "GSVRuntime"],
        path: "swift/GSVKit/Tests/GSVFrontendJATests",
        swiftSettings: frontendJASwiftSettings
    ),
]

if hasOpenJTalk {
    packageTargets.append(
        .binaryTarget(
            name: "COpenJTalk",
            path: "swift/GSVKit/Vendor/OpenJTalk.xcframework"
        )
    )
}

let package = Package(
    name: "GSVKit",
    platforms: [
        .iOS(.v18),
        .macOS(.v15),
    ],
    products: [
        .library(
            name: "GSVKit",
            targets: ["GSVKit"]
        ),
        .library(
            name: "GSVRuntime",
            targets: ["GSVRuntime"]
        ),
        .library(
            name: "GSVAudio",
            targets: ["GSVAudio"]
        ),
        .library(
            name: "GSVTestSupport",
            targets: ["GSVTestSupport"]
        ),
        .library(
            name: "GSVBackendCoreML",
            targets: ["GSVBackendCoreML"]
        ),
        .library(
            name: "GSVFamilyVITS",
            targets: ["GSVFamilyVITS"]
        ),
        .library(
            name: "GSVFrontendJA",
            targets: ["GSVFrontendJA"]
        ),
    ],
    targets: packageTargets
)

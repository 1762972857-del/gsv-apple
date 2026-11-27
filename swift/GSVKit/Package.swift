// swift-tools-version: 6.0
import Foundation
import PackageDescription

let packageDirectory = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
let openJTalkInfoPlistPath = packageDirectory
    .appendingPathComponent("Vendor/OpenJTalk.xcframework/Info.plist")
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
        swiftSettings: [
            .swiftLanguageMode(.v6),
        ]
    ),
    .target(
        name: "GSVAudio",
        dependencies: ["GSVRuntime"],
        swiftSettings: [
            .swiftLanguageMode(.v6),
        ]
    ),
    .target(
        name: "GSVKit",
        dependencies: ["GSVRuntime", "GSVAudio"],
        swiftSettings: [
            .swiftLanguageMode(.v6),
        ]
    ),
    .target(
        name: "GSVTestSupport",
        dependencies: ["GSVRuntime", "GSVAudio"],
        swiftSettings: [
            .swiftLanguageMode(.v6),
        ]
    ),
    .target(
        name: "GSVBackendCoreML",
        dependencies: ["GSVRuntime"],
        swiftSettings: [
            .swiftLanguageMode(.v6),
        ]
    ),
    .target(
        name: "GSVFamilyVITS",
        dependencies: ["GSVRuntime"],
        swiftSettings: [
            .swiftLanguageMode(.v6),
        ]
    ),
    .target(
        name: "GSVFrontendJA",
        dependencies: frontendJADependencies,
        swiftSettings: frontendJASwiftSettings,
        linkerSettings: frontendJALinkerSettings
    ),
    .testTarget(
        name: "GSVKitTests",
        dependencies: ["GSVRuntime", "GSVAudio", "GSVKit", "GSVTestSupport"],
        swiftSettings: [
            .swiftLanguageMode(.v6),
        ]
    ),
    .testTarget(
        name: "GSVBackendCoreMLTests",
        dependencies: ["GSVBackendCoreML", "GSVRuntime", "GSVTestSupport"],
        swiftSettings: [
            .swiftLanguageMode(.v6),
        ]
    ),
    .testTarget(
        name: "GSVFamilyVITSTests",
        dependencies: ["GSVFamilyVITS", "GSVBackendCoreML", "GSVRuntime", "GSVAudio", "GSVTestSupport"],
        swiftSettings: [
            .swiftLanguageMode(.v6),
        ]
    ),
    .testTarget(
        name: "GSVFrontendJATests",
        dependencies: ["GSVFrontendJA", "GSVRuntime"],
        swiftSettings: frontendJASwiftSettings
    ),
]

if hasOpenJTalk {
    packageTargets.append(
        .binaryTarget(
            name: "COpenJTalk",
            path: "Vendor/OpenJTalk.xcframework"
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

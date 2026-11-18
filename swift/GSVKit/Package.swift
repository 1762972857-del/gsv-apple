// swift-tools-version: 6.0
import PackageDescription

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
    ],
    targets: [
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
        .testTarget(
            name: "GSVKitTests",
            dependencies: ["GSVRuntime", "GSVAudio", "GSVKit", "GSVTestSupport"],
            swiftSettings: [
                .swiftLanguageMode(.v6),
            ]
        ),
    ]
)

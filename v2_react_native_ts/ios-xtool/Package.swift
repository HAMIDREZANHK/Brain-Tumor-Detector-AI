// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "BrainTumorDetectorV2",
    platforms: [.iOS(.v16)],
    products: [
        .library(name: "BrainTumorDetectorV2", targets: ["BrainTumorDetectorV2"])
    ],
    targets: [
        .target(
            name: "BrainTumorDetectorV2",
            path: "Sources",
            resources: [
                .copy("Resources")
            ]
        )
    ]
)

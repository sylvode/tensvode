// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "Tensvode",
    platforms: [
        .iOS(.v16),
        .macOS(.v13),
    ],
    products: [
        .library(
            name: "Tensvode",
            targets: ["Tensvode"]
        ),
    ],
    targets: [
        .binaryTarget(
            name: "TensvodeFFI",
            path: "Artifacts/TensvodeFFI.xcframework"
        ),
        .target(
            name: "Tensvode",
            dependencies: ["TensvodeFFI"],
            path: "Sources/Tensvode"
        ),
    ]
)

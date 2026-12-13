#!/usr/bin/env bash
set -euo pipefail

# Builds `mobile/ios/Artifacts/TensvodeFFI.xcframework` from `tensvode-engine-ios` + `tensvode_ffi.h`.
# Pass `--check` to validate workspace layout and header/modulemap presence without running Xcode builds.

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
HEADER_PATH="${ROOT_DIR}/engine/engine-ffi/include/tensvode_ffi.h"
MODULEMAP_PATH="${ROOT_DIR}/mobile/ios/Sources/CTensvode/module.modulemap"
CARGO_TOML="${ROOT_DIR}/engine/engine-ios/Cargo.toml"
OUT_DIR="${ROOT_DIR}/mobile/ios/Artifacts"
XCFRAMEWORK="${OUT_DIR}/TensvodeFFI.xcframework"

if [[ ! -f "${HEADER_PATH}" ]]; then
    echo "error: missing C ABI header at ${HEADER_PATH}" >&2
    exit 1
fi
if [[ ! -f "${MODULEMAP_PATH}" ]]; then
    echo "error: missing module.modulemap at ${MODULEMAP_PATH}" >&2
    exit 1
fi
if ! grep -q 'crate-type.*staticlib' "${CARGO_TOML}"; then
    echo "error: ${CARGO_TOML} must declare staticlib crate-type for iOS .a output" >&2
    exit 1
fi
if ! grep -q 'metal = \["tensvode-engine-ffi/metal"\]' "${CARGO_TOML}"; then
    echo "error: ${CARGO_TOML} must forward metal feature to tensvode-engine-ffi/metal" >&2
    exit 1
fi

if [[ "${1:-}" == "--check" ]]; then
    echo "OK: iOS XCFramework packaging prerequisites verified (${HEADER_PATH}, staticlib + metal enabled)"
    exit 0
fi

command -v cargo >/dev/null 2>&1 || { echo "error: cargo not found" >&2; exit 1; }
command -v xcodebuild >/dev/null 2>&1 || { echo "error: xcodebuild not found (macOS/Xcode required)" >&2; exit 1; }

HEADERS_STAGE="${OUT_DIR}/headers_stage"
rm -rf "${HEADERS_STAGE}" "${XCFRAMEWORK}"
mkdir -p "${HEADERS_STAGE}"
cp "${HEADER_PATH}" "${HEADERS_STAGE}/tensvode_ffi.h"
cp "${MODULEMAP_PATH}" "${HEADERS_STAGE}/module.modulemap"

cargo build --release --locked --target aarch64-apple-ios -p tensvode-engine-ios --features ios,metal
cargo build --release --locked --target aarch64-apple-ios-sim -p tensvode-engine-ios --features ios,metal

xcodebuild -create-xcframework \
    -library "${ROOT_DIR}/target/aarch64-apple-ios/release/libtensvode_engine_ios.a" \
    -headers "${HEADERS_STAGE}" \
    -library "${ROOT_DIR}/target/aarch64-apple-ios-sim/release/libtensvode_engine_ios.a" \
    -headers "${HEADERS_STAGE}" \
    -output "${XCFRAMEWORK}"

echo "Built ${XCFRAMEWORK}"

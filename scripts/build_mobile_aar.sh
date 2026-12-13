#!/usr/bin/env bash
set -euo pipefail

# Builds Android NDK shared libraries (`arm64-v8a`, `x86_64`) from `tensvode-engine-android`
# and stages JNI libraries into `mobile/android/src/main/jniLibs/` for Gradle `.aar` assembly.
# Pass `--check` to verify prerequisites without invoking Android NDK/Gradle.

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ANDROID_DIR="${ROOT_DIR}/mobile/android"
KT_SRC="${ANDROID_DIR}/src/main/kotlin/org/sylvode/tensvode/TensvodeSession.kt"
CARGO_TOML="${ROOT_DIR}/engine/engine-android/Cargo.toml"
JNI_LIBS="${ANDROID_DIR}/src/main/jniLibs"

if [[ ! -f "${KT_SRC}" ]]; then
    echo "error: missing Kotlin SDK wrapper at ${KT_SRC}" >&2
    exit 1
fi
if ! grep -q 'crate-type.*cdylib' "${CARGO_TOML}"; then
    echo "error: ${CARGO_TOML} must declare cdylib crate-type for Android .so output" >&2
    exit 1
fi

if [[ "${1:-}" == "--check" ]]; then
    echo "OK: Android AAR packaging prerequisites verified (${KT_SRC}, cdylib enabled)"
    exit 0
fi

command -v cargo >/dev/null 2>&1 || { echo "error: cargo not found" >&2; exit 1; }
command -v cargo-ndk >/dev/null 2>&1 || { echo "error: cargo-ndk not found (install via cargo install cargo-ndk)" >&2; exit 1; }

mkdir -p "${JNI_LIBS}"
(
    cd "${ROOT_DIR}"
    cargo ndk -t arm64-v8a -t x86_64 -o "${JNI_LIBS}" build --release --locked -p tensvode-engine-android --features android
)

if [[ -x "${ANDROID_DIR}/gradlew" ]]; then
    (cd "${ANDROID_DIR}" && ./gradlew assembleRelease)
fi

echo "Staged Android JNI libraries in ${JNI_LIBS}"

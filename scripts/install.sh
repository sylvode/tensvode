#!/usr/bin/env sh
# Tensvode one-line installer
# Website: https://sylvode.org
# Repository: https://github.com/sylvode/tensvode
#
# Usage:
#   curl -fsSL https://sylvode.org/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/sylvode/tensvode/main/scripts/install.sh | sh
#
# Optional environment variables:
#   TV_VERSION       Release tag to install (default: latest release)
#   TV_INSTALL_DIR   Destination directory for `tv` and `tv-train` (default: ~/.local/bin)
#   TV_FROM_SOURCE   Set to 1 to force building from source with cargo

set -eu

REPO="sylvode/tensvode"
INSTALL_DIR="${TV_INSTALL_DIR:-$HOME/.local/bin}"
REQUESTED_VERSION="${TV_VERSION:-latest}"
FROM_SOURCE="${TV_FROM_SOURCE:-0}"

log() {
    printf '[tensvode] %s\n' "$*"
}

err() {
    printf '[tensvode] error: %s\n' "$*" >&2
    exit 1
}

need_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        err "required command not found: $1"
    fi
}

detect_target() {
    os="$(uname -s)"
    arch="$(uname -m)"

    case "$os" in
        Darwin)
            case "$arch" in
                arm64|aarch64)
                    printf 'aarch64-apple-darwin'
                    ;;
                x86_64)
                    printf 'x86_64-apple-darwin'
                    ;;
                *)
                    err "unsupported macOS architecture: $arch"
                    ;;
            esac
            ;;
        Linux)
            case "$arch" in
                x86_64|amd64)
                    printf 'x86_64-unknown-linux-gnu'
                    ;;
                aarch64|arm64)
                    printf 'aarch64-unknown-linux-gnu'
                    ;;
                *)
                    err "unsupported Linux architecture: $arch"
                    ;;
            esac
            ;;
        *)
            err "unsupported operating system: $os (build from source with cargo)"
            ;;
    esac
}

resolve_version() {
    if [ "$REQUESTED_VERSION" != "latest" ]; then
        printf '%s' "$REQUESTED_VERSION"
        return 0
    fi

    api_url="https://api.github.com/repos/${REPO}/releases/latest"
    tag="$(curl -fsSL "$api_url" 2>/dev/null | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1 || true)"
    if [ -n "$tag" ]; then
        printf '%s' "$tag"
    else
        printf ''
    fi
}

verify_sha256() {
    archive="$1"
    checksum_file="$2"
    expected="$(awk '{print $1}' "$checksum_file")"
    if [ -z "$expected" ]; then
        err "empty SHA-256 checksum file"
    fi

    if command -v sha256sum >/dev/null 2>&1; then
        actual="$(sha256sum "$archive" | awk '{print $1}')"
    elif command -v shasum >/dev/null 2>&1; then
        actual="$(shasum -a 256 "$archive" | awk '{print $1}')"
    else
        log "warning: neither sha256sum nor shasum found; skipping checksum verification"
        return 0
    fi

    if [ "$expected" != "$actual" ]; then
        err "SHA-256 mismatch (expected $expected, got $actual)"
    fi
}

install_from_source() {
    need_cmd git
    need_cmd cargo

    target="$1"
    features="cpu"
    case "$target" in
        *-apple-darwin)
            features="cpu metal"
            ;;
    esac

    tmpdir="$(mktemp -d)"
    trap 'rm -rf "$tmpdir"' EXIT INT TERM

    log "cloning https://github.com/${REPO}.git ..."
    git clone --depth 1 "https://github.com/${REPO}.git" "${tmpdir}/tensvode"

    log "building tv (features: ${features}) and tv-train from source..."
    (
        cd "${tmpdir}/tensvode"
        cargo build --release --locked -p tensvode-cli-core --no-default-features --features "${features}"
        cargo build --release --locked -p tensvode-trainer-cli --no-default-features --features "cpu"
    )

    mkdir -p "$INSTALL_DIR"
    install -m 755 "${tmpdir}/tensvode/target/release/tv" "${INSTALL_DIR}/tv"
    install -m 755 "${tmpdir}/tensvode/target/release/tv-train" "${INSTALL_DIR}/tv-train"
}

install_prebuilt() {
    target="$1"
    version="$2"

    archive_name="tensvode-${version}-${target}.tar.gz"
    base_url="https://github.com/${REPO}/releases/download/${version}"

    tmpdir="$(mktemp -d)"
    trap 'rm -rf "$tmpdir"' EXIT INT TERM

    log "downloading ${archive_name}..."
    if ! curl -fsSL "${base_url}/${archive_name}" -o "${tmpdir}/${archive_name}"; then
        return 1
    fi

    if curl -fsSL "${base_url}/${archive_name}.sha256" -o "${tmpdir}/${archive_name}.sha256" 2>/dev/null; then
        verify_sha256 "${tmpdir}/${archive_name}" "${tmpdir}/${archive_name}.sha256"
        log "checksum verified"
    fi

    tar -xzf "${tmpdir}/${archive_name}" -C "${tmpdir}"
    stage="${tmpdir}/tensvode-${version}-${target}"
    mkdir -p "$INSTALL_DIR"
    install -m 755 "${stage}/tv" "${INSTALL_DIR}/tv"
    install -m 755 "${stage}/tv-train" "${INSTALL_DIR}/tv-train"
    return 0
}

main() {
    need_cmd curl
    need_cmd tar

    target="$(detect_target)"
    log "detected target: ${target}"

    if [ "$FROM_SOURCE" = "1" ]; then
        install_from_source "$target"
    else
        version="$(resolve_version)"
        if [ -n "$version" ] && install_prebuilt "$target" "$version"; then
            log "installed prebuilt Tensvode ${version} into ${INSTALL_DIR}"
        else
            log "prebuilt archive unavailable for ${target}; falling back to source build..."
            install_from_source "$target"
        fi
    fi

    log "installation complete: ${INSTALL_DIR}/tv and ${INSTALL_DIR}/tv-train"
    case ":${PATH}:" in
        *":${INSTALL_DIR}:"*) ;;
        *)
            log "add ${INSTALL_DIR} to your PATH:"
            printf '  export PATH="%s:$PATH"\n' "$INSTALL_DIR"
            ;;
    esac
    log "verify your hardware backends with: tv inspect"
}

main "$@"

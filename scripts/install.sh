#!/usr/bin/env sh
# Tensvode release installer (fail-closed)
# Website: https://sylvode.org
# Repository: https://github.com/sylvode/tensvode
#
# Recommended usage (download, inspect, then run):
#   curl -fsSL https://raw.githubusercontent.com/sylvode/tensvode/v0.6.5/scripts/install.sh -o install.sh
#   TV_VERSION=v0.6.5 sh install.sh
#
# Optional environment variables:
#   TV_VERSION                Pinned release tag to install (e.g. v0.6.5; default: latest release)
#   TV_INSTALL_DIR            Destination directory for `tv` and `tv-train` (default: ~/.local/bin)
#   TV_FROM_SOURCE            Set to 1 to build from source with cargo (clones TV_VERSION tag if pinned)
#   TV_ALLOW_SOURCE_FALLBACK  Set to 1 to allow falling back to a source build when TV_VERSION is
#                             not pinned and no prebuilt archive is available for this target

set -eu

REPO="sylvode/tensvode"
INSTALL_DIR="${TV_INSTALL_DIR:-$HOME/.local/bin}"
REQUESTED_VERSION="${TV_VERSION:-latest}"
FROM_SOURCE="${TV_FROM_SOURCE:-0}"
ALLOW_SOURCE_FALLBACK="${TV_ALLOW_SOURCE_FALLBACK:-0}"

TMPDIR_WORK=""
STAGED_TV=""
STAGED_TRAIN=""

cleanup() {
    if [ -n "$STAGED_TV" ] && [ -e "$STAGED_TV" ]; then
        rm -f "$STAGED_TV" || true
    fi
    if [ -n "$STAGED_TRAIN" ] && [ -e "$STAGED_TRAIN" ]; then
        rm -f "$STAGED_TRAIN" || true
    fi
    if [ -n "$TMPDIR_WORK" ] && [ -d "$TMPDIR_WORK" ]; then
        rm -rf "$TMPDIR_WORK" || true
    fi
}
trap cleanup EXIT INT TERM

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

is_pinned_version() {
    [ -n "$REQUESTED_VERSION" ] && [ "$REQUESTED_VERSION" != "latest" ]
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
    if is_pinned_version; then
        printf '%s' "$REQUESTED_VERSION"
        return 0
    fi

    api_url="${TV_RELEASE_API_URL:-https://api.github.com/repos/${REPO}/releases/latest}"
    if ! api_resp="$(curl -fsSL "$api_url" 2>/dev/null)"; then
        printf ''
        return 1
    fi
    tag="$(printf '%s\n' "$api_resp" | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
    if [ -n "$tag" ]; then
        printf '%s' "$tag"
        return 0
    fi
    printf ''
    return 1
}

compute_sha256() {
    archive="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$archive" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$archive" | awk '{print $1}'
    elif command -v openssl >/dev/null 2>&1; then
        openssl dgst -sha256 "$archive" | awk '{print $NF}'
    else
        err "cannot verify SHA-256: none of sha256sum, shasum, or openssl is available; refusing to unpack"
    fi
}

lookup_manifest_sha256() {
    sums_file="$1"
    archive_name="$2"
    awk -v target="$archive_name" '
        {
            sub(/\r$/, "")
            if ($0 ~ /^[[:space:]]*$/ || $0 ~ /^[[:space:]]*#/) next
            digest = $1
            if (length(digest) == 64 && digest ~ /^[0-9A-Fa-f]+$/) {
                rest = $0
                sub(/^[[:space:]]*[^[:space:]]+[[:space:]]+/, "", rest)
                sub(/^\*/, "", rest)
                sub(/^\.\//, "", rest)
                if (rest == target) {
                    count++
                    matched = digest
                }
            }
        }
        END {
            if (count == 1) {
                print matched
            } else if (count > 1) {
                print "DUPLICATE"
            }
        }
    ' "$sums_file"
}

verify_sha256_manifest() {
    archive="$1"
    archive_name="$2"
    sums_file="$3"

    if [ ! -s "$sums_file" ]; then
        err "SHA256SUMS.txt is missing or empty; refusing to unpack ${archive_name}"
    fi

    expected="$(lookup_manifest_sha256 "$sums_file" "$archive_name")"
    if [ -z "$expected" ]; then
        err "no SHA-256 entry found for ${archive_name} in SHA256SUMS.txt; refusing to unpack"
    fi
    if [ "$expected" = "DUPLICATE" ]; then
        err "multiple SHA-256 entries found for ${archive_name} in SHA256SUMS.txt; refusing to unpack"
    fi

    expected="$(printf '%s' "$expected" | tr 'A-F' 'a-f')"
    actual="$(compute_sha256 "$archive" | tr 'A-F' 'a-f')"

    case "$actual" in
        [0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f])
            ;;
        *)
            err "failed to compute valid SHA-256 digest for ${archive_name}; refusing to unpack"
            ;;
    esac

    if [ "$expected" != "$actual" ]; then
        err "SHA-256 mismatch for ${archive_name} (expected ${expected}, got ${actual}); refusing to unpack"
    fi
}

install_binary_pair_atomically() {
    src_tv="$1"
    src_train="$2"

    if [ ! -f "$src_tv" ] || [ ! -s "$src_tv" ]; then
        err "staged binary missing or empty: tv"
    fi
    if [ ! -f "$src_train" ] || [ ! -s "$src_train" ]; then
        err "staged binary missing or empty: tv-train"
    fi

    if ! mkdir -p "$INSTALL_DIR" 2>/dev/null; then
        err "failed to create install directory: ${INSTALL_DIR}"
    fi
    if [ ! -d "$INSTALL_DIR" ] || [ ! -w "$INSTALL_DIR" ]; then
        err "install directory is not writable: ${INSTALL_DIR}"
    fi

    STAGED_TV="${INSTALL_DIR}/.tv.tmp.$$"
    STAGED_TRAIN="${INSTALL_DIR}/.tv-train.tmp.$$"

    if ! cp "$src_tv" "$STAGED_TV" 2>/dev/null || ! chmod 755 "$STAGED_TV" 2>/dev/null; then
        err "failed to stage tv into ${INSTALL_DIR}; existing binaries left intact"
    fi
    if ! cp "$src_train" "$STAGED_TRAIN" 2>/dev/null || ! chmod 755 "$STAGED_TRAIN" 2>/dev/null; then
        err "failed to stage tv-train into ${INSTALL_DIR}; existing binaries left intact"
    fi

    backup_tv=""
    if [ -e "${INSTALL_DIR}/tv" ]; then
        backup_tv="${TMPDIR_WORK}/tv.prev"
        if ! cp -p "${INSTALL_DIR}/tv" "$backup_tv" 2>/dev/null; then
            err "failed to back up existing ${INSTALL_DIR}/tv before swap"
        fi
    fi

    if ! mv -f "$STAGED_TV" "${INSTALL_DIR}/tv" 2>/dev/null; then
        err "failed to atomically replace ${INSTALL_DIR}/tv"
    fi
    STAGED_TV=""

    if ! mv -f "$STAGED_TRAIN" "${INSTALL_DIR}/tv-train" 2>/dev/null; then
        if [ -n "$backup_tv" ] && [ -e "$backup_tv" ]; then
            mv -f "$backup_tv" "${INSTALL_DIR}/tv" 2>/dev/null || true
        else
            rm -f "${INSTALL_DIR}/tv" 2>/dev/null || true
        fi
        err "failed to atomically replace ${INSTALL_DIR}/tv-train; rolled back ${INSTALL_DIR}/tv"
    fi
    STAGED_TRAIN=""
}

install_from_source() {
    need_cmd git
    need_cmd cargo

    target="$1"
    features="cpu"
    train_features="cpu"
    case "$target" in
        *-apple-darwin)
            features="cpu metal"
            train_features="cpu metal"
            ;;
        *-unknown-linux-gnu)
            features="cpu cuda"
            train_features="cpu cuda"
            ;;
    esac

    TMPDIR_WORK="$(mktemp -d)"

    if is_pinned_version; then
        log "cloning https://github.com/${REPO}.git at tag ${REQUESTED_VERSION}..."
        if ! git clone --depth 1 --branch "$REQUESTED_VERSION" "https://github.com/${REPO}.git" "${TMPDIR_WORK}/tensvode"; then
            err "failed to clone pinned tag ${REQUESTED_VERSION} from https://github.com/${REPO}.git"
        fi
    else
        log "cloning https://github.com/${REPO}.git ..."
        if ! git clone --depth 1 "https://github.com/${REPO}.git" "${TMPDIR_WORK}/tensvode"; then
            err "failed to clone https://github.com/${REPO}.git"
        fi
    fi

    log "building tv (features: ${features}) and tv-train (features: ${train_features}) from source..."
    if ! (
        cd "${TMPDIR_WORK}/tensvode"
        cargo build --release --locked -p tensvode-cli-core --no-default-features --features "${features}"
        cargo build --release --locked -p tensvode-trainer-cli --no-default-features --features "${train_features}"
    ); then
        err "cargo source build failed; existing binaries left intact"
    fi

    install_binary_pair_atomically \
        "${TMPDIR_WORK}/tensvode/target/release/tv" \
        "${TMPDIR_WORK}/tensvode/target/release/tv-train"
    log "built and installed Tensvode from source into ${INSTALL_DIR}"
}

install_prebuilt() {
    target="$1"
    version="$2"

    archive_name="tensvode-${version}-${target}.tar.gz"
    base_url="${TV_RELEASE_BASE_URL:-https://github.com/${REPO}/releases/download/${version}}"

    TMPDIR_WORK="$(mktemp -d)"

    log "downloading ${archive_name}..."
    if ! curl -fsSL "${base_url}/${archive_name}" -o "${TMPDIR_WORK}/${archive_name}"; then
        rm -rf "$TMPDIR_WORK"
        TMPDIR_WORK=""
        return 1
    fi

    log "downloading SHA256SUMS.txt..."
    if ! curl -fsSL "${base_url}/SHA256SUMS.txt" -o "${TMPDIR_WORK}/SHA256SUMS.txt"; then
        err "failed to download SHA256SUMS.txt for ${version}; refusing to unpack unverified archive"
    fi

    verify_sha256_manifest "${TMPDIR_WORK}/${archive_name}" "${archive_name}" "${TMPDIR_WORK}/SHA256SUMS.txt"
    log "checksum verified (${archive_name})"

    if ! tar -xzf "${TMPDIR_WORK}/${archive_name}" -C "${TMPDIR_WORK}"; then
        err "failed to extract ${archive_name}; archive may be corrupted"
    fi

    stage="${TMPDIR_WORK}/tensvode-${version}-${target}"
    if [ ! -d "$stage" ]; then
        err "unexpected archive layout: missing directory tensvode-${version}-${target}"
    fi
    if [ ! -f "${stage}/tv" ] || [ ! -s "${stage}/tv" ]; then
        err "release archive ${archive_name} is missing binary: tv"
    fi
    if [ ! -f "${stage}/tv-train" ] || [ ! -s "${stage}/tv-train" ]; then
        err "release archive ${archive_name} is missing binary: tv-train"
    fi

    install_binary_pair_atomically "${stage}/tv" "${stage}/tv-train"
    log "installed official prebuilt package Tensvode ${version} (${target}) into ${INSTALL_DIR}"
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
        version="$(resolve_version || true)"
        if [ -z "$version" ]; then
            if is_pinned_version; then
                err "failed to resolve pinned TV_VERSION=${REQUESTED_VERSION}"
            fi
            if [ "$ALLOW_SOURCE_FALLBACK" = "1" ]; then
                log "unable to resolve latest release tag; TV_ALLOW_SOURCE_FALLBACK=1 set, building from source..."
                install_from_source "$target"
            else
                err "failed to resolve latest release tag (set TV_VERSION=vX.Y.Z, or opt in to a source build with TV_ALLOW_SOURCE_FALLBACK=1)"
            fi
        elif install_prebuilt "$target" "$version"; then
            :
        else
            if is_pinned_version; then
                err "prebuilt archive for pinned TV_VERSION=${version} (${target}) is unavailable; refusing silent fallback to default branch (use TV_FROM_SOURCE=1 to build tag ${version} from source)"
            fi
            if [ "$ALLOW_SOURCE_FALLBACK" = "1" ]; then
                log "prebuilt archive unavailable for ${version} (${target}); TV_ALLOW_SOURCE_FALLBACK=1 set, building from source..."
                install_from_source "$target"
            else
                err "prebuilt archive unavailable for ${version} (${target}); refusing silent source fallback (pass TV_ALLOW_SOURCE_FALLBACK=1 or TV_FROM_SOURCE=1 to build from source)"
            fi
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

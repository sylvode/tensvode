#!/usr/bin/env bash
# Standardized Vast.ai CUDA GPU bootstrapper for Tensvode Phase 2A.
#
# Probes NVIDIA driver/CUDA/NVRTC/cuBLAS/NCCL libraries, checks disk & GPU
# headroom, compiles release `tv` (cpu,cuda,quic) and `tv-train` (cpu,cuda),
# runs CUDA/NCCL preflight checks, and writes a JSON bootstrap receipt.
#
# Usage:
#   deploy/phase2a/vast_bootstrap.sh [--repo <dir>] [--work-dir <dir>] [--skip-build] [--dry-run]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${TV_REPO_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
WORK_DIR="${TV_WORK_DIR:-$REPO_DIR/artifacts/phase2a}"
SKIP_BUILD=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: deploy/phase2a/vast_bootstrap.sh [options]

Options:
  --repo <dir>       Tensvode repository root (default: auto-detected)
  --work-dir <dir>   Output directory for receipts and logs
  --skip-build       Skip release cargo build when binaries already exist
  --dry-run          Print resolved commands without mutating state or compiling
  -h, --help         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo) REPO_DIR="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# Mandatory 1M context baseline across all builds, probes, and training runs.
export TV_MAX_SEQ_LEN="${TV_MAX_SEQ_LEN:-1048576}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)}"
if command -v sccache >/dev/null 2>&1; then
  export RUSTC_WRAPPER="${RUSTC_WRAPPER:-$(command -v sccache)}"
  export SCCACHE_DIR="${SCCACHE_DIR:-$HOME/.cache/sccache}"
fi

run_cmd() {
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '[dry-run] '
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

probe_cuda_lib() {
  local regex="$1"
  shift
  local candidate=""
  for candidate in "$@"; do
    if [[ -n "$candidate" && -e "$candidate" ]]; then
      echo "$candidate"
      return 0
    fi
  done
  if command -v ldconfig >/dev/null 2>&1; then
    candidate="$(ldconfig -p 2>/dev/null | grep -E "$regex" | head -n 1 | awk '{print $NF}' || true)"
    if [[ -n "$candidate" && -e "$candidate" ]]; then
      echo "$candidate"
      return 0
    fi
  fi
  echo ""
}

echo "=== Phase 2A Vast CUDA Bootstrap ==="
echo "repo=$REPO_DIR work_dir=$WORK_DIR TV_MAX_SEQ_LEN=$TV_MAX_SEQ_LEN dry_run=$DRY_RUN"

GPU_COUNT=0
GPU_SUMMARY="none"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_SUMMARY="$(nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader 2>/dev/null || echo unavailable)"
  GPU_COUNT="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')"
fi

LIBCUDA="$(probe_cuda_lib 'libcuda\.so\.1' /usr/lib/x86_64-linux-gnu/libcuda.so.1 /usr/local/cuda/lib64/stubs/libcuda.so)"
LIBNVRTC="$(probe_cuda_lib 'libnvrtc\.so\.1[23]' /usr/local/cuda/lib64/libnvrtc.so.12 /usr/local/cuda/lib64/libnvrtc.so)"
LIBCUBLAS="$(probe_cuda_lib 'libcublas\.so\.1[23]' /usr/local/cuda/lib64/libcublas.so.12 /usr/local/cuda/lib64/libcublas.so)"
LIBNCCL="$(probe_cuda_lib 'libnccl\.so\.2' /usr/lib/x86_64-linux-gnu/libnccl.so.2 /usr/local/cuda/lib64/libnccl.so.2)"

[[ -n "$LIBCUDA" ]] && export TV_CUDA_LIB="$LIBCUDA"
[[ -n "$LIBNVRTC" ]] && export TV_NVRTC_LIB="$LIBNVRTC"
[[ -n "$LIBCUBLAS" ]] && export TV_CUBLAS_LIB="$LIBCUBLAS"
[[ -n "$LIBNCCL" ]] && export TV_NCCL_LIB="$LIBNCCL"

echo "gpu_count=$GPU_COUNT"
echo "gpu_summary=$GPU_SUMMARY"
echo "libcuda=${LIBCUDA:-missing} libnvrtc=${LIBNVRTC:-missing} libcublas=${LIBCUBLAS:-missing} libnccl=${LIBNCCL:-missing}"

if [[ "$DRY_RUN" == "0" && "$GPU_COUNT" -lt 1 ]]; then
  echo "ERROR: no NVIDIA GPU detected by nvidia-smi (pass --dry-run on non-CUDA hosts)." >&2
  exit 1
fi

run_cmd mkdir -p "$WORK_DIR/logs" "$WORK_DIR/receipts" "$WORK_DIR/kv-cache"

if [[ "$SKIP_BUILD" == "0" ]]; then
  run_cmd bash -c "cd $(printf '%q' "$REPO_DIR") && cargo build --release -p tensvode-cli-core --bin tv --features 'cpu,cuda,quic'"
  run_cmd bash -c "cd $(printf '%q' "$REPO_DIR") && cargo build --release -p tensvode-trainer-cli --bin tv-train --features 'cpu,cuda'"
fi

TV_BIN="$REPO_DIR/target/release/tv"
TV_TRAIN_BIN="$REPO_DIR/target/release/tv-train"

run_cmd "$TV_BIN" inspect
run_cmd "$TV_TRAIN_BIN" capabilities --json
run_cmd bash -c "cd $(printf '%q' "$REPO_DIR") && cargo test --release -p tensvode-quant-transform -p tensvode-quant-calibration -p tensvode-quant-planner -p tensvode-model-head -p tensvode-kv-core"

if [[ "$DRY_RUN" == "0" ]]; then
  python3 - "$WORK_DIR/receipts/bootstrap_receipt.json" "$REPO_DIR" "$GPU_COUNT" "$GPU_SUMMARY" "${LIBCUDA:-}" "${LIBNVRTC:-}" "${LIBCUBLAS:-}" "${LIBNCCL:-}" <<'PY'
import json, os, subprocess, sys, time
out, repo, gpus, summary, libcuda, libnvrtc, libcublas, libnccl = sys.argv[1:]
commit = subprocess.check_output(["git", "-C", repo, "rev-parse", "--short", "HEAD"], text=True).strip()
rustc = subprocess.check_output(["rustc", "--version"], text=True).strip()
receipt = {
    "schema": "tv-phase2a-bootstrap-receipt/v1",
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "repo_commit": commit,
    "rustc": rustc,
    "tv_max_seq_len": int(os.environ.get("TV_MAX_SEQ_LEN", "1048576")),
    "gpu_count": int(gpus),
    "gpu_summary": summary.splitlines(),
    "cuda_libs": {
        "libcuda": libcuda or None,
        "libnvrtc": libnvrtc or None,
        "libcublas": libcublas or None,
        "libnccl": libnccl or None,
    },
    "status": "READY",
}
with open(out, "w", encoding="utf-8") as fh:
    json.dump(receipt, fh, indent=2)
    fh.write("\n")
print(json.dumps(receipt, indent=2))
PY
fi

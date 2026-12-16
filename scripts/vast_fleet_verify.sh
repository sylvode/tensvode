#!/usr/bin/env bash
# Reproducible multi-SKU NVIDIA Vast.ai verification script for Tensvode.
# Supports 1x/2x/4x/8x NVIDIA GPU hosts (B200, B300, H200, H100, L40S, L4,
# A40, RTX 5090/5080/5070 Ti, RTX 3090/3060, DGX Spark GB10, etc.).
#
# Runs:
#   (a) GPU / driver / CUDA / NVRTC / cuBLAS / NCCL probe
#   (b) Release build of tv and tv-train (--features "cpu cuda")
#   (c) tv inspect + tv-train capabilities --json
#   (d) Release CUDA & NCCL crate tests
#   (e) Optional --run-compose-gate (run_compose_batches.py V04 + V05 when GPUs >= 2)
#   (f) Optional --hf-model / --gguf-model benchmarks at mandatory TV_MAX_SEQ_LEN=1048576
#       (including TP=1/2/4/8 and multi-GPU CUDA NCCL DDP when GPUs >= 2)
#   (g) Writes a compact JSON summary receipt to --out-json
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${TV_REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
HF_MODEL=""
GGUF_MODEL=""
RUN_COMPOSE_GATE=0
SKIP_BUILD=0
OUT_JSON=""
MAX_TOKENS=64
DDP_STEPS=2
PROMPT="Explain TCP congestion control in two concise sentences."

usage() {
  cat <<'EOF'
Usage: scripts/vast_fleet_verify.sh [options]

Options:
  --repo <dir>          Repository root (default: parent of scripts/)
  --hf-model <dir>      Optional HuggingFace model directory for CUDA inference/TP/DDP
  --gguf-model <file>   Optional GGUF model file for CUDA inference/TP
  --run-compose-gate    Run scripts/run_compose_batches.py V04 (and V05 if GPUs >= 2)
  --out-json <path>     Write compact JSON summary receipt (default: artifacts/vast_fleet_verify_receipt.json)
  --max-tokens <n>      Decode tokens per benchmark run (default: 64)
  --ddp-steps <n>       Optimizer steps for multi-GPU CUDA NCCL DDP check (default: 2)
  --prompt <text>       Prompt text for inference benchmarks
  --skip-build          Skip cargo build --release if binaries already exist
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo) REPO_DIR="$2"; shift 2 ;;
    --hf-model) HF_MODEL="$2"; shift 2 ;;
    --gguf-model) GGUF_MODEL="$2"; shift 2 ;;
    --run-compose-gate) RUN_COMPOSE_GATE=1; shift ;;
    --out-json) OUT_JSON="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --ddp-steps) DDP_STEPS="$2"; shift 2 ;;
    --prompt) PROMPT="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# Mandatory 1M context baseline across all benchmarks and checks.
export TV_MAX_SEQ_LEN=1048576

cd "$REPO_DIR"
if [[ -z "$OUT_JSON" ]]; then
  OUT_JSON="$REPO_DIR/artifacts/vast_fleet_verify_receipt.json"
fi

TMP_WORK="$(mktemp -d)"
BENCH_LOG_NDJSON="$TMP_WORK/bench_records.ndjson"
: > "$BENCH_LOG_NDJSON"
GPU_CSV_FILE="$TMP_WORK/gpus.csv"
: > "$GPU_CSV_FILE"
CAP_JSON_FILE="$TMP_WORK/capabilities.json"
: > "$CAP_JSON_FILE"
INSPECT_OUT_FILE="$TMP_WORK/tv_inspect.txt"
: > "$INSPECT_OUT_FILE"

STEP_BUILD="NOT_RUN"
STEP_INSPECT="NOT_RUN"
STEP_CAPABILITIES="NOT_RUN"
STEP_CARGO_TEST="NOT_RUN"
STEP_V04="NOT_RUN"
STEP_V05="NOT_RUN"
STEP_DDP="NOT_RUN"
DDP_DETAIL=""
OVERALL_STATUS="FAIL"

PROBED_LIBCUDA=""
PROBED_LIBNVRTC=""
PROBED_LIBCUBLAS=""
PROBED_LIBNCCL=""
NVCC_VERSION="not_found"
NUM_GPUS=0
PRIMARY_GPU=""
PRIMARY_SM=""
PRIMARY_SM_CODE=0
DRIVER_VERSION=""
TOTAL_VRAM_MIB=0

probe_shared_lib() {
  local soname_regex="$1"
  shift
  local p=""
  for cand in "$@"; do
    if [[ -n "$cand" && -e "$cand" ]]; then
      echo "$cand"
      return 0
    fi
  done
  if command -v ldconfig >/dev/null 2>&1; then
    p="$(ldconfig -p 2>/dev/null | grep -E "$soname_regex" | head -n 1 | awk '{print $NF}' || true)"
    if [[ -n "$p" && -e "$p" ]]; then
      echo "$p"
      return 0
    fi
  fi
  echo ""
}

probe_python_nvidia_lib() {
  local pkg="$1"
  shift
  local root=""
  local py=""
  local site=""
  local name=""
  local env_dir=""
  local roots=("/usr/local/lib" "/opt/conda/lib" "/usr/lib" "/opt/venv/lib")
  if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    roots=("${VIRTUAL_ENV}/lib" "${roots[@]}")
  fi
  if [[ -n "${CONDA_PREFIX:-}" ]]; then
    roots=("${CONDA_PREFIX}/lib" "${roots[@]}")
  fi
  for parent in /venv /opt/conda/envs; do
    if [[ -d "$parent" ]]; then
      for env_dir in "$parent"/*; do
        if [[ -d "$env_dir/lib" ]]; then
          roots+=("$env_dir/lib")
        fi
      done
    fi
  done
  for root in "${roots[@]}"; do
    [[ -d "$root" ]] || continue
    for name in "$@"; do
      if [[ -e "$root/$name" ]]; then
        echo "$root/$name"
        return 0
      fi
    done
    for py in "$root"/python3.*; do
      [[ -d "$py" ]] || continue
      for site in dist-packages site-packages; do
        for name in "$@"; do
          if [[ -e "$py/$site/nvidia/$pkg/lib/$name" ]]; then
            echo "$py/$site/nvidia/$pkg/lib/$name"
            return 0
          fi
        done
      done
    done
  done
  echo ""
}

write_summary_receipt() {
  mkdir -p "$(dirname "$OUT_JSON")"
  python3 - "$OUT_JSON" "$REPO_DIR" "$GPU_CSV_FILE" "$BENCH_LOG_NDJSON" "$CAP_JSON_FILE" <<PYEOF
import datetime
import json
import os
import socket
import subprocess
import sys

out_json, repo_dir, gpu_csv, bench_ndjson, cap_json_file = sys.argv[1:6]

def git_val(args):
    try:
        return subprocess.check_output(["git", *args], cwd=repo_dir, text=True).strip()
    except Exception:
        return "unknown"

gpus = []
if os.path.isfile(gpu_csv):
    with open(gpu_csv, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                mem_raw = parts[3].split()[0]
                try:
                    mem_mib = int(float(mem_raw))
                except ValueError:
                    mem_mib = 0
                gpus.append({
                    "index": int(parts[0]) if parts[0].isdigit() else len(gpus),
                    "name": parts[1],
                    "compute_cap": parts[2],
                    "memory_mib": mem_mib,
                    "driver_version": parts[4],
                })

benches = []
if os.path.isfile(bench_ndjson):
    with open(bench_ndjson, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                benches.append(json.loads(line))

cap_schema = None
if os.path.isfile(cap_json_file) and os.path.getsize(cap_json_file) > 0:
    try:
        cap_obj = json.loads(open(cap_json_file, "r", encoding="utf-8").read())
        cap_schema = cap_obj.get("schema_version")
    except Exception:
        cap_schema = "parse_error"

receipt = {
    "schema": "tv-vast-fleet-verify/v1",
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "hostname": socket.gethostname(),
    "git_commit": git_val(["rev-parse", "HEAD"]),
    "git_branch": git_val(["rev-parse", "--abbrev-ref", "HEAD"]),
    "context_baseline_tokens": int(os.environ.get("TV_MAX_SEQ_LEN", "1048576")),
    "hardware": {
        "num_gpus": int(os.environ.get("_VF_NUM_GPUS", "0")),
        "primary_gpu": os.environ.get("_VF_PRIMARY_GPU", ""),
        "primary_sm": os.environ.get("_VF_PRIMARY_SM", ""),
        "primary_sm_code": int(os.environ.get("_VF_PRIMARY_SM_CODE", "0")),
        "driver_version": os.environ.get("_VF_DRIVER_VERSION", ""),
        "total_vram_mib": int(os.environ.get("_VF_TOTAL_VRAM_MIB", "0")),
        "gpus": gpus,
    },
    "libraries": {
        "libcuda": os.environ.get("_VF_LIBCUDA", ""),
        "libnvrtc": os.environ.get("_VF_LIBNVRTC", ""),
        "libcublas": os.environ.get("_VF_LIBCUBLAS", ""),
        "libnccl": os.environ.get("_VF_LIBNCCL", ""),
        "nvcc_version": os.environ.get("_VF_NVCC_VERSION", ""),
    },
    "steps": {
        "build": os.environ.get("_VF_STEP_BUILD", "NOT_RUN"),
        "inspect": os.environ.get("_VF_STEP_INSPECT", "NOT_RUN"),
        "capabilities": os.environ.get("_VF_STEP_CAPABILITIES", "NOT_RUN"),
        "capabilities_schema": cap_schema,
        "cargo_test": os.environ.get("_VF_STEP_CARGO_TEST", "NOT_RUN"),
        "compose_v04": os.environ.get("_VF_STEP_V04", "NOT_RUN"),
        "compose_v05": os.environ.get("_VF_STEP_V05", "NOT_RUN"),
        "ddp_check": os.environ.get("_VF_STEP_DDP", "NOT_RUN"),
        "ddp_detail": os.environ.get("_VF_DDP_DETAIL", ""),
    },
    "benchmarks": benches,
    "overall_status": os.environ.get("_VF_OVERALL_STATUS", "FAIL"),
}

with open(out_json, "w", encoding="utf-8") as fh:
    json.dump(receipt, fh, indent=2, sort_keys=True)
    fh.write("\n")
print(f"Wrote verification receipt: {out_json}")
PYEOF
}

cleanup_and_flush() {
  export _VF_NUM_GPUS="$NUM_GPUS"
  export _VF_PRIMARY_GPU="$PRIMARY_GPU"
  export _VF_PRIMARY_SM="$PRIMARY_SM"
  export _VF_PRIMARY_SM_CODE="$PRIMARY_SM_CODE"
  export _VF_DRIVER_VERSION="$DRIVER_VERSION"
  export _VF_TOTAL_VRAM_MIB="$TOTAL_VRAM_MIB"
  export _VF_LIBCUDA="$PROBED_LIBCUDA"
  export _VF_LIBNVRTC="$PROBED_LIBNVRTC"
  export _VF_LIBCUBLAS="$PROBED_LIBCUBLAS"
  export _VF_LIBNCCL="$PROBED_LIBNCCL"
  export _VF_NVCC_VERSION="$NVCC_VERSION"
  export _VF_STEP_BUILD="$STEP_BUILD"
  export _VF_STEP_INSPECT="$STEP_INSPECT"
  export _VF_STEP_CAPABILITIES="$STEP_CAPABILITIES"
  export _VF_STEP_CARGO_TEST="$STEP_CARGO_TEST"
  export _VF_STEP_V04="$STEP_V04"
  export _VF_STEP_V05="$STEP_V05"
  export _VF_STEP_DDP="$STEP_DDP"
  export _VF_DDP_DETAIL="$DDP_DETAIL"
  export _VF_OVERALL_STATUS="$OVERALL_STATUS"
  write_summary_receipt || true
  rm -rf "$TMP_WORK"
}
trap cleanup_and_flush EXIT

record_bench_json() {
  local kind="$1"
  local model_path="$2"
  local quant="$3"
  local tp="$4"
  local status="$5"
  local elapsed_ms="$6"
  local out_file="$7"
  python3 - "$BENCH_LOG_NDJSON" "$kind" "$model_path" "$quant" "$tp" "$status" "$elapsed_ms" "$out_file" <<'PYEOF'
import json
import re
import sys

ndjson_path, kind, model_path, quant, tp, status, elapsed_ms, out_file = sys.argv[1:9]
text = ""
try:
    with open(out_file, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read()
except OSError:
    pass

tok_s = None
m = re.search(r"decode_tok_s=([0-9]+(?:\.[0-9]+)?)", text)
if not m:
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*tok/s", text)
if m:
    tok_s = float(m.group(1))

rec = {
    "kind": kind,
    "model": model_path,
    "quant": quant,
    "tp": int(tp),
    "context_baseline_tokens": 1048576,
    "status": status,
    "elapsed_ms": int(elapsed_ms),
    "tokens_per_sec": tok_s,
}
with open(ndjson_path, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(rec, sort_keys=True) + "\n")
PYEOF
}

run_infer_bench() {
  local kind="$1"
  local model_path="$2"
  local quant="$3"
  local tp="$4"
  local allow_tp_div_skip="$5"
  local out_file="$TMP_WORK/bench_${kind}_${quant}_tp${tp}.log"
  local t0 t1 elapsed_ms rc=0

  echo "--- Benchmark: kind=$kind quant=$quant tp=$tp ctx=$TV_MAX_SEQ_LEN ---"
  t0="$(python3 -c 'import time; print(int(time.monotonic()*1000))')"
  set +e
  if [[ "$quant" == "default" ]]; then
    env -u TV_CUDA_QUANT TV_MAX_SEQ_LEN=1048576 TV_CUDA_TP="$tp" \
      ./target/release/tv infer \
        --model "$model_path" \
        --prompt "$PROMPT" \
        --max-tokens "$MAX_TOKENS" \
        --temperature 0.0 >"$out_file" 2>&1
  else
    TV_MAX_SEQ_LEN=1048576 TV_CUDA_QUANT="$quant" TV_CUDA_TP="$tp" \
      ./target/release/tv infer \
        --model "$model_path" \
        --prompt "$PROMPT" \
        --max-tokens "$MAX_TOKENS" \
        --temperature 0.0 >"$out_file" 2>&1
  fi
  rc=$?
  set -e
  t1="$(python3 -c 'import time; print(int(time.monotonic()*1000))')"
  elapsed_ms=$((t1 - t0))
  cat "$out_file"

  if [[ "$rc" -eq 0 ]]; then
    record_bench_json "$kind" "$model_path" "$quant" "$tp" "PASS" "$elapsed_ms" "$out_file"
    return 0
  fi
  if [[ "$allow_tp_div_skip" -eq 1 ]] && grep -Eqi "divisible by tp|exceeds available NVIDIA GPU" "$out_file"; then
    echo "WARN: Skipping TP=$tp for $model_path due to model head/FFN divisibility"
    record_bench_json "$kind" "$model_path" "$quant" "$tp" "SKIP_HEAD_DIVISIBILITY" "$elapsed_ms" "$out_file"
    return 0
  fi
  record_bench_json "$kind" "$model_path" "$quant" "$tp" "FAIL" "$elapsed_ms" "$out_file"
  return 1
}

echo "=== (a) GPU / Driver / CUDA / NVRTC / cuBLAS / NCCL Probe ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found on PATH; live NVIDIA GPU required" >&2
  exit 1
fi
nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version --format=csv,noheader > "$GPU_CSV_FILE"
cat "$GPU_CSV_FILE"

NUM_GPUS="$(wc -l < "$GPU_CSV_FILE" | tr -d ' ')"
if [[ "$NUM_GPUS" -lt 1 ]]; then
  echo "ERROR: No live NVIDIA GPUs detected by nvidia-smi" >&2
  exit 1
fi
PRIMARY_GPU="$(head -n 1 "$GPU_CSV_FILE" | awk -F',' '{print $2}' | sed 's/^ *//;s/ *$//')"
PRIMARY_SM="$(head -n 1 "$GPU_CSV_FILE" | awk -F',' '{print $3}' | sed 's/^ *//;s/ *$//')"
DRIVER_VERSION="$(head -n 1 "$GPU_CSV_FILE" | awk -F',' '{print $5}' | sed 's/^ *//;s/ *$//')"
PRIMARY_SM_CODE="$(python3 - "$PRIMARY_SM" <<'PYEOF'
import sys
raw = sys.argv[1].strip()
parts = raw.split(".")
if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
    print(int(parts[0]) * 10 + int(parts[1]))
else:
    print(0)
PYEOF
)"
TOTAL_VRAM_MIB="$(python3 - "$GPU_CSV_FILE" <<'PYEOF'
import sys
tot = 0
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    for line in fh:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            try:
                tot += int(float(parts[3].split()[0]))
            except ValueError:
                pass
print(tot)
PYEOF
)"

if [[ "$NUM_GPUS" -ge 2 ]]; then
  echo "--- Multi-GPU Topology (nvidia-smi topo -m) ---"
  nvidia-smi topo -m || true
fi

NVCC_BIN=""
if command -v nvcc >/dev/null 2>&1; then
  NVCC_BIN="$(command -v nvcc)"
elif [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
  NVCC_BIN="/usr/local/cuda/bin/nvcc"
fi
if [[ -n "$NVCC_BIN" ]]; then
  NVCC_VERSION="$("$NVCC_BIN" --version | grep -E "release|Build" | tr '\n' ' ' | sed 's/ *$//')"
fi

CUDA13_NVRTC="$(ls -1 /usr/local/cuda-13*/lib64/libnvrtc.so.13 2>/dev/null | sort -r | head -n 1 || true)"
CUDA13_CUBLAS="$(ls -1 /usr/local/cuda-13*/lib64/libcublas.so.13 2>/dev/null | sort -r | head -n 1 || true)"

PROBED_LIBCUDA="$(probe_shared_lib "libcuda\.so\.1" \
  "/usr/lib/x86_64-linux-gnu/libcuda.so.1" \
  "/usr/lib/aarch64-linux-gnu/libcuda.so.1" \
  "/usr/lib64/libcuda.so.1")"
PROBED_LIBNVRTC="$(probe_shared_lib "libnvrtc\.so\.(13|12)" \
  "${TV_NVRTC_LIB:-}" \
  "/usr/local/cuda/lib64/libnvrtc.so.13" \
  "/usr/lib/x86_64-linux-gnu/libnvrtc.so.13" \
  "/usr/lib/aarch64-linux-gnu/libnvrtc.so.13" \
  "$CUDA13_NVRTC" \
  "/usr/local/cuda/lib64/libnvrtc.so.12" \
  "/usr/local/cuda/lib64/libnvrtc.so" \
  "/usr/lib/x86_64-linux-gnu/libnvrtc.so.12" \
  "/usr/lib/aarch64-linux-gnu/libnvrtc.so.12")"
if [[ -z "$PROBED_LIBNVRTC" ]]; then
  PROBED_LIBNVRTC="$(probe_python_nvidia_lib "cuda_nvrtc" "libnvrtc.so.13" "libnvrtc.so.12" "libnvrtc.so")"
fi

PROBED_LIBCUBLAS="$(probe_shared_lib "libcublas\.so\.(13|12)" \
  "${TV_CUDA_CUBLAS_LIB:-}" \
  "/usr/local/cuda/lib64/libcublas.so.13" \
  "/usr/lib/x86_64-linux-gnu/libcublas.so.13" \
  "/usr/lib/aarch64-linux-gnu/libcublas.so.13" \
  "$CUDA13_CUBLAS" \
  "/usr/local/cuda/lib64/libcublas.so.12" \
  "/usr/local/cuda/lib64/libcublas.so" \
  "/usr/lib/x86_64-linux-gnu/libcublas.so.12" \
  "/usr/lib/aarch64-linux-gnu/libcublas.so.12")"
if [[ -z "$PROBED_LIBCUBLAS" ]]; then
  PROBED_LIBCUBLAS="$(probe_python_nvidia_lib "cublas" "libcublas.so.13" "libcublas.so.12" "libcublas.so")"
fi

PROBED_LIBNCCL="$(probe_shared_lib "libnccl\.so\.2" \
  "${TV_NCCL_DRIVER_LIB:-}" \
  "${TV_NCCL_LIB:-}" \
  "${TV_NCCL_LIB_PATH:-}" \
  "/usr/lib/x86_64-linux-gnu/libnccl.so.2" \
  "/usr/lib/aarch64-linux-gnu/libnccl.so.2" \
  "/usr/local/cuda/lib64/libnccl.so.2" \
  "/usr/lib64/libnccl.so.2" \
  "/opt/conda/lib/libnccl.so.2" \
  "/usr/local/lib/libnccl.so.2")"
if [[ -z "$PROBED_LIBNCCL" ]]; then
  PROBED_LIBNCCL="$(probe_python_nvidia_lib "nccl" "libnccl.so.2")"
fi
if [[ -n "$PROBED_LIBNCCL" && -z "${TV_NCCL_LIB_PATH:-}" ]]; then
  export TV_NCCL_LIB_PATH="$PROBED_LIBNCCL"
fi

echo "Detected GPUs: count=$NUM_GPUS primary='$PRIMARY_GPU' sm=$PRIMARY_SM (sm_code=$PRIMARY_SM_CODE) total_vram_mib=$TOTAL_VRAM_MIB driver=$DRIVER_VERSION"
echo "Libraries: libcuda='${PROBED_LIBCUDA:-none}' libnvrtc='${PROBED_LIBNVRTC:-none}' libcublas='${PROBED_LIBCUBLAS:-none}' libnccl='${PROBED_LIBNCCL:-none}' nvcc='$NVCC_VERSION'"

echo "=== (b) Release Build (tv & tv-train --features cpu,cuda) ==="
if [[ "$SKIP_BUILD" -eq 1 && -x "./target/release/tv" && -x "./target/release/tv-train" ]]; then
  STEP_BUILD="SKIPPED_EXISTING"
  echo "Reusing existing release binaries (--skip-build)"
else
  cargo build --release -p tensvode-cli-core -p tensvode-trainer-cli --features "cpu cuda"
  STEP_BUILD="PASS"
fi

echo "=== (c) tv inspect & tv-train capabilities --json ==="
./target/release/tv inspect | tee "$INSPECT_OUT_FILE"
STEP_INSPECT="PASS"

./target/release/tv-train capabilities --json > "$CAP_JSON_FILE"
CAP_TEXT="$(./target/release/tv-train capabilities)"
echo "$CAP_TEXT"
if ! echo "$CAP_TEXT" | grep -q "cuda_backward_live_gpu=true"; then
  STEP_CAPABILITIES="FAIL"
  echo "ERROR: cuda_backward_live_gpu=true not reported by tv-train capabilities" >&2
  exit 3
fi
STEP_CAPABILITIES="PASS"

echo "=== (d) Release CUDA, NCCL & Dense-Model Parity Tests ==="
cargo test --release \
  -p tensvode-cuda-device \
  -p tensvode-cuda-kernels \
  -p tensvode-cuda-core \
  -p tensvode-distributed-nccl \
  -- --nocapture
cargo test --release \
  -p tensvode-engine-builder --features "cpu cuda" \
  -- gemma4 qwen35 --nocapture
STEP_CARGO_TEST="PASS"

if [[ "$RUN_COMPOSE_GATE" -eq 1 ]]; then
  echo "=== (e) Compose Hardware Gate (V04 / V05) ==="
  COMPOSE_RUN_ID="fleet_$(date -u +%Y%m%dT%H%M%SZ)_$$"
  python3 scripts/run_compose_batches.py --repo "$REPO_DIR" --node V04 --run-id "$COMPOSE_RUN_ID"
  V04_REC="$REPO_DIR/artifacts/compose_receipts/runs/$COMPOSE_RUN_ID/V04_receipt.json"
  V04_ST="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$V04_REC")"
  STEP_V04="$V04_ST"
  if [[ "$V04_ST" != "PASS" ]]; then
    echo "ERROR: Compose gate V04 did not pass (status=$V04_ST)" >&2
    exit 4
  fi
  if [[ "$NUM_GPUS" -ge 2 ]]; then
    python3 scripts/run_compose_batches.py --repo "$REPO_DIR" --node V05 --run-id "$COMPOSE_RUN_ID"
    V05_REC="$REPO_DIR/artifacts/compose_receipts/runs/$COMPOSE_RUN_ID/V05_receipt.json"
    V05_ST="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$V05_REC")"
    STEP_V05="$V05_ST"
    if [[ "$V05_ST" != "PASS" ]]; then
      echo "ERROR: Compose gate V05 did not pass (status=$V05_ST)" >&2
      exit 5
    fi
  else
    STEP_V05="SKIPPED_SINGLE_GPU"
  fi
fi

TP_MULTI_LIST=()
if [[ "$NUM_GPUS" -ge 2 ]]; then
  TP_MULTI_LIST+=(2)
fi
if [[ "$NUM_GPUS" -ge 4 ]]; then
  TP_MULTI_LIST+=(4)
fi
if [[ "$NUM_GPUS" -ge 8 ]]; then
  TP_MULTI_LIST+=(8)
fi

if [[ -n "$HF_MODEL" ]]; then
  echo "=== (f.1) HF Model Benchmarks at 1M Context Baseline ($HF_MODEL) ==="
  run_infer_bench "hf" "$HF_MODEL" "fp16" 1 0
  run_infer_bench "hf" "$HF_MODEL" "q4" 1 0
  if [[ "$PRIMARY_SM_CODE" -ge 89 ]]; then
    run_infer_bench "hf" "$HF_MODEL" "fp8" 1 0
  fi
  if [[ "$PRIMARY_SM_CODE" -ge 100 ]]; then
    run_infer_bench "hf" "$HF_MODEL" "nvfp4" 1 0
  fi
  if [[ "${#TP_MULTI_LIST[@]}" -gt 0 ]]; then
    for tp in "${TP_MULTI_LIST[@]}"; do
      run_infer_bench "hf" "$HF_MODEL" "fp16" "$tp" 1
    done
  fi
fi

if [[ -n "$GGUF_MODEL" ]]; then
  echo "=== (f.2) GGUF Model Benchmarks at 1M Context Baseline ($GGUF_MODEL) ==="
  run_infer_bench "gguf" "$GGUF_MODEL" "default" 1 0
  if [[ "${#TP_MULTI_LIST[@]}" -gt 0 ]]; then
    for tp in "${TP_MULTI_LIST[@]}"; do
      run_infer_bench "gguf" "$GGUF_MODEL" "fp16" "$tp" 1
    done
  fi
fi

if [[ "$NUM_GPUS" -ge 2 ]]; then
  echo "=== (f.3) Multi-GPU CUDA NCCL DDP Training Check (world_size=$NUM_GPUS) ==="
  if [[ -n "$HF_MODEL" ]]; then
    DDP_DS="$TMP_WORK/ddp_prx.jsonl"
    python3 - "$DDP_DS" "$NUM_GPUS" <<'PYEOF'
import json
import sys

path, ngpu = sys.argv[1], max(int(sys.argv[2]), 4)
with open(path, "w", encoding="utf-8") as fh:
    for i in range(ngpu):
        rec = {
            "schema_version": "prx-trajectory-v1",
            "sample_id": f"fleet-ddp-{i}",
            "task_family": "systems",
            "group_id": f"grp-{i}",
            "split": "train",
            "messages": [
                {"role": "user", "content": f"Summarize TCP flow control point {i}."},
                {"role": "assistant", "content": f"TCP flow control window point {i} prevents receiver buffer overrun."},
            ],
        }
        fh.write(json.dumps(rec) + "\n")
PYEOF
    DDP_OUT="$(TV_MAX_SEQ_LEN=1048576 ./target/release/tv-train ddp \
      --strict --backend cuda \
      --world-size "$NUM_GPUS" \
      --model "$HF_MODEL" \
      --dataset "$DDP_DS" \
      --steps "$DDP_STEPS" \
      --lr 0.005 \
      --verify-parity)"
    echo "$DDP_OUT"
    if ! echo "$DDP_OUT" | grep -q "actual_backend=cuda-nccl-ddp"; then
      STEP_DDP="FAIL"
      DDP_DETAIL="missing actual_backend=cuda-nccl-ddp"
      exit 6
    fi
    STEP_DDP="PASS"
    DDP_DETAIL="$DDP_OUT"
  elif [[ -n "$PROBED_LIBNCCL" ]]; then
    DDP_OUT="$(TV_MAX_SEQ_LEN=1048576 ./target/release/tv-train ddp \
      --demo --backend cuda \
      --world-size "$NUM_GPUS" \
      --steps "$DDP_STEPS" \
      --lr 0.005 \
      --verify-parity)"
    echo "$DDP_OUT"
    if ! echo "$DDP_OUT" | grep -q "actual_backend=cuda-nccl-ddp"; then
      STEP_DDP="FAIL"
      DDP_DETAIL="missing actual_backend=cuda-nccl-ddp"
      exit 6
    fi
    STEP_DDP="PASS_DEMO"
    DDP_DETAIL="$DDP_OUT"
  else
    STEP_DDP="SKIPPED_NO_NCCL"
  fi
else
  STEP_DDP="SKIPPED_SINGLE_GPU"
fi

OVERALL_STATUS="PASS"
echo "=== VAST_FLEET_VERIFY_COMPLETE (overall=$OVERALL_STATUS) ==="

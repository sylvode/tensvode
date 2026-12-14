#!/usr/bin/env bash
# Reproducible NVIDIA V100 (SM70) / Vast.ai bring-up and verification script.
#
# Runs:
#   1. Hardware/driver/NVRTC probe (`nvidia-smi`, `libcuda.so.1`, `libnvrtc.so` / `nvcc`).
#   2. Release build of `tv` and `tv-train` with `--features "cpu cuda"`.
#   3. CUDA crate unit tests (including C11 mock ABI and SM70 resident packing tests).
#   4. `tv inspect` hardware verification.
#   5. Optional real-model FP16 & Q4_0 resident CUDA inference benchmark + J1/J2/J3 RSI suite
#      when --hf-model <dir> (e.g. SmolLM2-135M-Instruct) is provided.
set -euo pipefail

REPO_DIR="${TV_REPO_DIR:-$(pwd)}"
HF_MODEL=""
WRONG_BASE=""
RUN_RSI=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hf-model) HF_MODEL="$2"; shift 2 ;;
    --wrong-base-model) WRONG_BASE="$2"; shift 2 ;;
    --run-rsi) RUN_RSI=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

echo "=== 1. NVIDIA GPU & Driver Probe ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version --format=csv
else
  echo "WARN: nvidia-smi not found"
fi
ldconfig -p 2>/dev/null | grep -E "libcuda\.so|libnvrtc\.so" || true
command -v nvcc >/dev/null 2>&1 && nvcc --version | tail -n 2 || echo "nvcc: not on PATH"

echo "=== 2. Build tv & tv-train (--features cpu,cuda) ==="
cd "$REPO_DIR"
cargo test --locked -p tensvode-cuda-device -p tensvode-cuda-kernels -p tensvode-cuda-core -- --nocapture
cargo build --release -p tensvode-cli-core -p tensvode-trainer-cli --features "cpu cuda"

echo "=== 3. tv inspect & tv-train capabilities (CUDA live check) ==="
./target/release/tv inspect
CAP_OUT=$(./target/release/tv-train capabilities)
echo "$CAP_OUT"
echo "$CAP_OUT" | grep -q "cuda_backward_live_gpu=true" || {
  echo "ERROR: CUDA live GPU backward not active; refusing GPU acceptance pass" >&2
  exit 3
}

if [[ "$RUN_RSI" -eq 1 && -z "$HF_MODEL" ]]; then
  echo "ERROR: --run-rsi requires explicit --hf-model <dir> (refusing silent skip)" >&2
  exit 2
fi

if [[ -n "$HF_MODEL" ]]; then
  echo "=== 4. Resident CUDA FP16 Benchmark ($HF_MODEL) ==="
  TV_CUDA_QUANT=fp16 ./target/release/tv infer \
    --model "$HF_MODEL" \
    --prompt "Explain TCP congestion control in two concise sentences." \
    --max-tokens 64 \
    --temperature 0.0

  echo "=== 5. Resident CUDA Q4_0 Benchmark ($HF_MODEL) ==="
  TV_CUDA_QUANT=q4 ./target/release/tv infer \
    --model "$HF_MODEL" \
    --prompt "Explain TCP congestion control in two concise sentences." \
    --max-tokens 64 \
    --temperature 0.0

  if [[ "$RUN_RSI" -eq 1 ]]; then
    echo "=== 6. Full J1/J2/J3 RSI Verification on CUDA (--backend cuda --strict) ==="
    EXTRA_ARGS=()
    if [[ -n "$WRONG_BASE" ]]; then
      EXTRA_ARGS+=(--wrong-base-model "$WRONG_BASE")
    fi
    python3 scripts/verify_rsi_j1_j2_j3.py \
      --tv ./target/release/tv \
      --tv-train ./target/release/tv-train \
      --hf-model "$HF_MODEL" \
      --backend cuda \
      --target-layer gqa_blocks.last.o_proj \
      --steps 20 --rank 4 --lr 0.02 \
      "${EXTRA_ARGS[@]}"
  else
    echo "[SKIPPED] RSI CUDA training suite (--run-rsi not set)"
  fi
else
  echo "[SKIPPED] Real-model CUDA inference & training suites (--hf-model not provided)"
fi

echo "=== VAST_V100_VERIFY_COMPLETE ==="

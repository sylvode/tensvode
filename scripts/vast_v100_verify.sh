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
RUN_RACECHECK=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hf-model) HF_MODEL="$2"; shift 2 ;;
    --wrong-base-model) WRONG_BASE="$2"; shift 2 ;;
    --run-rsi) RUN_RSI=1; shift ;;
    --racecheck) RUN_RACECHECK=1; shift ;;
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

    echo "=== 7. TV-21 Multi-Layer All-7-Proj CUDA LoRA + Resume + Export/Verify ==="
    TMP_MULTI=$(mktemp -d)
    trap 'rm -rf "$TMP_MULTI"' EXIT
    cat > "$TMP_MULTI/prx.jsonl" <<'JSONL'
{"schema_version":"prx-trajectory-v1","sample_id":"v21-1","task_family":"net","group_id":"grp-1","split":"train","messages":[{"role":"user","content":"Explain TCP handshake."},{"role":"assistant","content":"SYN, SYN-ACK, ACK establishes TCP."}]}
{"schema_version":"prx-trajectory-v1","sample_id":"v21-2","task_family":"net","group_id":"grp-2","split":"train","messages":[{"role":"user","content":"Explain UDP."},{"role":"assistant","content":"UDP sends connectionless datagrams."}]}
JSONL
    M1=$(./target/release/tv-train lora --strict --backend cuda --model "$HF_MODEL" \
      --dataset "$TMP_MULTI/prx.jsonl" --target-layer multi --layers last-2 --targets all \
      --grad-checkpoint --rank 4 --steps 2 --lr 0.005 \
      --save-ckpt "$TMP_MULTI/multi.ckpt" --out "$TMP_MULTI/adp1")
    echo "$M1"
    echo "$M1" | grep -q "actual_backend=cuda" || { echo "ERROR: expected actual_backend=cuda" >&2; exit 4; }
    echo "$M1" | grep -q "targets=14" || { echo "ERROR: expected 14 targets (2 layers x 7 projs)" >&2; exit 4; }
    M2=$(./target/release/tv-train lora --strict --backend cuda --model "$HF_MODEL" \
      --dataset "$TMP_MULTI/prx.jsonl" --target-layer multi --layers last-2 --targets all \
      --grad-checkpoint --rank 4 --steps 4 --lr 0.005 \
      --resume-ckpt "$TMP_MULTI/multi.ckpt" --save-ckpt "$TMP_MULTI/multi2.ckpt" --out "$TMP_MULTI/adp2")
    echo "$M2"
    echo "$M2" | grep -q "start_step=2 steps_executed=2 end_step=4" || { echo "ERROR: resume step mismatch" >&2; exit 4; }
    ./target/release/tv-train export --strict --candidate "$TMP_MULTI/adp2" --base-model "$HF_MODEL" --out "$TMP_MULTI/exp"
    ./target/release/tv-train verify --strict --artifact "$TMP_MULTI/exp" --base-model "$HF_MODEL" --reference-candidate "$TMP_MULTI/adp2"
  else
    echo "[SKIPPED] RSI CUDA training suite (--run-rsi not set)"
  fi

  if [[ "$RUN_RACECHECK" -eq 1 ]]; then
    echo "=== 8. TV-07 compute-sanitizer --tool racecheck (Flash GQA + Batched XA LoRA) ==="
    if command -v compute-sanitizer >/dev/null 2>&1; then
      cargo test --locked -p tensvode-cuda-core --lib --no-run
      RACE_BIN=$(find target/debug -type f -executable -name 'tensvode_cuda_core-*' | head -n 1)
      compute-sanitizer --tool racecheck --error-exitcode 1 \
        "$RACE_BIN" tv07_flash_gqa_and_batched_lora_boundary_lengths_gpu_parity --nocapture
    else
      echo "ERROR: --racecheck requested but compute-sanitizer not found on PATH" >&2
      exit 5
    fi
  fi
else
  echo "[SKIPPED] Real-model CUDA inference & training suites (--hf-model not provided)"
fi

echo "=== VAST_V100_VERIFY_COMPLETE ==="

#!/usr/bin/env bash
# End-to-end Inkling-2-Mini DIY Pipeline Runner (Wave D1 -> Wave D5, DIY01..DIY14).
#
# Runs against immutable local base models without modifying any original weights:
#   - $MODELS_ROOT/Inkling-2-Mini-UD-Q4_K_M/Inkling-2-Mini-UD-Q4_K_M.gguf
#   - $MODELS_ROOT/Inkling-2-Mini-Base/
# All outputs and receipts are written out-of-tree under $DIY_OUT (never committed to Git).
#
# Usage:
#   scripts/run_inkling2_diy_pipeline.sh [--wave all|d1|d2|d3|d4|d5]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TV_REPO="${TV_REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
MODELS_ROOT="${MODELS_ROOT:-/Users/nn/worker/tvdev/models}"
DIY_OUT="${DIY_OUT:-/Users/nn/worker/tvdev/diy-out/inkling2-mini}"
WAVE="all"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --wave)
      WAVE="${2:-all}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--wave all|d1|d2|d3|d4|d5]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

export TV_MAX_SEQ_LEN="${TV_MAX_SEQ_LEN:-1048576}"

TV_BIN="$TV_REPO/target/release/tv"
TV_TRAIN_BIN="$TV_REPO/target/release/tv-train"

Q4_DIR="$MODELS_ROOT/Inkling-2-Mini-UD-Q4_K_M"
PARENT_GGUF="$Q4_DIR/Inkling-2-Mini-UD-Q4_K_M.gguf"
DSPARK_GGUF="$Q4_DIR/dspark-Inkling-2-Mini-Q8_0.gguf"
MMPROJ_GGUF="$Q4_DIR/mmproj-F16.gguf"
BASE_NVFP4_DIR="$MODELS_ROOT/Inkling-2-Mini-Base"

SPLITS_DIR="$DIY_OUT/splits"
PA_DIR="$DIY_OUT/pipeline_a"
PB_DIR="$DIY_OUT/pipeline_b"
PC_DIR="$DIY_OUT/pipeline_c"
PD_DIR="$DIY_OUT/pipeline_d"

mkdir -p "$SPLITS_DIR" "$PA_DIR" "$PB_DIR" "$PC_DIR" "$PD_DIR"

build_binaries() {
  echo "[build] Building release tv (metal,quic) and tv-train (metal)..."
  (cd "$TV_REPO" && cargo build --release --bin tv --features metal,quic)
  (cd "$TV_REPO" && cargo build --release -p tensvode-trainer-cli --bin tv-train --features metal)
}

verify_base_sha256() {
  local baseline="$DIY_OUT/base_sha256_baseline.json"
  if [[ ! -f "$baseline" ]]; then
    echo "[DIY01] Recording immutable base SHA-256 baseline..."
    python3 - "$baseline" "$PARENT_GGUF" "$DSPARK_GGUF" "$MMPROJ_GGUF" "$BASE_NVFP4_DIR/model-00001-of-00001.safetensors" << 'PY'
import hashlib, json, os, sys
out, files = sys.argv[1], sys.argv[2:]
rec = {}
for p in files:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    rec[p] = {"bytes": os.path.getsize(p), "sha256": h.hexdigest()}
with open(out, "w") as f:
    json.dump(rec, f, indent=2)
PY
  else
    echo "[DIY01] Verifying immutable base files match baseline SHA-256..."
    python3 - "$baseline" << 'PY'
import hashlib, json, os, sys
base = json.load(open(sys.argv[1]))
for p, meta in base.items():
    assert os.path.getsize(p) == meta["bytes"], f"Size mismatch on {p}"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest()
    assert actual == meta["sha256"], f"SHA-256 mismatch on {p}: {actual} != {meta['sha256']}"
print("[DIY01] Immutable base SHA-256 check PASSED.")
PY
  fi
}

run_wave_d1() {
  echo "=== Wave D1: Immutable Base Check & Family Adapt Preflight ==="
  verify_base_sha256
  "$TV_BIN" compose adapt --model "$BASE_NVFP4_DIR" --out "$DIY_OUT/base_adapt.json"
  "$TV_BIN" compose adapt --model "$PARENT_GGUF" --out "$DIY_OUT/q4km_adapt.json"
  "$TV_BIN" infer --model "$PARENT_GGUF" --prompt "Write a Python function fib(n):" --max-tokens 64 --temperature 0.0 \
    > "$DIY_OUT/baseline_infer.log" 2>&1
}

run_wave_d2() {
  echo "=== Wave D2: Pipeline A (DIY02..DIY06 MoE Profile, Select, Prune, Reconstruct, Standalone) ==="
  local calib="$SPLITS_DIR/calib_split.json"
  local holdout="$SPLITS_DIR/sealed_holdout_split.json"

  "$TV_BIN" component profile \
    --model "$PARENT_GGUF" \
    --dataset "$calib" \
    --domains code,tools,reasoning \
    --out "$PA_DIR/profile.json"

  set +e
  "$TV_BIN" component profile --model "$PARENT_GGUF" --dataset "$holdout" --out "$PA_DIR/should_fail_holdout.json"
  local rc_holdout=$?
  set -e
  if [[ "$rc_holdout" -ne 32 ]]; then
    echo "Expected exit 32 for holdout profile, got $rc_holdout" >&2
    exit 1
  fi

  for k in 96 64; do
    "$TV_BIN" component select \
      --profile "$PA_DIR/profile.json" \
      --constraints "$SPLITS_DIR/constraints_k${k}.json" \
      --out "$PA_DIR/selection_k${k}.json"

    "$TV_BIN" component extract \
      --model "$PARENT_GGUF" \
      --selection "$PA_DIR/selection_k${k}.json" \
      --format gguf_v3 \
      --with-inverse \
      --out "$PA_DIR/bundle_k${k}"

    "$TV_BIN" compose verify --bundle "$PA_DIR/bundle_k${k}" --isolate-parent

    local sdir="$PA_DIR/standalone_k${k}"
    mkdir -p "$sdir"
    ln -sf "$PA_DIR/bundle_k${k}/child_model.gguf" "$sdir/inkling2-diy-code-k${k}.gguf"
    ln -sf "$MMPROJ_GGUF" "$sdir/mmproj-F16.gguf"
    ln -sf "$DSPARK_GGUF" "$sdir/dspark-Inkling-2-Mini-Q8_0.gguf"

    "$TV_BIN" infer --model "$sdir/inkling2-diy-code-k${k}.gguf" \
      --prompt "Write a Python function fib(n):" --max-tokens 64 --temperature 0.0 \
      > "$PA_DIR/diy06_standalone_k${k}_text_dspark.log" 2>&1
  done

  "$TV_BIN" component reconstruct \
    --bundle "$PA_DIR/bundle_k64" \
    --out "$PA_DIR/reconstructed_parent.gguf" \
    > "$PA_DIR/reconstruct_k64_receipt.json"
  rm -f "$PA_DIR/reconstructed_parent.gguf"
}

run_wave_d3() {
  echo "=== Wave D3: Pipeline B (DIY07 Varloop + DIY08 Read-Only Tap & Gated Writeback) ==="
  for passes in 2 3 4; do
    TV_INKLING2_LOOP_PASSES="$passes" TV_INKLING2_ALLOW_VARLOOP=1 TV_INKLING2_NO_DSPARK=1 \
      "$TV_BIN" infer --model "$PARENT_GGUF" \
      --prompt "Write a Python function fib(n):" --max-tokens 64 --temperature 0.0 \
      > "$PB_DIR/varloop_p${passes}.log" 2>&1
  done

  "$TV_BIN" compose validate \
    --model "$PA_DIR/standalone_k96/inkling2-diy-code-k96.gguf" \
    --overlay "$PB_DIR/overlay1_readonly_tap.json" \
    > "$PB_DIR/overlay1_validate_report.json"

  (cd "$TV_REPO" && TV_INKLING2_CPU=1 cargo test --release -p tensvode-cli-infer --features metal,quic \
    --test inkling2_diy_live_e2e diy08_real_inkling2_tap_zero_diff_and_gated_writeback -- --ignored --nocapture)
}

run_wave_d4() {
  echo "=== Wave D4: Pipeline C (DIY09 Guards + DIY10 Recovery/Resume/BlindEval + DIY11 Handoff/Modular) ==="
  local calib="$SPLITS_DIR/calib_split.json"
  local holdout="$SPLITS_DIR/sealed_holdout_split.json"
  local k96="$PA_DIR/standalone_k96/inkling2-diy-code-k96.gguf"
  local k64="$PA_DIR/standalone_k64/inkling2-diy-code-k64.gguf"

  "$TV_TRAIN_BIN" inkling2-recover \
    --frozen-base "$BASE_NVFP4_DIR" \
    --pruned-model "$k96" \
    --dataset "$calib" \
    --out "$PC_DIR/recover_k96_full" \
    --rank 8 --alpha 8 --steps 6 --lr 0.0005 --seed 42 --max-tokens 192

  "$TV_TRAIN_BIN" inkling2-recover \
    --frozen-base "$BASE_NVFP4_DIR" \
    --pruned-model "$k96" \
    --dataset "$calib" \
    --out "$PC_DIR/recover_k96_part1" \
    --rank 8 --alpha 8 --steps 3 --lr 0.0005 --seed 42 --max-tokens 192 \
    --save-ckpt "$PC_DIR/k96_step3.tvckpt17" --skip-base-rehash 1

  "$TV_TRAIN_BIN" inkling2-recover \
    --frozen-base "$BASE_NVFP4_DIR" \
    --pruned-model "$k96" \
    --dataset "$calib" \
    --out "$PC_DIR/recover_k96_resumed" \
    --rank 8 --alpha 8 --steps 3 --lr 0.0005 --seed 42 --max-tokens 192 \
    --resume-ckpt "$PC_DIR/k96_step3.tvckpt17" --skip-base-rehash 1

  "$TV_TRAIN_BIN" inkling2-recover \
    --frozen-base "$BASE_NVFP4_DIR" \
    --pruned-model "$k64" \
    --dataset "$calib" \
    --out "$PC_DIR/recover_k64_full" \
    --rank 8 --alpha 8 --steps 6 --lr 0.0005 --seed 42 --max-tokens 192 \
    --skip-base-rehash 1

  "$TV_TRAIN_BIN" inkling2-blind-eval --model "$PARENT_GGUF" --split "$holdout" --arm parent_baseline --out "$PC_DIR/blind_eval_parent.json"
  "$TV_TRAIN_BIN" inkling2-blind-eval --model "$k96" --split "$holdout" --arm k96_unrecovered --out "$PC_DIR/blind_eval_k96_unrecovered.json"
  "$TV_TRAIN_BIN" inkling2-blind-eval --model "$k96" --lora "$PC_DIR/recover_k96_full/inkling2_lora_adapter.tvilora" --split "$holdout" --arm k96_recovered --out "$PC_DIR/blind_eval_k96_recovered.json"
  "$TV_TRAIN_BIN" inkling2-blind-eval --model "$k96" --lora "$PC_DIR/recover_k96_resumed/inkling2_lora_adapter.tvilora" --split "$holdout" --arm k96_recovered_fresh_reload2 --out "$PC_DIR/blind_eval_k96_recovered_reload2.json"
  "$TV_TRAIN_BIN" inkling2-blind-eval --model "$k64" --split "$holdout" --arm k64_unrecovered --out "$PC_DIR/blind_eval_k64_unrecovered.json"
  "$TV_TRAIN_BIN" inkling2-blind-eval --model "$k64" --lora "$PC_DIR/recover_k64_full/inkling2_lora_adapter.tvilora" --split "$holdout" --arm k64_recovered --out "$PC_DIR/blind_eval_k64_recovered.json"

  "$TV_TRAIN_BIN" recover --student "$k96" --teacher "$PARENT_GGUF" --recipe "$PC_DIR/diy11_recover_recipe.json" --out "$PC_DIR/diy11_recover_run"
  "$TV_TRAIN_BIN" handoff --run "$PC_DIR/diy11_recover_run" --evidence "$PC_DIR/diy11_handoff_evidence.json" --out "$PC_DIR/diy11_handoff_bundle"
  (cd "$PC_DIR/diy11_handoff_bundle" && shasum -a 256 -c checksums.sha256)
  "$TV_TRAIN_BIN" modular --handoff "$PC_DIR/diy11_handoff_bundle" --recipe "$PC_DIR/diy11_modular_recipe.json" --out "$PC_DIR/diy11_modular_out"
}

run_wave_d5() {
  echo "=== Wave D5: Pipeline D (Live DIY08 Hot-Swap + DIY12 JSON Schema + DIY13 QUIC/WS/mmproj/Rollback + DIY14 PRX RSI) ==="
  (cd "$TV_REPO" && cargo test --release -p tensvode-cli-infer --features metal,quic \
    --test inkling2_diy_live_e2e diy08_diy12_diy13_diy14_live_serve_full_duplex_e2e -- --ignored --nocapture)
  verify_base_sha256
}

build_binaries
case "$WAVE" in
  all) run_wave_d1; run_wave_d2; run_wave_d3; run_wave_d4; run_wave_d5 ;;
  d1) run_wave_d1 ;;
  d2) run_wave_d2 ;;
  d3) run_wave_d3 ;;
  d4) run_wave_d4 ;;
  d5) run_wave_d5 ;;
  *)
    echo "Unknown wave: $WAVE (expected all|d1|d2|d3|d4|d5)" >&2
    exit 2
    ;;
esac
echo "Inkling-2-Mini DIY Pipeline ($WAVE) COMPLETED."

#!/usr/bin/env bash
# End-to-end Phase 2A Vast CUDA pipeline runner for Tensvode.
#
# Executes Stage 0 through Stage 5 in strict architectural order with the
# mandatory 1M context baseline (`TV_MAX_SEQ_LEN=1048576`):
#   Stage 0: Base surgery (`residual.ortho_project.v1` + `attn.sink_calibrate.v1`)
#   Stage 1: 8-domain balanced SFT (`tv-train sft --backend cuda --lora-targets all`)
#   Stage 2: JEV-MoR distillation (`tv-train compose extract/train --jev-mor/export/verify`)
#   Stage 3: Multi-layer CUDA LoRA GRPO & DPO (`tv-train grpo` + `tv-train dpo`)
#   Stage 4: SpinQuant + AWQ + LDLQ + STE LoRA-QAT + dspark alignment
#   Stage 5: Edge packaging + live `tv serve` J1 / `/v1/decisions` / 1M context / PRX 8-domain gate
#
# Usage:
#   deploy/phase2a/run_phase2a_pipeline.sh \
#     --config deploy/phase2a/config/mini_pilot_10pct.json \
#     --stage all|0|1|2|3|4|5|ctx1m \
#     --base-model /path/to/hf-model \
#     --data-dir /path/to/phase2a-data \
#     --work-dir /path/to/phase2a-out \
#     [--base-gguf /path/to/model.gguf] \
#     [--dspark-gguf /path/to/dspark.gguf] \
#     [--prx-bin /path/to/prx] \
#     [--dry-run]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${TV_REPO_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
CONFIG_PATH="$SCRIPT_DIR/config/mini_pilot_10pct.json"
STAGE="all"
BASE_MODEL="${TV_BASE_HF_DIR:-}"
BASE_GGUF="${TV_BASE_GGUF_PATH:-}"
DSPARK_GGUF="${TV_BASE_DSPARK_GGUF:-}"
DATA_DIR="${TV_PHASE2A_DATA_DIR:-$REPO_DIR/artifacts/phase2a-data}"
WORK_DIR="${TV_PHASE2A_WORK_DIR:-$REPO_DIR/artifacts/phase2a-out}"
PRX_BIN="${PRX_BIN:-prx}"
SERVE_PORT="${TV_SERVE_PORT:-18080}"
QUIC_PORT="${TV_QUIC_PORT:-18443}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: deploy/phase2a/run_phase2a_pipeline.sh [options]

Options:
  --config <json>       Pipeline config (default: deploy/phase2a/config/mini_pilot_10pct.json)
  --stage <name>        Stage to run: all | 0 | 1 | 2 | 3 | 4 | 5 | ctx1m (default: all)
  --repo <dir>          Tensvode repository root
  --base-model <dir>    Immutable HF SafeTensors base model directory
  --base-gguf <file>    Optional GGUF base model (e.g. Inkling-2-Mini GGUF)
  --dspark-gguf <file>  Optional dspark speculative draft GGUF
  --data-dir <dir>      Dataset directory containing sft/jev/grpo/dpo/calib inputs
  --work-dir <dir>      Output directory for stage checkpoints, packages, and receipts
  --prx-bin <path>      Optional `prx` binary for Stage 5 8-domain joint regression
  --dry-run             Print every resolved stage command without executing mutations
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG_PATH="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --repo) REPO_DIR="$2"; shift 2 ;;
    --base-model) BASE_MODEL="$2"; shift 2 ;;
    --base-gguf) BASE_GGUF="$2"; shift 2 ;;
    --dspark-gguf) DSPARK_GGUF="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --prx-bin) PRX_BIN="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "ERROR: config file not found: $CONFIG_PATH" >&2
  exit 2
fi

# Parse validated config parameters via Python (no jq dependency required).
eval "$(python3 - "$CONFIG_PATH" <<'PY'
import json, shlex, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
ctx = int(cfg["context_baseline_tokens"])
if ctx < 1048576:
    raise SystemExit(f"ERROR: context_baseline_tokens={ctx} violates mandatory 1M baseline")
hw = cfg["hardware"]
s1 = cfg["stage1_sft"]["lora"]
s2 = cfg["stage2_jev_mor"]["train"]
s3g = cfg["stage3_rl"]["grpo"]
s3d = cfg["stage3_rl"]["dpo"]
s4 = cfg["stage4_quant_qat_dspark"]["quant_recover"]
pairs = {
    "CFG_PROFILE": cfg["profile"],
    "CFG_CTX_1M": str(ctx),
    "CFG_BACKEND": hw["target_backend"],
    "CFG_WORLD_SIZE": str(hw["world_size"]),
    "CFG_DP_SIZE": str(hw["dp_size"]),
    "CFG_PRECISION": hw["precision"],
    "CFG_GRAD_CKPT": "1" if hw.get("grad_checkpoint", True) else "0",
    "CFG_SSD_KV_MIB": str(hw.get("ssd_kv_cache_max_mib", 32768)),
    "S1_TARGETS": s1["targets"],
    "S1_LAYERS": s1["layers"],
    "S1_RANK": str(s1["rank"]),
    "S1_ALPHA": str(s1["alpha"]),
    "S1_STEPS": str(s1["steps"]),
    "S1_LR": str(s1["lr"]),
    "S1_MAX_SEQ": str(s1["max_seq_len"]),
    "S1_SEED": str(s1["seed"]),
    "S2_STEPS": str(s2["steps"]),
    "S2_LR": str(s2["lr"]),
    "S3G_TARGETS": s3g["lora_targets"],
    "S3G_LAYERS": s3g["layers"],
    "S3G_RANK": str(s3g["rank"]),
    "S3G_ALPHA": str(s3g["alpha"]),
    "S3G_STEPS": str(s3g["steps"]),
    "S3G_LR": str(s3g["lr"]),
    "S3G_BETA_KL": str(s3g["beta_kl"]),
    "S3G_CLIP": str(s3g["clip_delta"]),
    "S3G_MAX_SEQ": str(s3g["max_seq_len"]),
    "S3G_SEED": str(s3g["seed"]),
    "S3D_TARGETS": s3d["lora_targets"],
    "S3D_LAYERS": s3d["layers"],
    "S3D_RANK": str(s3d["rank"]),
    "S3D_ALPHA": str(s3d["alpha"]),
    "S3D_STEPS": str(s3d["steps"]),
    "S3D_LR": str(s3d["lr"]),
    "S3D_BETA": str(s3d["beta"]),
    "S3D_MAX_SEQ": str(s3d["max_seq_len"]),
    "S3D_SEED": str(s3d["seed"]),
    "S4_BASE_SOURCE": s4["base_source"],
    "S4_BITS": str(s4["bits"]),
    "S4_GROUP_SIZE": str(s4["group_size"]),
    "S4_LORA_RANK": str(s4["lora_rank"]),
    "S4_STEPS": str(s4["steps"]),
    "S4_EVAL_MODE": s4["eval_mode"],
    "S4_TIMEOUT": str(s4["timeout_secs"]),
}
for k, v in pairs.items():
    print(f"{k}={shlex.quote(v)}")
PY
)"

export TV_MAX_SEQ_LEN="$CFG_CTX_1M"
TV_BIN="${TV_BIN:-$REPO_DIR/target/release/tv}"
TV_TRAIN_BIN="${TV_TRAIN_BIN:-$REPO_DIR/target/release/tv-train}"

BASE_MODEL_EFF="${BASE_MODEL:-<SET_TV_BASE_HF_DIR>}"
COMPOSE_MODEL_EFF="${BASE_GGUF:-$BASE_MODEL_EFF}"

run_cmd() {
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '[dry-run] '
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

require_path() {
  local label="$1"
  local path="$2"
  if [[ "$DRY_RUN" == "1" ]]; then
    return 0
  fi
  if [[ -z "$path" || "$path" == "<"* || ! -e "$path" ]]; then
    echo "ERROR: missing required $label at: $path" >&2
    exit 1
  fi
}

# F05: Resolve single-GPU root or DDP `current_generation.json` adapter directory cleanly.
resolve_adapter_dir() {
  local root="$1"
  if [[ -f "$root/current_generation.json" ]]; then
    local resolved
    resolved="$(python3 - "$root" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
doc = json.loads((root / "current_generation.json").read_text(encoding="utf-8"))
cands = []
for k in ("generation_dir", "adapter_dir", "active_dir", "path"):
    v = doc.get(k)
    if isinstance(v, str) and v:
        p = pathlib.Path(v)
        cands.append(p if p.is_absolute() else (root / p))
gen = doc.get("generation") or doc.get("active_generation") or doc.get("current_generation")
if gen is not None:
    cands.extend([root / f"gen_{gen}", root / f"generation_{gen}", root / str(gen)])
for c in cands:
    if (c / "tv-lora-v2-manifest.json").is_file():
        print(str(c))
        sys.exit(0)
sys.exit(1)
PY
)" || {
      echo "ERROR: failed to resolve active adapter manifest from $root/current_generation.json" >&2
      return 1
    }
    echo "$resolved"
    return 0
  fi
  if [[ -f "$root/tv-lora-v2-manifest.json" ]]; then
    echo "$root"
    return 0
  fi
  return 1
}

# F04: Validate or generate a compliant 256-hex-char (128-byte) NCCL unique ID.
resolve_nccl_unique_id() {
  local uid="${TV_NCCL_UNIQUE_ID:-}"
  if [[ -z "$uid" ]]; then
    uid="$(python3 -c 'import secrets; print(secrets.token_hex(128))')"
  fi
  if [[ "${#uid}" -ne 256 ]] || ! [[ "$uid" =~ ^[0-9a-fA-F]+$ ]]; then
    echo "ERROR: TV_NCCL_UNIQUE_ID must be exactly 256 hex characters (128 bytes), got length ${#uid}" >&2
    return 1
  fi
  echo "$uid"
}

stage0_surgery() {
  echo "=== [Stage 0] Base Surgery (residual.ortho_project.v1 + attn.sink_calibrate.v1) ==="
  local out="$WORK_DIR/stage0_surgery"
  local dry_args=()
  [[ "$DRY_RUN" == "1" ]] && dry_args+=(--dry-run)
  python3 "$SCRIPT_DIR/stage0_surgery_driver.py" \
    --config "$CONFIG_PATH" \
    --repo "$REPO_DIR" \
    --base-model "$BASE_MODEL_EFF" \
    --out-dir "$out" \
    ${dry_args[@]+"${dry_args[@]}"}
}

stage1_sft() {
  echo "=== [Stage 1] 8-Domain Balanced SFT (profile=$CFG_PROFILE backend=$CFG_BACKEND) ==="
  local ds="$DATA_DIR/stage1_sft_8domain.jsonl"
  local out="$WORK_DIR/stage1_sft_lora"
  local ckpt="$WORK_DIR/stage1_sft_resume.ckpt"
  require_path "HF base model" "$BASE_MODEL_EFF"
  require_path "Stage 1 SFT dataset" "$ds"
  run_cmd mkdir -p "$out"

  local cmd=(
    "$TV_TRAIN_BIN" sft
    --model "$BASE_MODEL_EFF"
    --dataset "$ds"
    --lora-targets "$S1_TARGETS"
    --layers "$S1_LAYERS"
    --rank "$S1_RANK"
    --alpha "$S1_ALPHA"
    --steps "$S1_STEPS"
    --max-seq-len "$S1_MAX_SEQ"
    --lr "$S1_LR"
    --seed "$S1_SEED"
    --backend "$CFG_BACKEND"
    --precision "$CFG_PRECISION"
    --run-id "phase2a-s1-${CFG_PROFILE}"
    --artifact-id "phase2a-s1-lora"
    --save-ckpt "$ckpt"
    --out "$out"
    --strict
  )
  [[ "$CFG_GRAD_CKPT" == "1" ]] && cmd+=(--grad-checkpoint)

  if [[ "$CFG_WORLD_SIZE" -ge 2 ]]; then
    echo "Launching multi-GPU NCCL DDP SFT across world_size=$CFG_WORLD_SIZE dp_size=$CFG_DP_SIZE"
    local uid
    uid="$(resolve_nccl_unique_id)"
    local pids=()
    for ((r = 0; r < CFG_WORLD_SIZE; r++)); do
      if [[ "$DRY_RUN" == "1" ]]; then
        run_cmd "${cmd[@]}" --world-size "$CFG_WORLD_SIZE" --dp-size "$CFG_DP_SIZE" --dist-rank "$r" --nccl-unique-id "$uid"
      else
        CUDA_VISIBLE_DEVICES="$r" "${cmd[@]}" \
          --world-size "$CFG_WORLD_SIZE" --dp-size "$CFG_DP_SIZE" --dist-rank "$r" --nccl-unique-id "$uid" &
        pids+=("$!")
      fi
    done
    if [[ "$DRY_RUN" == "0" ]]; then
      for pid in "${pids[@]}"; do
        wait "$pid"
      done
    fi
  else
    run_cmd "${cmd[@]}"
  fi
}

stage2_jev_mor() {
  echo "=== [Stage 2] JEV-MoR Distillation & Readout Export (tv-compose-jev-v2) ==="
  local steps_jsonl="$DATA_DIR/stage2_jev_decision_steps.jsonl"
  local feat_dir="$WORK_DIR/stage2_jev/features"
  local head_dir="$WORK_DIR/stage2_jev/head_cand"
  local readout_dir="$WORK_DIR/stage2_jev/readout"
  local export_dir="$WORK_DIR/stage2_jev/exported"
  local spec_json="$WORK_DIR/stage2_jev/train_spec.json"
  local verify_out="$WORK_DIR/stage2_jev/verify_receipt.json"
  require_path "Stage 2 base model" "$COMPOSE_MODEL_EFF"
  require_path "Stage 2 decision steps JSONL" "$steps_jsonl"
  run_cmd mkdir -p "$WORK_DIR/stage2_jev"

  if [[ "$DRY_RUN" == "0" ]]; then
    # Head readout trainer runs on CPU T0/T1 over GPU-extracted real-model hidden states.
    cat > "$spec_json" <<EOF
{
  "steps": $S2_STEPS,
  "lr": $S2_LR,
  "action_dim": 16,
  "backend": "cpu"
}
EOF
  fi

  if [[ "$CFG_BACKEND" == "cuda" ]]; then
    export TV_COMPOSE_REQUIRE_GPU=1
  fi

  local extract_adapter_args=()
  local train_adapter_args=()
  if [[ -d "$WORK_DIR/stage1_sft_lora" ]]; then
    local resolved_s1=""
    if resolved_s1="$(resolve_adapter_dir "$WORK_DIR/stage1_sft_lora")"; then
      extract_adapter_args+=(--adapter "$resolved_s1")
      train_adapter_args+=(--adapter "$resolved_s1")
    elif [[ "$DRY_RUN" == "0" ]]; then
      echo "ERROR: Stage 1 directory exists ($WORK_DIR/stage1_sft_lora) but has no resolvable adapter manifest" >&2
      return 1
    fi
  fi

  run_cmd "$TV_TRAIN_BIN" compose extract \
    --model "$COMPOSE_MODEL_EFF" \
    ${extract_adapter_args[@]+"${extract_adapter_args[@]}"} \
    --steps "$steps_jsonl" \
    --out "$feat_dir"

  run_cmd "$TV_TRAIN_BIN" compose train \
    --model "$COMPOSE_MODEL_EFF" \
    ${train_adapter_args[@]+"${train_adapter_args[@]}"} \
    --features "$feat_dir" \
    --spec "$spec_json" \
    --jev-mor \
    --export-readout "$readout_dir" \
    --out "$head_dir"

  run_cmd "$TV_TRAIN_BIN" compose export \
    --candidate "$head_dir" \
    --model "$COMPOSE_MODEL_EFF" \
    --out "$export_dir" \
    --strict

  run_cmd "$TV_TRAIN_BIN" compose verify \
    --bundle "$export_dir" \
    --reference "$head_dir" \
    --model "$COMPOSE_MODEL_EFF" \
    --out "$verify_out"
}

stage3_rl() {
  echo "=== [Stage 3] Multi-Layer CUDA LoRA GRPO (verifiable) + DPO (open-ended) ==="
  local ev_jsonl="$DATA_DIR/stage3_grpo_evidence.jsonl"
  local traj_jsonl="$DATA_DIR/stage3_grpo_trajectories.jsonl"
  local dpo_jsonl="$DATA_DIR/stage3_dpo_pairs.jsonl"
  local grpo_out="$WORK_DIR/stage3_rl/grpo_lora"
  local dpo_out="$WORK_DIR/stage3_rl/dpo_lora"
  require_path "HF base model" "$BASE_MODEL_EFF"
  require_path "Stage 3 GRPO evidence JSONL" "$ev_jsonl"
  require_path "Stage 3 GRPO trajectories JSONL" "$traj_jsonl"
  require_path "Stage 3 DPO pairs JSONL" "$dpo_jsonl"
  run_cmd mkdir -p "$grpo_out" "$dpo_out"

  local grpo_cmd=(
    "$TV_TRAIN_BIN" grpo
    --evidence "$ev_jsonl"
    --model "$BASE_MODEL_EFF"
    --dataset "$traj_jsonl"
    --lora-targets "$S3G_TARGETS"
    --layers "$S3G_LAYERS"
    --rank "$S3G_RANK"
    --alpha "$S3G_ALPHA"
    --steps "$S3G_STEPS"
    --max-seq-len "$S3G_MAX_SEQ"
    --lr "$S3G_LR"
    --beta-kl "$S3G_BETA_KL"
    --clip-delta "$S3G_CLIP"
    --seed "$S3G_SEED"
    --backend "$CFG_BACKEND"
    --precision "$CFG_PRECISION"
    --run-id "phase2a-s3-grpo-${CFG_PROFILE}"
    --artifact-id "phase2a-s3-grpo-lora"
    --out "$grpo_out"
  )
  [[ "$CFG_GRAD_CKPT" == "1" ]] && grpo_cmd+=(--grad-checkpoint)
  run_cmd "${grpo_cmd[@]}"

  local dpo_cmd=(
    "$TV_TRAIN_BIN" dpo
    --model "$BASE_MODEL_EFF"
    --dataset "$dpo_jsonl"
    --lora-targets "$S3D_TARGETS"
    --layers "$S3D_LAYERS"
    --rank "$S3D_RANK"
    --alpha "$S3D_ALPHA"
    --steps "$S3D_STEPS"
    --max-seq-len "$S3D_MAX_SEQ"
    --lr "$S3D_LR"
    --beta "$S3D_BETA"
    --seed "$S3D_SEED"
    --backend "$CFG_BACKEND"
    --precision "$CFG_PRECISION"
    --run-id "phase2a-s3-dpo-${CFG_PROFILE}"
    --artifact-id "phase2a-s3-dpo-lora"
    --out "$dpo_out"
    --strict
  )
  [[ "$CFG_GRAD_CKPT" == "1" ]] && dpo_cmd+=(--grad-checkpoint)
  run_cmd "${dpo_cmd[@]}"
}

stage4_quant_qat_dspark() {
  echo "=== [Stage 4] SpinQuant + AWQ + LDLQ + STE LoRA-QAT + dspark Alignment ==="
  local calib_splits="$DATA_DIR/stage4_calib_splits.json"
  local calib_out="$WORK_DIR/stage4_quant/calib_stats.json"
  local qat_out="$WORK_DIR/stage4_quant/qat_recovery"
  require_path "HF base model" "$BASE_MODEL_EFF"
  require_path "Stage 4 calibration splits JSON" "$calib_splits"
  run_cmd mkdir -p "$WORK_DIR/stage4_quant" "$qat_out"

  # Verify SpinQuant Cayley rotation, protected policy, and LDLQ invariants before quantizing.
  run_cmd bash -c "cd $(printf '%q' "$REPO_DIR") && cargo test --release -p tensvode-quant-transform cayley && cargo test --release -p tensvode-quant-calibration ldlq && cargo test --release -p tensvode-quant-planner protected_policy"

  run_cmd "$TV_BIN" quant calibrate \
    --source "$BASE_MODEL_EFF" \
    --splits "$calib_splits" \
    --out "$calib_out" \
    --offline

  run_cmd "$TV_TRAIN_BIN" quant-recover \
    --base-model "$BASE_MODEL_EFF" \
    --base-source "$S4_BASE_SOURCE" \
    --bits "$S4_BITS" \
    --group-size "$S4_GROUP_SIZE" \
    --lora-rank "$S4_LORA_RANK" \
    --steps "$S4_STEPS" \
    --eval-mode "$S4_EVAL_MODE" \
    --timeout-secs "$S4_TIMEOUT" \
    --backend "$CFG_BACKEND" \
    --out "$qat_out"

  if [[ -n "$BASE_GGUF" && -n "$DSPARK_GGUF" ]]; then
    run_cmd "$TV_BIN" infer \
      --model "$BASE_GGUF" \
      --draft-model "$DSPARK_GGUF" \
      --prompt "Write a concise Rust function that validates a SHA-256 hex string." \
      --max-tokens 64 \
      --temperature 0.0
  fi
}

stage5_ctx1m_and_release() {
  echo "=== [Stage 5 / ctx1m] 1M Context Baseline + Live J1 / Decisions / tv-tcp/v1 + PRX 8-Domain Gate ==="
  local receipts_dir="$WORK_DIR/stage5_release"
  local kv_dir="$WORK_DIR/kv-cache"
  local live_receipt="$receipts_dir/live_1m_j1_verification_receipt.json"
  local prx_out="$receipts_dir/prx_8domain_regression"
  run_cmd mkdir -p "$receipts_dir" "$kv_dir"

  local patch_sha=""
  if [[ -f "$WORK_DIR/stage0_surgery/abliteration_patch.sha256" ]]; then
    patch_sha="$(cat "$WORK_DIR/stage0_surgery/abliteration_patch.sha256")"
  fi
  local jev_head_path="$WORK_DIR/stage2_jev/exported"

  local verify_mode="${STAGE5_VERIFY_MODE:-sidecar}"
  if [[ "$DRY_RUN" == "1" ]]; then
    if [[ "$verify_mode" == "embedded" ]]; then
      echo "[dry-run] TV_MAX_SEQ_LEN=$CFG_CTX_1M $TV_BIN serve --model $BASE_MODEL_EFF --require-real-model --host 127.0.0.1 --port $SERVE_PORT --enable-ws --enable-quic --quic-port $QUIC_PORT --kv-cache-dir $kv_dir --kv-cache-max-mib $CFG_SSD_KV_MIB"
      echo "[dry-run] python3 $SCRIPT_DIR/verify_1m_context_baseline.py --url http://127.0.0.1:$SERVE_PORT --mode embedded --require-1m --require-non-demo --out $live_receipt"
    else
      echo "[dry-run] TV_MAX_SEQ_LEN=$CFG_CTX_1M TV_JEV_HEAD_PATH=$jev_head_path TV_ABLITERATION_PATCH_SHA256=${patch_sha:-<stage0_sha>} $TV_BIN serve --model $BASE_MODEL_EFF --require-real-model --host 127.0.0.1 --port $SERVE_PORT --enable-ws --enable-quic --quic-port $QUIC_PORT --kv-cache-dir $kv_dir --kv-cache-max-mib $CFG_SSD_KV_MIB"
      echo "[dry-run] python3 $SCRIPT_DIR/verify_1m_context_baseline.py --url http://127.0.0.1:$SERVE_PORT --mode $verify_mode --require-1m --require-non-demo --out $live_receipt"
    fi
    echo "[dry-run] $PRX_BIN research joint-regression --tv-endpoint http://127.0.0.1:$SERVE_PORT/v1 --expected-base-sha256 <from_receipt> --expected-compose-graph-sha256 <from_receipt> --expected-jev-head-sha256 <from_receipt> --expected-quant-codec <from_receipt> --expected-abliteration-patch-sha256 ${patch_sha:-<stage0_sha>} --out $prx_out"
    return 0
  fi

  require_path "base model for Stage 5 serving" "$BASE_MODEL_EFF"
  local serve_log="$receipts_dir/tv_serve_stage5.log"
  local env_args=("TV_MAX_SEQ_LEN=$CFG_CTX_1M")
  if [[ "$verify_mode" != "embedded" ]]; then
    [[ -d "$jev_head_path" ]] && env_args+=("TV_JEV_HEAD_PATH=$jev_head_path")
    [[ -n "$patch_sha" ]] && env_args+=("TV_ABLITERATION_PATCH_SHA256=$patch_sha")
  fi
  local lora_args=()
  local resolved_serve_adapter=""
  if [[ -d "$WORK_DIR/stage1_sft_lora" ]]; then
    if resolved_serve_adapter="$(resolve_adapter_dir "$WORK_DIR/stage1_sft_lora")"; then
      lora_args+=(--adapter "$resolved_serve_adapter")
    else
      echo "ERROR: Stage 5 cannot resolve Stage 1 adapter manifest from $WORK_DIR/stage1_sft_lora" >&2
      return 1
    fi
  fi

  # F06: Record explicit candidate lineage separating served bundle from parallel Stage 3/4 outputs.
  local lineage_manifest="$receipts_dir/lineage_manifest.json"
  python3 - "$lineage_manifest" "$WORK_DIR" "$BASE_MODEL_EFF" "${resolved_serve_adapter:-}" "$jev_head_path" <<'PY'
import json, pathlib, sys
out_p, work_dir, base_m, s1_adp, jev_dir = sys.argv[1:6]
wd = pathlib.Path(work_dir)
lineage = {
    "schema": "tv-phase2a-lineage/v1",
    "served_release_candidate": {
        "base_model": base_m,
        "sft_adapter": s1_adp or None,
        "jev_head_dir": jev_dir if pathlib.Path(jev_dir).is_dir() else None,
    },
    "parallel_stage_artifacts": {
        "stage3_grpo_lora_present": (wd / "stage3_rl" / "grpo_lora").is_dir(),
        "stage3_dpo_lora_present": (wd / "stage3_rl" / "dpo_lora").is_dir(),
        "stage4_calib_stats_present": (wd / "stage4_quant" / "calib_stats.json").is_file(),
        "stage4_qat_recovery_present": (wd / "stage4_quant" / "qat_recovery").is_dir(),
    },
    "note": "Stage 3 GRPO/DPO and Stage 4 QAT artifacts are evaluated independently as parallel outputs unless explicitly selected as the served release package.",
}
pathlib.Path(out_p).write_text(json.dumps(lineage, indent=2) + "\n", encoding="utf-8")
PY

  env "${env_args[@]}" "$TV_BIN" serve \
    --model "$BASE_MODEL_EFF" \
    ${lora_args[@]+"${lora_args[@]}"} \
    --require-real-model \
    --host 127.0.0.1 \
    --port "$SERVE_PORT" \
    --enable-ws \
    --enable-quic \
    --quic-port "$QUIC_PORT" \
    --kv-cache-dir "$kv_dir" \
    --kv-cache-max-mib "$CFG_SSD_KV_MIB" \
    --run-id "phase2a-s5-${CFG_PROFILE}" >"$serve_log" 2>&1 &
  local srv_pid=$!
  trap 'kill "$srv_pid" 2>/dev/null || true; wait "$srv_pid" 2>/dev/null || true' RETURN

  for _ in $(seq 1 60); do
    if curl -fsS "http://127.0.0.1:${SERVE_PORT}/health" >/dev/null 2>&1; then
      break
    fi
    sleep 0.5
  done

  # Build external approved identity manifest from disk artifacts (F01: never self-echo /health).
  local approved_manifest="$receipts_dir/approved_identity_manifest.json"
  python3 - "$approved_manifest" "$jev_head_path" "${patch_sha:-}" <<'PY'
import json, pathlib, sys
out_path, jev_dir, patch_sha = sys.argv[1], sys.argv[2], sys.argv[3]
manifest = {}
if patch_sha:
    manifest["abliteration_patch_sha256"] = patch_sha
hb = pathlib.Path(jev_dir) / "head_bundle.json"
if hb.is_file():
    doc = json.loads(hb.read_text(encoding="utf-8"))
    if doc.get("content_sha256"):
        manifest["jev_head_sha256"] = doc["content_sha256"]
    if doc.get("base_content_sha256"):
        manifest["base_sha256"] = doc["base_content_sha256"]
    if doc.get("graph_semantic_digest"):
        manifest["compose_graph_sha256"] = doc["graph_semantic_digest"]
pathlib.Path(out_path).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

  python3 "$SCRIPT_DIR/verify_1m_context_baseline.py" \
    --url "http://127.0.0.1:${SERVE_PORT}" \
    --mode "$verify_mode" \
    --require-1m \
    --require-non-demo \
    --expected-manifest "$approved_manifest" \
    --out "$live_receipt"

  if command -v "$PRX_BIN" >/dev/null 2>&1; then
    local prx_args=(
      research joint-regression
      --tv-endpoint "http://127.0.0.1:${SERVE_PORT}/v1"
      --out "$prx_out"
    )
    eval "$(python3 - "$approved_manifest" "$live_receipt" <<'PY'
import json, shlex, sys
approved = json.load(open(sys.argv[1], encoding="utf-8"))
rec = json.load(open(sys.argv[2], encoding="utf-8"))
j1 = rec.get("j1_identity", {})
for env_k, val in (
    ("REC_MODEL_ID", approved.get("model_id") or rec.get("model_id")),
    ("REC_BASE_SHA", approved.get("base_sha256")),
    ("REC_COMPOSE_SHA", approved.get("compose_graph_sha256")),
    ("REC_JEV_SHA", approved.get("jev_head_sha256")),
    ("REC_QUANT_CODEC", approved.get("quant_codec") or j1.get("quant_codec")),
    ("REC_ABLIT_SHA", approved.get("abliteration_patch_sha256")),
):
    print(f"{env_k}={shlex.quote(val or '')}")
PY
)"
    [[ -n "${REC_MODEL_ID:-}" ]] && prx_args+=(--model "$REC_MODEL_ID")
    [[ -n "${REC_BASE_SHA:-}" ]] && prx_args+=(--expected-base-sha256 "$REC_BASE_SHA")
    [[ -n "${REC_COMPOSE_SHA:-}" ]] && prx_args+=(--expected-compose-graph-sha256 "$REC_COMPOSE_SHA")
    [[ -n "${REC_JEV_SHA:-}" ]] && prx_args+=(--expected-jev-head-sha256 "$REC_JEV_SHA")
    [[ -n "${REC_QUANT_CODEC:-}" ]] && prx_args+=(--expected-quant-codec "$REC_QUANT_CODEC")
    [[ -n "${REC_ABLIT_SHA:-}" ]] && prx_args+=(--expected-abliteration-patch-sha256 "$REC_ABLIT_SHA")
    [[ -n "${TV_API_KEY_ENV:-}" ]] && prx_args+=(--api-key-env "$TV_API_KEY_ENV")
    [[ "$CFG_BACKEND" == "cuda" ]] && prx_args+=(--enforce-loop1-latency-gate)
    "$PRX_BIN" "${prx_args[@]}"
  else
    echo "INFO: prx binary not found in PATH ($PRX_BIN); skipped optional in-host PRX 8-domain harness."
  fi
}

echo "Phase 2A pipeline | profile=$CFG_PROFILE stage=$STAGE TV_MAX_SEQ_LEN=$TV_MAX_SEQ_LEN dry_run=$DRY_RUN"

case "$STAGE" in
  0) stage0_surgery ;;
  1) stage1_sft ;;
  2) stage2_jev_mor ;;
  3) stage3_rl ;;
  4) stage4_quant_qat_dspark ;;
  5|ctx1m) stage5_ctx1m_and_release ;;
  all)
    stage0_surgery
    stage1_sft
    stage2_jev_mor
    stage3_rl
    stage4_quant_qat_dspark
    stage5_ctx1m_and_release
    ;;
  *)
    echo "ERROR: unknown --stage '$STAGE' (expected all|0|1|2|3|4|5|ctx1m)" >&2
    exit 2
    ;;
esac

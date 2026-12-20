# Tensvode Model DIY Guide: MoE Pruning, Loop Depth, Compose Overlays, Recovery & Full-Duplex Serving

Tensvode (`tv` / `tv-train`) provides an end-to-end workflow for customizing existing Mixture-of-Experts (MoE) and looped transformer models without retraining from scratch or mutating the original base weights. Using real `Inkling-2-Mini` weights (`15.47 GiB` Q4_K_M GGUF + `481 MiB` DSpark speculative drafter + `610 MiB` `mmproj` vision encoder, alongside the `18.2 GiB` NVFP4 SafeTensors base), this guide walks through:

1. **Physical MoE Expert Pruning & Lossless Reconstruction** (`tv component`) — slimming a 128-expert model down to 96 (`12.0 GiB`, `-22.4%`) or 64 (`8.6 GiB`, `-44.4%`) experts per layer while keeping standalone execution, vision, and speculative decoding intact, plus byte-exact parent reconstruction via inverse deltas.
2. **Variable Loop Depth & Live Graph Overlays** (`tv compose`) — tuning compute depth at inference time (`36L / 48L / 60L` with zero extra weights) and hot-swapping read-only taps or zero-initialized gated writeback heads over HTTP with zero base-model reloads.
3. **Frozen-Base Recovery Training, Blind Evaluation & Modular Handoff** (`tv-train`) — recovering pruning loss on a frozen base with bit-exact `TVCKPT17` checkpoint resume, evaluating in fresh zero-shared-memory OS child processes on a sealed holdout split, and extracting standalone unseen subnets.
4. **Full-Duplex Real-Time Serving & Self-Improving Trajectory Capture** (`tv serve`) — serving the customized model with 1M-token dynamic KV context, strict OpenAI `json_schema` decoding, WebSocket + QUIC/WebTransport streaming (`mmproj` frame ingestion, `< 20 ms` barge-in rollback), and `prx-trajectory-v1` ingestion back into `tv-train`.

---

## Prerequisites and Artifact Formats

### Build `tv` and `tv-train`

```sh
# Apple Silicon (Metal inference, QUIC/WebTransport, and Metal recovery training)
cargo build --release --locked --bin tv --features metal,quic
cargo build --release --locked -p tensvode-trainer-cli --bin tv-train --features metal

# NVIDIA Linux (Zero-SDK CUDA + QUIC/WebTransport)
cargo build --release --locked --bin tv --features cpu,cuda,quic
cargo build --release --locked -p tensvode-trainer-cli --bin tv-train --features cpu,cuda
```

Set the workspace paths and enforce the 1M-token context baseline:

```sh
export TV_MAX_SEQ_LEN=1048576
export MODELS_ROOT=/path/to/models
export DIY_OUT=./diy-out/inkling2-mini
mkdir -p "$DIY_OUT"/{splits,pipeline_a,pipeline_b,pipeline_c,pipeline_d}
```

### Output Formats Produced by the DIY Workflow

Tensvode deliberately separates open interchange formats from native containers:

| Artifact | Format | Purpose |
|---|---|---|
| Pruned standalone model (`child_model.gguf`) | Standard **GGUF v3** (32-byte aligned) | Portable, self-contained model loadable without the parent directory. |
| Mixed-precision / SSD-paged packages | **`TVQPACK` v1.0** (`.tvq`, `.tvp`, `.qidx`, `.mrkl`, `quant.manifest.json`) | Native container for ultra-low-bit codecs, 4 MiB / 16 KiB Merkle verification, Ed25519 signatures, and delta packages. |
| Recovery LoRA adapter | **`.tvilora`** / **`tv-lora-v2`** | Lightweight adapter trained against a frozen SafeTensors base. |
| Training checkpoint | **`TVCKPT17`** (`.tvckpt17`) | Atomic sharded checkpoint for bit-exact resume. |
| Declarative graph overlay | **`tv-compose/v1`** (`head_bundle.json` + `weights.f32.bin`) | Zero-duplication taps and gated writeback heads hot-swapped at runtime. |
| Handoff & unseen subnet | **`tv-handoff/v1`** / **`TVMODW01`** (`.tvmodw`) | Checksum-verified transfer between recovery and modular supernet extraction. |

---

## Step 1: Preflight Check and Immutable Base Verification

Always verify architecture compatibility and record base-file SHA-256 digests before running any transformation. Original weights are strictly read-only throughout the workflow.

```sh
# Inspect and preflight both the GGUF and NVFP4 SafeTensors sources
tv compose adapt --model "$MODELS_ROOT/Inkling-2-Mini-UD-Q4_K_M/Inkling-2-Mini-UD-Q4_K_M.gguf" \
  --out "$DIY_OUT/q4km_adapt.json"

tv compose adapt --model "$MODELS_ROOT/Inkling-2-Mini-Base" \
  --out "$DIY_OUT/base_adapt.json"

# Baseline inference with DSpark speculative decoding (1M context baseline)
tv infer --model "$MODELS_ROOT/Inkling-2-Mini-UD-Q4_K_M/Inkling-2-Mini-UD-Q4_K_M.gguf" \
  --prompt "Write a Python function fib(n):" \
  --max-tokens 64 --temperature 0.0
```

Key architectural invariants for `Inkling-2-Mini` (`24` physical layers; `prelude 0..6`, 3-pass shared `loop_core 6..18`, `postlude 18..24` = `48` effective layers; `128` routed experts, `top-8`, `0` shared experts):

- Every physical layer must retain **at least 8 experts** (`num_experts_per_tok = 8`).
- Shared `loop_core` layers (`6..18`) execute three times per token; routing statistics must aggregate **all three passes** so experts activated only on pass 1 or pass 2 are not mistakenly pruned.
- `gate`, `up`, and `down` projections for every kept expert must remain strictly synchronized.

---

## Step 2: Physical MoE Expert Pruning and Lossless Reconstruction

### 2.1 Profile Experts Across All Loop Passes

Prepare a calibration split (`calib_split.json`) strictly disjoint from your evaluation holdout (`sealed_holdout_split.json`). Tensvode enforces holdout isolation at the CLI boundary: passing a holdout split into profiling or training fails closed with exit code `32` (`HOLDOUT_EXPOSED`).

```sh
# Profile routing activity across all 24 physical layers x 128 experts (all 3 loop passes)
tv component profile \
  --input "$MODELS_ROOT/Inkling-2-Mini-UD-Q4_K_M/Inkling-2-Mini-UD-Q4_K_M.gguf" \
  --split "$DIY_OUT/splits/calib_split.json" \
  --out "$DIY_OUT/pipeline_a/profile.json"

# Negative guard check: holdout exposure must fail closed with exit code 32
tv component profile \
  --input "$MODELS_ROOT/Inkling-2-Mini-UD-Q4_K_M/Inkling-2-Mini-UD-Q4_K_M.gguf" \
  --split "$DIY_OUT/splits/sealed_holdout_split.json" \
  --out "$DIY_OUT/pipeline_a/should_fail.json"
```

### 2.2 Select, Extract, Materialize, Isolate-Verify, and Reconstruct

Create constraint files targeting `K=96` (`-22.4%` size) and `K=64` (`-44.4%` size) experts per layer. Selecting fewer than 8 experts or desynchronizing `gate/up/down` projections is rejected automatically (`exit 55` for projection desync). Always resolve the materialized shard name from the bundle manifest and copy as a real standalone file rather than relying on relative symlinks.

```sh
for K in 96 64; do
  # 1. Select kept experts per layer
  tv component select \
    --profile "$DIY_OUT/pipeline_a/profile.json" \
    --constraints "$DIY_OUT/splits/constraints_k${K}.json" \
    --out "$DIY_OUT/pipeline_a/selection_k${K}.json"

  # 2. Extract component specification + inverse delta
  tv component extract \
    --input "$MODELS_ROOT/Inkling-2-Mini-UD-Q4_K_M/Inkling-2-Mini-UD-Q4_K_M.gguf" \
    --selection "$DIY_OUT/pipeline_a/selection_k${K}.json" \
    --out "$DIY_OUT/pipeline_a/component_k${K}"

  # 3. Materialize standalone GGUF v3 bundle
  tv component materialize \
    --input "$MODELS_ROOT/Inkling-2-Mini-UD-Q4_K_M/Inkling-2-Mini-UD-Q4_K_M.gguf" \
    --component "$DIY_OUT/pipeline_a/component_k${K}" \
    --out "$DIY_OUT/pipeline_a/bundle_k${K}"

  # 4. Verify zero parent dependency (parent_reads == 0)
  tv compose verify --bundle "$DIY_OUT/pipeline_a/bundle_k${K}" --isolate-parent

  # 5. Copy the manifest-declared shard into a standalone directory (no relative symlinks)
  mkdir -p "$DIY_OUT/pipeline_a/standalone_k${K}"
  CHILD_GGUF="$(ls "$DIY_OUT/pipeline_a/bundle_k${K}"/*.gguf | head -n 1)"
  cp -f "$CHILD_GGUF" "$DIY_OUT/pipeline_a/standalone_k${K}/inkling2-diy-code-k${K}.gguf"
  cp -f "$MODELS_ROOT/Inkling-2-Mini-UD-Q4_K_M/mmproj-F16.gguf" \
    "$DIY_OUT/pipeline_a/standalone_k${K}/mmproj-F16.gguf"
  cp -f "$MODELS_ROOT/Inkling-2-Mini-UD-Q4_K_M/dspark-Inkling-2-Mini-Q8_0.gguf" \
    "$DIY_OUT/pipeline_a/standalone_k${K}/dspark-Inkling-2-Mini-Q8_0.gguf"

  # 6. Run bare standalone inference with DSpark speculative decoding
  tv infer --model "$DIY_OUT/pipeline_a/standalone_k${K}/inkling2-diy-code-k${K}.gguf" \
    --prompt "Write a Python function fib(n):" \
    --max-tokens 64 --temperature 0.0
done

# 6. Verify byte-exact lossless parent reconstruction from inverse delta
tv component reconstruct \
  --bundle "$DIY_OUT/pipeline_a/bundle_k64" \
  --out "$DIY_OUT/pipeline_a/reconstructed_parent.gguf"
shasum -a 256 \
  "$MODELS_ROOT/Inkling-2-Mini-UD-Q4_K_M/Inkling-2-Mini-UD-Q4_K_M.gguf" \
  "$DIY_OUT/pipeline_a/reconstructed_parent.gguf"
```

### Measured Pruning Results (Apple M5 Max, 128 GB, Metal 4, 1M Context)

| Variant | Experts / Layer | Disk Size | Size Delta | Load Time | TTFT | Text + DSpark Decode | DSpark `tok/step` | Vision (`mmproj`) Decode | Mask-vs-Physical Greedy Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Parent Baseline | 128 | `15.47 GiB` | `0.0%` | `2267.6 ms` | `262.9 ms` | `116.52 tok/s` | `3.15` | — | baseline |
| `standalone_k96` | 96 | `12.00 GiB` | `-22.4%` | `2291.5 ms` | `182.1 ms` | `106.65 tok/s` | `2.86` | `75.64 tok/s` | **100% exact** |
| `standalone_k64` | 64 | `8.60 GiB` | `-44.4%` | `1799.3 ms` | `162.4 ms` | `102.74 tok/s` | `2.74` | `81.78 tok/s` | **100% exact** |

Additional verification highlights:
- Aggregating all 3 loop passes rescued **129 experts** inside `loop_core` (`6..18`) that had zero hits on `pass_0` alone.
- Reconstructing the parent GGUF from `bundle_k64` matched the original `16,610,544,608`-byte file bit-for-bit (`SHA-256` identical).

---

## Step 3: Variable Loop Depth and Live `tv-compose/v1` Overlays

### 3.1 Variable Loop Depth (`36L / 48L / 60L` With Zero Extra Weights)

Because `Inkling-2-Mini` defaults to `FixedDepth`, overriding loop passes without opt-in fails closed with exit code `16`. Enabling `TV_INKLING2_ALLOW_VARLOOP_OVERRIDE=1` lets you trade latency for reasoning depth on the exact same weight file (DSpark, which is trained for 48L, is automatically disabled when `passes != 3`):

```sh
for PASSES in 2 3 4; do
  TV_INKLING2_LOOP_PASSES="$PASSES" \
  TV_INKLING2_ALLOW_VARLOOP_OVERRIDE=1 \
  TV_INKLING2_NO_DSPARK=1 \
  tv infer --model "$MODELS_ROOT/Inkling-2-Mini-UD-Q4_K_M/Inkling-2-Mini-UD-Q4_K_M.gguf" \
    --prompt "A train travels 120 km in 1.5 hours and then 80 km in 1 hour. What is its average speed?" \
    --max-tokens 64 --temperature 0.0
done
```

| Loop Passes | Effective Layers | Code TTFT | Code Decode (AR) | Reasoning TTFT | Reasoning Decode (AR) | Observed Behavior |
|---:|---:|---:|---:|---:|---:|---|
| `2` | `36L` | `232.4 ms` | `99.34 tok/s` | `262.1 ms` | `98.73 tok/s` | Fastest, underfits multi-step reasoning |
| `3` | `48L` | `276.7 ms` | `75.15 tok/s` | `325.8 ms` | `74.50 tok/s` | Official balanced default |
| `4` | `60L` | `322.8 ms` | `60.29 tok/s` | `375.9 ms` | `60.04 tok/s` | Produces step-by-step structured derivations without extra weights |

### 3.2 Declarative Overlays and Zero-Reload Hot-Swap

Validate a `tv-compose/v1` overlay offline, then stage, activate, and roll back live over HTTP without reloading the base model:

```sh
# Offline static validation
tv compose validate \
  --spec "$DIY_OUT/pipeline_b/overlay1_readonly_tap.json"
```

Verified overlay measurements on `standalone_k96` (`12.0 GiB`):
- **Read-only tap overlay** (tapping `loop.pass_end@L17:p0/p1/p2` and `epilogue.post_mix_norm@L23:p0`): captured all 4 tensors with **`0.000e0` max logit diff** across all `200,058` vocabulary logits.
- **Zero-initialized gated writeback overlay**: `gate = 0.0` produced `0.000e0` diff; `gate = 0.05` produced deterministic finite delta `0.052892`.
- **Live HTTP hot-swap** (`/v1/tensvode/compose/{status,stage,activate,rollback}`): staged and activated Overlay 1 (gen 1) and Overlay 2 (gen 2) while serving live `/v1/chat/completions` traffic (`125.14 tok/s`, HTTP `200`, `0` base reloads), then rolled back cleanly via compare-and-swap to `base-g0` (gen 3).

---

## Step 4: Frozen-Base Recovery Training, Blind Evaluation, and Modular Handoff

Direct training on bare GGUF files is unsupported and fails closed (`exit 2` / `exit 59`). Recovery training binds to the immutable SafeTensors base (`Inkling-2-Mini-Base`, `NVFP4`), verifies its canonical SHA-256 digest before and after training, and updates only lightweight LoRA adapters.

### 4.1 Recovery Training and Bit-Exact `TVCKPT17` Resume

```sh
K96="$DIY_OUT/pipeline_a/standalone_k96/inkling2-diy-code-k96.gguf"
K64="$DIY_OUT/pipeline_a/standalone_k64/inkling2-diy-code-k64.gguf"

# Full 6-step recovery run on K=96
tv-train inkling2-recover \
  --frozen-base "$MODELS_ROOT/Inkling-2-Mini-Base" \
  --pruned-model "$K96" \
  --dataset "$DIY_OUT/splits/calib_split.json" \
  --out "$DIY_OUT/pipeline_c/recover_k96_full" \
  --rank 8 --alpha 8 --steps 6 --lr 0.0005 --seed 42 --max-tokens 192

# Verify bit-exact 3 + 3 checkpoint resume via TVCKPT17
tv-train inkling2-recover \
  --frozen-base "$MODELS_ROOT/Inkling-2-Mini-Base" \
  --pruned-model "$K96" \
  --dataset "$DIY_OUT/splits/calib_split.json" \
  --out "$DIY_OUT/pipeline_c/recover_k96_part1" \
  --rank 8 --alpha 8 --steps 3 --lr 0.0005 --seed 42 --max-tokens 192 \
  --save-ckpt "$DIY_OUT/pipeline_c/k96_step3.tvckpt17"

tv-train inkling2-recover \
  --frozen-base "$MODELS_ROOT/Inkling-2-Mini-Base" \
  --pruned-model "$K96" \
  --dataset "$DIY_OUT/splits/calib_split.json" \
  --out "$DIY_OUT/pipeline_c/recover_k96_resumed" \
  --rank 8 --alpha 8 --steps 3 --lr 0.0005 --seed 42 --max-tokens 192 \
  --resume-ckpt "$DIY_OUT/pipeline_c/k96_step3.tvckpt17"
```

The split `3 + 3` resume reproduced IEEE-754 step loss bits identically and emitted the exact same `adapter_sha256` as the continuous 6-step run, while keeping the frozen SafeTensors base digest unchanged.

### 4.2 Zero-Shared-Memory Fresh Subprocess Blind Evaluation

Every candidate arm is reloaded from disk in a separate OS process and evaluated once against `sealed_holdout_split.json` (including executing generated Python code in `python3` and validating structured JSON outputs):

```sh
HOLDOUT="$DIY_OUT/splits/sealed_holdout_split.json"

tv-train inkling2-blind-eval --model "$MODELS_ROOT/Inkling-2-Mini-UD-Q4_K_M/Inkling-2-Mini-UD-Q4_K_M.gguf" \
  --split "$HOLDOUT" --arm parent_baseline --out "$DIY_OUT/pipeline_c/blind_parent.json"

tv-train inkling2-blind-eval --model "$K96" \
  --split "$HOLDOUT" --arm k96_unrecovered --out "$DIY_OUT/pipeline_c/blind_k96_unrec.json"

tv-train inkling2-blind-eval --model "$K96" \
  --lora "$DIY_OUT/pipeline_c/recover_k96_full/inkling2_lora_adapter.tvilora" \
  --split "$HOLDOUT" --arm k96_recovered --out "$DIY_OUT/pipeline_c/blind_k96_rec.json"
```

### Smoke Checks vs. Family-Grouped Blind Evaluation

`tv-train inkling2-blind-eval` separates the built-in sandboxed `2+2` Python/JSON smoke check (`eval_kind: "fixed_smoke_not_blind_split"`, `production_ready: false`) from formal family-grouped blind evaluation via `--blind-tasks <tasks.jsonl>` (which reports Wilson 95% confidence intervals per family and executes model code in an isolated, resource-limited subprocess).

Also distinguish the three distinct serving paths and never combine throughput from one path with quality from another:
- **Bare `K=96` GGUF** (no LoRA): runs with DSpark speculative decoding (`106.65 tok/s` measured on M5 Max).
- **Recovered `K=96` GGUF + LoRA** (`TV_INKLING2_LORA=<adapter.tvilora>`): routes through the Metal LoRA logits path (bypassing DSpark) to apply recovery weights.
- **128-expert fused `TVQPACK v5`** (`Group32Q4` actual blocks): single-backbone serving with auto-mounted embedded JEV head, `layer=17 pass=2` writeback, and `POST /v1/forecasts` (`predict_only` / `shadow` / `adaptive` / `adaptive_writeback`).

### 4.3 Teacher-Student KL Handoff and Unseen Subnet Extraction

```sh
tv-train recover --student "$K96" \
  --teacher "$MODELS_ROOT/Inkling-2-Mini-UD-Q4_K_M/Inkling-2-Mini-UD-Q4_K_M.gguf" \
  --recipe "$DIY_OUT/pipeline_c/recover_recipe.json" \
  --out "$DIY_OUT/pipeline_c/recover_run"

tv-train handoff --run "$DIY_OUT/pipeline_c/recover_run" \
  --evidence "$DIY_OUT/pipeline_c/handoff_evidence.json" \
  --out "$DIY_OUT/pipeline_c/handoff_bundle"

(cd "$DIY_OUT/pipeline_c/handoff_bundle" && shasum -a 256 -c checksums.sha256)

tv-train modular --handoff "$DIY_OUT/pipeline_c/handoff_bundle" \
  --recipe "$DIY_OUT/pipeline_c/modular_recipe.json" \
  --out "$DIY_OUT/pipeline_c/modular_out"
```

---

## Step 5: Full-Duplex Serving (`WebSocket` + `QUIC`/`WebTransport`), `json_schema`, and Self-Improving Trajectory Ingest

Launch the customized `K=96` model with HTTP/SSE, RFC 6455 WebSocket (`/v1/realtime`), QUIC + HTTP/3 WebTransport (`/v1/realtime/wt`), `mmproj` vision support, and non-blocking `prx-trajectory-v1` recording:

```sh
tv serve \
  --model "$DIY_OUT/pipeline_a/standalone_k96/inkling2-diy-code-k96.gguf" \
  --host 127.0.0.1 --port 18080 \
  --enable-ws --enable-quic --enable-webtransport \
  --trajectory-out "$DIY_OUT/pipeline_d/prx_trajectories.jsonl"
```

### Verified Live Serving Capabilities

1. **Strict OpenAI Structured Outputs (`response_format: json_schema`)**:
   - Schemas using `$defs`, `$ref`, `anyOf`, `enum`, `minimum`/`maximum`, and `additionalProperties: false` return HTTP `200` with 100% schema-valid JSON (`65.71 tok/s` on `standalone_k96`).
   - Unsupported keywords (such as `not`) fail closed with HTTP `400` (`invalid_request_error`).
2. **Full-Duplex QUIC + WebSocket + `mmproj` Vision + `< 20 ms` Barge-In Rollback**:
   - `SessionReady` advertises `max_context_tokens: 1048576` and `modalities.video_in: true`.
   - Video/image frames sent over per-frame QUIC unidirectional streams are encoded live through the sibling `mmproj-F16.gguf`.
   - Sending `ControlInterrupt` mid-generation completed in **`15.43 ms`** (`< 20 ms` target), restoring the O(1) GPU KV/SConv prefix state and matching a fresh WebSocket recomputation **10/10 tokens (100% exact)**.
3. **Redacted Self-Improving Trajectory Loop (`tv-train ingest`)**:
   - Live requests emit `prx-trajectory-v1` JSONL records plus an incremental SHA-256 `.manifest.json` with Bearer/`tvk_` secrets redacted and raw media payloads stripped.
   - Writing trajectories into any `sealed_holdout` path fails closed with exit code `32`.
   - Ingest directly into the next training cycle:

```sh
tv-train ingest \
  --dataset "$DIY_OUT/pipeline_d/prx_trajectories.jsonl" \
  --manifest "$DIY_OUT/pipeline_d/prx_trajectories.jsonl.manifest.json" \
  --training-only
```

---

## Step 6: Single-Backbone `Inkling-2 + JEV` Fusion into Standalone `TVQPACK v5`

Starting in `v0.6.0`, when starting from a HuggingFace SafeTensors `Inkling-2-Mini` base checkpoint (note: direct LoRA/SFT/QAT on bare `.gguf` files is rejected fail-closed), you can fuse Stage 0–4 post-training, the 16D `JevMoRDecisionHead`, and the `layer=17 pass=2` `ZeroInitGatedWriteback` gate into one self-contained `TVQPACK v5` (`Group32Q4`) directory that boots directly in `tv serve` without any external `--jev-head` bundle:

```sh
# Train SFT -> Stage 2b JEV/writeback -> GRPO/DPO -> per-group-32 STE QAT and export TVQPACK v5
tv-train inkling2-pilot \
  --model "$MODELS_ROOT/Inkling-2-Mini-Base" \
  --data-dir ./pilot_data \
  --out "$DIY_OUT/fused_pilot" \
  --steps 4 --qat-steps 2 --rank 8 --lr 5e-4

# Verify zero parent reads (parent_reads == 0) and 3-way writeback ablation in a fresh process
tv-train inkling2-pilot \
  --verify-tvqpack "$DIY_OUT/fused_pilot/tvqpack" \
  --head-bundle "$DIY_OUT/fused_pilot/jev_head_bundle"

# Serve standalone (embedded JEV head and writeback auto-mount; no --jev-head required)
tv serve \
  --model "$DIY_OUT/fused_pilot/tvqpack" \
  --require-real-model \
  --host 127.0.0.1 --port 18080 \
  --kv-cache-dir "$DIY_OUT/ssd_kv" --kv-cache-max-mib 256
```

---

## Automated End-to-End Runner and Artifact Retention

To reproduce the complete workflow on your own local models:

```sh
MODELS_ROOT=/path/to/models DIY_OUT=./diy-out/inkling2-mini \
  scripts/run_inkling2_diy_pipeline.sh --wave all
```

### Which Artifacts to Keep After Running

- **Keep for daily deployment**: `standalone_k96/` (`12.0 GiB` bare GGUF + `mmproj` + `dspark` for speculative throughput; mount `TV_INKLING2_LORA` separately when running the recovered logits path) or the 128-expert fused `TVQPACK v5` package when deploying embedded JEV forecasting and writeback.
- **Keep for zero-cost reasoning boost**: `varloop` (`passes = 4`, `60L`) and `tv-compose/v1` overlay configs — zero extra model storage while unlocking step-by-step reasoning and live head hot-swaps.
- **Clean up intermediate verification bundles**: `bundle_k96/`, `bundle_k64/`, and `standalone_k64/` (unless you plan to run a full-scale domain recovery pass on `K=64`) can be removed after reconstruction verification to reclaim ~40 GiB of disk space.

For multi-GPU NVIDIA CUDA post-training (NCCL DDP BF16 LoRA SFT, 16D `JevMoRDecisionHead`, parallel GRPO/DPO, 2-bit cuBLAS `TVQPACK` QAT, and signed `tv-release-approval-v1` workflows), see [POST_TRAINING_AND_DIY_PIPELINE.md](POST_TRAINING_AND_DIY_PIPELINE.md).

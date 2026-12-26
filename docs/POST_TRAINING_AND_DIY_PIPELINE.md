# GPU Post-Training, Decision Heads & Model DIY Pipeline

This guide covers Tensvode's end-to-end post-training, unified stream-training, native composite assembly, quantization recovery, and Mixture-of-Experts (MoE) customization pipeline using `tv` and `tv-train` under the mandatory **1M-token (`1,048,576`) context baseline**.

All sections below separate **hardware-measured results** (executed on physical Apple Silicon GPUs, CPUs, and NVIDIA H100/V100/RTX GPUs) from **compile- and unit-verified backends** awaiting physical target GPU measurement.

---

## 1. Prerequisites & Build

Build release binaries for CUDA, ROCm, or Apple Silicon Metal (requires Rust `1.100.1`):

```sh
# NVIDIA Linux (Zero-SDK: dynamically loads libcuda, libnvrtc, libcublas, libcublasLt, libnccl)
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu cuda quic"
cargo build --release --locked -p tensvode-trainer-cli --no-default-features --features "cpu cuda"

# AMD ROCm Linux (dynamically loads libamdhip64, libhiprtc, librccl; requires /dev/kfd for GPU runs)
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu rocm"
cargo build --release --locked -p tensvode-trainer-cli --no-default-features --features "cpu rocm"

# Apple Silicon macOS
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu metal quic"
cargo build --release --locked -p tensvode-trainer-cli --no-default-features --features "cpu metal"
```

Export the `1,048,576`-token (`1M`) context baseline before running any workflow:

```sh
export TV_MAX_SEQ_LEN=1048576
export TV_ROPE_YARN=1
```

---

## 2. Unified Stream Training & Staged Native Composite Pipeline (`S0`–`S4`)

`tv-train stream` and `tv compose native` train and seal a single-trunk composite model (`tv-native-composite/v1`) uniting language generation, direct candidate selection (`C0`/`C1`), linear or `jam.predictor` successor forecasting, compute-value routing, and post-reload cascade calibration on one shared backbone owner.

### 2.1 One Mathematical Plan Across `resident`, `stream_sync`, and `stream_async`

`tv-train stream plan` compiles a `tv-stream-run/v1` specification and verified graph into two layered plans:

- **`NativeTrainPlan` (Mathematical Identity)**: Locks the graph digest, canonical `ParamCatalog` (normalizing tied/transposed parameter aliases before sharding), observation tap contracts (`loop1.raw_h1`, `epilogue.post_mix_norm`), per-task global valid denominators (`per_task_global_valid`), `PadMasked` remainder handling, AdamW hyperparameters, and deterministic `SplitMix` RNG streams.
- **`StreamPlan` (Physical Execution)**: Schedules `VisitPlan` entries, epoch-tagged `WeightLease` slots (`Free -> Loading -> Ready -> InUse -> Retiring -> Free`), fixed-offset `GradBucket` return slabs with hit bitmaps (`Reserved -> Filling -> D2H -> HostReady -> Accumulated -> Free`), and budgeted checkpointed `ReplayRecord` segments.

`resident`, `stream_sync` (single weight slot), and `stream_async` (double-buffered weight prefetch overlapped with compute and independent gradient D2H slabs) share the exact same `math_plan_digest` and commit identical parameter updates at window boundaries. All memory admission checks use checked 64-bit arithmetic and reject infeasible activation or dual-version candidate budgets before allocating device buffers. On Apple Silicon unified memory, shared CPU/GPU pages are counted once (`unique_shared_uma_bytes`) and gated by `MTLCommandBuffer` completion fences so host writes cannot touch an in-flight page before GPU completion.

### 2.2 Staged Composite Training Recipe (`S0` -> `S4`)

| Stage | Trainable Scope | Retained Baseline & Exit Invariants |
|---|---|---|
| **`S0`** | Frozen backbone; trains `C0`/`C1` choice heads, shared action projection, linear `v3` successor, and value head | Establishes pure-language retention, direct choice, and linear-only baselines with locked cost normalization and temperature. |
| **`S1`** | Loads locked `S0`; opens JAM bridge, latent/action projections, and zero-initialized residual gate | Preserves identity at step 0 via zero gate while learning non-zero historical state/action attribution; supports clean fallback to `S0`. |
| **`S2`** | Opens permitted last-two-layer JAM attention LoRA (`q/k/v/o`) under separate configs per predictor profile | Trained and stored independently for **384-D `jam-libero-small`** (6L, layers `4,5`) and **768-D `jam-robotwin-base`** (12L, layers `10,11`). |
| **`S3`** | Joint shared-backbone LoRA (or explicit supported trunk parameters) + direct choice + JAM successor + value + route + language retention | Consumes real token sequences and trajectory histories with multi-branch gradient confluence; requires an explicit physical parameter manifest (wildcards and all-frozen trunk configs are rejected from `joint` status). |
| **`S4`** | Freezes all candidate weights; fits counterfactual route policy on paired rollouts and runs post-reload cascade calibration | Locks `model_content_digest` first, fits single-pass temperature slices per `(device, quant, tap, domain, K_bucket, predictor, goal_mode, cost_spec)`, and invalidates stale calibration on any weight, quantization, or routing change. |

 Stage transitions reset optimizer moments and step counters for newly opened parameter groups (`--mode warm_start`); `--mode exact` checkpoint resume is permitted only within the same stage under an identical mathematical plan, split lock, topology, and frozen-parameter digest.

### 2.3 Action-Level Grouped GRPO with Inverse-Inclusion Importance Sampling

For multi-step agent trajectories, action-level grouped GRPO operates as an explicit opt-in stage over groups of `G` complete rollouts sampled from identical initial states:

- **Strict On-Policy Provenance**: Every sampled action must carry its candidate mask, ordering, temperature, policy generation, and finite `behavior_logp`. Greedy argmax, human-edited, approval-rewritten, fallback, or missing-`behavior_logp` records are rejected from policy-ratio updates. Groups with zero advantage variance are skipped without advancing active parameter steps.
- **Action-Level Clipped Objective & Debiased Subsampling**: The clipped ratio `exp(log pi_new - log pi_old)` is averaged across sub-decisions within each action and normalized by the original group size `G` and trajectory action count. Three sampling modes are supported: `100%` full updates, `25%` uniform action sampling, and `25%` importance sampling where action importance `|A| * (1 - p_bar) / N_actions` maps to an inclusion probability `p_incl` clamped to `[0.05, 1.0]`. Sampled actions update all constituent sub-choices weighted by `1 / p_incl` while preserving the original `(G, N_actions)` denominator, matching exact rational enumeration expectations.

### 2.4 End-to-End CLI Workflow & Standalone `tv-native-composite/v1` Sealing

```sh
# 1. Lock backbone & JAM predictor digests and build the single-trunk graph
tv compose native inspect --recipe recipe.json --out work/inputs.json
tv compose native build --recipe recipe.json --inputs work/inputs.json --out work/graph

# 2. Compile unified stream plan, run S3 joint stream training, resume if needed, and export candidate
tv-train stream plan --config run.json --graph work/graph --out work/plan.json
tv-train stream run --plan work/plan.json --run-dir work/train
tv-train stream resume --plan work/plan.json --checkpoint work/train/checkpoints --mode exact
tv-train stream export --checkpoint work/train/checkpoints --out work/candidate

# 3. Fit post-reload S4 cascade calibration and seal standalone tv-native-composite/v1 bundle
tv compose native calibrate --candidate work/candidate --split data/calibrate.json --out work/cal
tv compose native seal --candidate work/candidate --calibration work/cal --out releases/bundle-v1

# 4. Verify training lineage and offline standalone single-trunk isolation (parent_reads == 0)
tv-train stream verify --artifact releases/bundle-v1 --reference work/train/checkpoints
tv compose native verify --bundle releases/bundle-v1 --offline --require-single-trunk

# 5. Serve strictly from the sealed bundle and roll back atomically across release generations
tv serve --native-bundle releases/bundle-v1 --backend metal --strict
tv compose native rollback --root releases --expected bundle-v1 --target previous-active
```

`tv compose native seal` computes `model_content_digest` over `graph/`, `backbone/`, `heads/`, `forecast/`, and `adapters/` before binding `calibration/cascade_calibrator.json` and sealing the outer `bundle_digest` in `native.json` (which never lists itself). Symlinks, training JSONL, optimizer moments, teacher outputs, and credentials are rejected fail-closed, and `ParentRequired` / `allow_redistribution=false` metadata from extracted JAM predictors is preserved in `provenance/lineage.json`.

---

## 3. Dense SafeTensors Post-Training Pipeline (Stages 0–5)

Direct LoRA, SFT, GRPO, DPO, and QAT training require a HuggingFace SafeTensors checkpoint (bare `.gguf` inputs fail closed).

### Stage 0: Base Weight Ledger & Operator Verification

Stream-hash every weight shard and metadata file (`base_weights_sha256` and `abliteration_patch_sha256`) and run operator self-tests (`residual.ortho_project.v1` and `attn.sink_calibrate.v1` targeting `1,048,576` tokens; records `weights_applied: false` without mutating base weights on disk):

```sh
python3 deploy/phase2a/stage0_surgery_driver.py \
  --config deploy/phase2a/config/full_run_100pct.json \
  --repo . --base-model /path/to/Qwen2.5-3B-Instruct --out-dir ./out/stage0_surgery
```

### Stage 1: Multi-GPU NCCL DDP BF16 All-7-Projection LoRA SFT

Train all 7 linear projections (`q/k/v/o/gate/up/down`) across all transformer layers using live `libnccl.so.2` Data Parallelism (`--world-size 2 --dp-size 2`), writing a versioned generation directory referenced by `current_generation.json`:

```sh
tv-train sft \
  --model /path/to/Qwen2.5-3B-Instruct --dataset ./data/stage1_sft_balanced.jsonl \
  --lora-targets all --layers all --rank 64 --alpha 128.0 --steps 160 --max-seq-len 1024 \
  --lr 5e-5 --seed 42 --backend cuda --precision bf16 --grad-checkpoint \
  --world-size 2 --dp-size 2 --run-id sft-3b-ddp2 --artifact-id qwen3b-s1-lora \
  --save-ckpt ./out/stage1_sft_resume.ckpt --out ./out/stage1_sft_lora --strict
```

### Stage 2: GPU-Resident Adapter-Aligned 16D `JevMoRDecisionHead`

Extract hidden states from the Stage 1 LoRA-adapted GPU resident session (`lm_head_gemv_calls == 0`), then train, export, and verify `tv-compose-jev-v2`:

```sh
export TV_COMPOSE_REQUIRE_GPU=1
ADAPTER_DIR=./out/stage1_sft_lora/gen_00000160_...

tv-train compose extract --model /path/to/Qwen2.5-3B-Instruct --adapter "$ADAPTER_DIR" \
  --steps ./data/stage2_jev_decision_steps.jsonl --out ./out/stage2_jev/features
tv-train compose train --model /path/to/Qwen2.5-3B-Instruct --adapter "$ADAPTER_DIR" \
  --features ./out/stage2_jev/features --spec ./out/stage2_jev/train_spec.json \
  --jev-mor --export-readout ./out/stage2_jev/readout --out ./out/stage2_jev/head_cand
tv-train compose export --candidate ./out/stage2_jev/head_cand \
  --model /path/to/Qwen2.5-3B-Instruct --out ./out/stage2_jev/exported --strict
tv-train compose verify --bundle ./out/stage2_jev/exported --reference ./out/stage2_jev/head_cand \
  --model /path/to/Qwen2.5-3B-Instruct --out ./out/stage2_jev/verify_receipt.json
```

### Stage 3: Parallel Dual-GPU GRPO & DPO

Run evidence-gated GRPO (`tv-evidence-v1`) on GPU 0 and frozen-reference DPO on GPU 1 concurrently:

```sh
CUDA_VISIBLE_DEVICES=0 tv-train grpo --evidence ./data/stage3_grpo_evidence.jsonl \
  --model /path/to/Qwen2.5-3B-Instruct --dataset ./data/stage3_grpo_trajectories.jsonl \
  --lora-targets all --layers all --rank 32 --alpha 64.0 --steps 32 --max-seq-len 512 \
  --lr 3e-5 --beta-kl 0.04 --clip-delta 0.2 --seed 42 --backend cuda --precision bf16 \
  --grad-checkpoint --run-id rl-grpo --artifact-id qwen3b-grpo-lora --out ./out/stage3_rl/grpo_lora &

CUDA_VISIBLE_DEVICES=1 tv-train dpo --model /path/to/Qwen2.5-3B-Instruct \
  --dataset ./data/stage3_dpo_pairs.jsonl --lora-targets all --layers all --rank 32 --alpha 64.0 \
  --steps 24 --max-seq-len 512 --lr 3e-5 --beta 0.1 --seed 42 --backend cuda --precision bf16 \
  --grad-checkpoint --run-id rl-dpo --artifact-id qwen3b-dpo-lora --out ./out/stage3_rl/dpo_lora --strict &
wait
```

### Stage 4 & Stage 5: 1M Calibration, 2-Bit `TVQPACK` QAT, Serving & Signed Release Approval

```sh
tv quant calibrate --source /path/to/Qwen2.5-3B-Instruct \
  --splits ./data/stage4_calib_splits.json --out ./out/stage4_quant/calib_stats.json --offline

tv-train quant-recover --base-model /path/to/Qwen2.5-3B-Instruct --base-source locked-safetensors \
  --bits 2 --group-size 128 --lora-rank 16 --steps 16 --eval-mode subprocess-disk \
  --timeout-secs 1800 --backend cuda --out ./out/stage4_quant/qat_3b

TV_MAX_SEQ_LEN=1048576 TV_ROPE_YARN=1 TV_JEV_HEAD_PATH=./out/stage2_jev/exported \
tv serve --model /path/to/Qwen2.5-3B-Instruct --adapter "$ADAPTER_DIR" \
  --host 127.0.0.1 --port 18080 --enable-ws --enable-quic

tv-train bootstrap --outcomes ./out/stage5_verify/paired_outcomes.jsonl \
  --run-id release-run-01 --commit <git-sha> --scope blind_eval \
  --iterations 2000 --seed 42 --min-delta-pp 10.0 --min-clusters 20 --out ./out/stage5_verify/evidence

tv-train release-approve --evidence-dir ./out/stage5_verify/evidence/release-run-01 \
  --candidate "$ADAPTER_DIR" --base-model /path/to/Qwen2.5-3B-Instruct \
  --out ./out/stage5_verify/tv_release_approval_v1.json --secret "$TV_RELEASE_HMAC_SECRET" \
  --issuer release-authority --domain prod-1m --expected-generation 160 --ttl-secs 86400
```

---

## 4. Single-Backbone `Inkling-2 + JEV` Fusion & MoE Pruning

`tv-train inkling2-pilot` executes the Looped-MoE fusion workflow on a HuggingFace SafeTensors `thinkingmachines/Inkling-2-Mini` checkpoint (`128` routed experts, `24` physical / `48` effective looped layers) and exports a standalone **`TVQPACK v5` (`Group32Q4`, `tvq.inkling2.mixed_q4g32_ste_v1`)** bundle with embedded `JevMoRDecisionHead` and `layer=17 pass=2` `ZeroInitGatedWriteback`:

```sh
tv-train inkling2-pilot --model /path/to/thinkingmachines-Inkling-2-Mini \
  --data-dir ./pilot_data --out ./pilot_out --steps 4 --qat-steps 2 --rank 8 --lr 5e-4

tv-train inkling2-pilot --verify-tvqpack ./pilot_out/tvqpack --head-bundle ./pilot_out/jev_head_bundle

tv serve --model ./pilot_out/tvqpack --require-real-model --host 127.0.0.1 --port 18080 \
  --enable-ws --enable-quic --enable-webtransport --kv-cache-dir ./ssd_kv --kv-cache-max-mib 256
```

For physical MoE expert pruning (`128E -> k96 / k64`) on `Inkling-2-Mini` GGUF (`parent_reads == 0`, reversible reconstruction), use `tv component profile`, `tv component select`, and `tv component materialize` (see [MODEL_DIY_GUIDE.md](MODEL_DIY_GUIDE.md)).

### Hardware-Verified `Inkling-2-Mini` Fusion & MoE Materialization Summary

| Verification Item | Hardware | Measured Result |
|---|---|---|
| Fused `TVQPACK v5` Reload & Fidelity | H100 NVL 94 GB (`123edbd`) | `18.81 GiB` disk, `17.0 GiB` VRAM / `19.7 GiB` RSS, `RMSE = 0.00196` (`KL = 0.0015`), `parent_reads = 0` |
| 3-Way Writeback Ablation & Chat (`8/8`) | H100 NVL 94 GB (`123edbd`) | `ablation_passed = true` (`alpha = 0.3307`), **`12.94 tok/s`** avg (`9.32×` vs CPU), `0` padding leaks |
| `/v1/decisions` & Lease-Safe SSD-KV | H100 NVL 94 GB (`123edbd`) | **`p50 = 3.71 ms / p95 = 4.04 ms`** (`10/10` probes); **`5.64×`** SSD-KV cold→warm (`eviction_skips_active_lease = 1`) |
| Standalone `128E -> k96 / k64` Pruning | H100 PCIe 80 GB (1M ctx) | `16.61 -> 12.91 / 9.21 GB` (`-22.3% / -44.6%`), `parent_reads = 0`, 100% parity, `62.83 / 62.02 tok/s` decode |
| L1-Tiled Parallel LoRA Weight Merge | Apple M2 Max (12 cores) | `857.4 ms ->` **`29.1 ms`** (**`29.5×`** speedup on `2048×11008`, `r=64`), `0` ULP bit-exact vs scalar `f64` |
| Dense Multi-GPU NCCL DDP LoRA SFT | 2× H100 PCIe (`Qwen2.5-3B`) | `81,120` AllReduces (`0.000e0` rank diff), loss `5.6355 -> 0.1200` (`17.47 min`); earlier JEV/RL/QAT rows superseded pending clean re-run on disjoint family splits |

---

## 5. Current Scope Boundaries (Hardware-Verified vs. Pending)

| Capability | Status | Details |
|---|---|---|
| **1M (`1,048,576`) Context Baseline vs. Host Memory Boundaries** | **Enforced Globally** | All models, plans, and `/v1/models` endpoints default to `1,048,576` tokens (`TV_MAX_SEQ_LEN=1048576`). Single-host 32 GiB RAM systems enforce checked admission budgets, paged KV growth (`4,096`-token chunks), and lease-protected SSD-KV paging rather than silently lowering the 1M baseline; full 1M online `Inkling-2` prefill awaits batched prefill GEMM kernels. |
| **CPU & Apple Silicon Metal Stream Training (`tv-train stream`)** | **Hardware-Measured (CPU & Apple Silicon Metal)** | Verified FP64/FP32 central-FD VJP parity across `resident`, `stream_sync`, and `stream_async`, single-count UMA byte accounting (`unique_shared_uma_bytes`), `MTLCommandBuffer` completion-fence protection, and explicit blit copy accounting on Apple Silicon GPUs. |
| **NVIDIA CUDA Stream VJP, AMD ROCm HIP Stream VJP & Multi-GPU `NCCL`/`RCCL` Stream Collectives** | **Compile & Unit-Verified (Pending Target GPU Measurement)** | CUDA 3-timeline stream VJP (`d_gamma`, scatter-add, LoRA, gated bridge, chunked CE, `SM70` BF16 rejection), ROCm HIP stream VJP (`--features "cpu rocm"`, `hipMemcpyAsync` checks, wave32/wave64 reductions), and multi-rank sharded/empty-rank reducers pass all host RNE, precision-gate, and negative-control suites; physical V100/Ampere+, AMD MI300X+, and 2/4-GPU NCCL/RCCL runs are required before hardware certification. |
| **Native cuBLASLt FP8 E4M3 Prefill (`TV_CUDA_QUANT=fp8`)** | **Compile & Unit-Verified (Pending Live SM89/SM90 Benchmark)** | Host ABI, dispatch-gate (`TV_CUDA_REQUIRE_FP8_TC=1`), and numerical reference tests pass (`cosine > 0.997`); live SM89/SM90 throughput measurement is pending. |
| **Direct Training on Bare `.gguf` Weights & Non-Commercial Research Fixtures** | **Unsupported / Isolated (Fail-Closed)** | Direct LoRA/SFT/RL training on `.gguf` files fails closed (use SafeTensors sources). External non-commercial research reference formats are isolated in dedicated reference importers and never bundled into redistributable releases. |

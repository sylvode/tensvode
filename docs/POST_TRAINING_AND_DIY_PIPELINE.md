# GPU Post-Training, Decision Heads & Model DIY Pipeline

This guide covers Tensvode's end-to-end post-training, quantization recovery, and Mixture-of-Experts (MoE) customization pipeline using `tv` and `tv-train` under the mandatory **1M-token (`1,048,576`) context baseline**.

All tables below separate **hardware-measured results** (verified on physical NVIDIA H100 and Apple Silicon GPUs) from **compile- and unit-verified features** awaiting physical GPU measurement.

---

## 1. Prerequisites & Build

Build release binaries with Zero-SDK CUDA on Linux or Metal on macOS (requires Rust `1.100.1`):

```sh
# NVIDIA Linux (Zero-SDK: dynamically loads libcuda, libnvrtc, libcublas, libcublasLt, libnccl)
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu cuda quic"
cargo build --release --locked -p tensvode-trainer-cli --no-default-features --features "cpu cuda"

# Apple Silicon macOS
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu metal quic"
cargo build --release --locked -p tensvode-trainer-cli --no-default-features --features "cpu metal"
```

Export the 1M-token baseline before running any stage:

```sh
export TV_MAX_SEQ_LEN=1048576
export TV_ROPE_YARN=1
```

---

## 2. Dense SafeTensors Post-Training Pipeline (Stages 0–5)

Direct LoRA, SFT, GRPO, DPO, and QAT training require a HuggingFace SafeTensors checkpoint (bare `.gguf` inputs fail closed).

### Stage 0: Base Weight Ledger & Operator Verification

Stream-hash every weight shard and metadata file in the base model directory (`base_weights_sha256` and `abliteration_patch_sha256`) and run operator self-tests (`residual.ortho_project.v1` and `attn.sink_calibrate.v1` targeting `1,048,576` tokens). The generated manifest records `weights_applied: false` because this step verifies operator invariants and pins base shard identity without rewriting model weights on disk:

```sh
python3 deploy/phase2a/stage0_surgery_driver.py \
  --config deploy/phase2a/config/full_run_100pct.json \
  --repo . \
  --base-model /path/to/Qwen2.5-3B-Instruct \
  --out-dir ./out/stage0_surgery
```

### Stage 1: Multi-GPU NCCL DDP BF16 All-7-Projection LoRA SFT

Train all 7 linear projections (`q/k/v/o/gate/up/down`) across all transformer layers using live `libnccl.so.2` Data Parallelism (`--world-size 2 --dp-size 2`):

```sh
tv-train sft \
  --model /path/to/Qwen2.5-3B-Instruct \
  --dataset ./data/stage1_sft_balanced.jsonl \
  --lora-targets all --layers all \
  --rank 64 --alpha 128.0 --steps 160 --max-seq-len 1024 --lr 5e-5 --seed 42 \
  --backend cuda --precision bf16 --grad-checkpoint \
  --world-size 2 --dp-size 2 \
  --run-id sft-3b-ddp2 --artifact-id qwen3b-s1-lora \
  --save-ckpt ./out/stage1_sft_resume.ckpt \
  --out ./out/stage1_sft_lora \
  --strict
```

Multi-GPU DDP writes a versioned generation directory inside `--out` (referenced by `current_generation.json`, containing `lora_v2_weights.bin` and `tv-lora-v2-manifest.json`). Pass that exact generation directory to `--adapter` in downstream stages.

### Stage 2: GPU-Resident Adapter-Aligned 16D `JevMoRDecisionHead`

Extract hidden states directly from the Stage 1 LoRA-adapted GPU resident session (`lm_head_gemv_calls == 0`), then train, strict-export, and verify the 16-dimensional decision head (`tv-compose-jev-v2`). Pass the same `--adapter` directory to both `compose extract` and `compose train` so adapter content digests are bound into feature and head provenance, and keep `TV_COMPOSE_REQUIRE_GPU=1` consistent across all four subcommands:

```sh
export TV_COMPOSE_REQUIRE_GPU=1
ADAPTER_DIR=./out/stage1_sft_lora/gen_00000160_...

tv-train compose extract \
  --model /path/to/Qwen2.5-3B-Instruct \
  --adapter "$ADAPTER_DIR" \
  --steps ./data/stage2_jev_decision_steps.jsonl \
  --out ./out/stage2_jev/features

tv-train compose train \
  --model /path/to/Qwen2.5-3B-Instruct \
  --adapter "$ADAPTER_DIR" \
  --features ./out/stage2_jev/features \
  --spec ./out/stage2_jev/train_spec.json \
  --jev-mor \
  --export-readout ./out/stage2_jev/readout \
  --out ./out/stage2_jev/head_cand

tv-train compose export \
  --candidate ./out/stage2_jev/head_cand \
  --model /path/to/Qwen2.5-3B-Instruct \
  --out ./out/stage2_jev/exported --strict

tv-train compose verify \
  --bundle ./out/stage2_jev/exported \
  --reference ./out/stage2_jev/head_cand \
  --model /path/to/Qwen2.5-3B-Instruct \
  --out ./out/stage2_jev/verify_receipt.json
```

### Stage 3: Parallel Dual-GPU GRPO & DPO

Run evidence-gated GRPO (`tv-evidence-v1`) on GPU 0 and frozen-reference DPO on GPU 1 concurrently. In the default pipeline script, Stage 3 GRPO/DPO and Stage 4 QAT run as independent parallel outputs from the base model rather than chained into the Stage 5 serving command unless explicitly selected as the served candidate:

```sh
CUDA_VISIBLE_DEVICES=0 tv-train grpo \
  --evidence ./data/stage3_grpo_evidence.jsonl \
  --model /path/to/Qwen2.5-3B-Instruct \
  --dataset ./data/stage3_grpo_trajectories.jsonl \
  --lora-targets all --layers all --rank 32 --alpha 64.0 --steps 32 \
  --max-seq-len 512 --lr 3e-5 --beta-kl 0.04 --clip-delta 0.2 --seed 42 \
  --backend cuda --precision bf16 --grad-checkpoint \
  --run-id rl-grpo --artifact-id qwen3b-grpo-lora \
  --out ./out/stage3_rl/grpo_lora &

CUDA_VISIBLE_DEVICES=1 tv-train dpo \
  --model /path/to/Qwen2.5-3B-Instruct \
  --dataset ./data/stage3_dpo_pairs.jsonl \
  --lora-targets all --layers all --rank 32 --alpha 64.0 --steps 24 \
  --max-seq-len 512 --lr 3e-5 --beta 0.1 --seed 42 \
  --backend cuda --precision bf16 --grad-checkpoint \
  --run-id rl-dpo --artifact-id qwen3b-dpo-lora \
  --out ./out/stage3_rl/dpo_lora --strict &
wait
```

### Stage 4: 1M Calibration & Multi-Layer 2-Bit cuBLAS `TVQPACK` QAT

Calibrate per-layer sensitivity under the 1M baseline, then run 4-arm fresh-subprocess disk-reloaded 2-bit QAT (`MasterBaseline`, `UnrecoveredPtq`, `ShortBudgetControl`, `FullRecovered`):

```sh
tv quant calibrate \
  --source /path/to/Qwen2.5-3B-Instruct \
  --splits ./data/stage4_calib_splits.json \
  --out ./out/stage4_quant/calib_stats.json \
  --offline

tv-train quant-recover \
  --base-model /path/to/Qwen2.5-3B-Instruct \
  --base-source locked-safetensors \
  --bits 2 --group-size 128 --lora-rank 16 --steps 16 \
  --eval-mode subprocess-disk --timeout-secs 1800 \
  --backend cuda \
  --out ./out/stage4_quant/qat_3b
```

### Stage 5: 1M Serving, Paired Cluster Bootstrap & Signed Release Approval

Serve the adapted model with the Stage 2 16D decision head and verify the 1M context baseline, `/v1/decisions` latency, and `tv-tcp/v1` pre-judgment streaming:

```sh
TV_MAX_SEQ_LEN=1048576 TV_ROPE_YARN=1 \
TV_JEV_HEAD_PATH=./out/stage2_jev/exported \
tv serve \
  --model /path/to/Qwen2.5-3B-Instruct \
  --adapter "$ADAPTER_DIR" \
  --host 127.0.0.1 --port 18080 \
  --enable-ws --enable-quic

python3 deploy/phase2a/verify_1m_context_baseline.py \
  --url http://127.0.0.1:18080 \
  --require-1m --require-non-demo \
  --out ./out/stage5_verify/1m_baseline_receipt.json
```

After collecting paired base-vs-candidate evaluation outcomes across independent clusters, run paired bootstrap and sign a `tv-release-approval-v1` manifest:

```sh
tv-train bootstrap \
  --outcomes ./out/stage5_verify/paired_outcomes.jsonl \
  --run-id release-run-01 --commit <git-sha> --scope blind_eval \
  --iterations 2000 --seed 42 --min-delta-pp 10.0 --min-clusters 20 \
  --out ./out/stage5_verify/evidence

tv-train release-approve \
  --evidence-dir ./out/stage5_verify/evidence/release-run-01 \
  --candidate "$ADAPTER_DIR" \
  --base-model /path/to/Qwen2.5-3B-Instruct \
  --out ./out/stage5_verify/tv_release_approval_v1.json \
  --secret "$TV_RELEASE_HMAC_SECRET" \
  --issuer release-authority --domain prod-1m \
  --expected-generation 160 --ttl-secs 86400
```

---

## 3. MoE Expert Pruning & 16D Decision Head on CUDA (`Inkling-2-Mini`)

For `Inkling-2-Mini` (128 routed experts, 24 physical / 48 effective looped layers, `16.61 GB` Q4_K_M GGUF), see [MODEL_DIY_GUIDE.md](MODEL_DIY_GUIDE.md) for the full Apple Silicon workflow. On Linux CUDA hosts, 3-pass MoE profiling, standalone `k96`/`k64` materialization, 1M H100 CUDA inference, and 16D `JevMoRDecisionHead` extraction run end to end:

```sh
# 1. Real 3-pass stateful MoE profiling across all 24 physical layers
TV_INKLING2_CPU=1 tv component profile \
  --input /path/to/Inkling-2-Mini-UD-Q4_K_M.gguf \
  --split ./calib_split.json \
  --out ./out/inkling2_profile.json

# 2. Select & materialize standalone reversible k96 or k64 bundle
printf '{"target_experts": 96}\n' > ./constraints_k96.json
tv component select \
  --profile ./out/inkling2_profile.json \
  --constraints ./constraints_k96.json \
  --out ./out/selection_k96.json

TV_INKLING2_CPU=1 tv component materialize \
  --input /path/to/Inkling-2-Mini-UD-Q4_K_M.gguf \
  --selection ./out/selection_k96.json \
  --out ./out/k96_bundle

# 3. 1M-context CUDA inference on the materialized standalone GGUF
TV_MAX_SEQ_LEN=1048576 tv infer \
  --model ./out/k96_bundle/Inkling-2-Mini-UD-Q4_K_M.gguf \
  --prompt "Write a concise Rust function that validates a 64-character lowercase SHA-256 hex digest." \
  --max-tokens 128 --temperature 0.0
```

---

## 4. Hardware-Verified Results

### 4.1 Historical Dense Post-Training Progression (NVIDIA H100 80GB, Pre-Hardening Baseline)

> **Note:** The historical `Qwen2.5-1.5B` and `Qwen2.5-3B` measurements below were captured prior to separating JEV validation templates by scenario family, enabling symmetry-breaking JEV-MoR expert initialization, wiring full multi-layer DPO/GRPO/PPO updates, and persisting all intermediate multi-layer QAT tensors into sealed packages. Those accuracy, RL margin, and QAT NLL figures are superseded and pending a clean GPU re-run on the hardened codebase; SFT DDP transport, serving latency, and `Inkling-2-Mini` MoE profiling numbers below remain valid hardware measurements.

| Metric | `Qwen2.5-1.5B` (1× H100 SXM5) | `Qwen2.5-3B-Instruct` (2× H100 PCIe) |
|---|---:|---:|
| Base Parameters / Layers / LoRA Targets | `1.54B` / 28L / 196 targets | `3.09B` / 36L / 252 targets |
| Stage 1 SFT Topology & Rank | 1 GPU, `r=32`, 48 steps | **2× H100 NCCL DDP** (`81,120` AllReduces, `0.000e0` diff), `r=64`, 160 steps |
| Stage 1 Diagnostic Loss | `5.32 -> 0.24` | `5.6355 -> 0.1200` (`-97.87%`, `17.47 min`) |
| Stage 2 16D JEV-MoR Val Accuracy | Superseded (pre-split fix) | Superseded (pre-split & symmetry-breaking fix; pending re-run on disjoint families) |
| Stage 3 RL (GRPO / DPO) | Superseded (pre-objective fix) | Superseded (pre-DPO/GRPO gradient fix; pending clean GPU re-run) |
| Stage 4 2-Bit cuBLAS `TVQPACK` QAT | Superseded (pre-multilayer export fix) | Superseded (pre-full-layer persistence & FP16 RNE fix; pending re-run) |
| `POST /v1/decisions` Latency (FP16) | `p50=4.43 ms / p95=4.85 ms` (SXM5 `3.35 TB/s`) | `p50=7.91 ms / p95=9.11 ms` (PCIe `2.0 TB/s`); `tv-tcp/v1` `7.80 ms` |

### 4.2 `Inkling-2-Mini` Full 128E -> `k96` / `k64` (NVIDIA H100 PCIe 80GB, 1M Context)

| Variant | Experts / Layer | Disk Size | Isolated Reload | Logical-vs-Physical Parity | Load Time | TTFT | 1M Decode |
|---|---:|---:|---|---|---:|---:|---:|
| Parent Full 128E | 128 | `16.61 GB` | baseline | baseline | `13,211.5 ms` | `386.7 ms` | `63.07 tok/s` |
| `k96` Materialized | 96 | `12.91 GB` (`-22.3%`) | `true` (`parent_reads=0`) | `true` (100% exact) | `7,607.4 ms` | `388.4 ms` | `62.83 tok/s` |
| `k64` Materialized | 64 | `9.21 GB` (`-44.6%`) | `true` (`parent_reads=0`) | `true` (100% exact) | `6,597.8 ms` | `393.8 ms` | `62.02 tok/s` |

### 4.3 Multi-Threaded L1-Tiled LoRA Weight Merge (`Apple M2 Max`, 12 Cores)

Measured in release mode on a single `Qwen2.5-3B` MLP projection (`2048 x 11008`, `rank=64`):

| Implementation | Wall Time (1 Projection) | Speedup | Numerical Parity vs. Scalar `f64` Ref |
|---|---:|---:|---|
| Legacy single-threaded scalar (`i -> o -> k`) | `857.4 ms` | `1.0x` | baseline |
| **`merge_lora_delta_parallel` (L1-tiled, 12 threads)** | **`29.1 ms`** | **`29.5x`** | **Bit-exact (`0` ULP, identical IEEE-754 bits)** |

Control worker count with `TV_LORA_MERGE_THREADS=<n>` (defaults to `min(available_parallelism, 32)`).

---

## 5. Current Scope Boundaries (Hardware-Verified vs. Pending)

To keep release expectations clear, the following boundaries apply as of this version:

| Capability | Status | Details |
|---|---|---|
| **Native cuBLASLt FP8 E4M3 Tensor Core Prefill (`TV_CUDA_QUANT=fp8`)** | **Compile & Unit-Verified (Pending Live SM89/SM90 Benchmark)** | Dynamically loads `libcublasLt.so` (`CUDA_R_8F_E4M3 x CUDA_R_8F_E4M3`), quantizes FP32 activations on GPU with 16-row padding, executes cached `cublasLtMatmul` plans with zero weight dequantization, and fuses per-row weight scaling + bias + residual epilogue. Set `TV_CUDA_REQUIRE_FP8_TC=1` to fail closed if `libcublasLt` is missing or the GPU is pre-SM89. Host ABI, dispatch-gate, and numerical reference tests pass (`cosine > 0.997`); live H100 latency numbers will be added after the next SM90 hardware pass. |
| **Multi-Threaded L1-Tiled LoRA Merge (`merge_lora_delta_parallel`)** | **Hardware-Measured on Apple M2 Max / Compile-Verified on Linux** | Verified `29.5x` speedup and `0` ULP bit-exactness on Apple M2 Max; Linux x86_64/aarch64 multi-core startup timing will be recorded on the next GPU run. Host CPU tiled merge is used directly; GPU-side LoRA weight merging is not implemented. |
| **`tv-train inkling2-blind-eval` & `tv-train inkling2-recover`** | **Apple Silicon Metal Only** | Fails closed on Linux CUDA hosts (`requires resident Metal Inkling2 session`). Use Apple Silicon Metal for `Inkling-2-Mini` LoRA recovery and blind holdout evaluation. |
| **Direct LoRA / SFT / RL Training on `.gguf` Weights** | **Unsupported (Fail-Closed)** | Post-training requires HuggingFace SafeTensors checkpoints. Use `tv component` and `tv compose` for GGUF MoE pruning and decision heads. |

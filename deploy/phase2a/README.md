# Phase 2A Vast CUDA Pipeline Runbook

This directory provides self-contained configuration manifests and execution scripts for running the Tensvode Phase 2A post-training, JEV-MoR distillation, and low-bit QAT pipeline on NVIDIA Vast.ai CUDA GPUs.

## Mandatory 1M Context Baseline

All scripts enforce `TV_MAX_SEQ_LEN=1048576` (`1M` tokens) by default. Stage 5 (`--stage ctx1m` or `--stage 5`) verifies the running `tv serve` instance against the 1M baseline and records observed context length, J1 extended identity digests, `/v1/decisions` calibration, first-token `logprobs`, and `tv-tcp/v1` pre-judgment frames in a signed JSON receipt.

## Files

- `config/mini_pilot_10pct.json` — 10% data Mini Pilot profile for 1×–2× H100 80 GB or 2× RTX PRO 6000 96 GB.
- `config/full_run_100pct.json` — Full 100% production profile for 4× H100 80 GB with NCCL DDP (`world_size=4, dp_size=4`).
- `vast_bootstrap.sh` — Probes NVIDIA/CUDA/NVRTC/cuBLAS/NCCL libraries, compiles release `tv` (`cpu,cuda,quic`) and `tv-train` (`cpu,cuda`), runs preflight tests, and writes `bootstrap_receipt.json`.
- `stage0_surgery_driver.py` — Validates `residual.ortho_project.v1` and `attn.sink_calibrate.v1`, records immutable base SHA-256 digests, and emits `stage0_surgery_manifest.json` + `abliteration_patch.sha256`.
- `run_phase2a_pipeline.sh` — Runs Stage 0 → Stage 5 sequentially or resumes a single stage (`--stage 0|1|2|3|4|5|ctx1m`).
- `verify_1m_context_baseline.py` — Cross-process verifier for `GET /health`, `GET /v1/models`, `POST /v1/decisions` (`options` and `candidates` schemas), `POST /v1/chat/completions` & `POST /v1/completions` first-token `logprobs`, `tv-tcp/v1` (`StateTick -> JevPreJudge + ActionStreamLine`), and the 1M context baseline.

## Stage Order

1. **Stage 0 (Base Surgery)**: `residual.ortho_project.v1` (loop-aware row-norm-preserving orthogonalization) + `attn.sink_calibrate.v1` (1M context attention sink calibration).
2. **Stage 1 (8-Domain Balanced SFT)**: Multi-layer BF16 CUDA LoRA (`tv-train sft --lora-targets all --layers all --grad-checkpoint`) across code, tool calling, multilingual/voice, reasoning/long-context, desktop/mobile GUI, and authorized security.
3. **Stage 2 (JEV-MoR Distillation)**: `tv-train compose extract` → `tv-train compose train --jev-mor --export-readout` → `tv-train compose export --strict` → `tv-train compose verify`.
4. **Stage 3 (Hybrid RL)**: `tv-train grpo` on PRX `tv-evidence-v1` verifiable sandboxes (`beta_kl=0.04`) and `tv-train dpo` on preference triples, both using multi-layer BF16 CUDA LoRA.
5. **Stage 4 (Low-Bit Quantization + LoRA-QAT + dspark)**: SpinQuant (`rotation.cayley_fit.v1`), AWQ, LDLQ (`ldlq.fit_pairs.v1`), `tv quant calibrate`, `tv-train quant-recover --backend cuda --bits 2 --group-size 128`, and optional `dspark` alignment.
6. **Stage 5 (Release & 1M Gate)**: Live `tv serve --require-real-model --enable-ws --enable-quic`, `verify_1m_context_baseline.py --require-1m --require-non-demo`, and `prx research joint-regression --tv-endpoint ...` bound to all extended J1 SHA-256 digests (`--expected-base-sha256`, `--expected-compose-graph-sha256`, `--expected-jev-head-sha256`, `--expected-quant-codec`, `--expected-abliteration-patch-sha256`).

## Quick Start on a Vast CUDA Host

```bash
# 1. Bootstrap CUDA toolchain and release binaries
deploy/phase2a/vast_bootstrap.sh --work-dir /workspace/phase2a-out

# 2. Dry-run the 10% Mini Pilot pipeline to inspect every resolved command
deploy/phase2a/run_phase2a_pipeline.sh \
  --config deploy/phase2a/config/mini_pilot_10pct.json \
  --stage all \
  --base-model /workspace/models/Inkling-2-Mini-Base \
  --data-dir /workspace/phase2a-data \
  --work-dir /workspace/phase2a-out \
  --dry-run

# 3. Execute Stage 0 -> Stage 5
deploy/phase2a/run_phase2a_pipeline.sh \
  --config deploy/phase2a/config/mini_pilot_10pct.json \
  --stage all \
  --base-model /workspace/models/Inkling-2-Mini-Base \
  --data-dir /workspace/phase2a-data \
  --work-dir /workspace/phase2a-out
```

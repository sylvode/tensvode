# Tensvode Hardware Benchmarks

Authoritative, live-updated performance ledger for Tensvode. Every verified measurement is separated by workload regime (**Cold Prefill**, **L1 Prefix Cache**, **NVMe SSD KV Cache**, **Pure Autoregressive Decode**, **Speculative Decode**, and **Real-GPU Post-Training**) alongside its date, commit SHA, hardware profile, and runtime configuration. Speedup multipliers are reported **only against same-GPU, same-model baselines** (never cross-GPU ratios).

---

## Hardware Testbeds

| Machine | SoC / GPU | Unified Memory / Bandwidth | OS / Metal | Default Prefill Tile (`Inkling-2-Mini`) |
| :--- | :--- | :--- | :--- | :---: |
| **Apple M5 Max** | Apple10 GPU + Metal 4 NAX | 128 GB · 614 GB/s | macOS 26.6.2 · Metal 4.0 (`Apple10` + `Metal4`) | `B = 2048` (`metal4_nax=true`) |
| **Apple M2 Max** | Apple8 GPU | 32 GB · 400 GB/s | macOS · Metal 3.x (`Apple8`) | `B = 1024` (`metal4_nax=false`) |
| **NVIDIA Tesla V100-SXM2** | Volta `SM70` (80 SMs, FP16 HMMA) | 32 GB HBM2 · 900 GB/s | Ubuntu 22.04 · CUDA 12.4 (`nvrtc` Zero-SDK) | CUDA Graph + Split-KV + `B=64` prefill |
| **NVIDIA Tesla T4** | Turing `SM75` (40 SMs, `dp4a`/INT8) | 16 GB GDDR6 · 320 GB/s | Ubuntu 22.04 · CUDA 12.4 (`nvrtc` Zero-SDK) | CUDA Graph + Split-KV + Direct K-Quant |
| **NVIDIA A100-SXM4** | Ampere `SM80` (108 SMs, `cp.async`) | 80 GB HBM2e · 2,039 GB/s | Ubuntu 22.04 · CUDA 12.4 (`nvrtc` Zero-SDK) | CUDA Graph + Split-KV + `B=64` prefill |
| **NVIDIA GeForce RTX 3090** | Ampere `SM86` (82 SMs) | 24 GB GDDR6X · 936 GB/s | Ubuntu 22.04 · CUDA 12.4 (`nvrtc` Zero-SDK) | CUDA Graph + Split-KV + Direct K-Quant |
| **NVIDIA GeForce RTX 4090 (1× / 2×)** | Ada Lovelace `SM89` (128 SMs) | 24 GB GDDR6X · 1,008 GB/s | Ubuntu 22.04 · CUDA 12.4 (`nvrtc` Zero-SDK) | CUDA Graph + Split-KV + Multi-GPU P2P `TP=2` |
| **NVIDIA RTX 6000 Ada Generation** | Ada Lovelace `SM89` (142 SMs) | 48 GB GDDR6 · 960 GB/s | Ubuntu 22.04 · CUDA 12.4 (`nvrtc` Zero-SDK) | cuBLAS Prefill + Multi-Slot `B=32` + 35B & 16B MoE + PT-05 L4 Bwd |
| **NVIDIA H100 SXM** | Hopper `SM90` (132 SMs) | 80 GB HBM3 · 3,350 GB/s | Ubuntu 22.04 · CUDA 12.4 (`nvrtc` Zero-SDK) | cuBLAS Prefill + Multi-Slot `B=32` + 35B MoE Resident |
| **NVIDIA GeForce RTX 5090** | Blackwell `SM120` (170 SMs) | 32 GB GDDR7 · 1,792 GB/s | Ubuntu 22.04 · CUDA 12.8 (`nvrtc` Zero-SDK) | cuBLAS Prefill + Multi-Slot `B=32` + 16B MoE Resident |
| **NVIDIA RTX PRO 6000 Blackwell** | Blackwell `SM120` (188 SMs) | 96 GB GDDR7 · 1,792 GB/s | Ubuntu 22.04 · CUDA 12.8 (`nvrtc` Zero-SDK) | cuBLAS Prefill + Multi-Slot `B=32` + 35B & 16B MoE Resident |

---

## 1. Inkling-2-Mini (`26.4B UD-Q4_K_M`, 48 Effective Layers)

### Prefill & Long-Context Agent Progression (`tv serve`, OpenAI API)

Workload:
- **Short cold**: ~3.2K prompt tokens (`temp=0.0`, greedy).
- **28K cold 55-tool**: `28,050` prompt tokens with 55 JSON tool schemas (`temp=0.0`, greedy).
- **28K cached 55-tool**: `28,044` prompt tokens (`28,025` prefix-cache hit, `99.93%`) with real GPU-logits sampling (`temp=0.70`).

#### Apple M5 Max (128 GB · Metal 4 NAX)

| Metric | Pre-Wave 1 Baseline | Wave 1 (`b07d2f1`) | Wave 2 (`41f8d0e`) | Gain vs Wave 1 / Baseline |
| :--- | :---: | :---: | :---: | :--- |
| Peak Prefill (`B = 2048`) | ~650 tok/s | 1,417.4 tok/s (`1445 ms`) | **1,600.6 tok/s** (`1279.5 ms`) | **+12.9%** / **2.46x** |
| Prefill at 28K Pos (`B = 2048`) | — | 1,024.6 tok/s | **1,109.8 tok/s** | **+8.3%** |
| 28K Cold 55-Tool TTFT (`28,050` tok) | — | 25.06 s (avg 1,120 tok/s) | **22.79 s** (avg **1,231 tok/s**) | **-9.1%** (-2.27 s) |
| 28K Cached 55-Tool (`temp=0.70`) | — | 284.5 ms TTFT · 41.87 tok/s | **285.0 ms TTFT · 42.02 tok/s** | Parity + live sampling |
| 3.2K Cold (`3,236` tok, greedy) | — | — | **2.28 s TTFT · 48.84 tok/s** | `1,502.5 tok/s` first tile |

> Note: On M5 Max (`b07d2f1`), disabling Metal 4 NAX (`TV_METAL4_NAX=0`, 64x64 `simdgroup_half8x8`) measured `992.5 tok/s` at `B=2048`, confirming a **1.43x–1.61x** speedup from Metal 4 NAX + Wave 2 optimizations with bit-equivalent greedy output.

#### Apple M2 Max (32 GB · Metal 3 / Apple8)

| Metric | Pre-Wave 1 Baseline | Wave 1 (`b07d2f1`) | Wave 2 (`41f8d0e`) | Gain vs Wave 1 / Baseline |
| :--- | :---: | :---: | :---: | :--- |
| Peak Prefill (`B = 1024`) | 246 tok/s | 359.7 tok/s (`2846 ms`) | **384.0 tok/s** (`2667 ms`) | **+6.8%** / **+56.1%** |
| Prefill at 25.5K Pos (`B = 1024`) | — | 265.7 tok/s | **277.3 tok/s** (`271.9 tok/s` at 27.6K) | **+4.4%** |
| Long Cold 55-Tool TTFT | — | 91.8 s (26K, avg 283 tok/s) | **95.65 s** (28,050 tok, avg **293.3 tok/s**) | Higher avg throughput at +2K ctx |
| 28K Cached 55-Tool (`temp=0.70`) | — | 693.3 ms TTFT · 20.18 tok/s | **694.8 ms TTFT · 19.94 tok/s** | Parity + live sampling |
| 3.2K Cold (`3,236` tok, greedy) | — | — | **11.58 s TTFT · 24.17 tok/s** | `maxTPTG = 832` on Apple8 |

### Short-Context Decode & Speculative (`dspark`, M5 Max 128 GB)

| Mode | Throughput | Latency / Notes |
| :--- | :---: | :--- |
| Resident `NVFP4`/`Q8_0` + GPU `dspark` Spec (`K = 3`, Code Refactor) | **`120.40 tok/s`** | `1.78x` over AR, 100% greedy bit-exact (fits 32 GB Mac) |
| Single-CmdBuf Resident `NVFP4` + `Q8_0` Pure AR | **`76.43–79.4 tok/s`** | `149–212 ms` TTFT (`557 GB/s` LM head, `16.61 GB` footprint) |

---

## 2. Qwen4-35B-A3B (`UD-Q4_K_M` & `Swift-Qwen4-35B-A3B-Q4_K_M`)

### Wave 2 Prefill Metal 4 NAX A/B (`Swift-Qwen4-35B-A3B-Q4_K_M`, M5 Max 128 GB, `41f8d0e`)

All dense GEMMs (`tv_q4p_gemm64_q8_0/q4_0/f32`, `BM=64, BN=64, BK=32, 4-SG`) and all 8 MoE SGMM kernels (`IQ4_XS`/`Q4_K`/`Q5_K`/`Q6_K` Gate+Up and Down) run on Metal 4 NAX (`TV_METAL4_NAX=1`) vs 64x64 FP16 `simdgroup_half8x8` (`TV_METAL4_NAX=0`).

| Workload | `TV_METAL4_NAX=0` (FP16 SG-MM) | `TV_METAL4_NAX=1` (Metal 4 NAX) | NAX Speedup |
| :--- | :---: | :---: | :---: |
| ~2K Cold (`1,790` prompt tok, `48` gen) | `4.08 s` TTFT (`436.5 tok/s`) · `83.6 tok/s` gen | **`3.78 s` TTFT (`470.6 tok/s`)** · **`84.5 tok/s` gen** | **+7.8%** |
| ~8K Cold (`7,728` prompt tok, `48` gen) | `15.33 s` TTFT (`502.4 tok/s`) · `78.1 tok/s` gen | **`13.62 s` TTFT (`565.8 tok/s`)** · **`76.2 tok/s` gen** | **+12.6%** |

### Decode, MTP, Long-Context, Prefix Cache & NVMe SSD KV (M5 Max 128 GB)

| Workload | Mode / Configuration | Throughput | Latency / Notes |
| :--- | :--- | :---: | :--- |
| Code Repair (`C4`) | `UD-Q4_K_M` + `TV_QWEN4_Q4_FAST=2` + MTP/Suffix | **`212.50 tok/s`** | `4.7 ms/tok` (`189.78 tok/s` bit-exact) |
| Prose (`P1`) | `UD-Q4_K_M` + `TV_QWEN4_Q4_FAST=2` + `blk.40` MTP | **`154.19 tok/s`** | `6.5 ms/tok` (`140.91 tok/s` bit-exact) |
| 20,441-tok Context | `B = 256` FA2 + Chunk32 DeltaNet + Split-KV | **`426.03 tok/s` prefill** | **`95.16 tok/s` decode** at 20K context |
| 32K Multi-Turn Agent (27 turns) | GPU Blit Prefix Cache (L1) | **`99.8%` prefix hit** | `617 ms` TTFT at `32,063` tokens |
| Cross-Restart SSD KV (Plaintext) | NVMe Extent (`TV_QWEN4_SSD_ENCRYPT=0`) | **`7.60 GB/s` W · `10.02 GB/s` R** | `281.5 ms` cold-restart TTFT (`9.10x` speedup) |
| Cross-Restart SSD KV (Encrypted) | 8-Core ChaCha20-Poly1305 (`ENCRYPT=1`) | **`2.63 GB/s` W · `3.08 GB/s` R** | `309.2 ms` cold-restart TTFT (`8.28x` speedup) |

---

## 3. Small Dense Resident GPU Models (Apple Metal & NVIDIA CUDA)

### Apple M5 Max (128 GB · Resident Metal)

| Model | Mode | Decode Throughput | Latency |
| :--- | :--- | :---: | :---: |
| **`Qwen2.5-0.5B-Instruct`** | `Q4_0` + `INT8-KV` Resident Metal | **`502.55 tok/s`** | `43.4 ms` TTFT |
| **`SmolLM2-135M-Instruct`** | `Q4_0` + `INT8-KV` Resident Metal | **`673.95 tok/s`** | `1.5 ms/tok` |

### NVIDIA Tesla V100-SXM2-32GB (`SM70` · Zero-SDK NVRTC Resident CUDA, `040aa64`)

Compiled zero-SDK at runtime via `libnvrtc.so` (`sm_70` PTX cached on disk) with single-launch CUDA Graph decode (`graph=true`), 128-byte-coalesced split-array `Q4_0`, fused QKV, fused Gate+Up+SwiGLU, fused `down_proj` residual-add (13 → 8 kernels/layer), and 8-warp GEMV blocks:

| Model | Precision | VRAM | Stage 1 Baseline (`7359462`) | Wave 1 Graph+Q4 (`e0a464b`) | Wave 2 Fused (`040aa64`) | Latency / Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Qwen2.5-0.5B-Instruct`** | `Q4_0` | `549.5 MiB` | `159.22 tok/s` | `441.32 tok/s` | **`527.85 tok/s`** | **`20.2 ms` TTFT · `1.9 ms/tok` (3.32x)** |
| **`Qwen2.5-0.5B-Instruct`** | `FP16` | `1,226.7 MiB` | `319.68 tok/s` | `324.60 tok/s` | **`377.35 tok/s`** | `28.5 ms` TTFT · `2.7 ms/tok` (+18.0%) |
| **`SmolLM2-135M-Instruct`** | `Q4_0` | `171.5 MiB` | `299.39 tok/s` | `449.41 tok/s` | **`501.09 tok/s`** | **`10.6 ms` TTFT · `2.0 ms/tok` (+67.4%)** |
| **`SmolLM2-135M-Instruct`** | `FP16` | `355.8 MiB` | `383.89 tok/s` | `386.58 tok/s` | **`469.83 tok/s`** | `12.0 ms` TTFT · `2.1 ms/tok` (+22.4%) |
| **`Qwen2.5-1.5B-Instruct`** | `Q4_0` | `1,330.4 MiB` | — | — | **`235.43 tok/s`** | `48.7 ms` TTFT · `4.2 ms/tok` (`17*23=391`) |
| **`Qwen2.5-1.5B-Instruct`** | `FP16` | `3,446.4 MiB` | — | — | **`178.84 tok/s`** | `78.1 ms` TTFT · `551 GB/s` eff. HBM2 (`61%` peak) |

> Live `tv serve` on V100 confirmed `backend == receipt.backend == "cuda-resident"` with `is_demo=false` and sorted shard SHA-256 receipts, and `scripts/verify_rsi_j1_j2_j3.py` (`gqa_blocks.29.o_proj` LoRA on `SmolLM2-135M-Instruct`) passed all checks with byte-exact parity against Apple M5 Max Metal (`val_loss 5.1108 → 1.0986`, `ppl 165.81 → 3.00`, `rollback_exact_match=true`).

### Batched Tiled GPU Prefill A/B (`B = 64`, `1f6a4af`, Tesla V100-SXM2-32GB, ~1K Prompt)

| Model & Precision | `TV_CUDA_BATCH_PREFILL=0` TTFT | `TV_CUDA_BATCH_PREFILL=1` TTFT | Prefill Speedup | Greedy Output Parity |
| :--- | :---: | :---: | :---: | :---: |
| **`SmolLM2-135M-Instruct`** (`Q4_0`) | `12,813.4 ms` | **`374.5 ms`** | **34.2x** | 100% Bit-Exact |
| **`SmolLM2-135M-Instruct`** (`FP16`) | `12,980.5 ms` | **`851.9 ms`** | **15.2x** | 100% Bit-Exact |
| **`Qwen2.5-0.5B-Instruct`** (`Q4_0`) | `9,157.7 ms` | **`564.3 ms`** | **16.2x** | 100% Bit-Exact |
| **`Qwen2.5-1.5B-Instruct`** (`Q4_0`) | `18,732.1 ms` | **`1,394.7 ms`** | **13.4x** | 100% Bit-Exact |
| **`Qwen2.5-1.5B-Instruct`** (`FP16`) | `21,052.6 ms` | **`1,639.1 ms`** | **12.8x** | 100% Bit-Exact |

### 7-Generation NVIDIA Low-to-High CUDA Leaderboard (`SM70` → `SM120`, Zero-SDK NVRTC, `85c1ce5`)

One unified zero-SDK NVRTC CUDA resident engine (`cuda_resident` + `cuda_gguf_kquant` + `cuda_resident_tp`) verified across all 7 NVIDIA GPU architectures from entry-level Turing T4 (`$0.09/hr`) through Blackwell RTX 5090 & Hopper H100:

| NVIDIA GPU (Arch / Peak BW) | `0.5B` `Q4_0` | `1.5B` `FP16` (Eff. BW) | `1.5B` `Q4_0` / **`Q4_0Dp4a`** | `1.5B` `FP8` / `NVFP4` | `7B-Q4_K_M.gguf` (Direct K-Quant) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RTX 5090 32 GB** (`sm_120`, 1,792 GB/s) | **`1,378.62 tok/s`** | `375.67 tok/s` (`1,157 GB/s`) | `618.38` / **`748.57 tok/s`** | `429.60` / **`578.67 tok/s`** | **`193.55 tok/s`** (`4.9 GiB`, `5.8s` load) |
| **RTX 4090 24 GB** (`sm_89`, 1,008 GB/s) | **`836.54 tok/s`** | `239.03 tok/s` (`736 GB/s`, 73%) | `590.50` / **`597.68 tok/s`** | `423.04` / **`533.11 tok/s`** | **`155.42 tok/s`** (`4.9 GiB`, `2.5s` load) |
| **H100 80 GB HBM3** (`sm_90`, 3,350 GB/s) | **`616.25 tok/s`** | **`461.06 tok/s`** (**`1,420 GB/s`**) | `346.80` / **`512.53 tok/s`** | `408.02` / **`415.00 tok/s`** | **`152.73 tok/s`** (`4.9 GiB`, `5.7s` load) |
| **RTX 3090 24 GB** (`sm_86`, 936 GB/s) | **`805.81 tok/s`** | `227.96 tok/s` (`702 GB/s`, 75%) | `444.48` / **`480.71 tok/s`** | `294.29` / **`305.48 tok/s`** | **`96.51 tok/s`** (`4.9 GiB`, `4.0s` load) |
| **Tesla V100-SXM2 32 GB** (`sm_70`, 900 GB/s) | **`527.85 tok/s`** | `178.84 tok/s` (`551 GB/s`, 61%) | `235.43 tok/s` | — | — |
| **A100-SXM4 80 GB** (`sm_80`, 2,039 GB/s) | **`467.81 tok/s`** | `248.25 tok/s` (`765 GB/s`) | `225.66 tok/s` | — | — |
| **Tesla T4 16 GB** (`sm_75`, 320 GB/s) | **`235.92 tok/s`** | `85.28 tok/s` (`263 GB/s`, **82%**) | `148.26` / **`189.80 tok/s`** | `92.36` / **`109.01 tok/s`** | `17.13 tok/s` (pre-128B-vec, `4.9 GiB`) |

### Multi-Block Split-KV Long-Context Flash-Decoding A/B (`~1K` Prompt, `Qwen2.5-1.5B Q4_0`, 100% Bit-Exact)

| NVIDIA GPU | `TV_CUDA_SPLIT_KV=0` (1 block/head) | `TV_CUDA_SPLIT_KV=32` (32 blocks/head) | Speedup |
| :--- | :---: | :---: | :---: |
| **H100 80 GB HBM3** (`sm_90`) | `61.15 tok/s` (`16.4 ms/tok`) | **`434.77 tok/s`** (`2.3 ms/tok`) | **7.11×** |
| **RTX 5090 32 GB** (`sm_120`) | `116.20 tok/s` (`8.6 ms/tok`) | **`639.62 tok/s`** (`1.6 ms/tok`) | **5.50×** |
| **RTX 4090 24 GB** (`sm_89`) | `160.54 tok/s` (`6.2 ms/tok`) | **`547.60 tok/s`** (`1.8 ms/tok`) | **3.41×** |
| **RTX 3090 24 GB** (`sm_86`) | `127.63 tok/s` (`7.8 ms/tok`) | **`418.88 tok/s`** (`2.4 ms/tok`) | **3.28×** |
| **Tesla T4 16 GB** (`sm_75`) | `81.13 tok/s` (`12.3 ms/tok`) | **`138.27 tok/s`** (`7.2 ms/tok`) | **1.70×** |

### Large Sparse MoE GGUF & Multi-GPU P2P Tensor Parallelism (`TP = 2`, `85c1ce5`)

| Workload / Model | Hardware & Mode | Throughput / Latency | Verification |
| :--- | :--- | :---: | :--- |
| **`Qwen2.5-7B`** (`Q4_0Dp4a`, Sharded) | **2× RTX 4090** (`TV_CUDA_TP=2`, `PeerCopyAsync`) | **`197.07 tok/s`** (`5.1 ms/tok`, `5,987 MiB` total) | **+26.8%** vs single 4090 (`155.42 tok/s`), faster than single 5090 (`193.55 tok/s`) |
| **`Qwen2.5-1.5B`** (`Q4_0`, Sharded) | **2× RTX 4090** (`TV_CUDA_TP=2`, `PeerCopyAsync`) | **`336.33 tok/s`** (`3.0 ms/tok`, 56 AllReduces/tok) | 100% character-identical greedy parity vs `TP=1` (`56 tok -> Eos`) |
| **`Qwen2.5-1.5B`** (`FP16`, Sharded) | **2× RTX 4090** (`TV_CUDA_TP=2`, `PeerCopyAsync`) | **`231.03 tok/s`** (`4.3 ms/tok`, `3,892 MiB` total) | 100% character-identical greedy parity vs `TP=1` (`50 tok -> Eos`) |
| **`Inkling-2-Mini-UD-Q4_K_M.gguf`** (`16 GB`, 128-Expert `NVFP4`/`Q5_K`/`Q8_0` MoE) | **RTX 5090 32 GB** (`CudaGgufSlabExecutor` baseline, `85c1ce5`) | `9.17 tok/s` (`7.99 s` load, `5.47 s` TTFT) | First NVIDIA Blackwell baseline, exact `7 * 8 = 56` QA |
| **`Swift-Qwen4-35B-A3B-Q4_K_M.gguf`** (`36.1 GB`, 128-Expert Top-8 Hybrid MoE) | **H100 80 GB HBM3** (`CudaGgufSlabExecutor` baseline, `85c1ce5`) | `4.47 tok/s` (`9.43 s` load, `7.03 s` TTFT) | First NVIDIA H100 35B MoE baseline, exact `7 * 8 = 56` QA |

### NVIDIA Wave 2 Resident MoE, cuBLAS Long-Prefill & Multi-Slot Continuous Batching (`56a1c15` / `abec9d6`)

With zero-division 2D-grid `__shared__` GGML dequantization, eager cuBLAS Tensor Core prefill (`CUDA_PREFILL_MAX_CHUNK = 512`), `TV_MAX_SEQ_LEN` resident support, GPU-resident MoE executors (`cuda_inkling2`, `cuda_qwen4`), and GPU Prefix-Cache Multi-Slot Continuous Batching (`B = 1..32`):

#### Resident Sparse MoE Breakthrough (Same-GPU Speedups vs `85c1ce5` Slab Baseline)

| Model | NVIDIA GPU | Decode Throughput | TTFT | VRAM | Same-GPU Speedup vs `85c1ce5` Slab |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`Swift-Qwen4-35B-A3B-Q4_K_M`** (`36.1 GB`, 40L, 128E Top-8) | **H100 80 GB HBM3** (`sm_90`) | **`112.85 tok/s`** (`8.9 ms/tok`) | `136.1 ms` | `19.74 GiB` | **25.25x** decode (`4.47 -> 112.85`) · **51.65x** TTFT |
| **`Swift-Qwen4-35B-A3B-Q4_K_M`** (`36.1 GB`, 40L, 128E Top-8) | **RTX PRO 6000 Blackwell 96 GB** (`sm_120`) | **`135.31 tok/s`** (`7.4 ms/tok`) | `111.0 ms` | `19.74 GiB` | N/A (no same-GPU `85c1ce5` slab baseline) |
| **`Swift-Qwen4-35B-A3B-Q4_K_M`** (`36.1 GB`, 40L, 128E Top-8) | **RTX 6000 Ada 48 GB** (`sm_89`) | **`131.90 tok/s`** (`7.6 ms/tok`) | `114.8 ms` | `19.74 GiB` | N/A (no same-GPU `85c1ce5` slab baseline) |
| **`Inkling-2-Mini-UD-Q4_K_M`** (`16 GB`, 48L, 128E MoE) | **RTX 5090 32 GB** (`sm_120`) | **`115.85 tok/s`** (`8.6 ms/tok`) | `119.8 ms` | `15.83 GiB` | **12.63x** decode (`9.17 -> 115.85`) |
| **`Inkling-2-Mini-UD-Q4_K_M`** (`16 GB`, 48L, 128E MoE) | **RTX 6000 Ada 48 GB** (`sm_89`) | **`93.12 tok/s`** (`10.7 ms/tok`) | `156.4 ms` | `15.83 GiB` | N/A (`max_seq = 8192`; no same-GPU `85c1ce5` slab) |
| **`Inkling-2-Mini-UD-Q4_K_M`** (`16 GB`, 48L, 128E MoE) | **RTX PRO 6000 Blackwell 96 GB** (`sm_120`) | **`91.16 tok/s`** (`11.0 ms/tok`) | `154.2 ms` | `16.58 GiB` | N/A (`max_seq = 32768`; no same-GPU `85c1ce5` slab) |

#### `Qwen2.5-7B-Instruct-Q4_K_M` cuBLAS Prefill A/B & Multi-Slot Continuous Batching (`B = 1..32`)

| NVIDIA GPU | Short Decode (`TTFT`) | 1K Prefill `CUBLAS=0 -> 1` | 4K Prefill (`TV_MAX_SEQ_LEN=8192`) | Prefix Fork | Batch `B=1 / 8 / 16 / 32` (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RTX PRO 6000 Blackwell 96 GB** (`sm_120`) | **`184.00 tok/s`** (`6.1 ms`) | **`273.3 ms`** | **`1,969.7 ms`** (`151.35 tok/s` dec) | `0.351 ms` | `26.77 / 205.07 / 390.77 /` **`804.61`** (`30.1x`) |
| **H100 80 GB HBM3** (`sm_90`) | **`156.00 tok/s`** (`7.1 ms`) | `2,003.9 ms ->` **`265.1 ms`** (**7.56x**) | **`1,828.9 ms`** (fastest) | `0.141 ms` | `24.98 / 198.91 / 395.39 /` **`792.10`** (`31.7x`, 99.1%) |
| **RTX 5090 32 GB** (`sm_120`) | **`191.73 tok/s`** (`56.8 ms`) | `2,379.4 ms ->` **`385.3 ms`** (**6.18x**) | **`3,229.8 ms`** | `0.141 ms` | `23.62 / 177.19 / 342.70 /` **`714.66`** (`30.2x`) |
| **RTX 6000 Ada 48 GB** (`sm_89`) | **`141.64 tok/s`** (`69.1 ms`) | `2,830.1 ms ->` **`416.7 ms`** (**6.79x**) | **`3,518.3 ms`** (`111.61 tok/s` dec) | `0.218 ms` | `22.77 / 159.97 / 315.88 /` **`608.95`** (`26.7x`) |

#### Post-Training v2.1 Batch L4 Real-GPU CUDA Backward Kernel Verification (`7ad1579`, RTX 6000 Ada `sm_89`)

| Check (`PT-05` / `N01` / `N17` / `R20` / `R22`) | Hardware | Result | Measured Accuracy / Resource |
| :--- | :--- | :---: | :--- |
| Zero-SDK NVRTC compilation (`CUDA_TRAIN_BACKWARD_SM70_SOURCE`) | **RTX 6000 Ada 48 GB** (`sm_89`) | **PASS** | All 5 training backward kernels resolved (`chunked_ce`, `lora_fwd/bwd_db/bwd_da`, `adamw_step`) |
| `tv_cuda_chunked_ce_fwd_bwd` vs CPU FP64 (`[-100, 0, +100]` & masked `-1`) | **RTX 6000 Ada 48 GB** (`sm_89`) | **PASS** | `max_loss_err = 3.099e-6`, `max_grad_err = 1.709e-8`, masked row exact `0.0` |
| 100-step sustained launch + RAII `Drop` leak check (`R20`) | **RTX 6000 Ada 48 GB** (`sm_89`) | **PASS** | `0.77 ms` for 100 launches, post-Drop `nvidia-smi` VRAM = **`0 MiB`** |
| `cargo test -p tensvode-trainer-cli --features cuda` on live CUDA host | **RTX 6000 Ada 48 GB** (`sm_89`) | **PASS** | `14 passed; 0 failed` (`2.25s`) |

#### Audit v2.0 Real-GPU Multi-Layer LoRA, Racecheck & Memory-Capped Training (`6b7cba9`, `SmolLM2-135M-Instruct`)

All 30 layers × all 7 projections (`210` LoRA targets, `--grad-checkpoint`), verified on live Apple Silicon Metal (`TV-18`) and live NVIDIA Tesla V100-SXM2-32GB (`SM70`, CUDA 12.4.131, `TV-07/12/13/14/15/16/21`):

| Hardware & Workload | `2a20cfe` Same-GPU Baseline | `6b7cba9` Audit v2.0 | Same-GPU Speedup / Evidence |
| :--- | :---: | :---: | :--- |
| **Tesla V100-SXM2 32 GB** (`sm_70`) · 30L×7p (`210` LoRA, `r=8`, `--grad-checkpoint`) | `460.16 ms/step` | **`76.98 ms/step`** (`402.7 tok/s`) · resume **`73.74 ms/step`** (`420.4 tok/s`) | **6.0×–6.24×** same-GPU speedup (`TV-14` batched `XA`/`GB^T` + `TV-15` async stream); `diag_loss 3.139954 -> 0.794610 -> 0.166800`, `peak_vram = 567.9 MiB`, `host_rss = 905.9 MiB`, `verify max_abs_diff = 0.0` |
| **Apple M5 Max** (Metal 4) · 30L×7p (`210` LoRA, `r=4`, `--grad-checkpoint`) | CPU-only | **`61.01 ms/step`** (`508.1 tok/s`) · resume **`60.74 ms/step`** (`510.4 tok/s`) | Native FP32 Metal backend (`TV-18`, 17 MSL kernels); `diag_loss 3.139954 -> 1.748335 -> 0.744036`, `peak_vram = 549.5 MiB`, `verify max_abs_diff = 0.0` |
| **Tesla V100-SXM2 32 GB** (`sm_70`) · `compute-sanitizer --tool racecheck` (`TV-07`) | — | **`0 hazards (0 errors, 0 warnings)`** | Boundary lengths `S=63,64,65,127,128,129`, `rank=4,8,16,32` Flash GQA + batched LoRA vs CPU FP64 (`< 1e-4`) |
| **Tesla V100-SXM2 32 GB** (`sm_70`) · `TV-16` Budgeted CE (`4 MiB` vs `256 MiB`) & `TV-12` `tv-head-v1` | — | **Bit-exact SFT** (`2.410030 -> 0.767000`, `l2=8.530103`) · DPO (`0.693147 -> 0.000044`) | `tv-head-v1` directly verified (`max_abs_diff=0.0`) & evaluated: `val_loss 1.6661 -> 0.4384` (`ppl 5.29 -> 1.55`) |
| **Tesla V100-SXM2 32 GB** (`sm_70`) · `vast_v100_verify.sh` (`TV-21`) | — | **`703.31 tok/s`** FP16 · **`764.20 tok/s`** Q4_0 · `last-2×7` LoRA **`8.01 ms/step`** (`3,058.9 tok/s`) | All J1/J2/J3 checks passed (`val_loss 4.7751 -> 3.8079`, `rollback_exact_match=true`) |

#### Engineering A/B Verification: 1M Default Baseline, Shared-Base Hot-Swap, Long-Context NIAH & 151K-Vocab LoRA (`a49ac3c`)

| Hardware & Experiment | Before (`ea433db`) | After (`a49ac3c`) | Verified Gain / Evidence |
| :--- | :---: | :---: | :--- |
| **Apple M5 Max** · Zero-Env Default `context_length` (`SmolLM2-135M`, `Swift-Qwen4-35B`) | `32,768` (HF) / `500,000` (GGUF) | **`1,048,576` (`1M`)** across all resident backends | Default 1M context baseline with zero env vars |
| **Apple M5 Max** · `Inkling-2-Mini-UD-Q4_K_M` (`1M` ctx) Long-Context NIAH | — | `17.6K`: `1,326.4 tok/s` (`68.1` dec) · `70K`: `939.3 tok/s` (`41.3` dec) · **`139,886` tok (`140K`)**: **`615.6 tok/s`** (`25.6` dec, `31.1 GiB RSS`) | 100% exact needle retrieval (`TV-INK-8841`, `TV-INK-3297`, `TV-INK-6419`); `~81.1 KB/tok` KV growth |
| **Apple M5 Max** · `Swift-Qwen4-35B-A3B` (`1M` ctx) + `enable_thinking: false` | `17*23 -> "39"`, `21K NIAH -> ""` (consumed by `<think>`) | `17*23 -> "391"` (`847 ms`) · **`18,973` tok NIAH**: **`TV-QW4-8105`** (`41.53 s`, exact hit); `83.8K` decode **`42.02 tok/s`** (`+0.96 GiB` RSS over `+62.8K` tok = **`16.0 KB/tok`**) | `enable_thinking` & `chat_template_kwargs.enable_thinking` verified live |
| **Apple M5 Max** · 53× Signed Live HTTP Hot-Swap (`SmolLM2-135M`, `TV_REQUIRE_RELEASE_APPROVAL=1`) | `2,022.9 ms` p50 · `4,377.4 MiB` RSS | Cold **`252.7–827.1 ms`** (`2.5×–8.0×`) · Warm **`50.66 ms` p50 (`39.9×`)** · Rollback **`0.30 ms`** | `rss_samples`: `4132.1 -> 4132.2 MiB` (`0.1 MiB` drift across 55 gens, `bit_exact_rollback=true`) |
| **Tesla V100-PCIE 32 GB** (`sm_70`, CUDA 12.4) · Zero-Env 1M + 53× Signed Hot-Swap + `--racecheck` | — | Zero-env **`1,048,576`** (`cuda-resident`) · Cold 210t LoRA **`43.8 ms`** · Warm **`44.31 ms` p50** · Rollback **`0.73 ms`** | `rss_samples`: `2305.5 -> 2305.5 MiB` (**`0.0 MiB` drift** across 55 gens), `bit_exact_rollback=true`, `vast_v100_verify.sh --racecheck` PASS |
| **Apple M5 Max** · `Qwen2.5-0.5B` (151,936 vocab, 168 LoRA targets) + `NF4 QLoRA` (`SmolLM2-135M`) | `host_rss_bytes=unknown` | `Qwen2.5-0.5B` `CE=32M` vs `256M`: **`139.99–148.20 ms/step`**, bit-exact `bundle_sha256` (`b7ac3024d5f4`) · `NF4 QLoRA`: **`7.53×`** weight compression (`405 -> 53.8 MiB`) | Live macOS `host_rss_bytes=1,933,361,152` reported; all 6 artifact types passed `export/verify --strict` (`max_abs_diff=0.0`) |

#### Market-Parity 4-Track Real-Hardware Sweep: GPU FP16/BF16/NF4 QLoRA, Multi-GPU `TP=1/2/4`, 1M Dynamic KV + YaRN & Live Structured Outputs (`bf70be3` / `0f6fde0`)

##### A. Track 1 — GPU-Native Mixed-Precision (`FP16`/`BF16`) LoRA & 4-Bit Double-Quantized NF4 QLoRA (`compute-sanitizer --tool racecheck`: `0 hazards` on both `sm_70` and `sm_89`)

| Hardware & Model (All Layers × 7 Projs) | Precision | Base Weight Memory | Peak GPU Alloc | Step Latency | Throughput | Loss Convergence (`before -> after`) | Parity / Verify |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Apple M5 Max** (Metal 4) · `SmolLM2-135M` (`210t`, `r=8`) | `FP32` | `405.0 MiB` | `643.6 MiB` | `62.21 ms` | **`843.9 tok/s`** | `5.346896 -> 5.148397` | `verify max_abs_diff=0.0` |
| **Apple M5 Max** (Metal 4) · `SmolLM2-135M` (`210t`, `r=8`) | `FP16` | **`202.5 MiB`** (`2.00×`) | `441.1 MiB` | `62.70 ms` | **`837.4 tok/s`** | `5.346896 -> 5.148396` | `verify max_abs_diff=0.0` |
| **Apple M5 Max** (Metal 4) · `SmolLM2-135M` (`210t`, `r=8`) | `BF16` | **`202.5 MiB`** (`2.00×`) | `441.1 MiB` | `62.49 ms` | **`840.1 tok/s`** | `5.346896 -> 5.148397` | Bit-identical SHA256 to FP32 (`f49525652e72`) |
| **Apple M5 Max** (Metal 4) · `SmolLM2-135M` (`210t`, `r=8`) | **`NF4 QLoRA`** | **`53.8 MiB`** (**`7.53×`**) | **`292.4 MiB`** (`-54.6%`) | `99.12 ms` | `529.6 tok/s` | `5.487697 -> 5.288645` | `tv-lora-v2`, `verify max_abs_diff=0.0` |
| **Apple M5 Max** (Metal 4) · `Qwen2.5-0.5B` (`168t`, `151K` vocab) | `FP32` | `1,365.0 MiB` | `2,138.5 MiB` | `118.39 ms` | **`416.7 tok/s`** | `6.144960 -> 4.776019` | `verify max_abs_diff=0.0` |
| **Apple M5 Max** (Metal 4) · `Qwen2.5-0.5B` (`168t`, `151K` vocab) | `FP16` | **`682.5 MiB`** (`2.00×`) | `1,456.0 MiB` | `120.14 ms` | `410.6 tok/s` | `6.144961 -> 4.776025` | `verify max_abs_diff=0.0` |
| **Apple M5 Max** (Metal 4) · `Qwen2.5-0.5B` (`168t`, `151K` vocab) | `BF16` | **`682.5 MiB`** (`2.00×`) | `1,456.0 MiB` | `119.93 ms` | `411.4 tok/s` | `6.144960 -> 4.776019` | Bit-identical SHA256 to FP32 (`a25f5537ee78`) |
| **Apple M5 Max** (Metal 4) · `Qwen2.5-0.5B` (`168t`, `151K` vocab) | **`NF4 QLoRA`** | **`181.3 MiB`** (**`7.53×`**) | **`954.8 MiB`** (`< 1 GiB`) | `238.13 ms` | `207.2 tok/s` | `6.171162 -> 4.849237` | `tv-lora-v2`, `verify max_abs_diff=0.0` |
| **Tesla V100-SXM2 32 GB** (`sm_70`) · `SmolLM2-135M` (`210t`, `r=8`) | `FP32` | `405.0 MiB` | `584.9 MiB` | `82.21 ms` | `638.6 tok/s` | `5.346896 -> 5.147348` | `racecheck`: **0 hazards** (`TV-07` + `Track 1`) |
| **Tesla V100-SXM2 32 GB** (`sm_70`) · `SmolLM2-135M` (`210t`, `r=8`) | `FP16` | **`202.5 MiB`** (`2.00×`) | `382.4 MiB` | `84.67 ms` | `620.1 tok/s` | `5.346896 -> 5.147348` | Exact loss parity |
| **Tesla V100-SXM2 32 GB** (`sm_70`) · `SmolLM2-135M` (`210t`, `r=8`) | `BF16` | **`202.5 MiB`** (`2.00×`) | `382.4 MiB` | **`80.04 ms`** | **`655.9 tok/s`** | `5.346896 -> 5.147348` | Bit-identical SHA256 to FP32 (`a64d54411565`) |
| **Tesla V100-SXM2 32 GB** (`sm_70`) · `SmolLM2-135M` (`210t`, `r=8`) | **`NF4 QLoRA`** | **`53.8 MiB`** (**`7.53×`**) | **`233.6 MiB`** (`-60.1%`) | **`84.78 ms`** | **`605.5 tok/s`** | `5.487697 -> 5.410929 -> 5.287883` | `TVCKPT17` resume `step 3 -> 6` verified |
| **RTX 4090 24 GB** (`sm_89`) · `Qwen2.5-0.5B` (`168t`, `151K` vocab) | `FP32` | `1,365.0 MiB` | `2,036.3 MiB` | `107.51 ms` | `453.9 tok/s` | `6.144960 -> 5.051921` | `racecheck`: **0 hazards** (`TV-07` + `Track 1`) |
| **RTX 4090 24 GB** (`sm_89`) · `Qwen2.5-0.5B` (`168t`, `151K` vocab) | `FP16` | **`682.5 MiB`** (`2.00×`) | `1,353.8 MiB` | `105.23 ms` | `463.7 tok/s` | `6.144961 -> 5.051931` | Exact loss parity |
| **RTX 4090 24 GB** (`sm_89`) · `Qwen2.5-0.5B` (`168t`, `151K` vocab) | `BF16` | **`682.5 MiB`** (`2.00×`) | `1,353.8 MiB` | **`102.21 ms`** | **`477.4 tok/s`** | `6.144960 -> 5.051921` | Bit-identical SHA256 to FP32 (`c7569a11bab9`) |
| **RTX 4090 24 GB** (`sm_89`) · `Qwen2.5-0.5B` (`168t`, `151K` vocab) | **`NF4 QLoRA`** | **`181.3 MiB`** (**`7.53×`**) | **`852.6 MiB`** (`-58.1%`) | **`107.58 ms`** | **`453.6 tok/s`** | `6.171163 -> 5.007142` | Same speed as FP32 at `7.53×` lower base VRAM |

##### B. Track 2 & 3 — Real 4-GPU `TP=1/2/4` Scaling, 1M Dynamic KV Growth (`4,096 -> 1M` + YaRN) & Live OpenAI Structured Outputs (`Track 4`)

| Hardware & Scenario | Config / Quant | VRAM / Per-GPU | Prefill / TTFT | Decode Throughput | Verification / Parity |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **4× RTX 3090 24 GB** (`sm_86`, `PIX+PHB`) · `TinyLlama-1.1B` (`32Q/4KV`, `1M` ctx) | `TP=1` · `FP16` | `2,186.8 MiB` | `11.7 ms` (`cuBLAS`) | **`318.40 tok/s`** | Baseline (`TP1`) |
| **4× RTX 3090 24 GB** (`sm_86`, `PIX+PHB`) · `TinyLlama-1.1B` (`32Q/4KV`, `1M` ctx) | `TP=2` · `FP16` (`PeerCopyAsync`) | `2,312.2 MiB` (`1,156/GPU`) | `247.7 ms` | **`285.42 tok/s`** | **`TP1 == TP2`: 100% char-identical** |
| **4× RTX 3090 24 GB** (`sm_86`, `PIX+PHB`) · `TinyLlama-1.1B` (`32Q/4KV`, `1M` ctx) | `TP=4` · `FP16` (`PeerCopyAsync`) | `2,563.1 MiB` (**`640.8/GPU`**) | `532.9 ms` | `136.58 tok/s` | **`TP1 == TP4`: 100% char-identical** |
| **4× RTX 3090 24 GB** (`sm_86`) · **`TP=4` Live 1M Dynamic KV Growth (`>4,096`)** | `TP=4` · `FP16` · `TV_ROPE_YARN=1` | Grows `4096 -> 8192` across 4 GPUs | `6,234` prompt tok | **`132.92 tok/s`** | Zero OOM across all 4 GPUs |
| **4× RTX 3090 24 GB** (`sm_86`) · `TinyLlama-1.1B` (`Q4_0Dp4a`, `1M` ctx) | `TP=1 / 2 / 4` | `768.7` / `894.1` / `1,145.0 MiB` (`286/GPU`) | `15.7 / 183.4 / 533.5 ms` | **`620.99 / 397.40 / 135.78 tok/s`** | **`TP1 == TP4`: 100% char-identical** |
| **RTX 4090 24 GB** (`sm_89`) · `Qwen2.5-0.5B` **1M Dynamic KV + YaRN NIAH** | `FP16` · `TV_ROPE_YARN=1` | `1,250.8 MiB` boot -> grows `16,384` | **`8,924` tok in `2.32 s`** (`3,850 tok/s`) | **`254.01 tok/s`** | **Exact NIAH hit (`TV-L4-8821`)** |
| **Apple M5 Max** (Metal 4) · `Qwen2.5-0.5B` **1M Dynamic KV + YaRN** | `BF16` · `TV_ROPE_YARN=1` | `4,096` initial -> grows `16,384` | **`8,946` tok in `19.38 s`** (`461.6 tok/s`) | `13.45 tok/s` | Zero OOM; `/v1/tensvode/scheduler` `max_batch=16` |
| **Apple M5 Max** / **V100** / **RTX 4090** · **Live OpenAI Structured Outputs** | `$defs`/`$ref`/`anyOf`/`allOf`/`oneOf`/`const`/bounds | `tv serve` `JsonSchemaFsm` | `0.48 s` (M5) · `2.11 s` (V100) · `1.33 s` (4090) | **`161.5` (M5) · `152.2` (V100) · `169.3 tok/s` (4090)** | **100% strict schema-valid JSON on all 3 platforms** |

---

## 4. Microbenchmarks

| Kernel / Primitive | Hardware | Throughput | Accuracy |
| :--- | :--- | :---: | :--- |
| Metal 4 NAX `mpp::tensor_ops::matmul2d` (`64x64x32`, FP16 -> FP32) | Apple M5 Max (`Apple10` / `Metal4`) | **`39.5 TFLOPS`** (`2.76x` over `simdgroup_half8x8`) | `max_diff = 1e-6` |
| `lm_head` Q8_0 GEMV (4 rows/SG, 16 rows/TG) | Apple M5 Max (`614 GB/s` peak) | **`557 GB/s`** (`91%` of peak) | Bit-exact |
| Batched Q8_0 GEMM (`M = 4..8`, 1 row/SG) | Apple M5 Max | **`552–563 GB/s`** | Bit-exact |

---

## 5. RSI Closed-Loop Verification (TV-01..TV-10 · J1/J2/J3)

Verified end-to-end on local Apple M5 Max (`128 GB`) using separate OS processes for serving, training, export, reload verification, and rollback:

| Stage / Contract | Model & Mode | Verified Result |
| :--- | :--- | :--- |
| **J1 / TV-01 & TV-02** (Identity & Tool Roundtrip) | `Inkling-2-Mini-UD-Q4_K_M` (`18080`, `--require-real-model`) | Sorted 3-shard SHA-256 receipt (`is_demo=false`, `base_sha256=e08dd72c...`), `7*8=56` (`0.44 s`), live tool call `get_service_status` (`1.18 s`) + tool result follow-up `HEALTHY / rev-9421` (`0.86 s`); strict mode rejects missing `--model` (`exit=2`) and invalid paths (`exit=1`). |
| **J2 / TV-03 & TV-04 & TV-05** (Ingest, Real SFT, Ckpt) | `SmolLM2-135M-Instruct` (`prx-trajectory-v1`) | `6/6` dev trajectories accepted (`0` leaked groups), exact assistant-only loss mask verified token-by-token; real SFT `2` steps `loss 2.3232 -> 2.1036`, `param_l2_delta = 0.6927`; `TVCKPT17` resume matches continuous `N=9` (`<= 1e-6`) and reads legacy `TVCKPT16`. |
| **TV-06 & TV-08** (Real LoRA, Export & Reload Verify) | `SmolLM2-135M-Instruct` (`lm_head` & `gqa_blocks.29.o_proj`, `rank=4`, frozen base) | Base `base_sha256` (`9100b3eb...`) unchanged before/after; `lm_head` (`36` steps): `loss 2.3232 -> 0.1721`; Transformer attention `gqa_blocks.29.o_proj` (`20` steps, exact analytical backprop through `o_proj -> n2 -> SwiGLU FFN -> final_norm -> lm_head`): `loss 4.3313 -> 2.2043`; independent-process `tv-train verify` A->A `max_abs_diff = 0.00000000` (`probe_exact=true`); A->B mismatch, tampered byte, and wrong base (`Qwen2.5-0.5B-Instruct`) all rejected. |
| **J3 / TV-07, TV-09 & TV-10** (Serve Load, Rollback & Gain) | `SmolLM2-135M-Instruct` Base vs `+lm_head` & `+gqa_blocks.29.o_proj` LoRA (held-out `4` prompts) | Independent eval (`lm_head`): `val_loss` **`2.2039 -> 0.1376`** (`ppl 9.06 -> 1.15`), `exact_match` **`0/4 -> 2/4`** (`task_score 0.00 -> 0.50`); Independent eval (`gqa_blocks.29.o_proj`): `val_loss` **`5.1108 -> 1.0986`** (`ppl 165.81 -> 3.00`); corrupted candidate & cross-base rejected; rollback restored exact base receipt (`adapter_sha256=""`) and `100%` bit-identical base probe outputs. Automated end-to-end suite: `scripts/verify_rsi_j1_j2_j3.py`. |

---

## 6. Chronological Verification Log

| Date (UTC) | Commit | Hardware | Summary of Recorded Results |
| :--- | :---: | :--- | :--- |
| 2026-12-15 | `0f6fde0` | Apple M5 Max (Metal 4) + Tesla V100-SXM2 32 GB (`SM70`) + RTX 4090 24 GB (`SM89`) + **4× RTX 3090 24 GB (`96 GB`, `SM86`)** | **4-Track Market-Parity Closeout + Multi-GPU Multi-Scenario Sweep**: (1) GPU-native `FP16`/`BF16` LoRA (`2.00×` base savings, BF16 bit-identical to FP32) and 4-bit double-quantized **NF4 QLoRA (`7.53×` base compression)** verified on Apple M5 Max (`SmolLM2-135M` `292.4 MiB` peak, `Qwen2.5-0.5B` `954.8 MiB` peak), Tesla V100 (`233.6 MiB` peak, `605.5 tok/s`, `TVCKPT17` resume `3->6`), and RTX 4090 (`852.6 MiB` peak, **`453.6 tok/s` matching FP32**), with **`compute-sanitizer --tool racecheck` `0 hazards`** on both `sm_70` and `sm_89`; (2) Multi-GPU **`TP=1/2/4`** verified on **4× RTX 3090** (`TinyLlama-1.1B`, `FP16` `TP1==TP2==TP4` 100% char-identical, `Q4_0Dp4a` `620.99 / 397.40 / 135.78 tok/s` `TP1==TP4` exact, `/v1/tensvode/scheduler` `max_batch=16`); (3) **1M Dynamic KV (`4096 -> 1M`) + YaRN** verified across M5 Max (`8,946` tok), RTX 4090 (`8,924` tok in `2.32 s`, `254.01 tok/s`, exact NIAH `TV-L4-8821`), and **4× RTX 3090 `TP=4`** (`6,234` tok growing across all 4 GPUs at `132.92 tok/s`); (4) Full OpenAI Structured Outputs (`$defs`/`$ref`/`anyOf`/`allOf`/`oneOf`/`const`/bounds) live on M5 Max (`161.5 tok/s`), V100 (`152.2 tok/s`), and RTX 4090 (`169.3 tok/s`) + DeepSeek-V3 MLA & Qwen3-MoE primitives; GitHub Actions CI all green (`4m54s`). |
| 2026-12-15 | `a49ac3c` | Apple M5 Max (Metal 4) + NVIDIA Tesla V100-PCIE 32 GB (`SM70`) | **1M Default Context Baseline + Shared-Base Fast Hot-Swap + macOS RSS + `enable_thinking` + CLI Aliases**: Upgraded default context baseline to **`1,048,576` (`1M`)** across Qwen4/Inkling2/HF resident backends; M5 Max `Inkling-2-Mini` passed **`139,886` tok (`140K`)** exact NIAH (`615.6 tok/s`, `25.59 tok/s` dec, `31.1 GiB` RSS); `Swift-Qwen4-35B` passed `18,973`-tok exact NIAH via `chat_template_kwargs.enable_thinking=false` (`41.53 s`) and measured `16.0 KB/tok` KV growth at `83.8K` tokens; shared-base + warm `Arc::clone` hot-swap cut 53× signed activation p50 from `2,022.9 ms` to **`50.66 ms` (`39.9×`)** on M5 Max (`0.1 MiB` RSS drift) and **`44.31 ms` p50** (`43.8 ms` cold 210t LoRA, **`0.0 MiB` RSS drift**, `0.73 ms` rollback) on **Tesla V100-PCIE-32GB** alongside full `vast_v100_verify.sh --racecheck` pass; GitHub Actions CI all green (`4m49s`). |
| 2026-12-14 | `6b7cba9` | Apple M5 Max (Metal) + NVIDIA V100-SXM2 32 GB (`SM70`) | **Audit v2.0 Full 23-Ticket Closeout (`TV-01..TV-23`)**: Fixed CUDA shared-memory WAR races (`compute-sanitizer --tool racecheck`: **0 hazards, 0 errors, 0 warnings** across `S=63..129`); batched `XA`/`GB^T` + async stream (`TV-14`/`TV-15`) cut V100 30L×7p (`210` LoRA targets) `SmolLM2-135M` step time from `460.16 ms` (`2a20cfe`) to **`73.74–76.98 ms/step`** (**`6.0×–6.24×`** same-GPU speedup); native Apple Silicon Metal LoRA (`TV-18`) hit **`60.74–61.01 ms/step` (`510.4 tok/s`)** on all 210 targets with bit-exact resume (`3.139954 -> 1.748335 -> 0.744036`) and `verify max_abs_diff = 0.0`; `TV-16` budgeted CE (`4 MiB` vs `256 MiB`) bit-exact on SFT & DPO; `TV-12` `tv-head-v1` directly loaded & evaluated (`val_loss 1.6661 -> 0.4384`). |
| 2026-12-14 | `85c1ce5` | 7 NVIDIA Gens (`T4 SM75` · `V100 SM70` · `3090 SM86` · `A100 SM80` · `4090 SM89` · `H100 SM90` · `5090 SM120`) + `2× RTX 4090` | **Full Low-to-High NVIDIA Series + Split-KV + `dp4a`/`FP8`/`NVFP4` + Direct GGUF K-Quant & MoE + Multi-GPU P2P `TP=2`**: `Qwen2.5-0.5B` `Q4_0` reached **`1,378.62 tok/s`** (RTX 5090) / **`805.81 tok/s`** (RTX 3090) / **`235.92 tok/s`** (T4); `Q4_0Dp4a` boosted `1.5B` to **`748.57 tok/s`** (5090), **`597.68 tok/s`** (4090), **`512.53 tok/s`** (H100), **`480.71 tok/s`** (3090), **`189.80 tok/s`** (T4); Multi-Block Split-KV accelerated 1K decode **7.11×** on H100 (`61.15 -> 434.77 tok/s`), **5.50×** on 5090 (`116.20 -> 639.62 tok/s`), **3.41×** on 4090 (`160.54 -> 547.60 tok/s`), **3.28×** on 3090 (`127.63 -> 418.88 tok/s`), **1.70×** on T4 (`81.13 -> 138.27 tok/s`); 128B-coalesced Direct GGUF `Qwen2.5-7B-Q4_K_M` hit **`193.55 tok/s`** (5090), **`155.42 tok/s`** (4090), **`152.73 tok/s`** (H100), **`96.51 tok/s`** (3090) with zero FP32 host inflation (`4.9 GiB` VRAM); **2× RTX 4090 `TP=2`** hit **`197.07 tok/s`** on `7B` (+26.8% over 1× 4090) with 100% bit-exact parity; first live NVIDIA runs of **16 GB `Inkling-2-Mini-UD-Q4_K_M`** (`9.17 tok/s`, RTX 5090) and **36.1 GB `Swift-Qwen4-35B-A3B-Q4_K_M`** (`4.47 tok/s`, H100 80 GB). |
| 2026-12-14 | `1f6a4af` | NVIDIA V100 (`SM70`) + A100 (`SM80`) + RTX 4090 (`SM89`) + H100 (`SM90`) + RTX 5090 (`SM120`) | **5-Generation NVIDIA CUDA Sweep + `B=64` Batched Tiled Prefill**: V100 1K prefill **12.8x–34.2x faster** (`374.5 ms` SmolLM2 Q4, `564.3 ms` Qwen2.5-0.5B Q4, `1,394.7 ms` Qwen2.5-1.5B Q4) with 100% bit-exact greedy parity; Blackwell **RTX 5090 (`sm_120`)** hit **`1,126.61 tok/s`** (`Qwen2.5-0.5B` Q4, `0.9 ms/tok`), **`618.38 tok/s`** (`Qwen2.5-1.5B` Q4), **`375.67 tok/s`** (`1,157 GB/s` FP16); Ada **RTX 4090 (`sm_89`)** **`938.75 tok/s`** (`SmolLM2` Q4) / **`836.54 tok/s`** (`Qwen2.5-0.5B` Q4); Hopper **H100 (`sm_90`)** **`616.25 tok/s`** (`Qwen2.5-0.5B` Q4) / **`339.91 tok/s`** (`1,047 GB/s` FP16); Ampere **A100 (`sm_80`)** **`467.81 tok/s`** (`Qwen2.5-0.5B` Q4) / **`248.25 tok/s`** (`Qwen2.5-1.5B` FP16). |
| 2026-12-14 | `040aa64` | NVIDIA V100-SXM2 32 GB (`SM70`) | **CUDA SM70 Zero-SDK Resident Bring-up & Wave 2 Fusion**: First real NVIDIA hardware verification via `libnvrtc.so` + single-launch CUDA Graph + 128B-coalesced split `Q4_0` + 8 fused kernels/layer; `Qwen2.5-0.5B` `Q4_0` **`527.85 tok/s`** (`20.2 ms` TTFT, 3.32x over Stage 1, faster than M5 Max Metal), `SmolLM2-135M` `Q4_0` **`501.09 tok/s`** (`10.6 ms` TTFT), `Qwen2.5-1.5B` `Q4_0` **`235.43 tok/s`** / `FP16` **`178.84 tok/s`** (`551 GB/s` HBM2); live `tv serve` (`backend="cuda-resident"`) & full `verify_rsi_j1_j2_j3.py` passed with byte-exact Metal parity. |
| 2026-12-14 | `eee30c1` | M5 Max 128 GB | **RSI Polish (Attention `o_proj` LoRA + Unified Demo Backend + `verify_rsi_j1_j2_j3.py`)**: Extended real LoRA (`tv-train lora --target-layer gqa_blocks.last.o_proj`) to Transformer attention output projection with finite-difference-verified analytical backprop (`SmolLM2-135M-Instruct` `gqa_blocks.29.o_proj` `val_loss 5.1108 -> 1.0986`, `ppl 165.81 -> 3.00`, exact rollback); unified demo `backend == receipt.backend == "tier0-cpu"`; full 11-check `scripts/verify_rsi_j1_j2_j3.py` passed in `65 s`. |
| 2026-12-14 | `143a87f` | M5 Max 128 GB | **RSI Closed-Loop (TV-01..TV-10, J1/J2/J3)**: `Inkling-2-Mini` J1 receipt & live tool roundtrip (`0.44 s` QA, `1.18 s` tool call, `0.86 s` follow-up); `SmolLM2-135M-Instruct` frozen-base LoRA (`val_loss 2.2039 -> 0.1376`, `exact_match 0/4 -> 2/4`, separate-process verify `max_abs_diff=0.0`, `100%` exact rollback); 38/38 CLI/trainer unit + negative tests pass. |
| 2026-12-13 | `41f8d0e` | M5 Max 128 GB + M2 Max 32 GB | **Wave 2**: Inkling-2-Mini peak prefill **`1,600.6 tok/s`** (M5 Max, 28K cold `22.79 s`) / **`384.0 tok/s`** (M2 Max, 25.5K `277.3 tok/s`); Swift-Qwen4-35B-A3B Metal 4 NAX prefill **`565.8 tok/s`** at 8K (+12.6% over NAX=0); 54/54 Metal tests pass for `NAX=1` and `NAX=0`. |
| 2026-12-13 | `b07d2f1` | M5 Max 128 GB + M2 Max 32 GB | **Wave 1**: 64x64 4-SG + Metal 4 NAX prefill + GPU logits sampling; Inkling-2-Mini `1,417.4 tok/s` (M5 Max, `25.06 s` 28K cold) / `359.7 tok/s` (M2 Max, `91.8 s` 26K cold); zero-LUT bit-ALU decode. |
| 2026-12-12 | `v0.1.0` | M5 Max 128 GB | Initial verified Qwen4-35B-A3B (`212.50 tok/s` C4, `154.19 tok/s` P1, `426.03 tok/s` 20K prefill, `7.60/10.02 GB/s` SSD KV), Inkling-2-Mini (`120.40 tok/s` dspark, `79.4 tok/s` AR), Qwen2.5-0.5B (`502.55 tok/s`), SmolLM2-135M (`673.95 tok/s`). |

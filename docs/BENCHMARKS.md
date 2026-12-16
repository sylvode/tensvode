# Tensvode Hardware Benchmarks

Live-updated hardware benchmark ledger for Tensvode. Every measurement is grouped by workload regime (**Apple Silicon Inference**, **NVIDIA Single-GPU & Multi-GPU Inference**, **1M Context / Dynamic KV / Structured Outputs**, and **GPU-Native LoRA & 4-Bit NF4 QLoRA Training**) with exact hardware specs, model configurations, and commit SHAs. Speedups are always reported against **same-GPU, same-model baselines**.

---

## Hardware Testbeds

| Machine | GPU / Architecture | Memory / Bandwidth | OS / Runtime |
| :--- | :--- | :--- | :--- |
| **Apple M5 Max** | Apple10 GPU + Metal 4 NAX | 128 GB Unified · 614 GB/s | macOS · Metal 4.0 |
| **Apple M2 Max** | Apple8 GPU | 32 GB Unified · 400 GB/s | macOS · Metal 3.x |
| **NVIDIA Tesla V100-SXM2 / PCIE** | Volta `SM70` (80 SMs) | 32 GB HBM2 · 900 GB/s | Ubuntu 22.04 · CUDA 12.4 (Zero-SDK NVRTC) |
| **NVIDIA Tesla T4** | Turing `SM75` (40 SMs) | 16 GB GDDR6 · 320 GB/s | Ubuntu 22.04 · CUDA 12.4 (Zero-SDK NVRTC) |
| **NVIDIA A100-SXM4** | Ampere `SM80` (108 SMs) | 80 GB HBM2e · 2,039 GB/s | Ubuntu 22.04 · CUDA 12.4 (Zero-SDK NVRTC) |
| **NVIDIA GeForce RTX 3090 (1× / 4×)** | Ampere `SM86` (82 SMs/GPU) | 24 GB GDDR6X/GPU (96 GB total) · 936 GB/s | Ubuntu 22.04 · CUDA 12.4 (`TP=1/2/4`) |
| **NVIDIA GeForce RTX 4090 (1× / 2×)** | Ada Lovelace `SM89` (128 SMs/GPU) | 24 GB GDDR6X/GPU · 1,008 GB/s | Ubuntu 22.04 · CUDA 12.4 (`TP=1/2`) |
| **NVIDIA RTX 6000 Ada** | Ada Lovelace `SM89` (142 SMs) | 48 GB GDDR6 · 960 GB/s | Ubuntu 22.04 · CUDA 12.4 |
| **NVIDIA H100 SXM** | Hopper `SM90` (132 SMs) | 80 GB HBM3 · 3,350 GB/s | Ubuntu 22.04 · CUDA 12.4 |
| **NVIDIA GeForce RTX 5090** | Blackwell `SM120` (170 SMs) | 32 GB GDDR7 · 1,792 GB/s | Ubuntu 22.04 · CUDA 12.8 |
| **NVIDIA RTX PRO 6000 Blackwell** | Blackwell `SM120` (188 SMs) | 96 GB GDDR7 · 1,792 GB/s | Ubuntu 22.04 · CUDA 12.8 |

---

## 1. Apple Silicon Inference (Metal 3 & Metal 4 NAX)

### `Inkling-2-Mini` (`26.4B UD-Q4_K_M`, 48 Effective Looped Layers, 128-Expert MoE)

| Hardware & Workload | Mode | Throughput | Latency / Notes |
| :--- | :--- | :---: | :--- |
| **M5 Max (128 GB)** · Peak Prefill (`B = 2048`) | Metal 4 NAX + FP16 MoE (`41f8d0e`) | **`1,600.6 tok/s`** | `1,279.5 ms` tile (`+61%` vs Metal 3 `simdgroup_half8x8` `992.5 tok/s`) |
| **M5 Max (128 GB)** · 28K Cold 55-Tool Agent (`28,050` tok) | Metal 4 NAX (`41f8d0e`) | **`1,231 tok/s` avg** | `22.79 s` cold TTFT (`1,109.8 tok/s` at 28K pos) |
| **M5 Max (128 GB)** · 28K Cached 55-Tool (`temp=0.70`) | GPU Blit Prefix Cache (`99.93%` hit) | **`42.02 tok/s`** | `285.0 ms` cached TTFT |
| **M5 Max (128 GB)** · Speculative Decode (`dspark`, `K=3`) | Resident `NVFP4`/`Q8_0` | **`120.40 tok/s`** | `1.78×` over pure AR, 100% greedy bit-exact (`16.61 GB`, fits 32 GB Mac) |
| **M5 Max (128 GB)** · Pure Autoregressive Decode | Single-CmdBuf Resident `NVFP4`/`Q8_0` | **`76.43–79.4 tok/s`** | `149–212 ms` TTFT (`557 GB/s` LM head) |
| **M2 Max (32 GB)** · Peak Prefill (`B = 1024`) | Metal 3 `simdgroup_half8x8` (`41f8d0e`) | **`384.0 tok/s`** | `277.3 tok/s` at 25.5K; `95.65 s` 28K cold (`293.3 tok/s` avg); `694.8 ms` 28K cached |

### `Qwen4-35B-A3B` (`UD-Q4_K_M` & `Swift-Qwen4-35B-A3B-Q4_K_M`, 40 Layers, 256-Expert MoE)

| Hardware & Workload | Mode / Configuration | Throughput | Latency / Notes |
| :--- | :--- | :---: | :--- |
| **M5 Max (128 GB)** · 8K Cold Prefill (`Swift-Qwen4-35B`) | Metal 4 NAX (`TV_METAL4_NAX=1`, `41f8d0e`) | **`565.8 tok/s`** | `13.62 s` TTFT (`+12.6%` over NAX=0 `502.4 tok/s`); `76.2–84.5 tok/s` decode |
| **M5 Max (128 GB)** · Code Repair (`C4`) | `UD-Q4_K_M` + `TV_QWEN4_Q4_FAST=2` + MTP/Suffix | **`212.50 tok/s`** | `4.7 ms/tok` (`189.78 tok/s` bit-exact) |
| **M5 Max (128 GB)** · Prose (`P1`) | `UD-Q4_K_M` + `TV_QWEN4_Q4_FAST=2` + MTP | **`154.19 tok/s`** | `6.5 ms/tok` (`140.91 tok/s` bit-exact) |
| **M5 Max (128 GB)** · 20,441-Token Context | `B=256` FA2 + Chunk32 DeltaNet + Split-KV | **`426.03 tok/s` prefill** | **`95.16 tok/s` decode** at 20K context |
| **M5 Max (128 GB)** · 32K Multi-Turn Agent (27 turns) | L1 GPU Blit Prefix Cache | **`99.8%` prefix hit** | `617 ms` TTFT at `32,063` tokens |
| **M5 Max (128 GB)** · Cross-Restart NVMe SSD KV (Plaintext) | `TV_QWEN4_SSD_ENCRYPT=0` | **`7.60 GB/s` W · `10.02 GB/s` R** | `281.5 ms` cold-restart TTFT (`9.10×` speedup) |
| **M5 Max (128 GB)** · Cross-Restart NVMe SSD KV (Encrypted) | 8-Core ChaCha20-Poly1305 (`ENCRYPT=1`) | **`2.63 GB/s` W · `3.08 GB/s` R** | `309.2 ms` cold-restart TTFT (`8.28×` speedup) |

### Dense Resident Models on Apple M5 Max

| Model | Mode | Decode Throughput | Latency |
| :--- | :--- | :---: | :---: |
| **`SmolLM2-135M-Instruct`** | `Q4_0` + `INT8-KV` Resident Metal | **`673.95 tok/s`** | `1.5 ms/tok` |
| **`Qwen2.5-0.5B-Instruct`** | `Q4_0` + `INT8-KV` Resident Metal | **`502.55 tok/s`** | `43.4 ms` TTFT |
| **`HY-MT1.5-1.8B`** (`Q4_K_M`, 1M ctx) | `metal-hunyuan-dense` | **`292.5 tok/s`** | `14.7 ms` 2-ctx TTFT |
| **`Gemma 4 E2B`** (`Q4_0`, 1M ctx) | `metal-gemma4` (1-slot / 4-stream batch) | **`224.4` / `323.5 tok/s`** | `18.6 ms` warm / `68.5 ms` 4-way max |
| **`Qwen3-4B`** (`Q4_K_M`, 1M ctx) | `metal-qwen3` (1-slot / 4-stream batch) | **`156.6` / `136.6 tok/s`** | `39.3 ms` warm / `269.5 ms` 4-way max |
| **`Qwen3.5-4B`** (`Q4_K_M`, 1M ctx) | `metal-qwen4` (1-slot / 4-stream batch) | **`140.8` / `115.8 tok/s`** | `58.2 ms` warm / `462.1 ms` 4-way max |
| **`Gemma 4 E4B`** (`Q4_0`, 1M ctx) | `metal-gemma4` (1-slot / 4-stream batch) | **`135.6` / `146.5 tok/s`** | `43.0 ms` warm / `221.9 ms` 4-way max |
| **`HY-MT1.5-7B`** (`Q4_K_M`, 1M ctx) | `metal-hunyuan-dense` (1-slot / 4-stream batch) | **`101.3` / `104.8 tok/s`** | `40.6 ms` 2-ctx / `274.6 ms` 4-way max |

See [VOICE_TV_BENCHMARK_1M.md](VOICE_TV_BENCHMARK_1M.md) for the complete 8-model single-stream comparison against `llama-bench`, 80-sentence CT-12 / ZH↔RU live translation accuracy, and 4-stream concurrent scaling (`batch=1/2/4`, 1M context, `32/32` byte-exact determinism).

---

## 2. NVIDIA CUDA Inference (Zero-SDK NVRTC, 7 GPU Generations)

### Single-GPU Leaderboard (`SM70` Volta through `SM120` Blackwell, `85c1ce5`)

| NVIDIA GPU (Arch / Peak BW) | `Qwen2.5-0.5B` `Q4_0` | `Qwen2.5-1.5B` `FP16` (Eff. BW) | `Qwen2.5-1.5B` `Q4_0` / **`Q4_0Dp4a`** | `Qwen2.5-1.5B` `FP8` / `NVFP4` | `Qwen2.5-7B-Q4_K_M` (Direct GGUF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RTX 5090 32 GB** (`sm_120`, 1,792 GB/s) | **`1,378.62 tok/s`** | `375.67 tok/s` (`1,157 GB/s`) | `618.38` / **`748.57 tok/s`** | `429.60` / **`578.67 tok/s`** | **`193.55 tok/s`** (`4.9 GiB`) |
| **RTX 4090 24 GB** (`sm_89`, 1,008 GB/s) | **`836.54 tok/s`** | `239.03 tok/s` (`736 GB/s`, 73%) | `590.50` / **`597.68 tok/s`** | `423.04` / **`533.11 tok/s`** | **`155.42 tok/s`** (`4.9 GiB`) |
| **H100 80 GB HBM3** (`sm_90`, 3,350 GB/s) | **`616.25 tok/s`** | **`461.06 tok/s`** (`1,420 GB/s`) | `346.80` / **`512.53 tok/s`** | `408.02` / **`415.00 tok/s`** | **`152.73 tok/s`** (`4.9 GiB`) |
| **RTX 3090 24 GB** (`sm_86`, 936 GB/s) | **`805.81 tok/s`** | `227.96 tok/s` (`702 GB/s`, 75%) | `444.48` / **`480.71 tok/s`** | `294.29` / **`305.48 tok/s`** | **`96.51 tok/s`** (`4.9 GiB`) |
| **Tesla V100-SXM2 32 GB** (`sm_70`, 900 GB/s) | **`527.85 tok/s`** | `178.84 tok/s` (`551 GB/s`, 61%) | `235.43 tok/s` | — | — |
| **A100-SXM4 80 GB** (`sm_80`, 2,039 GB/s) | **`467.81 tok/s`** | `248.25 tok/s` (`765 GB/s`) | `225.66 tok/s` | — | — |
| **Tesla T4 16 GB** (`sm_75`, 320 GB/s) | **`235.92 tok/s`** | `85.28 tok/s` (`263 GB/s`, 82%) | `148.26` / **`189.80 tok/s`** | `92.36` / **`109.01 tok/s`** | `17.13 tok/s` (`4.9 GiB`) |

### Resident Sparse MoE on NVIDIA GPUs (`56a1c15` / `abec9d6`)

| Model | NVIDIA GPU | Decode Throughput | TTFT | VRAM | Same-GPU Speedup vs Initial Slab |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`Swift-Qwen4-35B-A3B-Q4_K_M`** (36.1 GB, 40L, 128E MoE) | **RTX PRO 6000 Blackwell 96 GB** (`sm_120`) | **`135.31 tok/s`** | `111.0 ms` | `19.74 GiB` | — |
| **`Swift-Qwen4-35B-A3B-Q4_K_M`** (36.1 GB, 40L, 128E MoE) | **RTX 6000 Ada 48 GB** (`sm_89`) | **`131.90 tok/s`** | `114.8 ms` | `19.74 GiB` | — |
| **`Swift-Qwen4-35B-A3B-Q4_K_M`** (36.1 GB, 40L, 128E MoE) | **H100 80 GB HBM3** (`sm_90`) | **`112.85 tok/s`** | `136.1 ms` | `19.74 GiB` | **25.25×** decode (`4.47 -> 112.85`) · **51.65×** TTFT |
| **`Inkling-2-Mini-UD-Q4_K_M`** (16 GB, 48L, 128E MoE) | **RTX 5090 32 GB** (`sm_120`) | **`115.85 tok/s`** | `119.8 ms` | `15.83 GiB` | **12.63×** decode (`9.17 -> 115.85`) |
| **`Inkling-2-Mini-UD-Q4_K_M`** (16 GB, 48L, 128E MoE) | **RTX 6000 Ada 48 GB** (`sm_89`) | **`93.12 tok/s`** | `156.4 ms` | `15.83 GiB` | — |
| **`Inkling-2-Mini-UD-Q4_K_M`** (16 GB, 48L, 128E MoE) | **RTX PRO 6000 Blackwell 96 GB** (`sm_120`) | **`91.16 tok/s`** | `154.2 ms` | `16.58 GiB` | — |

### cuBLAS Prefill, Split-KV & Continuous Batching (`Qwen2.5-7B-Q4_K_M`, `B = 1..32`)

| NVIDIA GPU | Short Decode (`TTFT`) | 1K Prefill (`cuBLAS` Gain) | 4K Prefill (`TTFT`) | Prefix Fork | Batch `B=1 / 8 / 16 / 32` (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RTX PRO 6000 Blackwell 96 GB** (`sm_120`) | **`184.00 tok/s`** (`6.1 ms`) | **`273.3 ms`** | **`1,969.7 ms`** (`151.35 tok/s` dec) | `0.351 ms` | `26.77 / 205.07 / 390.77 /` **`804.61`** (`30.1×`) |
| **H100 80 GB HBM3** (`sm_90`) | **`156.00 tok/s`** (`7.1 ms`) | `2,003.9 ->` **`265.1 ms`** (`7.56×`) | **`1,828.9 ms`** | `0.141 ms` | `24.98 / 198.91 / 395.39 /` **`792.10`** (`31.7×`) |
| **RTX 5090 32 GB** (`sm_120`) | **`191.73 tok/s`** (`56.8 ms`) | `2,379.4 ->` **`385.3 ms`** (`6.18×`) | **`3,229.8 ms`** | `0.141 ms` | `23.62 / 177.19 / 342.70 /` **`714.66`** (`30.2×`) |
| **RTX 6000 Ada 48 GB** (`sm_89`) | **`141.64 tok/s`** (`69.1 ms`) | `2,830.1 ->` **`416.7 ms`** (`6.79×`) | **`3,518.3 ms`** (`111.61 tok/s` dec) | `0.218 ms` | `22.77 / 159.97 / 315.88 /` **`608.95`** (`26.7×`) |

- **Multi-Block Split-KV (`~1K` prompt, `Qwen2.5-1.5B Q4_0`, 100% bit-exact)**: H100 `61.15 -> 434.77 tok/s` (**7.11×**), RTX 5090 `116.20 -> 639.62 tok/s` (**5.50×**), RTX 4090 `160.54 -> 547.60 tok/s` (**3.41×**), RTX 3090 `127.63 -> 418.88 tok/s` (**3.28×**), Tesla T4 `81.13 -> 138.27 tok/s` (**1.70×**).
- **Batched Tiled Prefill (`B = 64`, Tesla V100 `sm_70`, ~1K prompt)**: `12.8×–34.2×` TTFT speedup across `SmolLM2-135M` (`374.5 ms` Q4), `Qwen2.5-0.5B` (`564.3 ms` Q4), and `Qwen2.5-1.5B` (`1,394.7 ms` Q4) with 100% bit-exact parity.

### Multi-GPU Tensor Parallelism (`TP = 1 / 2 / 4`)

| Hardware & Model | Mode & Quant | Total VRAM (Per-GPU) | Decode Throughput | Greedy Parity & Notes |
| :--- | :--- | :---: | :---: | :--- |
| **2× RTX 4090** (`sm_89`) · `Qwen2.5-7B` | `TP=2` · `Q4_0Dp4a` (`PeerCopyAsync`, `85c1ce5`) | `5,987 MiB` (`~2.99 GiB/GPU`) | **`197.07 tok/s`** | **+26.8%** vs 1× 4090 (`155.42 tok/s`), faster than 1× 5090 (`193.55 tok/s`) |
| **2× RTX 4090** (`sm_89`) · `Qwen2.5-1.5B` | `TP=2` · `Q4_0` / `FP16` (`85c1ce5`) | `3,892 MiB` (`FP16`) | **`336.33` / `231.03 tok/s`** | 100% character-identical vs `TP=1` |
| **4× RTX 3090** (`sm_86`, 96 GB) · `TinyLlama-1.1B` (`32Q/4KV`) | `TP=1 / 2 / 4` · `FP16` (`0f6fde0`, `1M` ctx) | `2,186.8` / `2,312.2` / `2,563.1 MiB` (**`640.8 MiB/GPU`**) | **`318.40` / `285.42` / `136.58 tok/s`** | **`TP1 == TP2 == TP4`: 100% character-identical** |
| **4× RTX 3090** (`sm_86`, 96 GB) · `TinyLlama-1.1B` (`32Q/4KV`) | `TP=1 / 2 / 4` · `Q4_0Dp4a` (`0f6fde0`, `1M` ctx) | `768.7` / `894.1` / `1,145.0 MiB` (**`286.3 MiB/GPU`**) | **`620.99` / `397.40` / `135.78 tok/s`** | **`TP1 == TP4`: 100% character-identical** |
| **4× RTX 3090** (`sm_86`) · **`TP=4` Dynamic KV Growth (`>4,096`)** | `TP=4` · `FP16` · `TV_ROPE_YARN=1` (`0f6fde0`) | Grows `4,096 -> 8,192` across 4 GPUs | **`132.92 tok/s`** (`6,234` prompt tok) | Zero OOM across all 4 GPUs |

---

## 3. 1M Context Baseline, Dynamic KV Growth, Structured Outputs & Live Hot-Swap

| Hardware & Scenario | Commit | Measured Result | Verification |
| :--- | :---: | :--- | :--- |
| **Apple M5 Max** · `Inkling-2-Mini` (`1M` ctx) Long-Context NIAH | `a49ac3c` | `17.6K`: `1,326.4 tok/s` · `70K`: `939.3 tok/s` · **`139,886` tok (`140K`)**: **`615.6 tok/s`** (`25.6` dec, `31.1 GiB` RSS) | 100% exact needle retrieval (`TV-INK-8841`, `TV-INK-3297`, `TV-INK-6419`) |
| **Apple M5 Max** · `Swift-Qwen4-35B` (`1M` ctx, `enable_thinking=false`) | `a49ac3c` | **`18,973` tok NIAH**: exact hit (`41.53 s`) · `83.8K` decode **`42.02 tok/s`** (`16.0 KB/tok` KV growth) | Per-request `enable_thinking` toggle verified live |
| **RTX 4090 24 GB** (`sm_89`) · `Qwen2.5-0.5B` **1M Dynamic KV + YaRN** | `0f6fde0` | Boots at `1,250.8 MiB` (`4,096` init KV) → grows to `16,384` for **`8,924` tok** (`2.32 s`, **`3,850 tok/s`** prefill, **`254.01 tok/s`** dec) | **Exact NIAH hit (`TV-L4-8821`)** |
| **Apple M5 Max** · `Qwen2.5-0.5B` **1M Dynamic KV + YaRN** | `bf70be3` | Boots at `4,096` init KV → grows to `16,384` for **`8,946` tok** (`19.38 s`, `461.6 tok/s`) | Zero OOM; `/v1/tensvode/scheduler` `max_batch=16` |
| **M5 Max / V100 / RTX 4090** · **OpenAI Structured Outputs (`json_schema`)** | `bf70be3` / `0f6fde0` | **`161.5 tok/s`** (`0.48 s`, M5) · **`152.2 tok/s`** (`2.11 s`, V100) · **`169.3 tok/s`** (`1.33 s`, 4090) | 100% strict schema-valid JSON (`$defs`/`$ref`/`anyOf`/`allOf`/`oneOf`/`const`/bounds) |
| **Apple M5 Max** · 53× Signed Adapter Hot-Swap (`SmolLM2-135M`) | `a49ac3c` | Cold `252.7–827.1 ms` · Warm **`50.66 ms` p50 (`39.9×` vs `2,022.9 ms`)** · Rollback **`0.30 ms`** | `0.1 MiB` RSS drift across 55 generations, bit-exact rollback |
| **Tesla V100-PCIE 32 GB** · 53× Signed Adapter Hot-Swap (`SmolLM2-135M`) | `a49ac3c` | Cold 210t LoRA **`43.8 ms`** · Warm **`44.31 ms` p50** · Rollback **`0.73 ms`** | **`0.0 MiB` RSS drift** across 55 generations, bit-exact rollback |

---

## 4. GPU-Native Post-Training (LoRA `FP32`/`FP16`/`BF16`, 4-Bit `NF4 QLoRA` & Racecheck)

All runs below train **all layers × all 7 projections** (`q/k/v/o/gate/up/down`, `210` targets on `SmolLM2-135M`, `168` targets on `Qwen2.5-0.5B` with `151,936`-token vocabulary) natively on GPU with Flash GQA, batched `XA`/`GB^T` reuse, AdamW, `TVCKPT17` checkpoint resume, and strict export/verify (`max_abs_diff = 0.0`).

| Hardware & Model | Precision | Base Weight Memory | Peak GPU Alloc | Step Latency | Throughput | Loss (`before -> after`) | Verification |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Apple M5 Max** (Metal 4) · `SmolLM2-135M` (`210t`, `r=8`) | `FP32` | `405.0 MiB` | `643.6 MiB` | `62.21 ms` | **`843.9 tok/s`** | `5.346896 -> 5.148397` | `verify max_abs_diff=0.0` |
| **Apple M5 Max** (Metal 4) · `SmolLM2-135M` (`210t`, `r=8`) | `FP16` | **`202.5 MiB`** (`2.00×`) | `441.1 MiB` | `62.70 ms` | **`837.4 tok/s`** | `5.346896 -> 5.148396` | `verify max_abs_diff=0.0` |
| **Apple M5 Max** (Metal 4) · `SmolLM2-135M` (`210t`, `r=8`) | `BF16` | **`202.5 MiB`** (`2.00×`) | `441.1 MiB` | `62.49 ms` | **`840.1 tok/s`** | `5.346896 -> 5.148397` | Bit-identical SHA256 to `FP32` |
| **Apple M5 Max** (Metal 4) · `SmolLM2-135M` (`210t`, `r=8`) | **`NF4 QLoRA`** | **`53.8 MiB`** (**`7.53×`**) | **`292.4 MiB`** (`-54.6%`) | `99.12 ms` | `529.6 tok/s` | `5.487697 -> 5.288645` | `tv-lora-v2`, `verify=0.0` |
| **Apple M5 Max** (Metal 4) · `Qwen2.5-0.5B` (`168t`, 151K) | `FP32` | `1,365.0 MiB` | `2,138.5 MiB` | `118.39 ms` | **`416.7 tok/s`** | `6.144960 -> 4.776019` | `verify max_abs_diff=0.0` |
| **Apple M5 Max** (Metal 4) · `Qwen2.5-0.5B` (`168t`, 151K) | `BF16` | **`682.5 MiB`** (`2.00×`) | `1,456.0 MiB` | `119.93 ms` | `411.4 tok/s` | `6.144960 -> 4.776019` | Bit-identical SHA256 to `FP32` |
| **Apple M5 Max** (Metal 4) · `Qwen2.5-0.5B` (`168t`, 151K) | **`NF4 QLoRA`** | **`181.3 MiB`** (**`7.53×`**) | **`954.8 MiB`** (`< 1 GiB`) | `238.13 ms` | `207.2 tok/s` | `6.171162 -> 4.849237` | `tv-lora-v2`, `verify=0.0` |
| **Tesla V100 32 GB** (`sm_70`) · `SmolLM2-135M` (`210t`, `r=8`) | `FP32` | `405.0 MiB` | `584.9 MiB` | `82.21 ms` | `638.6 tok/s` | `5.346896 -> 5.147348` | `6.0×` vs `2a20cfe`; `racecheck`: **0 hazards** |
| **Tesla V100 32 GB** (`sm_70`) · `SmolLM2-135M` (`210t`, `r=8`) | `BF16` | **`202.5 MiB`** (`2.00×`) | `382.4 MiB` | **`80.04 ms`** | **`655.9 tok/s`** | `5.346896 -> 5.147348` | Bit-identical SHA256 to `FP32` |
| **Tesla V100 32 GB** (`sm_70`) · `SmolLM2-135M` (`210t`, `r=8`) | **`NF4 QLoRA`** | **`53.8 MiB`** (**`7.53×`**) | **`233.6 MiB`** (`-60.1%`) | **`84.78 ms`** | **`605.5 tok/s`** | `5.487697 -> 5.410929 -> 5.287883` | `TVCKPT17` resume `3 -> 6` verified |
| **RTX 4090 24 GB** (`sm_89`) · `Qwen2.5-0.5B` (`168t`, 151K) | `FP32` | `1,365.0 MiB` | `2,036.3 MiB` | `107.51 ms` | `453.9 tok/s` | `6.144960 -> 5.051921` | `racecheck`: **0 hazards** |
| **RTX 4090 24 GB** (`sm_89`) · `Qwen2.5-0.5B` (`168t`, 151K) | `BF16` | **`682.5 MiB`** (`2.00×`) | `1,353.8 MiB` | **`102.21 ms`** | **`477.4 tok/s`** | `6.144960 -> 5.051921` | Bit-identical SHA256 to `FP32` |
| **RTX 4090 24 GB** (`sm_89`) · `Qwen2.5-0.5B` (`168t`, 151K) | **`NF4 QLoRA`** | **`181.3 MiB`** (**`7.53×`**) | **`852.6 MiB`** (`-58.1%`) | **`107.58 ms`** | **`453.6 tok/s`** | `6.171163 -> 5.007142` | Same speed as `FP32` at `7.53×` lower base VRAM |

- **CUDA Racecheck (`compute-sanitizer --tool racecheck --error-exitcode 1`)**: Both Flash GQA / batched LoRA (`S = 63..129`, `rank = 4..32`) and all 6 mixed-precision / NF4 QLoRA kernels (`FP16`/`BF16`/`NF4` `NN`/`NT` on non-aligned `M=17, K=65, N=33`) passed with **`0 hazards (0 errors, 0 warnings)`** on both **Tesla V100 (`sm_70`)** and **RTX 4090 (`sm_89`)**.

---

## 5. Microbenchmarks

| Kernel / Primitive | Hardware | Throughput | Accuracy |
| :--- | :--- | :---: | :--- |
| Metal 4 NAX `mpp::tensor_ops::matmul2d` (`64×64×32`, FP16 → FP32) | Apple M5 Max (`Apple10` / `Metal4`) | **`39.5 TFLOPS`** (`2.76×` over `simdgroup_half8x8`) | `max_diff = 1e-6` |
| `lm_head` Q8_0 GEMV (4 rows/SG, 16 rows/TG) | Apple M5 Max (`614 GB/s` peak) | **`557 GB/s`** (`91%` of peak) | Bit-exact |
| Batched Q8_0 GEMM (`M = 4..8`, 1 row/SG) | Apple M5 Max | **`552–563 GB/s`** | Bit-exact |

---

## 6. Release & Verification Log

| Date (UTC) | Commit | Hardware | Summary |
| :--- | :---: | :--- | :--- |
| 2026-12-15 | `0f6fde0` | M5 Max + V100 32 GB + RTX 4090 24 GB + **4× RTX 3090 96 GB** | GPU-native `FP16`/`BF16` LoRA (`2.00×` base savings) & 4-bit `NF4 QLoRA` (`7.53×` savings, `0` racecheck hazards on `sm_70` & `sm_89`); 4-GPU `TP=1/2/4` (`FP16` 100% char-identical + `6,234`-tok `TP=4` dynamic KV growth); 1M dynamic KV + YaRN NIAH on RTX 4090 (`8,924` tok, `254.01 tok/s`, exact hit); live OpenAI Structured Outputs on M5 Max, V100, and RTX 4090. |
| 2026-12-15 | `a49ac3c` | M5 Max + V100-PCIE 32 GB | 1M (`1,048,576`) default context baseline; M5 Max `Inkling-2-Mini` `140K` exact NIAH (`615.6 tok/s`); `Swift-Qwen4-35B` `enable_thinking=false` `19K` exact NIAH & `83.8K` decode (`42.02 tok/s`, `16 KB/tok` KV); 53× signed live adapter hot-swap (`50.66 ms` p50 M5 Max, `44.31 ms` p50 V100, `0.0–0.1 MiB` RSS drift). |
| 2026-12-14 | `6b7cba9` | M5 Max + V100-SXM2 32 GB | CUDA Flash GQA & batched LoRA (`6.0×` speedup on V100, `73.7–77.0 ms/step`, `0` racecheck hazards); native Metal multi-layer LoRA (`60.7 ms/step`); budgeted vocab-chunked SFT/DPO & `tv-head-v1` serving. |
| 2026-12-14 | `56a1c15` / `85c1ce5` | 7 NVIDIA Gens (`T4`..`RTX 5090`/`H100`/`PRO 6000`) + `2× RTX 4090` | Full 7-gen NVIDIA CUDA bring-up (`1,378.62 tok/s` 0.5B, `748.57 tok/s` 1.5B `dp4a`, `197.07 tok/s` 2× 4090 `TP=2` 7B, `804.61 tok/s` `B=32` batching, `135.31 tok/s` 35B MoE on PRO 6000, `115.85 tok/s` 26B MoE on 5090). |
| 2026-12-13 | `41f8d0e` / `v0.1.0` | M5 Max + M2 Max | Initial `v0.1.0` release: Metal 4 NAX prefill (`1,600.6 tok/s` Inkling 2, `565.8 tok/s` Qwen4), `212.50 tok/s` Qwen4 code decode, `7.60/10.02 GB/s` NVMe SSD KV persistence. |

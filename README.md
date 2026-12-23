# Tensvode (`tv` / `tv-train`)

**A pure-Rust LLM inference, full-duplex real-time serving, model DIY, and GPU post-training engine for Apple Silicon and NVIDIA GPUs — zero vendor SDKs required to build, 1M-token context by default.**

[Website](https://sylvode.org) · [Quickstart](docs/QUICKSTART.md) · [Model DIY Guide](docs/MODEL_DIY_GUIDE.md) · [Post-Training Pipeline](docs/POST_TRAINING_AND_DIY_PIPELINE.md) · [CLI & Server Guide](docs/CLI_AND_SERVER.md) · [Hardware & Architecture](docs/HARDWARE_AND_ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARKS.md) · [Capabilities Manifest](docs/CAPABILITIES.json) · [Security](SECURITY.md) · [License](LICENSE)

---

## What Tensvode Does

Tensvode ships as a self-contained Rust binary pair — **`tv`** (inference, chat, multi-protocol serving, model DIY & quantization, benchmarks) and **`tv-train`** (LoRA, 4-bit NF4 QLoRA, SFT, DPO, GRPO, recovery fine-tuning, artifact verification) — with no Python runtime, no CUDA toolkit required at build time, and strict memory safety (`unsafe_code = "deny"` across the core workspace).

Only **hardware-measured, working capabilities** are listed in the core sections below. Compile-time stubs, hardware-untested paths, and research-only bit-widths are explicitly separated under [Experimental, Skeleton & Planned Support](#experimental-skeleton--planned-support).

---

## Core Capabilities (Hardware-Verified)

- **Zero-SDK Apple Silicon & NVIDIA GPU Execution**
  - **Apple Silicon (M2 – M5, Metal 2.4 – 4.0)**: GPU-resident inference with Metal 4 NAX acceleration, FlashAttention-2 prefill, Split-KV decoding, 16 KiB Direct-I/O NVMe streaming for 500 GB+ sparse models, and native Metal `FP32` / `FP16` / `BF16` LoRA & 4-bit `NF4` QLoRA training.
  - **NVIDIA CUDA (Volta V100 through Blackwell RTX 5090 / PRO 6000 & H100)**: Dynamically loads `libcuda.so`, `libnvrtc.so`, `libcublas.so`, and `libnccl.so` at runtime — compiles on any Linux machine without installing the CUDA SDK. Hardware-verified for CUDA Graph decode, cuBLAS Tensor Core prefill, `FP16` / `Q4_0` / `Q4_0Dp4a` / `FP8` / `NVFP4`, Direct GGUF K-Quant, **Multi-GPU Tensor Parallelism (`TP=2/4/8`)**, and native CUDA LoRA / 4-bit `NF4` QLoRA training (`compute-sanitizer --tool racecheck`: `0` hazards on V100 & RTX 4090).

- **Full 48-Shard `DeepSeek-V4.1-Flash-1214` (510 GB) on Apple M5 Max**
  - Streaming `u64` SafeTensors inspection (`0.87 s` across 48 shards / 96,085 tensors / 768M Engram rows) and sub-second read-only server startup without modifying snapshot directories.
  - Full 40-layer Metal 4 NAX execution across all four heterogeneous attention classes, 4-stream Hyper-Connections, parallel QD16 16 KiB Direct-I/O reads over the `203 GB` external Engram tables (`1.17 ms` p50), and `mtp.0..2` DSpark 5-token speculative decoding (`47.8%–84.4%` acceptance, 100% greedy bit-exact vs autoregressive).
  - Supports native lossless **`MXFP4`** (`20.36 tok/s` hot M=1, `5/5` Rust compile-and-test pass) and zero-calibration online **`2.50 bpw`** (`KL = 0.2063`, `5/5` Rust compile-and-test pass), plus standalone Merkle-verified `TVQPACK` v1.0 containers (fail-closed bad-page rejection) and single-expert transactional edit / CAS / undo.
  - *Ultra-low-bit `1.00–1.15 bpw` online quantization is research-only; see [Experimental, Skeleton & Planned Support](#experimental-skeleton--planned-support).*

- **1M-Token (`1,048,576`) Context Baseline with Dynamic KV Growth**
  - Every resident GPU backend defaults to a **1M-token logical context** while starting at **4,096 physical KV tokens** (`< 50 MiB` initial KV on dense models) and growing dynamically on demand via GPU-to-GPU copy.
  - Supports **YaRN NTK-by-parts RoPE scaling** (`TV_ROPE_YARN=1`), sub-millisecond **GPU Blit prefix caching** (`99.8%` reuse on 32K multi-turn sessions), cross-restart **NVMe SSD KV persistence** (`7.60 GB/s` write / `10.02 GB/s` read plaintext; optional ChaCha20-Poly1305 encryption via `TV_QWEN4_SSD_ENCRYPT=1`), and **`0.177 ms` O(1) state rollback** on 1M KV / indexer caches.

- **Full-Duplex Multi-Protocol Serving (`tv serve`)**
  - **OpenAI & Anthropic HTTP/SSE**: Drop-in `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`, **`/v1/messages` (Anthropic Messages API)**, `/v1/models`, and `/health`, with incremental `delta.tool_calls`, `reasoning_content`, per-request `enable_thinking`, and thinking-token budgets (`TV_QWEN4_THINK_BUDGET`).
  - **Full-Duplex Real-Time Streaming (`--enable-ws --enable-quic`)**:
    - **WebSocket `/v1/realtime`**: Bidirectional text/audio sessions with `session.update`, incremental turns, and `conversation.item.truncate` barge-in rollback (`11.68 ms` on standalone `TVQPACK`).
    - **Native Binary TCP (`tv-tcp/v1`)**: 24-byte framed full-duplex transport supporting per-session `system_prompt`, `enable_thinking`, `stop_sequences`, persistent 1M multi-turn KV slots, and urgent `ControlInterrupt` barge-in (`11.35 ms` on standalone `TVQPACK`).
    - **UDP QUIC & WebTransport (`ALPN tv-rt/1`)**: Self-signed SPKI-pinned QUIC streams plus **RFC 9221 unreliable datagrams** (`0.08–0.10 ms` local RTT) for low-latency voice/video clients.
  - **Strict OpenAI Structured Outputs (`response_format: json_schema`)**: Token-level FSM logit masking across dense, `Gemma 4`, `Qwen3.5/4`, and `Inkling 2` engines supporting `$defs`/`definitions`, local `$ref` (with cycle guard), `anyOf`, `oneOf`, `allOf`, `const`, `enum`, type arrays, and numeric/length bounds; unsupported keywords (`pattern`, `not`) fail closed with HTTP `400`.
  - **Live Adapter & Composition Hot-Swap**: Signed activation and sub-millisecond rollback of trained LoRA / head adapters (`/v1/tensvode/adapter/*`) and declarative `tv-compose/v1` overlays (`/v1/tensvode/compose/*`) with zero base-model duplication and per-request isolation domains.

- **Model DIY, MoE Expert Pruning & Declarative Composition (`tv compose` / `tv quant` / `tv component`)**
  - End-to-end MoE expert pruning and bit-exact reverse-patch reconstruction (`Inkling-2-Mini` verified on Apple M5 Max), variable loop depth control, standalone package materialization, declarative `tv-compose/v1` graph overlays (taps, JEV/JEPA heads, gated writebacks), and frozen-base recovery fine-tuning with blind evaluation. See the [Model DIY Guide](docs/MODEL_DIY_GUIDE.md).

- **GPU-Native Fine-Tuning & 4-Bit NF4 QLoRA (`tv-train`)**
  - Multi-layer, all-7-projection (`q/k/v/o/gate/up/down`) LoRA training in `FP32`, `FP16`, `BF16`, and **4-bit Double-Quantized NF4 QLoRA (`7.53×` base compression)** natively on both **Apple Silicon Metal** and **NVIDIA CUDA**.
  - Supports SFT, DPO, GRPO, PPO, gradient checkpointing (`--grad-checkpoint`), deterministic checkpoint resume (`--save-ckpt` / `--resume-ckpt`), and strict export/reload verification (`tv-train export --strict`, `tv-train verify --strict`).

- **Hardware-Verified Model Families & Formats**
  - **Models**: `DeepSeek-V4.1-Flash-1214` (40L 384-expert MoE + 203 GB Engram + DSpark MTP, M5 Max), `Qwen4-35B-A3B` & `Qwen3.5` (hybrid Gated DeltaNet + GQA + MoE), `Inkling-2-Mini` (looped 128-expert MoE + `dspark` + `mmproj` vision), `Gemma 4` / `Gemma 3`, `SenseNova-Loop-9B`, `Qwen2` / `Qwen2.5` / `Qwen3` / `Qwen3-MoE`, `Llama` / `TinyLlama` / `SmolLM2`, `Mistral`, and `HY-MT`.
  - **Formats**: Sharded & single-file GGUF (`Q2_K`–`Q8_0`, `IQ4_XS`, `NVFP4`, `MXFP8`), HuggingFace SafeTensors (`F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E8M0`, `I8`), and standalone `TVQPACK` v1.0 containers.

---

## Experimental, Skeleton & Planned Support

Tensvode keeps strict boundaries between hardware-verified features and work that is compile-verified only, awaiting physical hardware validation, or intended strictly for research. Components below **should not be treated as production-verified**:

| Component / Feature | Current Maturity | What Exists Today vs. What Is Missing |
| :--- | :---: | :--- |
| **AMD ROCm / HIP** (`backend-rocm`) | **Compile / Dynamic-Load Skeleton** | Zero-SDK `dlopen` wrapper for `libamdhip64.so`, ISA profiles (RDNA 3/4, CDNA 2/3/4, Strix Halo), and HIP kernel descriptors. Fails closed on missing driver; **not yet benchmarked on physical AMD GPUs**. |
| **Huawei Ascend CANN** (`cann-core`) | **Compile / Dynamic-Load Skeleton** | Zero-SDK `dlopen` wrapper for `libascendcl.so` / `libhccl.so`, Ascend C tiling planners, and CI simulation tests. Fails closed on driverless hosts; **not yet benchmarked on physical Ascend NPUs**. |
| **Intel oneAPI Level Zero / XMX** (`backend-intel`) | **Compile / Dynamic-Load Skeleton** | Zero-SDK `dlopen` wrapper for `libze_loader.so.1` and Xe/XMX dispatch contracts. Strictly fails closed (`Unsupported`) when runtime symbols are absent; **not yet benchmarked on physical Intel Arc / XPU hardware**. |
| **Vulkan 1.3 SPIR-V & WebGPU (WGSL)** (`backend-vulkan`, `backend-wgpu`) | **Compile / Contract Skeleton** | Zero-SDK SPIR-V 1.6 emitter/validator, ICD probe, and WGSL buffer-limit contracts. **Not wired into full production LLM serving or hardware-benchmarked**. |
| **Apple Neural Engine (ANE)** | **Planned / Contract Only** | Capability-lowering descriptors exist in `quant-lowering`; **no live ANE inference runtime**. |
| **CUDA DeepSeek-V4.1 40L, New Unified Quant Kernels & Multi-Node Distributed (`EP` / `CP` / TCP Ring / ZeRO)** | **Compile & Unit-Verified (Untested on Hardware)** | Single-stream CUDA 40L DS4.1 / CUDA Graph invalidation guards, new unified quant CUDA kernels, and multi-rank `EP` / `CP` / TCP Ring AllReduce crates compile and pass unit tests, but **have not yet been verified on physical NVIDIA GPUs** (unlike CUDA dense/GGUF/Qwen4/Inkling2, `TP=2/4/8`, and CUDA LoRA/QLoRA, which are hardware-measured). |
| **C11 FFI, iOS & Android JNI Bindings** (`engine-ffi`, `engine-ios`, `engine-android`) | **ABI & Host Unit-Verified** | Generational 64-bit `TvHandle` C ABI, streaming/real-time C exports, iOS Jetsam & Android `onTrimMemory` pressure adapters, and JNI entry points compile cleanly and pass host tests. **No prebuilt XCFramework / AAR releases or on-device phone benchmarks yet**. |
| **DeepSeek-V4.1 Ultra-Low-Bit Online Quantization (`1.00–1.15 bpw`)** | **Research / Experimental** | Online RTN `1.15 bpw` runs at `25.30 tok/s` hot M=1 on M5 Max (`KL = 1.0031`, `70.1%` Top-1, `90.3%` Top-5) but **fails strict code generation (`0/5` Rust compile/test pass)**; `1.00 bpw` collapses (`KL = 4.1308`). The release gate automatically blocks production sign-off (`exit 59`). **Use native `MXFP4` or `2.50 bpw` for production code generation** (both verified `5/5` Rust compile/test). |
| **Direct LoRA / SFT Training on Quantized GGUF Weights** | **Unsupported (Fail-Closed)** | Explicitly rejected at runtime. Post-training requires HuggingFace SafeTensors base models (use `tv-train qlora` for 4-bit NF4 base compression during training). |

---

## Install

### Prebuilt Release Archives (Recommended)

Official prebuilt archives containing both `tv` and `tv-train` are published on [GitHub Releases](https://github.com/sylvode/tensvode/releases) for three targets:

- `aarch64-apple-darwin` (Apple Silicon macOS, CPU + Metal)
- `x86_64-unknown-linux-gnu` (Linux x86\_64, CPU + Zero-SDK CUDA)
- `aarch64-unknown-linux-gnu` (Linux ARM64, CPU + Zero-SDK CUDA)

Download the archive for your platform along with `SHA256SUMS.txt` and verify the checksum before extracting:

```sh
VERSION=v0.6.5
TARGET=aarch64-apple-darwin   # or x86_64-unknown-linux-gnu / aarch64-unknown-linux-gnu
BASE="https://github.com/sylvode/tensvode/releases/download/${VERSION}"

curl -fsSLO "${BASE}/tensvode-${VERSION}-${TARGET}.tar.gz"
curl -fsSLO "${BASE}/SHA256SUMS.txt"

# Verify SHA-256 (macOS: shasum -a 256 --check --ignore-missing; Linux: sha256sum -c --ignore-missing)
shasum -a 256 -c --ignore-missing SHA256SUMS.txt

tar -xzf "tensvode-${VERSION}-${TARGET}.tar.gz"
install -m 755 "tensvode-${VERSION}-${TARGET}/tv" ~/.local/bin/tv
install -m 755 "tensvode-${VERSION}-${TARGET}/tv-train" ~/.local/bin/tv-train
```

### Scripted Installer (Download, Inspect, Then Run)

You can also use `scripts/install.sh`, which verifies `SHA256SUMS.txt` and fails closed without falling back to a source build when `TV_VERSION` is pinned:

```sh
curl -fsSL https://raw.githubusercontent.com/sylvode/tensvode/v0.6.5/scripts/install.sh -o install.sh
# Inspect install.sh, then run with pinned version:
TV_VERSION=v0.6.5 sh install.sh
```

Verify installation and detected GPUs / CPU SIMD capabilities:

```sh
tv --version
tv-train --version
tv inspect
```

### Build from Source (Other Targets & Custom Features)

Source builds are required for other targets (such as `x86_64-apple-darwin`) or custom feature combinations (such as enabling `--features "quic"`). Requires Rust `1.100.1` (pinned in `rust-toolchain.toml` and `Cargo.toml`); no vendor GPU SDK is required at build time.

```sh
git clone https://github.com/sylvode/tensvode.git
cd tensvode

# macOS Apple Silicon (Metal inference + QUIC/WebTransport real-time serving + Metal LoRA/QLoRA)
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu metal quic"
cargo build --release --locked -p tensvode-trainer-cli --no-default-features --features "cpu metal"

# Linux with NVIDIA CUDA (Zero-SDK — no CUDA toolkit needed at build time)
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu cuda quic"
cargo build --release --locked -p tensvode-trainer-cli --no-default-features --features "cpu cuda"

# Linux CPU-only
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu"
```

---

## Quickstart

### 1. Pull a Model & Chat

```sh
tv pull inkling2-mini
tv pull qwen4-35b
tv list
tv chat inkling2-mini
```

### 2. Single-Turn CLI Inference

```sh
tv infer --model inkling2-mini \
  --prompt "Write a concise Rust function to reverse a string." \
  --max-tokens 128
```

### 3. OpenAI, Anthropic & Full-Duplex Real-Time Server (`tv serve`)

```sh
# Start OpenAI + Anthropic + WebSocket (/v1/realtime) + Binary TCP (tv-tcp/v1) + UDP QUIC server
tv serve --model /path/to/model \
  --require-real-model \
  --host 127.0.0.1 --port 18080 \
  --enable-ws --enable-quic --quic-port 18081 \
  --enable-webtransport

# Serve a standalone fused Inkling-2 + JEV TVQPACK v5 package (embedded head & writeback, no --jev-head needed)
tv serve --model /path/to/inkling2-tvqpack \
  --require-real-model \
  --host 127.0.0.1 --port 18080 \
  --kv-cache-dir ./ssd_kv --kv-cache-max-mib 256
```

### 3b. Verification & Benchmarking (`tv bench`)

```sh
# Compile and verify mathematical specification plans
tv bench math plan --registry spec/math --out ./math_plan.json
tv bench smoke
tv bench p1p6 --suite default --model /path/to/model
```

Query OpenAI `/v1/chat/completions` with strict Structured Outputs:

```sh
curl -s http://127.0.0.1:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local-model",
    "messages": [{"role": "user", "content": "Return status ok with score 95."}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "status_report",
        "strict": true,
        "schema": {
          "type": "object",
          "additionalProperties": false,
          "required": ["status", "score"],
          "properties": {
            "status": {"const": "ok"},
            "score": {"type": "integer", "minimum": 0, "maximum": 100}
          }
        }
      }
    }
  }'
```

Query Anthropic `/v1/messages`:

```sh
curl -s http://127.0.0.1:18080/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "local-model",
    "max_tokens": 64,
    "system": "Answer concisely.",
    "messages": [{"role": "user", "content": "What is 6 * 7?"}]
  }'
```

### 4. Multi-GPU Tensor Parallelism (NVIDIA CUDA)

```sh
TV_CUDA_TP=4 TV_CUDA_QUANT=q4_0_dp4a TV_ROPE_YARN=1 \
tv serve --model /path/to/hf-model --host 127.0.0.1 --port 18080
```

### 5. GPU-Native LoRA & 4-Bit NF4 QLoRA Training

```sh
# Mixed-precision BF16 LoRA across all layers & projections (use --backend metal on Mac, cuda on NVIDIA)
tv-train lora --strict --backend cuda --precision bf16 \
  --model /path/to/hf-model --dataset /path/to/train.jsonl \
  --target-layer multi --layers all --targets all \
  --rank 8 --steps 20 --lr 5e-4 --out ./adapter_bf16

# 4-bit Double-Quantized NF4 QLoRA (7.53x base memory reduction)
tv-train qlora --strict --backend cuda \
  --model /path/to/hf-model --dataset /path/to/train.jsonl \
  --layers all --targets all --rank 8 --steps 20 --lr 5e-4 \
  --save-ckpt ./qlora.ckpt --out ./adapter_nf4

# Serve the trained adapter immediately
tv serve --model /path/to/hf-model --adapter ./adapter_nf4 --port 18080
```

---

## Verified Hardware Highlights

All numbers below were measured on real hardware. Complete tables and hardware testbeds live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### Inference & Serving

| Workload / Model | Hardware & Mode | Measured Performance | Notes |
| :--- | :--- | :---: | :--- |
| **`DeepSeek-V4.1-Flash-1214`** (48 shards, `510 GB`, native `MXFP4`) | Apple M5 Max (`128 GB`, Metal 4 NAX, `52 GiB` LRU) | **`20.36 tok/s`** hot M=1 · **`22.22 tok/s`** steady DSpark | `1.17 ms` p50 QD16 Direct-I/O `203 GB` Engram · `47.8%–84.4%` DSpark 5-tok accept (`5.22 tok/cyc` Python) · **`5/5` Rust exec** · `0.177 ms` 1M O(1) rollback · `0` swaps |
| **`DeepSeek-V4.1-Flash-1214`** (online `2.50 bpw`) | Apple M5 Max (`128 GB`, Metal 4 NAX) | **`KL = 0.2063`** · **`Top-1 = 86.8%`** · **`Top-5 = 98.6%`** | Zero-calibration RTN · **`5/5` Rust compile/test pass (`+0.0pp` drop)** · production quality gate PASS |
| **`DeepSeek-V4.1-Flash-1214`** (online `1.15 bpw`, *Research Only*) | Apple M5 Max (`128 GB`, Metal 4 NAX) | **`25.30 tok/s`** hot M=1 · `23.96 tok/s` steady DSpark | `41.11 GiB` peak · `KL = 1.0031`, `0/5` Rust exec — research only; use `MXFP4` or `2.50 bpw` for production codegen |
| **Full-Duplex `tv serve` (OpenAI + Anthropic + WS + `tv-tcp/v1` + QUIC)** | Apple M5 Max (standalone `TVQPACK` & live `510 GB` DS4.1) | **`0.080–0.086 ms`** QUIC Datagram RTT · **`11.35 ms`** TCP barge-in | `< 1 s` read-only `510 GB` boot (`0` sidecars), `11.68 ms` WS truncate (`TVQPACK`), `1M` context, `0` swaps |
| **`Qwen2.5-0.5B`** (`Q4_0`) | NVIDIA RTX 5090 (`sm_120`) | **`1,378.62 tok/s`** | `836.54 tok/s` on RTX 4090 · `527.85 tok/s` on V100 · `502.55 tok/s` on M5 Max |
| **`Qwen2.5-1.5B`** (`Q4_0Dp4a`) | NVIDIA RTX 5090 / 4090 / H100 | **`748.57` / `597.68` / `512.53 tok/s`** | `480.71 tok/s` on RTX 3090 · `189.80 tok/s` on T4 |
| **`Qwen2.5-7B-Q4_K_M`** (Direct GGUF) | 2× RTX 4090 (`TP=2`) / 1× RTX 5090 | **`197.07` / `193.55 tok/s`** | `804.61 tok/s` aggregate at `B=32` on RTX PRO 6000 (`792.10 tok/s` on H100) |
| **`TinyLlama-1.1B`** (`TP=1/2/4` + 1M KV) | **4× RTX 3090** (`sm_86`, 96 GB) | **`620.99` / `397.40` / `135.78 tok/s`** (`Q4_0Dp4a`) | `FP16` `TP1==TP2==TP4` 100% identical; `6,234`-tok dynamic KV growth across all 4 GPUs |
| **`Qwen4-35B-A3B`** (35B Hybrid MoE) | Apple M5 Max (`128 GB`, Metal 4) | **`212.50 tok/s`** (code) · **`154.19 tok/s`** (prose) | `99.8%` L1 prefix hit at 32K · `7.60 / 10.02 GB/s` NVMe SSD KV |
| **`Swift-Qwen4-35B-A3B`** (35B MoE) | RTX PRO 6000 / 6000 Ada / H100 | **`135.31` / `131.90` / `112.85 tok/s`** | `19.74 GiB` VRAM · `111–136 ms` TTFT |
| **`Inkling-2-Mini`** (26B Looped MoE) | Apple M5 Max (Metal 4 NAX) | **`1,600.6 tok/s`** prefill · **`120.40 tok/s`** decode | `139,886`-tok (`140K`) exact needle retrieval at `615.6 tok/s`; lossless K96/K64 MoE pruning & reverse reconstruction |
| **`Inkling-2-Mini` Fused `TVQPACK v5`** (`Group32Q4`, 128E + Embedded JEV & Writeback) | **NVIDIA H100 NVL 94 GB** (`cuda-resident`, `123edbd`) | **`12.94 tok/s`** avg chat · **`4.04 ms`** Loop-1 p95 | `17.0 GiB` VRAM · `19.7 GiB` RSS · `8/8` coherent chat · `10/10` security probes · `5.64×` 32 MiB SSD-KV cold→warm (`3563 → 632 ms`) · `parent_reads = 0` |
| **1M Dynamic KV + YaRN NIAH (`8,924` tok)** | NVIDIA RTX 4090 (`sm_89`) | **`3,850 tok/s`** prefill · **`254.01 tok/s`** decode | Boots at `1,250.8 MiB`, grows to `16,384` on demand, exact needle hit |
| **Live OpenAI Structured Outputs** | M5 Max / V100 / RTX 4090 | **`161.5` / `152.2` / `169.3 tok/s`** | 100% schema-valid JSON on `$defs`/`$ref`/`anyOf`/`allOf`/`const`/bounds |

### GPU-Native LoRA & 4-Bit NF4 QLoRA Training (All Layers × 7 Projections)

| Hardware & Model | `FP32` LoRA | `BF16` LoRA (`2.00×` Base Savings) | **4-Bit `NF4 QLoRA` (`7.53×` Base Savings)** |
| :--- | :---: | :---: | :---: |
| **Apple M5 Max** · `SmolLM2-135M` (`210` targets) | `643.6 MiB` · `843.9 tok/s` | `441.1 MiB` · `840.1 tok/s` (exact parity) | **`292.4 MiB`** (`-54.6%`) · `529.6 tok/s` |
| **Apple M5 Max** · `Qwen2.5-0.5B` (`168` targets, 151K vocab) | `2,138.5 MiB` · `416.7 tok/s` | `1,456.0 MiB` · `411.4 tok/s` (exact parity) | **`954.8 MiB`** (`< 1 GiB`) · `207.2 tok/s` |
| **Tesla V100 32 GB** · `SmolLM2-135M` (`210` targets) | `584.9 MiB` · `638.6 tok/s` | **`382.4 MiB` · `655.9 tok/s`** | **`233.6 MiB`** (`-60.1%`) · **`605.5 tok/s`** · `0` racecheck hazards |
| **RTX 4090 24 GB** · `Qwen2.5-0.5B` (`168` targets, 151K vocab) | `2,036.3 MiB` · `453.9 tok/s` | **`1,353.8 MiB` · `477.4 tok/s`** | **`852.6 MiB`** (`-58.1%`) · **`453.6 tok/s`** · `0` racecheck hazards |

---

## Documentation

- [Quickstart Guide](docs/QUICKSTART.md) — Installation, pulling models, running `tv serve`, multi-GPU Tensor Parallelism, and GPU LoRA/QLoRA fine-tuning.
- [Model DIY Guide](docs/MODEL_DIY_GUIDE.md) — End-to-end MoE expert pruning and lossless reconstruction, variable loop depth, live `tv-compose/v1` overlays, frozen-base recovery with blind evaluation, and full-duplex QUIC/WebSocket serving.
- [CLI & Server Reference](docs/CLI_AND_SERVER.md) — Full `tv` and `tv-train` commands, OpenAI & Anthropic HTTP endpoints, WebSocket / `tv-tcp/v1` / QUIC protocols, Structured Outputs, live adapter hot-swap, and environment variables.
- [Hardware & Architecture](docs/HARDWARE_AND_ARCHITECTURE.md) — Accelerator verification matrix, supported model families and quantizations, and workspace design.
- [Benchmarks](docs/BENCHMARKS.md) — Complete Apple Silicon and NVIDIA single-GPU / multi-GPU benchmark ledger.
- [Capabilities Manifest](docs/CAPABILITIES.json) — Machine-readable capability and verification-tier table (`tv-train capabilities --json`).
- [Metal Optimization Playbook](docs/METAL_OPTIMIZATION_PLAYBOOK.md) — Apple Silicon MSL kernel design and roofline tuning notes.
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security Policy](SECURITY.md)

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Copyright 2026 [Sylvode](https://sylvode.org).

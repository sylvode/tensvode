# Tensvode (`tv` / `tv-train`)

**High-performance, memory-safe Rust inference and training engine for modern hybrid, MoE, looped, and multimodal models across heterogeneous hardware.**

[Website (`sylvode.org`)](https://sylvode.org) · [Quickstart](docs/QUICKSTART.md) · [CLI & Server Guide](docs/CLI_AND_SERVER.md) · [Hardware & Architecture](docs/HARDWARE_AND_ARCHITECTURE.md) · [Security Policy](SECURITY.md) · [License](LICENSE)

---

## Why Tensvode

Tensvode is built from the ground up in pure Rust (Edition 2024, MSRV `1.85.0`, **214 modular crates**) to deliver bare-metal inference throughput without sacrificing memory safety, multi-tenant isolation, or zero-SDK portability.

- **Zero-SDK Compilation, Five-Vendor Runtime Acceleration**: Compiles cleanly on any host with `--no-default-features` (zero CUDA, ROCm, CANN, Level Zero, or mobile SDK required at build time) while dynamically loading native accelerators at runtime:
  - **Apple Silicon Metal (2.4 – 4.0)**: Single-command-buffer GPU-resident execution compatible across Apple M2 Max (32 GB) through Apple M5 Max (128 GB).
  - **NVIDIA CUDA**: Runtime `dlopen` Driver API, executable PTX 7.8 kernels, CUDA Graph lease draining, and NCCL collectives.
  - **Huawei Ascend CANN**: Runtime `dlopen` AscendCL / `aclnn` (Ascend 910A/910B/910C/310P, 512 B HBM alignment) and HCCL collectives.
  - **AMD ROCm / HIP**: Runtime `dlopen` `libamdhip64` supporting RDNA 4 (`RX 9070 XT`), Ryzen AI Max+ Strix Halo (`gfx1151`, up to 128 GB unified memory), and CDNA 3/4 (`MI300X`–`MI355X`).
  - **Intel Level Zero / XMX**: Runtime `dlopen` `libze_loader` supporting Arc Battlemage (`Xe2-HPG`) and Core Ultra Lunar Lake / Panther Lake (`Xe2-LPG` / `Xe3-LPG`) unified-memory XMX engines.
  - **CPU & Mobile**: ARM NEON, x86 AVX2 / AVX-512, BLIS GEMM, plus generational C11 / iOS / Android JNI host bridges.
- **Native Support for Next-Generation Model Architectures**:
  - **Hybrid Linear + Attention MoE**: Full zero-FP32-expansion sharded GGUF execution for `Qwen4-35B-A3B` (30-layer Gated DeltaNet + 10-layer Partial-RoPE GQA + 256-expert Top-8 MoE + 4-Stream Hyper-Connections + `blk.40` MTP + sparse Top-K indexer).
  - **Looped & Variable-Depth Transformers**: Native execution for `Inkling 2 Mini` / `TML-d24-varloop-research` (24 physical → 48+ looped layers, 5:1 1024-window SWA + global relative bias, 128-expert SITU MoE, native GGML `NVFP4`) and `SenseNova-Loop-9B` (2-Stream mHC Sinkhorn-Knopp).
  - **Mainstream GGUF, HuggingFace & Multimodal**: Generic resident Metal executor for `Qwen2` / `Qwen3` / `Qwen3-MoE` / `Llama` / `Gemma3` / `Mistral` plus `mmproj` / `image_url` vision inputs.
- **Lossless Speculative Decoding**: Fused GPU `blk.40` MTP, `DFlash2` multi-layer draft runtime, and adaptive suffix N-gram drafting with strict zero-relaxation verification.
- **Multi-Tier Prefix & NVMe SSD KV Persistence**:
  - Sub-millisecond GPU Blit prefix snapshots across multi-turn coding agent sessions (`99.8%` prefix cache reuse at 32K context).
  - High-throughput NVMe SSD KV persistence (`7.60 GB/s` write, `10.02 GB/s` read default plaintext; optional 8-core parallel ChaCha20-Poly1305 AEAD encryption via `TV_QWEN4_SSD_ENCRYPT=1` at `2.63 GB/s` write / `3.08 GB/s` read).
  - Chunked SHA-256 prefix matching and `CacheBlend` selective recomputation.
- **Production OpenAI-Compatible Serving (`tv serve`)**: Real-time SSE streaming with incremental `delta.tool_calls`, `reasoning_content`, configurable thinking-token budget (`TV_QWEN4_THINK_BUDGET`), complete JSON Schema finite-state-machine constrained decoding, and multi-slot concurrent scheduling.
- **Memory & Multi-Tenant Safety**: Workspace-wide `unsafe_code = "deny"`, `unwrap_used = "deny"`, `expect_used = "deny"`, `IsolationDomainId` cache partitioning with deterministic zeroization, and zero unsealed `mmap`.

---

## One-Line Installation

Install prebuilt `tv` and `tv-train` binaries (or fall back automatically to a local Cargo release build):

```sh
curl -fsSL https://sylvode.org/install.sh | sh
```

Or directly from GitHub:

```sh
curl -fsSL https://raw.githubusercontent.com/sylvode/tensvode/main/scripts/install.sh | sh
```

Verify installation and probe available accelerators:

```sh
tv inspect
```

### Build from Source

Requires Rust `1.85.0+` (`1.100.1` recommended).

```sh
git clone https://github.com/sylvode/tensvode.git
cd tensvode

# Apple Silicon macOS (CPU + Metal)
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu metal"

# Linux CPU (zero vendor SDK dependencies)
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu"

# Linux with dynamic NVIDIA CUDA or Huawei Ascend CANN support
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu cuda"
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu cann"

# Training & SFT CLI
cargo build --release --locked -p tensvode-trainer-cli --no-default-features --features "cpu"
```

---

## Quickstart

### 1. Pull a Model (`tv pull` / `tv list`)

```sh
# Pull a curated model alias (resumable download into ~/.cache/tensvode/models/)
tv pull inkling2-mini
tv pull qwen4-35b
tv pull swift-qwen4-35b

# Or pull any HuggingFace GGUF / SafeTensors repository directly
tv pull unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M

# Inspect cached models and curated aliases
tv list
```

### 2. Interactive Multi-Turn Chat (`tv chat`)

```sh
# Chat with a pulled model alias or local GGUF/HF path (streams live with KV prefix reuse)
tv chat inkling2-mini
tv chat --model /path/to/Qwen4-35B-A3B-UD-Q4_K_M --think-budget 768
```

### 3. Single-Turn CLI Inference (`tv infer`)

```sh
# Single-file or sharded GGUF model (e.g., Qwen4-35B-A3B, Inkling-2-Mini, Qwen3, Llama)
tv infer --model inkling2-mini \
  --prompt "Write a concise Rust function to reverse a string." \
  --max-tokens 128

# HuggingFace SafeTensors model directory
tv infer --model /path/to/hf-model-dir --prompt "Explain memory ordering in Rust." --max-tokens 128
```

### 4. Start OpenAI-Compatible Server (`tv serve`)

```sh
# Start server on 127.0.0.1:18080 with NVMe SSD KV persistence and thinking budget
TV_QWEN4_SSD_CACHE_DIR=~/.cache/tensvode/kv \
TV_QWEN4_THINK_BUDGET=768 \
tv serve --model /path/to/Qwen4-35B-A3B-UD-Q4_K_M --host 127.0.0.1 --port 18080
```

Query with any OpenAI-compatible client or `curl`:

```sh
curl -s http://127.0.0.1:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-UD-Q4_K_M",
    "messages": [{"role": "user", "content": "Implement binary search in Rust."}],
    "stream": true,
    "max_tokens": 256
  }'
```

### 3. Benchmark Your Hardware (`tv bench`)

```sh
# Standard P1-P6 prose/code/CoT/SARIF/multi-turn/RAG suite
tv bench p1p6 --model /path/to/Qwen4-35B-A3B-UD-Q4_K_M

# Coding and tool-calling suite (C1-C6)
tv bench p1p6 --suite code-tools --model /path/to/Qwen4-35B-A3B-UD-Q4_K_M

# Long-context prefill & decode scaling
tv bench prefill --model /path/to/Qwen4-35B-A3B-UD-Q4_K_M --tokens 2048,4096,20441

# NVMe SSD KV slab throughput benchmark
tv bench kv
```

---

## Verified Apple Silicon Benchmarks

Measurements recorded on local **Apple M5 Max (128 GB, Metal 4 NAX, 614 GB/s)** and **Apple M2 Max (32 GB, Metal 3 / Apple8, 400 GB/s)** hardware. Full A/B tables, wave progressions, and commit-stamped logs live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Model / Workload | Hardware / Mode | Throughput | Latency / Notes |
| :--- | :--- | :---: | :--- |
| **`Inkling-2-Mini`** (26.4B, 2K–28K Prefill) | M5 Max · Metal 4 NAX (`B=2048`) + FP16 MoE | **`1,600.6 tok/s` peak** | `22.79 s` 28K cold 55-tool TTFT (`1,231 tok/s` avg); `285 ms` cached (`temp=0.70`) |
| **`Inkling-2-Mini`** (26.4B, 1K–28K Prefill) | M2 Max (32 GB) · `simdgroup_half8x8` (`B=1024`) | **`384.0 tok/s` peak** | `277.3 tok/s` at 25.5K; `694.8 ms` 28K cached TTFT (`19.94 tok/s`, `temp=0.70`) |
| **`Inkling-2-Mini`** (48 Eff. Layers, Code Refactor) | M5 Max · Resident `NVFP4`/`Q8_0` + GPU `dspark` (`K=3`) | **`120.40 tok/s`** | `1.78x` over AR, 100% greedy bit-exact (fits 32 GB Mac) |
| **`Inkling-2-Mini`** (48 Eff. Layers, Pure AR) | M5 Max · Single-CmdBuf Resident `NVFP4` + `Q8_0` | **`76.43–79.4 tok/s`** | `149–212 ms` TTFT (`557 GB/s` LM head, `16.61 GB`) |
| **`Swift-Qwen4-35B-A3B`** (8K Cold Prefill) | M5 Max · `Q4_K_M` + Metal 4 NAX (`64x64` + MoE SGMM) | **`565.8 tok/s` prefill** | `13.62 s` 8K TTFT (`+12.6%` over NAX=0); `76.2–84.5 tok/s` decode |
| **`Qwen4-35B-A3B`** (Code Repair `C4`) | M5 Max · `UD-Q4_K_M` + `Q4_FAST=2` + MTP/Suffix | **`212.50 tok/s`** | `4.7 ms/tok` (`189.78 tok/s` bit-exact) |
| **`Qwen4-35B-A3B`** (Prose `P1`) | M5 Max · `UD-Q4_K_M` + `Q4_FAST=2` + `blk.40` MTP | **`154.19 tok/s`** | `6.5 ms/tok` (`140.91 tok/s` bit-exact) |
| **`Qwen4-35B-A3B`** (20,441-tok Context) | M5 Max · `B=256` FA2 + Chunk32 DeltaNet + Split-KV | **`426.03 tok/s` prefill** | **`95.16 tok/s` decode** at 20K context |
| **`Qwen4-35B-A3B`** (32K Multi-Turn Agent) | M5 Max · GPU Blit Prefix Cache (27 turns) | **`99.8%` prefix hit** | `617 ms` TTFT at 32,063 tokens |
| **`Qwen4-35B-A3B`** (Cross-Restart SSD KV) | M5 Max · NVMe Extent (`TV_QWEN4_SSD_ENCRYPT=0`) | **`7.60 GB/s` W · `10.02 GB/s` R** | `281.5 ms` cold-restart TTFT (`9.10x` speedup) |
| **`Qwen4-35B-A3B`** (Encrypted SSD KV) | M5 Max · 8-Core ChaCha20-Poly1305 (`ENCRYPT=1`) | **`2.63 GB/s` W · `3.08 GB/s` R** | `309.2 ms` cold-restart TTFT (`8.28x` speedup) |
| **`Qwen2.5-0.5B-Instruct`** | M5 Max · `Q4_0` + `INT8-KV` Resident Metal | **`502.55 tok/s`** | `43.4 ms` TTFT |
| **`SmolLM2-135M-Instruct`** | M5 Max · `Q4_0` + `INT8-KV` Resident Metal | **`673.95 tok/s`** | `1.5 ms/tok` |

---

## Documentation

- [Quickstart Guide](docs/QUICKSTART.md) — Installation, model setup, first inference, and OpenAI client integration.
- [CLI & Server Reference](docs/CLI_AND_SERVER.md) — Complete flags, HTTP API endpoints, tool calling, JSON Schema constraints, multimodal vision, and environment variables.
- [Hardware & Architecture](docs/HARDWARE_AND_ARCHITECTURE.md) — Five-vendor accelerator matrix, 214-crate workspace architecture, security invariants, and verification scripts.
- [Benchmarks](docs/BENCHMARKS.md) — Live-updated Apple Silicon (M5 Max & M2 Max) benchmark ledger with commit-stamped Wave 1/Wave 2 progressions and NAX A/B numbers.
- [Metal Optimization Playbook](docs/METAL_OPTIMIZATION_PLAYBOOK.md) — Empirically verified Apple Silicon MSL kernel rules, shared primitive composition, and roofline parity gates.
- [Contributing](CONTRIBUTING.md) · [Security Policy](SECURITY.md) · [Changelog](CHANGELOG.md)

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Copyright 2026 [Sylvode](https://sylvode.org).

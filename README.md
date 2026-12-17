# Tensvode (`tv` / `tv-train`)

**A fast, pure-Rust LLM inference, OpenAI-compatible serving, and GPU post-training engine for Apple Silicon and NVIDIA GPUs — zero vendor SDKs required to build, 1M-token context by default.**

[Website](https://sylvode.org) · [Quickstart](docs/QUICKSTART.md) · [CLI & Server Guide](docs/CLI_AND_SERVER.md) · [Hardware & Architecture](docs/HARDWARE_AND_ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARKS.md) · [Capabilities Manifest](docs/CAPABILITIES.json) · [Security](SECURITY.md) · [License](LICENSE)

---

## What Tensvode Does

Tensvode gives you a single, self-contained Rust binary pair — **`tv`** (inference, chat, OpenAI server, benchmarks) and **`tv-train`** (LoRA, 4-bit QLoRA, SFT, DPO, evaluation, artifact verification) — with no Python runtime, no CUDA toolkit required at build time, and strict memory safety (`unsafe_code = "deny"` across the core workspace).

### Core Capabilities

- **Zero-SDK Apple Silicon & NVIDIA GPU Execution**
  - **Apple Silicon (M2 – M5, Metal 2.4 – 4.0)**: GPU-resident inference with Metal 4 NAX acceleration, FlashAttention-2 prefill, Split-KV decoding, and native Metal LoRA / 4-bit NF4 QLoRA training.
  - **NVIDIA CUDA (Volta V100 through Blackwell RTX 5090 / PRO 6000 & H100)**: Dynamically loads `libcuda.so` and `libnvrtc.so` at runtime — compiles on any Linux machine without installing the CUDA SDK. Supports CUDA Graph decode, cuBLAS Tensor Core prefill, `FP16` / `Q4_0` / `dp4a` / `FP8` / `NVFP4`, Direct GGUF K-Quant, and **Multi-GPU Tensor Parallelism (`TP=2/4/8`)**.
  - **CPU & Mobile**: ARM NEON, x86 AVX2 / AVX-512, plus C11, iOS, and Android JNI bindings.
  - **Extensible Accelerator Loaders**: Compile-verified dynamic `dlopen` backends for Huawei Ascend CANN, AMD ROCm/HIP, and Intel Level Zero (see [docs/CAPABILITIES.json](docs/CAPABILITIES.json) for the exact per-feature verification status).

- **1M-Token (`1,048,576`) Context Baseline with Dynamic KV Growth**
  - Every resident GPU backend defaults to a **1M-token logical context** while allocating only **4,096 KV tokens at startup** (`< 50 MiB` initial KV on dense models) and growing dynamically on demand via GPU-to-GPU copy.
  - Supports **YaRN NTK-by-parts RoPE scaling** (`TV_ROPE_YARN=1`), sub-millisecond **GPU Blit prefix caching** (`99.8%` reuse on 32K multi-turn coding agents), and cross-restart **NVMe SSD KV persistence** (`7.60 GB/s` write / `10.02 GB/s` read plaintext; optional parallel ChaCha20-Poly1305 encryption via `TV_QWEN4_SSD_ENCRYPT=1`).

- **Production OpenAI-Compatible Server (`tv serve`)**
  - Drop-in `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`, `/v1/models`, and `/health`.
  - Real-time SSE streaming with incremental `delta.tool_calls`, `reasoning_content`, per-request `enable_thinking` toggle, and configurable thinking-token caps (`TV_QWEN4_THINK_BUDGET`).
  - **Full OpenAI Structured Outputs (`response_format: json_schema`)**: Token-level finite-state-machine logit masking supporting `$defs`/`definitions`, local `$ref` (with cycle protection), `anyOf`, `oneOf`, `allOf`, `const`, `enum`, type arrays, and `minLength`/`maxLength`/`minItems`/`maxItems`/`minimum`/`maximum`/`exclusive*` bounds. Unsupported constraint keywords (such as regex `pattern` or `not`) fail closed with HTTP `400` rather than being silently ignored.
  - **Live Adapter & Composition Hot-Swap**: Cryptographically signed activation and sub-millisecond rollback of trained LoRA / head adapters (`/v1/tensvode/adapter/*`) and declarative `tv-compose/v1` overlays (`/v1/tensvode/compose/*`) with zero base-model duplication, per-request `tensvode_isolation_domain`, and live batch scheduler telemetry (`GET /v1/tensvode/scheduler`).
- **Declarative Model Composition (`tv compose` / `tv-train compose`, `v0.3.0`)**
  - Inspect, validate, diff, compile, compare, and cryptographically verify `tv-compose/v1` graph patches (taps, read-only JEV/JEPA heads, zero-init gated writebacks, skip-LM-head feature extraction, and variable loop depth locking) across `MicroSecHybrid`, `Dense HF`, `Inkling 2`, and `Qwen4` with 14 deterministic CLI exit codes (`10..=23`).

- **GPU-Native Fine-Tuning & 4-Bit NF4 QLoRA (`tv-train`)**
  - Full multi-layer, all-7-projection (`q/k/v/o/gate/up/down`) LoRA training in **`FP32`**, **`FP16`**, **`BF16`**, and **4-bit Double-Quantized NF4 QLoRA (`7.53×` base weight compression)** natively on both **Apple Silicon Metal** and **NVIDIA CUDA** (verified with `compute-sanitizer --tool racecheck`: `0` hazards on both Volta `sm_70` and Ada `sm_89`).
  - Includes SFT, DPO, GRPO, PPO, gradient checkpointing (`--grad-checkpoint`), deterministic checkpoint resume (`--save-ckpt` / `--resume-ckpt`), and strict export/reload verification (`tv-train export --strict`, `tv-train verify --strict`).

- **Broad Model & Quantization Support**
  - **Models**: `Qwen4-35B-A3B` (hybrid Gated DeltaNet + GQA + 256-expert MoE), `Inkling 2 Mini` (looped 128-expert MoE + speculative `dspark`), `SenseNova-Loop-9B`, `Qwen2` / `Qwen2.5` / `Qwen3` / `Qwen3-MoE`, `Llama` / `TinyLlama` / `SmolLM2`, `Gemma 3`, `Mistral`, multimodal vision (`mmproj` / `image_url`), plus `DeepSeek-V3` MLA latent-KV and sparse MoE primitives.
  - **Formats**: Single-file and sharded GGUF (`Q2_K`–`Q8_0`, `IQ4_XS`, `NVFP4`, `MXFP8`) and HuggingFace SafeTensors (`F32`, `F16`, `BF16`).

---

## Install

### One-Line Installer

```sh
curl -fsSL https://sylvode.org/install.sh | sh
```

Or directly from GitHub:

```sh
curl -fsSL https://raw.githubusercontent.com/sylvode/tensvode/main/scripts/install.sh | sh
```

Verify installation and check detected GPUs / CPU SIMD capabilities:

```sh
tv inspect
```

### Build from Source

Requires Rust `1.85.0+` (`1.100.1` pinned in `rust-toolchain.toml`).

```sh
git clone https://github.com/sylvode/tensvode.git
cd tensvode

# macOS Apple Silicon (Metal inference + Metal LoRA/QLoRA)
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu metal"
cargo build --release --locked -p tensvode-trainer-cli --no-default-features --features "cpu metal"

# Linux with NVIDIA CUDA (Zero-SDK — no CUDA toolkit needed at build time)
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu cuda"
cargo build --release --locked -p tensvode-trainer-cli --no-default-features --features "cpu cuda"

# Linux CPU-only
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu"
```

---

## Quickstart

### 1. Pull a Model & Chat

```sh
# Pull a curated model alias or any HuggingFace GGUF / SafeTensors repo
tv pull inkling2-mini
tv pull qwen4-35b
tv list

# Start an interactive multi-turn streaming chat
tv chat inkling2-mini
```

### 2. Single-Turn CLI Inference

```sh
tv infer --model inkling2-mini \
  --prompt "Write a concise Rust function to reverse a string." \
  --max-tokens 128
```

### 3. OpenAI-Compatible Server & Structured Outputs

```sh
# Start the server with persistent NVMe SSD KV caching and 1M dynamic context
TV_QWEN4_SSD_CACHE_DIR=~/.cache/tensvode/kv \
TV_QWEN4_THINK_BUDGET=768 \
tv serve --model /path/to/model --host 127.0.0.1 --port 18080
```

Query with any OpenAI SDK or `curl` (including strict JSON Schema outputs):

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

### 4. Multi-GPU Tensor Parallelism (NVIDIA CUDA)

Shard weights and KV cache across 2, 4, or 8 NVIDIA GPUs with one environment variable:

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

### 6. Benchmark Your Hardware

```sh
tv bench p1p6 --model /path/to/model
tv bench prefill --model /path/to/model --tokens 2048,4096,20441
tv bench kv
```

---

## Verified Hardware Highlights

All numbers below were measured on real hardware. Full tables, hardware testbeds, and reproducible commit logs live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### Inference & Serving

| Workload / Model | Hardware & Mode | Measured Performance | Notes |
| :--- | :--- | :---: | :--- |
| **`Qwen2.5-0.5B`** (`Q4_0`) | NVIDIA RTX 5090 (`sm_120`) | **`1,378.62 tok/s`** | `836.54 tok/s` on RTX 4090 · `527.85 tok/s` on V100 · `502.55 tok/s` on M5 Max |
| **`Qwen2.5-1.5B`** (`Q4_0Dp4a`) | NVIDIA RTX 5090 / 4090 / H100 | **`748.57` / `597.68` / `512.53 tok/s`** | `480.71 tok/s` on RTX 3090 · `189.80 tok/s` on T4 |
| **`Qwen2.5-7B-Q4_K_M`** (Direct GGUF) | 2× RTX 4090 (`TP=2`) / 1× RTX 5090 | **`197.07` / `193.55 tok/s`** | `804.61 tok/s` aggregate at `B=32` on RTX PRO 6000 (`792.10 tok/s` on H100) |
| **`TinyLlama-1.1B`** (`TP=1/2/4` + 1M KV) | **4× RTX 3090** (`sm_86`, 96 GB) | **`620.99` / `397.40` / `135.78 tok/s`** (`Q4_0Dp4a`) | `FP16` `TP1==TP2==TP4` 100% identical; `6,234`-tok dynamic KV growth across all 4 GPUs |
| **`Qwen4-35B-A3B`** (35B Hybrid MoE) | Apple M5 Max (`128 GB`, Metal 4) | **`212.50 tok/s`** (code) · **`154.19 tok/s`** (prose) | `99.8%` L1 prefix hit at 32K · `7.60 / 10.02 GB/s` NVMe SSD KV |
| **`Swift-Qwen4-35B-A3B`** (35B MoE) | RTX PRO 6000 / 6000 Ada / H100 | **`135.31` / `131.90` / `112.85 tok/s`** | `19.74 GiB` VRAM · `111–136 ms` TTFT |
| **`Inkling-2-Mini`** (26B Looped MoE) | Apple M5 Max (Metal 4 NAX) | **`1,600.6 tok/s`** prefill · **`120.40 tok/s`** decode | `139,886`-tok (`140K`) exact needle retrieval at `615.6 tok/s` |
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
- [CLI & Server Reference](docs/CLI_AND_SERVER.md) — Full `tv` and `tv-train` commands, OpenAI HTTP API endpoints, Structured Outputs, live adapter hot-swap, and environment variables.
- [Hardware & Architecture](docs/HARDWARE_AND_ARCHITECTURE.md) — Accelerator verification matrix, supported model families and quantizations, and workspace design.
- [Benchmarks](docs/BENCHMARKS.md) — Complete Apple Silicon and NVIDIA single-GPU / multi-GPU benchmark ledger.
- [Capabilities Manifest](docs/CAPABILITIES.json) — Machine-readable capability and verification-tier table (`tv-train capabilities --json`).
- [Metal Optimization Playbook](docs/METAL_OPTIMIZATION_PLAYBOOK.md) — Apple Silicon MSL kernel design and roofline tuning notes.
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security Policy](SECURITY.md)

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Copyright 2026 [Sylvode](https://sylvode.org).

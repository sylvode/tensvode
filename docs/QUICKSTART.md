# Quickstart Guide

This guide walks through installing Tensvode (`tv` and `tv-train`), checking detected hardware, running local or server inference on Apple Silicon or NVIDIA GPUs, enabling multi-GPU Tensor Parallelism, and running GPU-native LoRA / 4-bit NF4 QLoRA fine-tuning.

---

## 1. Install Tensvode

### Option A: Prebuilt Release Archive + SHA-256 Verification (Recommended)

Prebuilt release tarballs containing both `tv` and `tv-train` are published for:

- `aarch64-apple-darwin` (Apple Silicon macOS)
- `x86_64-unknown-linux-gnu` (Linux x86\_64)
- `aarch64-unknown-linux-gnu` (Linux ARM64)

Download the archive and `SHA256SUMS.txt`, verify the digest, then extract and install:

```sh
VERSION=v0.6.5
TARGET=aarch64-apple-darwin   # or x86_64-unknown-linux-gnu / aarch64-unknown-linux-gnu
BASE="https://github.com/sylvode/tensvode/releases/download/${VERSION}"

curl -fsSLO "${BASE}/tensvode-${VERSION}-${TARGET}.tar.gz"
curl -fsSLO "${BASE}/SHA256SUMS.txt"
shasum -a 256 -c --ignore-missing SHA256SUMS.txt   # Linux: sha256sum -c --ignore-missing SHA256SUMS.txt

tar -xzf "tensvode-${VERSION}-${TARGET}.tar.gz"
install -m 755 "tensvode-${VERSION}-${TARGET}/tv" ~/.local/bin/tv
install -m 755 "tensvode-${VERSION}-${TARGET}/tv-train" ~/.local/bin/tv-train
```

### Option B: Scripted Installer (`scripts/install.sh`)

Download and inspect `install.sh` before running it, and pass environment variables directly to `sh` (not to `curl` in a pipeline):

```sh
curl -fsSL https://raw.githubusercontent.com/sylvode/tensvode/v0.6.5/scripts/install.sh -o install.sh
TV_VERSION=v0.6.5 sh install.sh
```

Install into a custom directory:

```sh
TV_INSTALL_DIR=/usr/local/bin TV_VERSION=v0.6.5 sh install.sh
```

Force compiling from source via the installer (required for targets without prebuilt archives, such as `x86_64-apple-darwin`):

```sh
TV_FROM_SOURCE=1 TV_VERSION=v0.6.5 sh install.sh
```

### Option C: Build from Source with Cargo

Requires Rust `1.100.1` (pinned in `rust-toolchain.toml` and `Cargo.toml`). No vendor GPU SDK is required at build time.

```sh
git clone https://github.com/sylvode/tensvode.git
cd tensvode

# macOS Apple Silicon (Metal inference + Metal LoRA/QLoRA)
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu metal"
cargo build --release --locked -p tensvode-trainer-cli --no-default-features --features "cpu metal"

# Linux with NVIDIA CUDA (Zero-SDK runtime dlopen of libcuda/libnvrtc)
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu cuda"
cargo build --release --locked -p tensvode-trainer-cli --no-default-features --features "cpu cuda"

# Linux CPU-only
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu"
```

Binaries are written to `target/release/tv` and `target/release/tv-train`.

---

## 2. Inspect Detected Hardware

Run `tv inspect` to verify CPU SIMD, Apple Silicon Metal unified memory, NVIDIA CUDA drivers, and optional accelerator runtimes:

```sh
tv inspect
```

---

## 3. Pull a Model & Run Local Inference

Pull a curated model alias or any HuggingFace `org/repo[:quant]` GGUF / SafeTensors repository into `~/.cache/tensvode/models/`:

```sh
# Pull a model
tv pull inkling2-mini
tv pull qwen4-35b

# View cached models and aliases
tv list

# Interactive streaming chat with automatic KV prefix reuse
tv chat inkling2-mini
```

Single-turn CLI generation works with aliases, local `.gguf` files, sharded GGUF directories, or HuggingFace SafeTensors directories:

```sh
tv infer --model /path/to/model \
  --prompt "Explain Rust's Send and Sync traits in three concise bullet points." \
  --max-tokens 160
```

### Memory & Quantization Tips

- **Apple Silicon 32 GB (e.g., M2 Max)**: Models up to ~16 GB (`Inkling-2-Mini-UD-Q4_K_M`) fit fully resident in GPU memory. For 35B MoE models on 32 GB Macs, set `TV_LOW_MEM_32G=1` or `TV_QWEN4_Q4_FAST=2 TV_QWEN4_KV_INT8=1`.
- **Apple Silicon 64–128 GB (e.g., M5 Max)**: 35B MoE models run fully resident with Metal 4 NAX prefill and sub-millisecond prefix caching out of the box.
- **NVIDIA GPUs (V100 – Blackwell)**: Set `TV_CUDA_QUANT=q4_0_dp4a` (fastest 4-bit decode on Turing and newer), `TV_CUDA_QUANT=q4_0` (best 4-bit on Volta V100), or `TV_CUDA_QUANT=fp16` (default).

---

## 4. Launch the OpenAI-Compatible Server (`tv serve`)

All resident GPU backends default to a **1M-token (`1,048,576`) logical context** while starting with a `4,096`-token physical KV cache that grows automatically as needed.

```sh
TV_QWEN4_SSD_CACHE_DIR="$HOME/.cache/tensvode/kv" \
TV_QWEN4_THINK_BUDGET=768 \
tv serve --model /path/to/model --require-real-model --host 127.0.0.1 --port 18080
```

Serve a standalone fused `Inkling-2 + JEV` `TVQPACK v5` (`Group32Q4`) directory with lease-protected SSD KV paging (no external `--jev-head` flag required; embedded head and pass 1→2 writeback mount automatically):

```sh
tv serve \
  --model /path/to/tvqpack \
  --require-real-model \
  --host 127.0.0.1 --port 18080 \
  --enable-ws --enable-quic --enable-webtransport \
  --kv-cache-dir ./ssd_kv --kv-cache-max-mib 256
```

Run built-in verification and benchmark commands:

```sh
tv bench smoke
tv bench p1p6 --suite default --model /path/to/model
tv bench math plan --registry spec/math --out ./math_plan.json
```

### Multi-GPU Tensor Parallelism (NVIDIA CUDA)

Use `TV_CUDA_TP=2`, `4`, or `8` to shard dense HuggingFace models across multiple NVIDIA GPUs:

```sh
TV_CUDA_TP=4 TV_CUDA_QUANT=q4_0_dp4a TV_ROPE_YARN=1 \
tv serve --model /path/to/hf-model --host 127.0.0.1 --port 18080
```

### Health, Models & Scheduler Telemetry

```sh
curl -s http://127.0.0.1:18080/health
curl -s http://127.0.0.1:18080/v1/models
curl -s http://127.0.0.1:18080/v1/tensvode/scheduler
```

### OpenAI Python SDK (Streaming, Tool Calling & Structured Outputs)

Point any OpenAI-compatible client or coding agent at `http://127.0.0.1:18080/v1`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:18080/v1", api_key="local")

resp = client.chat.completions.create(
    model="local-model",
    messages=[{"role": "user", "content": "Extract service status: prod, score 95."}],
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "service_audit",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["env", "score", "note"],
                "properties": {
                    "env": {"type": "string", "enum": ["prod", "staging", "dev"]},
                    "score": {"type": "integer", "minimum": 0, "maximum": 100},
                    "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                },
            },
        },
    },
)
print(resp.choices[0].message.content)
```

---

## 5. Fine-Tune on GPU with LoRA or 4-Bit NF4 QLoRA (`tv-train`)

Training supports HuggingFace SafeTensors base models (GQA architectures such as `Llama`, `SmolLM2`, `Qwen2`, `Qwen2.5`, `Qwen3`) on **Apple Silicon Metal** (`--backend metal`), **NVIDIA CUDA** (`--backend cuda`), or **CPU** (`--backend cpu`).

```sh
# 1. Train a 4-bit Double-Quantized NF4 QLoRA adapter (7.53x base memory savings)
tv-train qlora --strict --backend cuda \
  --model /path/to/hf-model \
  --dataset /path/to/train.jsonl \
  --layers all --targets all --rank 8 --steps 20 --lr 5e-4 \
  --save-ckpt ./run.ckpt \
  --out ./adapter_nf4

# Or train mixed-precision BF16 / FP16 / FP32 LoRA
tv-train lora --strict --backend metal --precision bf16 \
  --model /path/to/hf-model \
  --dataset /path/to/train.jsonl \
  --target-layer multi --layers all --targets all \
  --rank 8 --steps 20 --lr 5e-4 \
  --save-ckpt ./run_bf16.ckpt \
  --out ./adapter_bf16

# 2. Export and strictly verify the adapter before deployment
tv-train export --strict --candidate ./run.ckpt --model /path/to/hf-model --out ./release_adapter
tv-train verify --strict --model /path/to/hf-model --adapter ./release_adapter

# 3. Serve the verified adapter
tv serve --model /path/to/hf-model --adapter ./adapter_nf4 --port 18080
```

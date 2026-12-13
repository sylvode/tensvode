# Quickstart Guide

This guide walks through installing Tensvode (`tv` and `tv-train`), probing your local hardware, running GGUF or HuggingFace models, and starting an OpenAI-compatible serving endpoint.

---

## 1. Install Tensvode

### Option A: One-Line Installer (Recommended)

```sh
curl -fsSL https://sylvode.org/install.sh | sh
```

Custom install directory or specific version:

```sh
TV_INSTALL_DIR=/usr/local/bin TV_VERSION=v0.1.0 \
  curl -fsSL https://sylvode.org/install.sh | sh
```

Force compiling from source via the installer:

```sh
TV_FROM_SOURCE=1 curl -fsSL https://sylvode.org/install.sh | sh
```

### Option B: Build from Source with Cargo

Ensure Rust `1.85.0` or newer is installed (`rustup toolchain install 1.100.1`).

```sh
git clone https://github.com/sylvode/tensvode.git
cd tensvode

# macOS Apple Silicon (Metal + CPU)
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu metal"

# Linux x86_64 / aarch64 (CPU)
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu"

# Linux with NVIDIA CUDA dynamic driver support
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu cuda"

# Linux with Huawei Ascend CANN dynamic runtime support
cargo build --release --locked -p tensvode-cli-core --no-default-features --features "cpu cann"
```

The resulting binary is located at `target/release/tv`.

---

## 2. Inspect Hardware Backends

Run `tv inspect` to inspect detected CPU SIMD features, Apple Metal unified memory, NVIDIA CUDA driver, Huawei Ascend CANN runtime, AMD ROCm/HIP runtime, and Intel Level Zero XMX devices:

```sh
tv inspect
```

---

## 3. Pull a Model & Start Chatting

Pull a curated model alias (or any HuggingFace `org/repo[:quant]` GGUF/SafeTensors repository) directly into `~/.cache/tensvode/models/`:

```sh
# Pull Inkling 2 Mini (15.5 GiB, fits 32 GB+ unified memory)
tv pull inkling2-mini

# Or pull Qwen4-35B-A3B (32.8 GiB)
tv pull qwen4-35b

# View local models and curated aliases
tv list

# Launch interactive multi-turn streaming chat
tv chat inkling2-mini
```

You can also pass any local `.gguf` file or model directory directly to `tv chat`, `tv infer`, or `tv serve`:

- **Sharded or single-file GGUF (`v2` / `v3`)**: `Qwen4-35B-A3B` (`qwen4exp`), `Inkling 2 Mini` / `TML-d24-varloop` (`inkling2_loop`), `Qwen2`/`Qwen3`/`Qwen3-MoE`, `Llama`, `Gemma3`, `Mistral`.
- **HuggingFace directory**: `config.json` + `tokenizer.json` + `*.safetensors`.

### Local CLI Generation

```sh
# Sharded GGUF directory (e.g., Qwen4-35B-A3B-UD-Q4_K_M)
tv infer --model /path/to/Qwen4-35B-A3B-UD-Q4_K_M \
  --prompt "Explain Rust's Send and Sync traits in three concise bullet points." \
  --max-tokens 160

# Single-file GGUF (e.g., Inkling-2-Mini-UD-Q4_K_M.gguf)
tv infer --model /path/to/Inkling-2-Mini-UD-Q4_K_M.gguf \
  --prompt "Write a thread-safe LRU cache sketch in Rust." \
  --max-tokens 160

# Positional prompt syntax is also supported
tv infer --model /path/to/model.gguf "Hello, Tensvode!" --max-tokens 64
```

### Hardware Auto-Tuning (32 GB vs. 64 GB+ Unified Memory)

On Apple Silicon, Tensvode detects system unified memory automatically:

- **32 GB systems (e.g., M2 Max 32 GB)**: Enable `TV_LOW_MEM_32G=1` (streaming Top-K experts) or `TV_QWEN4_Q4_FAST=2` with `TV_QWEN4_KV_INT8=1` to avoid swap on 35B MoE models. Smaller 15 GB models like `Inkling-2-Mini-UD-Q4_K_M` fit fully resident in 32 GB.
- **64–128 GB systems (e.g., M5 Max 128 GB)**: Models load fully resident in GPU unified memory with sub-millisecond prefix caching enabled out of the box.

---

## 4. Launch the OpenAI-Compatible Server

Start `tv serve` with persistent NVMe SSD KV caching and a bounded thinking budget:

```sh
TV_QWEN4_SSD_CACHE_DIR="$HOME/.cache/tensvode/kv" \
TV_QWEN4_THINK_BUDGET=768 \
tv serve --model /path/to/Qwen4-35B-A3B-UD-Q4_K_M --host 127.0.0.1 --port 18080
```

### Verify Health & Models

```sh
curl -s http://127.0.0.1:18080/health
curl -s http://127.0.0.1:18080/v1/models
```

### Streaming Chat Completion with Tool Calling

```sh
curl -N http://127.0.0.1:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-UD-Q4_K_M",
    "stream": true,
    "max_tokens": 256,
    "messages": [
      {"role": "system", "content": "You are a precise Rust systems engineer."},
      {"role": "user", "content": "Check Cargo.toml in the current repository."}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "read_file",
          "description": "Read a file from disk",
          "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"]
          }
        }
      }
    ]
  }'
```

### Connect OpenAI Python SDK or Coding Agents

Point any OpenAI-compatible SDK or coding agent to `http://127.0.0.1:18080/v1`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:18080/v1", api_key="local")
resp = client.chat.completions.create(
    model="Qwen4-35B-A3B-UD-Q4_K_M",
    messages=[{"role": "user", "content": "Summarize zero-copy parsing in Rust."}],
    max_tokens=200,
)
print(resp.choices[0].message.content)
```

---

## 5. Run Local SFT / Training (`tv-train`)

```sh
cargo build --release --locked -p tensvode-trainer-cli --no-default-features --features "cpu"
./target/release/tv-train sft --dataset /path/to/train.jsonl
```

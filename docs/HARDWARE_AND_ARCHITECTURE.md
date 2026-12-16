# Hardware Support & Architecture

---

## 1. Hardware Support Matrix

Tensvode uses **zero-SDK compilation**: the entire Rust workspace compiles cleanly on any host with `--no-default-features`, and GPU runtimes are loaded dynamically at runtime (`libcuda.so`/`libnvrtc.so` on Linux, `objc2-metal` on macOS/iOS). See [CAPABILITIES.json](CAPABILITIES.json) (`tv-train capabilities --json`) for the exact machine-readable verification status of every operation.

| Platform / Backend | Build Flag | Runtime Binding | Status | Verified Capabilities |
| :--- | :---: | :--- | :---: | :--- |
| **Apple Silicon (Metal 2.4–4.0)** | `--features "cpu metal"` | `objc2-metal` (MSL) | **Hardware-Measured** | M2 / M3 / M4 / M5 GPU-resident inference (GGUF & HF), Metal 4 NAX prefill, 1M dynamic KV + YaRN, native Metal `FP32`/`FP16`/`BF16` LoRA & **4-bit NF4 QLoRA** |
| **NVIDIA CUDA (SM70–SM121)** | `--features "cpu cuda"` | Dynamic `libcuda.so.1`, `libnvrtc.so.{13,12}`, `libcublas.so.{13,12}`, `libnccl.so.2` | **Hardware-Measured** | Volta (V100), Turing (T4), Ampere (A100, A40, 3090), Ada (L4, L40S, 4070 SUPER, 4090, 6000 Ada), Hopper (H100, H200), Blackwell (B200 `SM100`, B300 `SM103`, 5080, 5090, PRO 6000); CUDA 12.x & 13.x, CUDA Graph decode, cuBLAS prefill, Direct GGUF K-Quant, **Multi-GPU `TP=1/2/4/8`**, **8-GPU NCCL DDP**, 1M dynamic KV + YaRN, CUDA `FP32`/`FP16`/`BF16` LoRA & **4-bit NF4 QLoRA** (`compute-sanitizer --tool racecheck`: 0 hazards); `SM87` (Jetson Orin) & `SM121` (GB10 / DGX Spark) arch profiles included |
| **CPU SIMD** | `--features "cpu"` | Static intrinsics + BLIS GEMM | **Unit-Verified** | ARM64 NEON, x86_64 AVX2 / AVX-512 inference + CPU SFT / DPO / LoRA / 4-bit NF4 QLoRA |
| **Mobile & C ABI** | `ios` / `android` | Generational 64-bit C11 / Swift / JNI handles | **Unit-Verified** | macOS, Linux, iOS, Android (`aarch64-linux-android`) |
| **Huawei Ascend CANN** | `--features "cpu cann"` | Dynamic `libascendcl.so`, `libhccl.so` | **Compile / Dynamic-Load Stub** | Compile/ABI-verified dynamic loader; not hardware-benchmarked in CI |
| **AMD ROCm / HIP** | Default / dynamic | Dynamic `libamdhip64.so` | **Compile / Dynamic-Load Stub** | Compile/ABI-verified dynamic loader; not hardware-benchmarked in CI |
| **Intel Level Zero / XMX** | Default / dynamic | Dynamic `libze_loader.so.1` | **Compile / Dynamic-Load Stub** | Compile/ABI-verified dynamic loader; not hardware-benchmarked in CI |

---

## 2. Supported Model Architectures & Quantization Formats

### Model Architectures

| Architecture Family | Formats / Config Types | Key Runtime Features |
| :--- | :--- | :--- |
| **Qwen4 Hybrid MoE** (`Qwen4-35B-A3B`) | Sharded & single-file GGUF (`qwen4exp`), HF (`qwen4_moe`) | 3:1 Gated DeltaNet + Partial-RoPE GQA, 256-expert Top-8 MoE, multi-token prediction (MTP), Top-K sparse attention indexer, L1 GPU Blit + L2 NVMe SSD KV persistence |
| **Inkling 2 Mini** | GGUF (`inkling2_loop`) | 24 physical → 48+ looped layers, 5:1 sliding-window + global attention, 128-expert MoE, native `NVFP4`, lossless `dspark` speculative decoding |
| **SenseNova-Loop** | GGUF (`sensenova_loop` / `qwen3_5_text`) | 32 physical → 56 effective looped layers, 3:1 DeltaNet + GQA |
| **Dense & Hybrid GGUF / HF** | `gemma4`, `gemma3`, `qwen3`, `qwen35`, `hunyuan-dense`, `qwen2`, `qwen2.5`, `qwen3_moe`, `llama`, `tinyllama`, `smollm2`, `mistral` | Resident Apple Metal & NVIDIA CUDA GQA / SWA / PLE / Gated DeltaNet, Split-KV Flash-Decoding, cuBLAS prefill, 1M dynamic KV + YaRN, L1 GPU prefix cache, Multi-GPU `TP=1/2/4/8`, 8-GPU NCCL DDP, GPU LoRA & 4-bit NF4 QLoRA |
| **DeepSeek-V3 MLA & Qwen3-MoE** | HF `config.json` (`deepseek_v3`, `qwen3_moe`) | Compressed Multi-Head Latent Attention (`c_kv` + decoupled RoPE `k_pe` latent KV cache) and Softmax / Sigmoid+Bias+Shared sparse MoE router primitives |
| **Multimodal Vision (VLM)** | `mmproj` (`Inkling2Vision`, `Qwen3.5/SenseNova Vision`) | ViT + 2D patch merge projection via OpenAI `image_url` (base64 & local paths) |

### Quantization Formats

- **Floating Point & Legacy**: `F32`, `F16`, `BF16`, `Q4_0`, `Q4_0Dp4a` (INT8 `dp4a` dot product), `Q8_0`, `INT8` KV cache
- **GGML K-Quants & Importance Quants**: `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`
- **Next-Gen FP4 / FP8 & Training QLoRA**: `FP8 E4M3`, `MXFP8`, `NVFP4` (`GGML_TYPE_NVFP4`), and 4-bit Double-Quantized **`NF4`** (`block_size=32`) for GPU-native QLoRA training

---

## 3. Codebase Organization

Tensvode is structured as a single Cargo workspace (**216 crates across 23 subsystems**) with an enforced acyclic dependency graph (`scripts/check_dep_dag.py`) and strict safety lints (`unsafe_code = "deny"`, `unwrap_used = "deny"`, `expect_used = "deny"` across safe crates):

- **Core & Hardware Backends**: `core/`, `backend/`, `cpu/`, `metal/`, `cuda/`, `cann/`
- **Models & Loaders**: `model/` (attention, MLA, RoPE, DeltaNet, MoE, FFN, norms, heads), `loader/` (sharded GGUF v2/v3, SafeTensors, Ed25519 manifests, BPE/ByteLevel tokenizers)
- **Memory & Decoding**: `kv-cache/` (4 KiB paged KV, radix prefix cache, NVMe SSD persistence, optional ChaCha20-Poly1305 encryption), `decode/` (speculative MTP/DFlash/suffix drafting, OpenAI JSON Schema FSM, sampling)
- **Serving & CLI**: `runtime/`, `engine/`, `server/`, `cli/` (`tv` binary, OpenAI HTTP/SSE server, live adapter hot-swap, C11/iOS/Android FFI)
- **Post-Training & Verification**: `autodiff/`, `optimizer/`, `distributed/`, `dataset/`, `finetune/`, `distillation/`, `trainer/` (`tv-train` binary), `export/`, `benchmark/`

---

## 4. Repository Quality Gates

Every commit is verified by automated CI across Linux (Zero-SDK), macOS (Apple Silicon), and Android targets:

```sh
python3 scripts/check_source_limits.py   # File size (< 2,000 lines) and LF line-ending checks
python3 scripts/check_dep_dag.py         # Acyclic workspace dependency DAG check
cargo clippy --workspace --all-targets --locked --no-default-features -- -D warnings
cargo test --workspace --locked --no-default-features
```

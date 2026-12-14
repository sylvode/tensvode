# Hardware Support Matrix & Architecture Overview

---

## 1. Heterogeneous Hardware Matrix

Tensvode uses a **zero-SDK compilation** design. Hardware accelerators are bound dynamically at runtime via `dlopen` (or `objc2-metal` on macOS/iOS), so the full 214-crate workspace compiles and passes static and unit verification on any clean CPU host.

| Platform / Vendor | Crate(s) | Feature Flag | Runtime Binding | Verification Status | Supported Hardware Profiles |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **Apple Silicon (Metal)** | `metal/metal-*` | `--features "cpu metal"` | `objc2-metal` (Metal 2.4–4.0 MSL) | **Hardware-Measured** | Apple M2 / M3 / M4 / M5 (inference + native Metal FP32 LoRA training) |
| **NVIDIA CUDA** | `cuda/cuda-*`, `distributed/distributed-nccl` | `--features "cpu cuda"` | Dynamic `libcuda.so.1` & `libnvrtc.so` | **Hardware-Measured** | Volta SM70 (V100), Turing SM75 (T4), Ampere SM80/86 (A100/3090), Ada SM89 (L4/4090/6000 Ada), Hopper SM90 (H100), Blackwell SM120 (5090/PRO 6000) |
| **CPU SIMD & BLIS** | `cpu/cpu-*` | `--features "cpu"` | Static intrinsics + BLIS microkernels | **Unit-Verified** | ARM64 NEON, x86_64 AVX2 / FMA, AVX-512 (inference + SFT/DPO LoRA + 4-bit NF4 QLoRA) |
| **Huawei Ascend CANN** | `cann/cann-core`, `distributed/distributed-hccl` | `--features "cpu cann"` | Dynamic `libascendcl.so`, `aclnn`, `libhccl.so` | **Compile / Dynamic-Load Stub** | Ascend 910A/910B/910C/310P (compile/ABI-verified; not hardware-benchmarked in CI) |
| **AMD ROCm / HIP** | `backend/backend-rocm` | Default / dynamic | Dynamic `libamdhip64.so` | **Compile / Dynamic-Load Stub** | RDNA 4 / Strix Halo / CDNA 3–4 (compile/ABI-verified; not hardware-benchmarked in CI) |
| **Intel Level Zero / XMX** | `backend/backend-intel` | Default / dynamic | Dynamic `libze_loader.so.1` | **Compile / Dynamic-Load Stub** | Lunar Lake / Panther Lake / Arc Battlemage (compile/ABI-verified; not hardware-benchmarked in CI) |
| **Mobile & C ABI** | `engine/engine-{ffi,ios,android}` | `ios` / `android` | Generational 64-bit C11 / Swift / JNI handles | **Unit-Verified** | macOS, Linux, iOS, Android (`aarch64-linux-android`) |

---

## 2. Supported Model Architectures & Quantization Formats

### Model Architectures

| Architecture | GGUF `general.architecture` / HF Type | Key Operators |
| :--- | :--- | :--- |
| **Qwen4 Hybrid MoE** | `qwen4exp` / `qwen4_moe` | 3:1 Gated DeltaNet + Partial-RoPE GQA + 256-Expert Top-8 MoE + 4-Stream HC + Layer-1 PLE + `blk.40` MTP + Sparse Indexer |
| **Inkling 2 Mini / VarLoop** | `inkling2_loop` | 24 physical → 48+ looped layers, 5:1 1024-window SWA + Global relative bias, attention sinks, short convs, block attention residuals, 128-Expert Top-8 SITU MoE, `dspark` DFlash |
| **SenseNova-Loop-9B** | `sensenova_loop` / `qwen3_5_text` | 32 physical → 56 effective looped layers, 2-Stream mHC (20-step Sinkhorn-Knopp), 3:1 DeltaNet + GQA |
| **Mainstream Dense & MoE** | `qwen2`, `qwen3`, `qwen3moe`, `llama`, `gemma3`, `mistral` | Resident Metal GQA, Split-KV Flash-Decoding, RoPE, SwiGLU, Top-K MoE |
| **Multimodal Vision (VLM)** | `mmproj` (`Inkling2Vision`, `Qwen3.5/SenseNova Vision`) | ViT + 2D spatial patch merge projection, OpenAI `image_url` (base64 & local file) |

### Quantization Formats

- **Dense & Legacy**: `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `INT8` KV
- **GGML K-Quants & Importance Quants**: `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`
- **Next-Generation FP4 / FP8**: Native `GGML_TYPE_NVFP4` (`block_nvfp4`, 64-element 36-byte UE4M3 + E2M1) and `MXFP8` (`E4M3` + `E8M0`)

---

## 3. Workspace Architecture (214 Crates across 23 Subsystems)

The repository is organized as a single Cargo workspace with a strictly enforced acyclic dependency DAG (`scripts/check_dep_dag.py`):

- `core/` (8 crates) — Types, errors, checked `i128` strided shapes, dtypes, traits, redacted tracing.
- `backend/` (10 crates) — Device registry, multi-timeline events, deferred buffer reclaim, ROCm, Intel XPU, Vulkan, WGPU.
- `cpu/` (10 crates) — Scalar, NEON, AVX2, AVX-512, BLIS matmul, quantized CPU kernels, threadpool.
- `metal/` (13 crates) — Apple Silicon Metal device, resident Qwen4/generic/NVFP4/loop kernels, FlashAttention-2 prefill, Split-KV Flash-Decoding, sparse Top-K GQA, prefix Blit cache.
- `cuda/` (13 crates) — Dynamic CUDA driver, PTX 7.8 kernels, stream-ordered memory zeroization, graph launch-lease draining.
- `cann/` (1 crate) — Huawei Ascend CANN AscendCL/`aclnn` dynamic FFI, 512 B HBM allocator, Ascend C kernel planner.
- `model/` (15 crates) — Configs, attention, RoPE, Gated DeltaNet recurrence, MoE, norms, activations, heads, state.
- `loader/` (10 crates) — Sharded GGUF v2/v3, SafeTensors, Ed25519 signed manifests, sealed-`memfd` mmap, embedded BPE/ByteLevel tokenizers.
- `kv-cache/` (9 crates) — 4 KiB `SharedKv4KPage`, NEON prefix matching, 4x Softmax FP4 index, Radix tree, chunked SHA-256 index, `CacheBlend`, NVMe SSD persistence, disaggregated ciphertext transfer.
- `decode/` (12 crates) — Three-length frontier speculative verification, `blk.40` MTP, `DFlash2`, suffix N-gram drafting, JSON Schema / SARIF / STIX grammar FSMs, rollbackable `ChaCha8Rng`.
- `runtime/`, `engine/`, `server/`, `cli/` — Continuous batching, multi-slot scheduling, OpenAI HTTP/SSE server, `tv` CLI, C11/iOS/Android FFI.
- `autodiff/`, `optimizer/`, `distributed/`, `dataset/`, `finetune/`, `distillation/`, `trainer/`, `export/`, `benchmark/` — Full end-to-end training, LoRA/SFT, distillation, NCCL/HCCL/TCP collectives, and verification export pipeline.

---

## 4. Verification & Architectural Audits

Every change is verified by deterministic repository gates:

```sh
python3 scripts/check_source_limits.py   # Every source file < 2,000 lines, LF endings only
python3 scripts/check_dep_dag.py         # 214-crate acyclic layer DAG verification
python3 scripts/oracle.py                # Structural & safety invariant audit
cargo clippy --workspace --all-targets --locked --no-default-features -- -D warnings
cargo test --workspace --locked --no-default-features
```

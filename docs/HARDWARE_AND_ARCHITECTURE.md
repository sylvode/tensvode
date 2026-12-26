# Hardware Support & Architecture

---

## 1. Hardware Support Matrix

Tensvode uses **zero-SDK compilation**: the entire Rust workspace compiles cleanly on any host with `--no-default-features`, and GPU runtimes are loaded dynamically at runtime (`libcuda.so`/`libnvrtc.so` on NVIDIA Linux, `libamdhip64.so`/`libhiprtc.so` on AMD ROCm Linux, `objc2-metal` on macOS/iOS). See [CAPABILITIES.json](CAPABILITIES.json) (`tv-train capabilities --json`) for the exact machine-readable verification status of every operation.

### Hardware-Verified Backends

| Platform / Backend | Build Flag | Runtime Binding | Status | Verified Capabilities |
| :--- | :---: | :--- | :---: | :--- |
| **Apple Silicon (Metal 2.4–4.0)** | `--features "cpu metal quic"` | `objc2-metal` (MSL) | **Hardware-Measured** | M2 / M3 / M4 / M5 GPU-resident inference (GGUF, HF SafeTensors, standalone `TVQPACK` v1.0), full 48-shard `DeepSeek-V4.1-Flash-1214` (Metal 4 NAX + QD16 16 KiB Direct-I/O `203 GB` Engram + `mtp.0..2` DSpark), `Qwen4-35B-A3B`, `Inkling-2-Mini` DIY/pruning, `Gemma 4`, `Qwen3.5`, 1M dynamic KV + YaRN + O(1) rollback, full-duplex WS / `tv-tcp/v1` / QUIC serving, and native Metal `FP32`/`FP16`/`BF16` LoRA & **4-bit NF4 QLoRA** |
| **NVIDIA CUDA (SM70–SM121)** | `--features "cpu cuda quic"` | Dynamic `libcuda.so.1`, `libnvrtc.so.{13,12}`, `libcublas.so.{13,12}`, `libnccl.so.2` | **Hardware-Measured (Core Paths)** | Volta (V100), Turing (T4), Ampere (A100, A40, 3090), Ada (L4, L40S, 4070 SUPER, 4090, 6000 Ada), Hopper (H100, H200), Blackwell (B200 `SM100`, B300 `SM103`, 5080, 5090, PRO 6000); CUDA 12.x & 13.x, CUDA Graph decode, cuBLAS prefill, Direct GGUF K-Quant, **Multi-GPU `TP=1/2/4/8`**, **8-GPU NCCL DDP**, 1M dynamic KV + YaRN, CUDA `FP32`/`FP16`/`BF16` LoRA & **4-bit NF4 QLoRA** (`compute-sanitizer --tool racecheck`: `0` hazards). *Note: CUDA DeepSeek-V4.1 40L, newly added unified quant CUDA kernels, and multi-node `EP`/`CP`/TCP Ring remain compile/unit-verified only pending physical GPU testing.* |
| **CPU SIMD** | `--features "cpu"` | Static intrinsics + BLIS GEMM | **Unit-Verified** | ARM64 NEON, x86_64 AVX2 / AVX-512 inference + CPU SFT / DPO / LoRA / 4-bit NF4 QLoRA |

### Experimental, Compile-Stub & Planned Backends

| Platform / Backend | Build Flag / Crate | Runtime Binding | Status | Scope & Limitations |
| :--- | :---: | :--- | :---: | :--- |
| **C11 FFI, iOS & Android JNI** | `engine-ffi`, `engine-ios`, `engine-android` | Generational 64-bit `TvHandle`, Jetsam / `onTrimMemory`, JNI | **ABI & Host Unit-Verified** | Cross-compiles and passes host ABI/lifecycle tests; no prebuilt mobile SDK packages or physical phone benchmarks yet |
| **AMD ROCm / HIP (`gfx942`, `gfx1201`, `gfx1151`)** | `--features "cpu rocm"` (`"cpu cuda rocm"` on Linux `x86_64` releases) | Dynamic `libamdhip64.so.{7,6}`, `libhiprtc.so.{7,6}`, `/dev/kfd` | **Host, Mock-ABI, Oracle & Offline Real-ROCm-Compiler HSACO Verified (Live GPU Pending)** | Zero-SDK `dlopen` HIP + HIPRTC module loader with content-addressed HSACO caching, RAII stream/event/memory guards, dense `FP32`/`BF16`/`FP16` MatMul & RMSNorm, `tv.sym_int4_v1` (`G=32` W4A16 GEMV/GEMM/`table.gather`), standalone `tv.nf4_v1` (`36 B`/64-weight decode/GEMV/GEMM), and `TVQPACK` v5 `Group32Q4`/`Group32Q2` fused `Inkling-2` MoE causal inference across `--execution resident\|streamed\|hybrid`. All 38 production HIP `__global__` kernels across 5 modules are offline-compiled and ELF/register-audited (`0` VGPR/SGPR spills) via real ROCm 7.2 `libhiprtc.so` and `hipcc --genco -O3` for CDNA 3 Wave64 (`gfx942` MI300X 192 GB), RDNA 4 Wave32 (`gfx1201` R9700 32 GB resident vs RX 9070 XT 16 GB layer-streamed DMA), and Strix Halo UMA (`gfx1151` Ryzen AI Max+ 395 copy and `hipHostMallocMapped` zero-copy) (`python3 scripts/verify_rocm.py hsaco-offline`). Offline compiler verification (`hip_event_completions = 0`), mock/simulated drivers, and driverless hosts cannot emit `hardware_measured` receipts; live physical AMD GPU execution (`scripts/verify_rocm.py`), ROCm post-training (`tv-train`), and multi-GPU ROCm collectives remain pending hardware runs. |
| **Huawei Ascend CANN** | `--features "cpu cann"` (`cann-core`) | Dynamic `libascendcl.so`, `libhccl.so` | **Compile / Dynamic-Load Skeleton** | Zero-SDK dynamic loader and Ascend C tiling planners; fails closed on driverless hosts; not hardware-benchmarked |
| **Intel Level Zero / XMX** | `backend-intel` | Dynamic `libze_loader.so.1` | **Compile / Dynamic-Load Skeleton** | Zero-SDK dynamic loader and Xe/XMX dispatch contracts; strictly fails closed (`Unsupported`) when symbols are absent; not hardware-benchmarked |
| **Vulkan 1.3 SPIR-V & WebGPU (WGSL)** | `backend-vulkan`, `backend-wgpu` | Zero-SDK SPIR-V 1.6 / WGSL | **Compile / Contract Skeleton** | SPIR-V validation, ICD probing, and WebGPU buffer-limit contracts; not wired into production LLM serving |
| **Apple Neural Engine (ANE)** | `quant-lowering` | Capability contract only | **Planned** | Lowering descriptor only; no live ANE execution runtime |

---

## 2. Supported Model Architectures, Protocols & Quantization Formats

### Model Architectures

| Architecture Family | Formats / Config Types | Key Runtime Features |
| :--- | :--- | :--- |
| **DeepSeek-V4.1-Flash-1214** | 48-shard HF SafeTensors (`deepseek_v41_flash`), standalone `TVQPACK` v1.0 | 40 layers × 384 routed experts + 40 shared experts, 4 heterogeneous attention classes, 4-stream Hyper-Connections, `203 GB` 16 KiB Direct-I/O Engram streaming (`1.17 ms` p50), `mtp.0..2` DSpark 5-token speculative decode, 1M YaRN context + `0.177 ms` O(1) rollback. Production codegen verified with native `MXFP4` and online `2.50 bpw`; `1.00–1.15 bpw` online RTN is research-only. |
| **Qwen4 Hybrid MoE & Qwen3.5** (`Qwen4-35B-A3B`) | Sharded & single-file GGUF (`qwen4exp`), HF (`qwen4_moe`) | 3:1 Gated DeltaNet + Partial-RoPE GQA, 256-expert Top-8 MoE, multi-token prediction (MTP), DFlash 2 lossless speculative decode, Top-K sparse attention indexer, L1 GPU Blit + L2 NVMe SSD KV persistence, persistent real-time slots |
| **Inkling 2 Mini** | GGUF (`inkling2_loop`) | 24 physical → 48+ looped layers (variable loop depth), 5:1 sliding-window + global attention, 128-expert MoE (lossless expert pruning & reverse reconstruction), native `NVFP4`, lossless `dspark` speculative decoding, `tv-compose/v1` live head hot-swap |
| **SenseNova-Loop** | GGUF (`sensenova_loop` / `qwen3_5_text`) | 32 physical → 56 effective looped layers, 3:1 DeltaNet + GQA |
| **Dense & Hybrid GGUF / HF** | `gemma4`, `gemma3`, `qwen3`, `qwen35`, `hunyuan-dense`, `qwen2`, `qwen2.5`, `qwen3_moe`, `llama`, `tinyllama`, `smollm2`, `mistral` | Resident Apple Metal & NVIDIA CUDA GQA / SWA / PLE / Gated DeltaNet, Split-KV Flash-Decoding, cuBLAS prefill, 1M dynamic KV + YaRN, L1 GPU prefix cache, strict `json_schema` FSM decoding, Multi-GPU `TP=1/2/4/8`, 8-GPU NCCL DDP, GPU LoRA & 4-bit NF4 QLoRA |
| **DeepSeek-V3 MLA Primitives** | HF `config.json` (`deepseek_v3`) | Compressed Multi-Head Latent Attention (`c_kv` + decoupled RoPE `k_pe` latent KV cache) and Sigmoid+Bias+Shared sparse MoE router primitives |
| **Multimodal Vision (VLM)** | `mmproj` (`Inkling2Vision`, `Qwen3.5/SenseNova Vision`) | ViT + 2D patch merge projection via OpenAI `image_url` (base64 & local paths) |

### Serving Protocols (`tv serve`)

- **HTTP / SSE**: OpenAI-compatible `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`, `/v1/models`, `/health`, plus **Anthropic Messages API `/v1/messages`**.
- **Full-Duplex Real-Time (`--enable-ws --enable-quic`)**: WebSocket `/v1/realtime`, native 24-byte framed binary TCP (`tv-tcp/v1`), and UDP **QUIC / WebTransport** (`ALPN tv-rt/1`) with **RFC 9221 unreliable datagrams** and precise KV/state barge-in truncation.
- **Control Plane**: Signed live hot-swap for LoRA/head adapters (`/v1/tensvode/adapter/*`), `tv-compose/v1` overlays (`/v1/tensvode/compose/*`), quantization/component control (`/v1/quant/*`, `/v1/components/*`), and scheduler telemetry (`/v1/tensvode/scheduler`).

### Quantization Formats

- **Floating Point & Native Sparse**: `F32`, `F16`, `BF16`, `FP8 E4M3`, `F8_E8M0` (UE8M0 scales), `MXFP4`, `MXFP8`, `NVFP4` (`GGML_TYPE_NVFP4`)
- **Legacy & GGML K-Quants**: `Q4_0`, `Q4_0Dp4a`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `INT8` KV cache
- **Unified Quantization & `TVQPACK` v1.0**: `tv.ds_mxfp4_v1`, `tv.ds_ih4_swar_v1` (`2.50 bpw` production-verified on DS4.1; `1.00–1.15 bpw` research-only), `tv.ds_pair_v1`, `IQ2_S`, Merkle-verified 4 MiB shards & 4/16 KiB interleaved Engram pages (`tv.engram.pages.v1`)
- **Training QLoRA**: 4-bit Double-Quantized **`NF4`** (`block_size=32`) for GPU-native QLoRA training

---

## 3. Codebase Organization

Tensvode is structured as a single Cargo workspace (**231 crates across 24 subsystems**) with an enforced acyclic dependency graph (`scripts/check_dep_dag.py`) and strict safety lints (`unsafe_code = "deny"`, `unwrap_used = "deny"`, `expect_used = "deny"` across safe crates):

- **Core, Quantization & Hardware Backends**: `core/`, `quant/` (13 crates: IR, codecs, transforms, calibration, planner, lowering, `TVQPACK` packer, recovery, bench), `backend/`, `cpu/`, `metal/`, `cuda/`, `cann/`
- **Models & Loaders**: `model/` (attention, MLA, RoPE, DeltaNet, MoE, FFN, norms, heads, `tv-compose/v1` IR), `loader/` (sharded GGUF v2/v3, streaming `u64` SafeTensors, Ed25519 manifests, BPE/ByteLevel tokenizers)
- **Memory & Decoding**: `kv-cache/` (4 KiB paged KV, radix prefix cache, NVMe SSD persistence, optional ChaCha20-Poly1305 encryption), `decode/` (speculative MTP/DSpark/DFlash/suffix drafting, OpenAI JSON Schema FSM, sampling)
- **Serving & CLI**: `runtime/`, `engine/`, `server/` (`server-core`, `server-stream`, `server-ws`, `server-quic`), `cli/` (`tv` binary, OpenAI/Anthropic HTTP server, WS/TCP/QUIC real-time bridge, live hot-swap, C11/iOS/Android FFI)
- **Post-Training & Verification**: `autodiff/`, `optimizer/`, `distributed/`, `dataset/`, `finetune/`, `distillation/`, `trainer/` (`tv-train` binary), `export/`, `benchmark/`

---

## 4. Repository Quality Gates

Every commit is verified by automated checks across Linux (Zero-SDK), macOS (Apple Silicon), and cross-target builds:

```sh
python3 scripts/check_source_limits.py        # File size (< 2,000 lines) and LF line-ending checks
python3 scripts/check_dep_dag.py --self-test  # Acyclic workspace dependency DAG check (231 crates)
python3 scripts/verify_rocm.py --self-test    # ROCm outer receipt schema, format oracles & negative-receipt checks
cargo clippy --workspace --all-targets --locked --no-default-features -- -D warnings
cargo test --workspace --locked --no-default-features
```

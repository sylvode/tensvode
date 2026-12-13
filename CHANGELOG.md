# Changelog

All notable changes to Tensvode are documented in this file.

## [0.1.0] - 2026-12-13

### Added

- **Unified 214-Crate Rust Workspace**: Zero-SDK core (`Edition 2024`, MSRV `1.85.0`) spanning inference, structured decoding, multi-tier KV caching, quantization, distributed collectives, training/SFT/distillation, and C/iOS/Android FFI bridges.
- **Apple Silicon Metal Inference Engine**: Single-command-buffer GPU-resident Metal 2.4–4.0 execution for dense, hybrid DeltaNet+GQA MoE (`Qwen4-35B-A3B`), generic GGUF (`Qwen3`, `Qwen3-MoE`, `Llama`, `Gemma3`, `Mistral`), and looped architectures (`SenseNova-Loop-9B`, `Inkling 2 Mini`, `TML-d24-varloop-research`).
- **Native Quantization & Speculative Decoding**: Full GGML `Q2_K`, `Q3_K`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `BF16`, `MXFP8`, and `NVFP4` (`GGML_TYPE_NVFP4`) loaders and Metal GPU kernels; lossless `blk.40` MTP, `DFlash2`, and adaptive suffix N-gram hybrid speculative decoding.
- **Multi-Tier Prefix & NVMe SSD KV Persistence**: Sub-millisecond GPU Blit prefix snapshots, chunked SHA-256 prefix matching, `CacheBlend` selective recomputation, and high-throughput NVMe SSD KV persistence (`7.6 GB/s` write / `10.0 GB/s` read default plaintext; optional 8-core ChaCha20-Poly1305 AEAD encryption via `TV_QWEN4_SSD_ENCRYPT=1`).
- **Production OpenAI-Compatible Serving (`tv serve`)**: `/v1/chat/completions`, `/v1/models`, `/health`, real-time SSE streaming with incremental `delta.tool_calls`, `reasoning_content`, configurable thinking budget (`TV_QWEN4_THINK_BUDGET`), full JSON Schema FSM constrained decoding, `image_url` / `mmproj` multimodal support, and multi-slot concurrent scheduling.
- **Heterogeneous Hardware Backends (Zero-SDK Dynamic `dlopen`)**:
  - Apple Silicon Metal (`metal-*`)
  - NVIDIA CUDA Driver / PTX 7.8 / NCCL (`cuda-*`, `distributed-nccl`)
  - Huawei Ascend CANN / AscendCL / aclnn / HCCL (`cann-core`, `distributed-hccl`)
  - AMD ROCm / HIP for RDNA 4, Ryzen AI Max+ Strix Halo unified memory, and CDNA 3/4 (`backend-rocm`)
  - Intel Level Zero / XMX for Arc Battlemage and Core Ultra Lunar Lake / Panther Lake unified memory (`backend-intel`)
- **Cross-Platform Tooling**: `tv` CLI (`infer`, `serve`, `bench`, `inspect`, `classify`, `redact`, `embed`, `rerank`), `tv-train` CLI, hardware auto-tuning (`hw_autotune`), one-click installer (`scripts/install.sh`), and GitHub CI/Release workflows.

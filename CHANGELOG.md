# Changelog

All notable changes to Tensvode are documented in this file.

## [0.3.0] - 2026-12-15

### Added

- **Declarative Model Decomposition & Composition Framework (`tv-compose/v1`)**:
  - Added two new workspace crates (`tensvode-model-ir` and `tensvode-engine-plan`, `216` crates total, `0` DAG violations) implementing a canonical JSON/TOML graph IR, 9-stage deterministic compiler, §7.5 family/backend support matrix, 14 stable `ComposeErrorCode` CLI exit codes (`10..=23`), `EnvSnapshot` secret-excluding drift protection, and streaming SHA-256 + `.tv-sha256` sidecar digests.
  - Added `tv compose {inspect,validate,diff,compile,compare,verify}` inference CLI (zero dependency on `trainer-*`/`export-*`) and `tv-train compose {extract,train,export,verify}` layered training CLI (`T0`/`T1`/`T2`, cross-split anti-leakage `FeatureSource`, checkpoint save/resume, `tv-compose-head-v1`, `tv-compose-approval-v1` HMAC-SHA256 / Ed25519 signing, action-conditioned JEPA bridge with Roy-Vetterli effective rank collapse monitoring, and deterministic autodiff tape).
  - Added zero-copy `Arc` live overlay hot-swap HTTP endpoints (`/v1/tensvode/compose/{status,stage,activate,rollback}`) and per-request `tensvode_isolation_domain` on `/v1/chat/completions`, with zero raw activation HTTP exposure.
  - Upgraded multi-GPU `CudaResidentTpSession::ensure_kv_capacity` to two-phase reserve-then-commit with cluster-wide atomic rollback across the `4096 → 1M` context boundary, hardware-verified on 4× NVIDIA RTX 3090 (`TV_CUDA_TP=3`, `4200` tokens across `4096`, `972.90 tok/s` single-GPU, `975.90 tok/s` CUDA `tv serve`, bit-exact cross-OS digest parity with macOS).
- **Apple Silicon Metal 4 & Splash-Grade Acceleration**:
  - Added automatic `Apple7..Apple10` + `Metal 4` hardware capability probing (`AppleUnifiedMemoryPlan` anchored to the `1M` context baseline), demand-paged virtual sparse KV tile pool (`MetalSparseVirtualKvPool`), load-time simdgroup-coalesced `Q4_K`/`Q4_0` weight repacking (`tv_repacked_q4k_gemv_f32`), and tier-aware Metal 4 (`0x40000`) / Metal 3.1 (`0x30001`) compilation with seamless M1/M2 fallback.
  - Wired external `DFlash 2` SafeTensors loading and zero-MTP lossless Metal batched speculative verification (`qwen4_dflash_wire`) with adaptive anti-degradation guard (`Swift-Qwen4-35B-A3B-Q4_K_M` code refactoring boosted from `87.24 tok/s` to **`141.57 tok/s`** on M5 Max with bit-exact output).
  - Connected `Qwen4` concurrent multislot batching to shared Paged KV + Gated DeltaNet (GDN) recurrent state prefix snapshots + Metal 4 NAX chunk-16 suffix prefill and lazy-zeroed active-range KV slot blitting (`100%` shared prefix reuse across 4 concurrent 1.1K requests, `-75.8%` prefill latency).
  - Added hard cumulative SSD write-byte wear-protection quota (`TV_QWEN4_SSD_MAX_WRITE_BYTES`, default `8 GiB` per session) to `Qwen4SsdKvBridge` and `.tv-sha256` sidecar reuse in `tv serve` (cutting 36 GB Qwen4-35B server startup from `~62 s` to **`4 s`**).

## [0.2.0] - 2026-12-15

### Added

- **GPU-Native Mixed-Precision LoRA (`FP16`/`BF16`) & 4-Bit Double-Quantized NF4 QLoRA (`tv-train`)**:
  - Full multi-layer, all-7-projection (`q/k/v/o/gate/up/down`) GPU training in `FP32`, `FP16`, `BF16` (`2.00×` base memory savings, `BF16` bit-identical to `FP32`), and 4-bit Double-Quantized `NF4` QLoRA (`7.53×` base weight compression) on both **Apple Silicon Metal** and **NVIDIA CUDA (`SM70`–`SM120`)**.
  - Verified with `compute-sanitizer --tool racecheck --error-exitcode 1` (`0` hazards, `0` errors, `0` warnings) on both Tesla V100 (`sm_70`) and RTX 4090 (`sm_89`).
  - Added unified `export`/`verify` CLI aliases (`--model`, `--adapter`, `--ckpt`), `tv-head-v1` direct serving/rollback, and macOS live `host_rss_bytes` telemetry.
- **Multi-GPU NVIDIA Tensor Parallelism (`TP=2/4/8`) & Serving Scheduler**:
  - Hardware-verified `TP=1/2/4` on **4× RTX 3090 (96 GB)** and `TP=2` on **2× RTX 4090** with Megatron column/row sharding, `DirectUvaP2p` / `PeerCopyAsync` AllReduce, chunked prefill (`TV_CUDA_TP_CHUNK_SIZE`), and 100% character-identical `FP16` parity across `TP=1/2/4`.
  - Configurable continuous batching (`TV_SERVE_MAX_BATCH=16`, up to `32`) and live `GET /v1/tensvode/scheduler` telemetry.
- **1M-Token (`1,048,576`) Context Baseline + Dynamic KV Growth + YaRN**:
  - Upgraded default logical context across all resident GPU backends (`Qwen4`, `Inkling 2`, dense HF/GGUF, and multi-GPU `TP=2/4/8`) to `1,048,576` tokens.
  - Physical KV starts at `4,096` tokens (`< 50 MiB` initial KV on dense models) and dynamically doubles on demand via GPU-to-GPU copy up to `1M`, paired with YaRN NTK-by-parts RoPE scaling (`TV_ROPE_YARN=1`).
  - Verified live dynamic KV growth on Apple M5 Max (`8,946` tok), RTX 4090 (`8,924` tok, exact NIAH hit at `254.01 tok/s`), 4× RTX 3090 `TP=4` (`6,234` tok across all 4 GPUs), and `Inkling-2-Mini` `140K` (`139,886` tok) exact NIAH on M5 Max.
- **Full OpenAI Structured Outputs (`JsonSchemaFsm`) & Live Hot-Swap**:
  - Upgraded `response_format: json_schema` constrained decoding and wired it end-to-end into `tv serve`, supporting `$defs`/`definitions`, local `$ref` (with cycle guard), `anyOf`, `oneOf`, `allOf`, `const`, `enum`, type arrays, and `minLength`/`maxLength`/`minItems`/`maxItems`/`minimum`/`maximum`/`exclusive*` bounds.
  - Added per-request `enable_thinking` / `chat_template_kwargs.enable_thinking` toggle and shared-base warm `Arc::clone` adapter hot-swap (`50.66 ms` p50 on M5 Max, `44.31 ms` p50 on V100, `0.0–0.1 MiB` RSS drift, sub-millisecond rollback).
- **DeepSeek-V3 MLA & Qwen3-MoE Primitives**:
  - Added HF `config.json` parsers and presets for `deepseek_v3` and `qwen3_moe`, compressed MLA latent KV attention (`MultiHeadLatentAttention` + `MlaLatentKvCache`), and sparse MoE routing (`SparseMoeRouterBlock` supporting Qwen3 Softmax and DeepSeek-V3 Sigmoid+Bias+Shared experts).
- **7-Generation NVIDIA CUDA Acceleration**:
  - Hardware-verified across Tesla T4 (`sm_75`), V100 (`sm_70`), RTX 3090 (`sm_86`), A100 (`sm_80`), RTX 4090 / 6000 Ada (`sm_89`), H100 (`sm_90`), and RTX 5090 / PRO 6000 Blackwell (`sm_120`), including `Q4_0Dp4a`, `FP8`, `NVFP4`, cuBLAS Tensor Core prefill, Multi-Block Split-KV, Direct GGUF K-Quant, and resident 35B/26B Sparse MoE (`135.31 tok/s` on PRO 6000, `115.85 tok/s` on RTX 5090, `112.85 tok/s` on H100).

## [0.1.0] - 2026-12-13

### Added

- Initial pure-Rust 214-crate workspace (`Edition 2024`, MSRV `1.85.0`) with zero-SDK compilation.
- Apple Silicon Metal 2.4–4.0 inference engine for `Qwen4-35B-A3B`, `Inkling 2 Mini`, `SenseNova-Loop-9B`, and generic dense/MoE GGUF models, including Metal 4 NAX prefill, NVFP4, speculative decoding (`MTP`, `DFlash2`, suffix N-gram), GPU Blit prefix caching, and NVMe SSD KV persistence.
- OpenAI-compatible HTTP/SSE server (`tv serve`), interactive CLI (`tv pull`, `tv list`, `tv chat`, `tv infer`, `tv bench`, `tv inspect`), `tv-train` CLI, and C11/iOS/Android FFI bridges.

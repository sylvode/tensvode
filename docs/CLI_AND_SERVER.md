# CLI & Server Reference

Complete command-line, OpenAI HTTP API, Structured Outputs, environment variable, and post-training reference for `tv` and `tv-train`.

---

## 1. `tv` Subcommands

| Command | Synopsis | Description |
| :--- | :--- | :--- |
| `tv pull` | `tv pull <alias\|org/repo[:quant]> [--revision <rev>] [--profile <profile>] [--with-extras]` | Resumable download into `$TV_MODELS_DIR` (`~/.cache/tensvode/models/`) with immutable `(repo, revision, profile, format_version)` cache isolation, full-file SHA-256 verification, and `HF_ENDPOINT` mirror support. |
| `tv list` | `tv list` (`tv ls`) | Lists cached local models with disk size/format and curated aliases. |
| `tv rm` | `tv rm <name>` (`tv remove`) | Removes a cached model directory from the local cache. |
| `tv chat` | `tv chat <alias\|--model path> [--backend auto\|cpu\|metal\|cuda\|rocm] [--device <ordinal>] [--execution resident\|streamed\|hybrid] [--max-tokens N] [--effort none\|low\|medium\|high] [--think-budget N]` | Interactive multi-turn terminal chat with live streaming, stateful KV prefix reuse, and slash commands (`/help`, `/clear`, `/stats`, `/max`, `/effort`, `/think`, `/exit`). |
| `tv infer` | `tv infer --model <alias\|path> [--backend auto\|cpu\|metal\|cuda\|rocm] [--device <ordinal>] [--execution resident\|streamed\|hybrid] [--prompt <text>] [--max-tokens N] [--temperature T] [--draft-k K] [--draft-model <dir>]` | Single-turn local inference with TTFT, ITL, and decode throughput metrics. |
| `tv serve` | `tv serve --model <alias\|path> [--backend auto\|cpu\|metal\|cuda\|rocm] [--device <ordinal>] [--execution resident\|streamed\|hybrid] [--adapter <dir>] [--require-real-model] [--enable-ws] [--enable-quic [--quic-port P]] [--enable-webtransport] [--max-realtime-sessions N] [--kv-cache-dir <dir> --kv-cache-max-mib M] [--jev-head <dir> \| --allow-builtin-jev] [--run-id <id>] [--host 127.0.0.1] [--port 8080]` | Multi-threaded OpenAI & Anthropic HTTP/1.1 + SSE, WebSocket `/v1/realtime`, binary TCP `tv-tcp/v1`, UDP QUIC & WebTransport server with lease-aware SSD KV paging, Structured Outputs, `/v1/decisions`, live adapter/compose hot-swap, and cryptographic model receipts. |
| `tv model` | `tv model <load-plan\|check-load-plan> <model-dir> [--stage import\|cache_hit\|hot_swap\|rollback] [--approved-plan <file> \| --sd-report <file>] [--enforce] [--out <file>]` | Emits and enforces `sd.model-load-plan/1` artifact inventories (covering `payload.tvq`, `merkle.mrkl`, `quant.manifest.json`, and `tokenizer.json` on `TVQPACK` v5 bundles). |
| `tv quant` | `tv quant <inspect\|decompose\|inventory\|compose\|build\|verify\|extract\|edit\|calibrate\|plan\|materialize\|import\|compile\|migrate\|rollback\|bench>` | Unified quantization, transactional single-expert editing, Merkle-verified `TVQPACK` packaging, and offline import. |
| `tv compose` | `tv compose <inspect\|validate\|diff\|compile\|compare\|verify\|adapt>` | Declarative model decomposition, graph overlay compilation, and parent-isolation verification. |
| `tv component` | `tv component <profile\|select\|extract\|materialize\|verify\|run\|reconstruct>` | Physical MoE expert pruning, standalone `jam.predictor` (`tv-jam-predictor/v1`: `jam-libero-small` 384-D/6L and `jam-robotwin-base` 768-D/12L) extraction, offline parent-isolation verification (`parent_reads == 0`), fixture execution (`world` / `policy` on `cpu` or `metal`), and lossless inverse reconstruction. |
| `tv bench` | `tv bench [smoke]` / `tv bench p1p6 [--suite default\|code-tools\|agent-multiturn] --model <path>` | Smoke tests and standardized prose, coding, tool-calling, and multi-turn agent benchmarks. |
| `tv bench math` | `tv bench math <plan\|verify\|report> [--registry <dir>] [--freeze <freeze.json>] [--node <node>] [--runs <dir>] [--out <path>]` | Compiles mathematical specification registries, runs fail-closed verification gates, and aggregates control verdicts. |
| `tv bench tune` | `tv bench tune ...` | Automated single-stream inference tuning and verification harness. |
| `tv bench realtime` | `tv bench realtime ...` | Real-time streaming and barge-in latency benchmark harness. |
| `tv bench prefill` | `tv bench prefill --model <path> --tokens 2048,4096,20441` | Long-context prefill and decode scaling benchmark. |
| `tv bench kv` | `tv bench kv` | Local NVMe SSD 4 KiB KV slab read/write benchmark. |
| `tv inspect` | `tv inspect [--backend <name>] [--device <ordinal>] [--json]` | Probes detected accelerators (Metal, CUDA, ROCm/HIP, CPU SIMD, plus optional CANN/Level Zero loaders), ISA/wavefront capabilities, and memory budgets. |
| `tv classify` | `tv classify [--model <path>] <payload>` | Classification inference task. |
| `tv redact` | `tv redact [--model <path>] <payload>` | Sequence tagging and sensitive-data redaction task. |
| `tv embed` | `tv embed [--model <path>] <payload>` | Dense vector embedding generation. |
| `tv rerank` | `tv rerank [--model <path>] <query> <doc>` | Pairwise relevance reranking. |

---

## 2. OpenAI-Compatible HTTP Server (`tv serve`)

### Endpoints

- `GET /health` — Non-blocking liveness and readiness probe (`200 OK`) including loaded `source`, `backend`, `causal_decode_device`, `quant_codec`, `jev_head_source`, `writeback_enabled`, `ssd_kv` metrics, `active_realtime_sessions`, `is_demo`, and cryptographic model/adapter identity `receipt`.
- `GET /v1/models` — Lists loaded model metadata in OpenAI format (`context_length` / `max_model_len`) alongside `tensvode_receipt`.
- `POST /v1/chat/completions` — Synchronous JSON or real-time Server-Sent Events (`"stream": true`).
- `POST /v1/messages` — Anthropic Messages API (`anthropic-version`) with synchronous JSON and SSE streaming.
- `POST /v1/completions` — Legacy text completions endpoint.
- `POST /v1/embeddings` — Dense embedding generation endpoint (fails closed with HTTP `501` on backends that do not provide native embeddings).
- `POST /v1/responses` — OpenAI Responses API endpoint.
- `POST /v1/decisions` — Bounded low-latency Loop-1 decision-head evaluation (`tv-compose-jev-v2`). Standalone fused `TVQPACK` packages auto-mount their embedded head and `layer=17 pass=2` writeback without passing `--jev-head`; unmounted servers fail closed (`501`) unless `--jev-head <dir>` or explicit `--allow-builtin-jev` is passed.
- `POST /v1/forecasts` & `POST /v1/forecasts/rollback` — Candidate successor and compute-value forecasting across legacy `tv-compose-jev-v2`, linear `tv-jev-forecast/v3`, and optional `tv-jev-jam-composite/v1` releases, reporting `requested_backend`, `executed_backend`, `artifact_digest`, `feature_contract_digest`, `predictor_invocations`, `writeback_receipt`, shadow diagnostics, and atomic release rollback.
- `GET /v1/realtime` (WebSocket, `--enable-ws`), native 24-byte binary TCP (`tv-tcp/v1` on the same port), UDP QUIC (`--enable-quic`, `ALPN tv-rt/1`), and HTTP/3 WebTransport (`/v1/realtime/wt`, `--enable-webtransport`) — Full-duplex real-time sessions bounded by `--max-realtime-sessions` (exceeding capacity returns `75 SessionCapacityExceeded`).
- `GET /v1/tensvode/receipt` — Returns the cryptographic identity receipt (`model_id`, `model_source`, `backend`, `quantization`, `base_sha256`, `adapter_sha256`, `tokenizer_sha256`, `template_sha256`, `run_id`, and sorted `shards` manifest).
- `GET /v1/tensvode/scheduler` — Live batch scheduler telemetry (`max_batch`, `coalesce_window_ms`, `chunked_prefill_tokens`, `pending_queue_depth`, `multi_batches_executed`, `weight_reads_saved_total`).
- `GET /v1/tensvode/adapter/status`, `POST /v1/tensvode/adapter/stage`, `POST /v1/tensvode/adapter/activate`, & `POST /v1/tensvode/adapter/rollback` — Zero-downtime staged activation and sub-millisecond rollback of verified LoRA (`tv-lora-v1`, `tv-lora-v2`) and head (`tv-head-v1`) adapters (optionally guarded by signed release approval via `TV_REQUIRE_RELEASE_APPROVAL=1`).
- `GET /v1/tensvode/compose/status`, `POST /v1/tensvode/compose/stage`, `POST /v1/tensvode/compose/activate`, & `POST /v1/tensvode/compose/rollback` — Zero-downtime composition overlay hot-swap sharing the base engine `Arc` with sub-millisecond rollback to `base-g0`.

### Fail-Closed HTTP Request Limits

- **Oversized Request Body (`HTTP 413 Payload Too Large`)**: Requests whose `Content-Length` or chunked body exceeds the configured limit (`4 MiB` default; override with `TV_SERVE_MAX_HTTP_BODY_BYTES`, clamped to `1 KiB..=64 MiB`) are rejected immediately with `413 Payload Too Large` without allocating the body or blocking subsequent requests.
- **Context Overflow (`HTTP 400 context_length_exceeded`)**: Prompts whose token length plus `max_tokens` exceeds the active backend's context ceiling fail closed with `HTTP 400` and error type `"context_length_exceeded"` without silent truncation.
- **SSD-KV Paging (`--kv-cache-dir`, `--kv-cache-max-mib`)**: Persists causal prefix snapshots to disk and evicts cold entries once the configured MiB cap is reached while skipping active leased subtrees (`eviction_skips_active_lease`).

### Supported `/v1/chat/completions` Parameters

| Field | Support | Notes |
| :--- | :---: | :--- |
| `messages` | Full | `system`, `user`, `assistant`, `tool` roles; string or multimodal content parts (`text`, `image_url`). |
| `stream` | Full | Real-time SSE emitting incremental `delta.reasoning_content`, `delta.content`, and `delta.tool_calls` with keepalive heartbeats. |
| `tools` / `tool_choice` | Full | OpenAI function calling with structured JSON argument parsing. |
| `enable_thinking` / `chat_template_kwargs.enable_thinking` | Full | Per-request toggle to enable or disable `<think>...</think>` reasoning blocks on thinking-capable models. |
| `max_tokens` / `max_completion_tokens` | Full | Upper bound on generated tokens. |
| `temperature`, `top_p`, `min_p` | Full | Deterministic greedy (`0.0`) or stochastic sampling. |
| `presence_penalty`, `frequency_penalty`, `repetition_penalty` | Full | Applied prior to grammar masking and sampling. |
| `stop` | Full | Single string or array of stop sequences checked in flight. |
| `response_format` | Full | `text`, `json_object`, and strict `json_schema` enforced via token-level FSM logit masking. Supported keywords: `type` (scalar or union array), `properties`, `required`, `additionalProperties`, `items`, `enum`, `const`, `$defs`/`definitions`, local `$ref` (with cycle guard), `anyOf`, `oneOf`, `allOf`, `minLength`/`maxLength`, `minItems`/`maxItems`, `minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum`, `title`, `description`, `default`. Unsupported constraint keywords (`pattern`, `patternProperties`, `format`, `not`, `if`/`then`/`else`, remote `$ref`) fail closed with HTTP `400`. |

Responses report `usage.prompt_tokens`, `usage.completion_tokens`, `usage.total_tokens`, `usage.prompt_tokens_details.cached_tokens`, and `tensvode_metrics` (`ttft_ms`, `itl_ms`, `decode_tok_s`, `restored_prefix`).

---

## 3. Environment Variables

### Context, RoPE & Scheduling

| Variable | Default | Description |
| :--- | :---: | :--- |
| `TV_MAX_SEQ_LEN` | `1048576` | Logical maximum sequence length (`1M` baseline) for dense HF/GGUF resident GPU backends; physical KV starts at `4,096` tokens and grows dynamically on demand. |
| `TV_QWEN4_MAX_SEQ_LEN` / `TV_INKLING2_MAX_SEQ_LEN` | `1048576` | Logical maximum sequence length for Qwen4 / Inkling 2 GGUF backends (paged KV grows dynamically in 4,096-token chunks). |
| `TV_ROPE_YARN` | `0` | Set to `1` to enable YaRN NTK-by-parts frequency scaling for extending dense models past their native `max_position_embeddings` up to `1M`. |
| `TV_ROPE_SCALE_FACTOR` | `1.0` | Explicit YaRN RoPE scale factor (auto-computed when `TV_ROPE_YARN=1`). |
| `TV_SERVE_MAX_BATCH` | `16` | Maximum concurrent batch coalescing slots in `tv serve` (`1..=32`). |
| `TV_SERVE_MAX_HTTP_BODY_BYTES` | `4194304` (`4 MiB`) | Hard HTTP request body size limit (`1024..=67108864`); oversized requests immediately return HTTP `413 Payload Too Large`. |

### NVIDIA CUDA & Multi-GPU Tensor Parallelism

| Variable | Default | Description |
| :--- | :---: | :--- |
| `TV_CUDA_QUANT` | `fp16` | Resident CUDA weight precision for dense HF models: `fp16`, `q4_0`, `q4_0_dp4a` (fastest 4-bit on Turing+), `fp8`, or `nvfp4`. |
| `TV_CUDA_TP` | `1` | Multi-GPU Tensor Parallelism degree (`1`, `2`, `4`, or `8`). Shards attention heads and FFN columns across GPUs with automatic P2P UVA / async peer-copy AllReduce and 1M dynamic KV growth. |
| `TV_CUDA_TP_CHUNK_SIZE` | `2048` | Token chunk size for multi-GPU TP prefill. |
| `TV_CUDA_DRIVER_LIB` / `TV_NVRTC_LIB` | auto | Optional explicit paths to `libcuda.so.1` and `libnvrtc.so` (falls back to `nvcc --ptx` if needed). |
| `TV_CUDA_CACHE_DIR` | `~/.cache/tensvode/cuda-ptx` | Content-addressed disk cache for compiled PTX modules. |

### AMD ROCm / HIP (`--features "cpu rocm"`)

| Variable | Default | Description |
| :--- | :---: | :--- |
| `TV_ROCM_HIP_LIB` / `TV_ROCM_HIPRTC_LIB` | auto | Optional explicit paths to `libamdhip64.so` and `libhiprtc.so` (invalid explicit paths fail closed without silent CPU fallback). |
| `ROCM_PATH` | `/opt/rocm` | Root ROCm installation prefix searched for `lib/libamdhip64.so` and `lib/libhiprtc.so` when explicit library paths are unset. |
| `TV_ROCM_CACHE_DIR` | `~/.cache/tensvode/rocm-hsaco` | Atomic content-addressed cache for HIPRTC-compiled code objects keyed by kernel source, ISA, wavefront width, and runtime version. |
| `TV_SD_APPROVED_LOAD_PLAN` | unset | Optional path to an externally approved `sd.model-load-plan/1` JSON manifest enforced before `tv serve` startup and hot-swap activation. |

Execution modes with `--backend rocm --device <ordinal> --execution <mode>` (live GPU execution requires Linux `/dev/kfd` and AMD ROCm user-space libraries):

- `resident`: Keeps backbone weights, `1,048,576`-token baseline paged KV slots (`8` global + `40` sliding-window slots on `Inkling-2-Mini`), and causal compute on the target GPU (`gfx942` MI300X 192 GB, `gfx1201` Radeon AI PRO R9700 32 GB, or `gfx1151` Strix Halo unified memory within available physical RAM). Over-budget loads (such as an `18.81 GiB` `Group32Q4` bundle on a 16 GB card or dual-generation hot-swap exceeding 32 GB) fail closed with exit code `61` (`BudgetInfeasible`).
- `streamed`: Double-buffers MoE expert slabs layer-by-layer over host-to-device DMA while executing compute on the GPU, allowing `18.81 GiB` `Group32Q4` packages to run on 16 GB discrete GPUs (`gfx1201` Radeon RX 9070 XT) with explicit DMA byte accounting.
- `hybrid`: Permits mixed GPU/CPU stage execution and reports exact per-stage and per-window device attribution in serving telemetry.

### Apple Silicon Metal & Large MoE Tuning

| Variable | Default | Description |
| :--- | :---: | :--- |
| `TV_METAL_QUANT` | `fp16` | For dense HF/GGUF models on Metal: set to `q4` for `Q4_0` resident Metal execution. |
| `TV_METAL_KV_INT8` | `0` | Set to `1` to enable INT8 KV cache compression on dense Metal resident models. |
| `TV_METAL4_NAX` | `auto` | Automatically enabled on Apple10+ / Metal 4 GPUs (M5 Max+) to accelerate prefill dense GEMMs and MoE SGMM. Set to `0` to force Metal 3 `simdgroup_half8x8`. |
| `TV_QWEN4_Q4_FAST` | `0` | `0`: bit-exact GGUF weights. `1`: repacks dense `Q8_0` layers to `Q4_0`. `2`: repacks dense `Q8_0` + `output.weight` to `Q4_0` for peak M5 Max speed (`154–212 tok/s`). |
| `TV_LOW_MEM_32G` | `0` | Set to `1` on 32 GB Macs to stream Top-K MoE experts on demand on 35B models. |
| `TV_QWEN4_KV_INT8` | `0` | Set to `1` to enable INT8 full-attention KV quantization on Qwen4 (halves KV RAM for long contexts). |
| `TV_QWEN4_SPARSE_INDEXER` | `0` | Set to `1` to enable Top-2048 sparse attention indexing on long Qwen4 contexts. |

### Reasoning, NVMe SSD KV Persistence & Serving Governance

| Variable | Default | Description |
| :--- | :---: | :--- |
| `TV_QWEN4_THINK_BUDGET` | unset | Hard token cap for `<think>...</think>` blocks (e.g., `768`); cleanly closes reasoning and transitions to final answer or tool call. |
| `TV_QWEN4_SSD_CACHE_DIR` | unset | Directory path to enable cross-restart NVMe SSD prefix KV persistence. |
| `TV_QWEN4_SSD_ENCRYPT` | `0` | `0`: plaintext extent I/O with integrity checksums (`7.60 GB/s` W / `10.02 GB/s` R on M5 Max). `1`: 8-core parallel ChaCha20-Poly1305 AEAD encryption (`2.63 GB/s` W / `3.08 GB/s` R). |
| `TV_QWEN4_SSD_SYNC` | `0` | Set to `1` to `fsync` every KV slab write. |
| `TV_REQUIRE_REAL_MODEL` | `0` | Set to `1` (or pass `--require-real-model`) to refuse starting if `--model` is omitted (disables the built-in micro demo fallback). |
| `TV_REQUIRE_RELEASE_APPROVAL` | `0` | Set to `1` to require signed approval manifests (`tv-compose-approval-v1` / release approval) for `/v1/tensvode/adapter/stage` and `/v1/tensvode/compose/stage`. |
| `TV_RUN_ID` | unset | Optional run identifier echoed in `/v1/tensvode/receipt`. |

---

## 4. Post-Training CLI (`tv-train`)

`tv-train` supports HuggingFace SafeTensors GQA base models (`Llama`, `SmolLM2`, `Qwen2`, `Qwen2.5`, `Qwen3`). Direct training on quantized `.gguf` files is explicitly rejected fail-closed.

| Command | Synopsis | Description |
| :--- | :--- | :--- |
| `tv-train lora` | `tv-train lora --strict --backend cuda\|metal\|cpu --precision fp32\|fp16\|bf16 --model <hf-dir> --dataset <jsonl> --target-layer multi --layers all --targets all --rank 8 --steps N --lr 5e-4 [--grad-checkpoint] [--save-ckpt <file>] [--resume-ckpt <file>] --out <dir>` | GPU-native multi-layer all-7-projection (`q/k/v/o/gate/up/down`) LoRA training with Flash GQA, batched `XA`/`GB^T` reuse, AdamW, deterministic `TVCKPT17` resume, and `tv-lora-v2` export. |
| `tv-train qlora` | `tv-train qlora --strict --backend cuda\|metal\|cpu --model <hf-dir> --dataset <jsonl> --layers all --targets all --rank 8 --steps N --lr 5e-4 [--grad-checkpoint] [--save-ckpt <file>] [--resume-ckpt <file>] --out <dir>` | GPU-native 4-bit Double-Quantized NF4 (`block_size=32`, `7.53×` base memory compression) QLoRA training with FP32 LoRA adapters and AdamW states, emitting `tv-lora-v2`. |
| `tv-train sft` | `tv-train sft --strict --model <hf-dir> --dataset <jsonl> [--lora-targets all] [--precision fp32\|fp16\|bf16] --steps N --out <dir>` | Supervised fine-tuning (assistant-only loss masking, budgeted vocab-chunked cross-entropy) exporting `tv-lora-v2` or `tv-head-v1`. |
| `tv-train dpo` | `tv-train dpo --strict --model <hf-dir> --dataset <pairs.jsonl> [--lora-targets all] --steps N --out <dir>` | Direct Preference Optimization with reference-model KL margin and `tv-lora-v2` / `tv-head-v1` export. |
| `tv-train grpo` / `ppo` | `tv-train grpo\|ppo --strict --model <hf-dir> --dataset <jsonl> --steps N [--save-ckpt <file>] [--resume-ckpt <file>] [--fork-from-ckpt <file>]` | Group-relative / PPO reinforcement post-training with verified reward-evidence checks and checkpoint lineage binding. |
| `tv-train ingest` | `tv-train ingest --dataset <jsonl> [--manifest <manifest.json>] --training-only` | Validates JSONL dataset schema, roles, duplicate IDs, cross-split group leakage, and SHA-256 manifests. |
| `tv-train export` | `tv-train export --strict --candidate <ckpt\|adapter> --model <hf-dir> --out <export-dir>` | Packages a signed, base-bound release artifact (`tv-lora-v2` or `tv-head-v1`) with `tv-candidate-manifest.json`. |
| `tv-train verify` | `tv-train verify --strict --model <hf-dir> --adapter <export-dir>` | Independent-process digest, schema, and numerical reload verification (`max_abs_diff = 0.0`). |
| `tv-train eval` | `tv-train eval --task generation\|classification --model <hf-dir> [--adapter <dir>] --dataset <eval.jsonl>` | Held-out evaluation reporting validation loss, perplexity, exact match, and paired comparison metrics. |
| `tv-train inkling2-pilot` | `tv-train inkling2-pilot --model <hf-dir> --data-dir <dir> --out <dir> [--steps N] [--qat-steps M] [--rank R] [--lr 5e-4]` / `tv-train inkling2-pilot --verify-tvqpack <tvqpack-dir> [--head-bundle <dir>]` | End-to-end single-backbone `Inkling-2 + JEV` fusion pipeline (Stages 0–4 SFT/JEV-writeback/GRPO/DPO/per-group-32 STE QAT -> standalone `TVQPACK v5` `Group32Q4`) and independent child-process reload verification (`parent_reads == 0` + 3-way writeback ablation). |
| `tv-train compose` | `tv-train compose <extract\|train\|ablate-jam> ... [--head-schema v1\|v2\|v3] [--predictor linear\|jam-residual] [--predictor-dir <dir>] [--recipe <json>] [--save-ckpt <file>] [--resume-ckpt <file>] --out <dir>` | Feature extraction, exhaustive `v1`/`v2`/`v3` decision and forecast head training (including `tv-jev-jam-composite/v1` frozen-JAM bridge and last-two-layer LoRA modes), and multi-seed controlled ablation evaluation. |
| `tv-train capabilities` | `tv-train capabilities --json` | Prints the canonical machine-readable capabilities manifest matching [docs/CAPABILITIES.json](CAPABILITIES.json). |

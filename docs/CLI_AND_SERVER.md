# CLI & Server Reference

Complete command-line, OpenAI HTTP API, Structured Outputs, environment variable, and post-training reference for `tv` and `tv-train`.

---

## 1. `tv` Subcommands

| Command | Synopsis | Description |
| :--- | :--- | :--- |
| `tv pull` | `tv pull <alias\|org/repo[:quant]> [--with-extras]` | Resumable download into `$TV_MODELS_DIR` (`~/.cache/tensvode/models/`) with `HF_ENDPOINT` mirror support. |
| `tv list` | `tv list` (`tv ls`) | Lists cached local models with disk size/format and curated aliases. |
| `tv rm` | `tv rm <name>` (`tv remove`) | Removes a cached model directory from the local cache. |
| `tv chat` | `tv chat <alias\|--model path> [--max-tokens N] [--effort none\|low\|medium\|high] [--think-budget N]` | Interactive multi-turn terminal chat with live streaming, stateful KV prefix reuse, and slash commands (`/help`, `/clear`, `/stats`, `/max`, `/effort`, `/think`, `/exit`). |
| `tv infer` | `tv infer --model <alias\|path> [--prompt <text>] [--max-tokens N] [--temperature T] [--draft-k K] [--draft-model <dir>]` | Single-turn local inference with TTFT, ITL, and decode throughput metrics. |
| `tv serve` | `tv serve --model <alias\|path> [--adapter <dir>] [--require-real-model] [--run-id <id>] [--host 127.0.0.1] [--port 8080]` | Multi-threaded OpenAI-compatible HTTP/1.1 + SSE server with prefix caching, Structured Outputs, tool calling, live adapter hot-swap/rollback, and cryptographic model identity receipts. |
| `tv bench` | `tv bench p1p6 [--suite default\|code-tools\|agent-multiturn] --model <path>` | Standardized prose, coding, tool-calling, and multi-turn agent benchmarks. |
| `tv bench prefill` | `tv bench prefill --model <path> --tokens 2048,4096,20441` | Long-context prefill and decode scaling benchmark. |
| `tv bench kv` | `tv bench kv` | Local NVMe SSD 4 KiB KV slab read/write benchmark. |
| `tv inspect` | `tv inspect` | Probes detected accelerators (Metal, CUDA, CPU SIMD, plus optional CANN/ROCm/Level Zero loaders) and memory budgets. |
| `tv classify` | `tv classify [--model <path>] <payload>` | Classification inference task. |
| `tv redact` | `tv redact [--model <path>] <payload>` | Sequence tagging and sensitive-data redaction task. |
| `tv embed` | `tv embed [--model <path>] <payload>` | Dense vector embedding generation. |
| `tv rerank` | `tv rerank [--model <path>] <query> <doc>` | Pairwise relevance reranking. |

---

## 2. OpenAI-Compatible HTTP Server (`tv serve`)

### Endpoints

- `GET /health` — Non-blocking liveness and readiness probe (`200 OK`) including loaded `backend`, `is_demo`, and cryptographic model/adapter identity `receipt`.
- `GET /v1/models` — Lists loaded model metadata in OpenAI format alongside `tensvode_receipt`.
- `POST /v1/chat/completions` — Synchronous JSON or real-time Server-Sent Events (`"stream": true`).
- `POST /v1/completions` — Legacy text completions endpoint.
- `POST /v1/embeddings` — Dense embedding generation endpoint.
- `POST /v1/responses` — OpenAI Responses API endpoint.
- `GET /v1/tensvode/receipt` — Returns the cryptographic identity receipt (`model_id`, `model_source`, `backend`, `quantization`, `base_sha256`, `adapter_sha256`, `tokenizer_sha256`, `template_sha256`, `run_id`, and sorted `shards` manifest).
- `GET /v1/tensvode/scheduler` — Live batch scheduler telemetry (`max_batch`, `coalesce_window_ms`, `chunked_prefill_tokens`, `pending_queue_depth`, `multi_batches_executed`, `weight_reads_saved_total`).
- `GET /v1/tensvode/adapter/status`, `POST /v1/tensvode/adapter/stage`, `POST /v1/tensvode/adapter/activate`, & `POST /v1/tensvode/adapter/rollback` — Zero-downtime staged activation and sub-millisecond rollback of verified LoRA (`tv-lora-v1`, `tv-lora-v2`) and head (`tv-head-v1`) adapters (optionally guarded by signed release approval via `TV_REQUIRE_RELEASE_APPROVAL=1`).
- `GET /v1/tensvode/compose/status`, `POST /v1/tensvode/compose/stage`, `POST /v1/tensvode/compose/activate`, & `POST /v1/tensvode/compose/rollback` — Zero-downtime composition overlay hot-swap sharing the base engine `Arc` with sub-millisecond rollback to `base-g0`.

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

### NVIDIA CUDA & Multi-GPU Tensor Parallelism

| Variable | Default | Description |
| :--- | :---: | :--- |
| `TV_CUDA_QUANT` | `fp16` | Resident CUDA weight precision for dense HF models: `fp16`, `q4_0`, `q4_0_dp4a` (fastest 4-bit on Turing+), `fp8`, or `nvfp4`. |
| `TV_CUDA_TP` | `1` | Multi-GPU Tensor Parallelism degree (`1`, `2`, `4`, or `8`). Shards attention heads and FFN columns across GPUs with automatic P2P UVA / async peer-copy AllReduce and 1M dynamic KV growth. |
| `TV_CUDA_TP_CHUNK_SIZE` | `2048` | Token chunk size for multi-GPU TP prefill. |
| `TV_CUDA_DRIVER_LIB` / `TV_NVRTC_LIB` | auto | Optional explicit paths to `libcuda.so.1` and `libnvrtc.so` (falls back to `nvcc --ptx` if needed). |
| `TV_CUDA_CACHE_DIR` | `~/.cache/tensvode/cuda-ptx` | Content-addressed disk cache for compiled PTX modules. |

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
| `tv-train capabilities` | `tv-train capabilities --json` | Prints the canonical machine-readable capabilities manifest matching [docs/CAPABILITIES.json](CAPABILITIES.json). |

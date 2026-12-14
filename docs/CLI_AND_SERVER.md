# CLI & Server Reference

Complete command-line, HTTP API, structured decoding, and environment tuning reference for `tv` and `tv-train`.

---

## 1. `tv` Subcommands

| Command | Synopsis | Description |
| :--- | :--- | :--- |
| `tv pull` | `tv pull <alias\|org/repo[:quant]> [--with-extras]` | Resumable download into `$TV_MODELS_DIR` (`~/.cache/tensvode/models/`) with `HF_ENDPOINT` mirror support. |
| `tv list` | `tv list` (`tv ls`) | Lists cached local models with disk size/format and curated pull aliases. |
| `tv rm` | `tv rm <name>` (`tv remove`) | Removes a cached model directory from the local cache. |
| `tv chat` | `tv chat <alias\|--model path> [--max-tokens N] [--effort none\|low\|medium\|high] [--think-budget N]` | Interactive multi-turn terminal REPL with real-time token streaming, stateful KV prefix reuse, and slash commands (`/help`, `/clear`, `/stats`, `/max`, `/effort`, `/think`, `/exit`). |
| `tv infer` | `tv infer --model <alias\|path> [--prompt <text>] [--max-tokens N] [--temperature T] [--draft-k K] [--draft-model <dir>]` | Local text generation with TTFT, ITL, and decode throughput metrics. |
| `tv serve` | `tv serve --model <alias\|path> [--adapter <lora-dir>] [--require-real-model] [--run-id <id>] [--host 127.0.0.1] [--port 8080]` | Multi-threaded OpenAI-compatible HTTP/1.1 + SSE server (`Qwen4`, `Inkling 2`, and generic HF/GGUF models) with prefix caching, incremental tool streaming, cryptographic J1/J3 model identity receipts, and verified LoRA candidate loading. For PRX integration, pass explicit `--port 18080 --model <path> --require-real-model`. |
| `tv bench` | `tv bench p1p6 [--suite default\|code-tools\|agent-multiturn] --model <path>` | Standardized prose, coding, tool-calling, and multi-turn agent benchmarks. |
| `tv bench prefill` | `tv bench prefill --model <path> --tokens 2048,4096,20441` | Long-context prefill and decode scaling benchmark. |
| `tv bench kv` | `tv bench kv` | Local NVMe SSD 4 KiB KV slab read/write and FP4 index scan benchmark. |
| `tv inspect` | `tv inspect` | Hardware backend probe (Metal, CUDA, Ascend CANN, AMD ROCm, Intel Level Zero, CPU SIMD) and memory budgets. |
| `tv classify` | `tv classify [--model <path>] <payload>` | Classification inference task. |
| `tv redact` | `tv redact [--model <path>] <payload>` | Sequence tagging and sensitive-data redaction task. |
| `tv embed` | `tv embed [--model <path>] <payload>` | Dense vector embedding generation. |
| `tv rerank` | `tv rerank [--model <path>] <query> <doc>` | Pairwise relevance reranking. |

---

## 2. OpenAI-Compatible HTTP Server (`tv serve`)

### Endpoints

- `GET /health` — Non-blocking liveness and readiness probe (`200 OK`) including `is_demo`, `is_demo_model`, unified `backend` (`backend == receipt.backend`), and the full J1/J3 `receipt`.
- `GET /v1/models` — Lists loaded model metadata in OpenAI format with `is_demo`, `is_demo_model`, and `tensvode_receipt`.
- `GET /v1/tensvode/receipt` — Returns the cryptographic model identity receipt (`model_id`, `model_source`, `is_demo`, `is_demo_model`, `backend`, `quantization`, `base_sha256`, `adapter_sha256`, `adapter_id`, `artifact_id`, `tokenizer_sha256`, `template_sha256`, `run_id`, and sorted `shards` manifest).
- `POST /v1/chat/completions` — Synchronous JSON or real-time Server-Sent Events (`"stream": true`).

### Supported Request Parameters

| Field | Support | Notes |
| :--- | :---: | :--- |
| `messages` | Full | `system`, `user`, `assistant`, `tool` roles; string or multimodal content parts (`text`, `image_url`). |
| `stream` | Full | Incremental `delta.reasoning_content`, `delta.content`, and live incremental `delta.tool_calls` with 4-second SSE keepalive heartbeats. |
| `tools` / `tool_choice` | Full | Native OpenAI function calling with tolerant XML-in-`<tool_call>` parsing and structured JSON arguments. |
| `max_tokens` / `max_completion_tokens` | Full | Hard upper bound on generated tokens. |
| `temperature`, `top_p`, `min_p` | Full | Deterministic greedy (`0.0`) or stochastic sampling via rollbackable `ChaCha8Rng`. |
| `presence_penalty`, `frequency_penalty`, `repetition_penalty` | Full | Applied prior to grammar masking and truncation. |
| `stop` | Full | Single string or array of stop sequences checked in flight. |
| `response_format` | Full | `json_object` and full `json_schema` (`properties`, `required`, `enum`, `array`, nested objects, scalar types) enforced via finite-state-machine vocabulary masking; malformed schemas return HTTP `400`. |

### Response Telemetry

Responses include `usage.prompt_tokens`, `usage.completion_tokens`, `usage.total_tokens`, and `usage.prompt_tokens_details.cached_tokens` showing exact tokens restored from L1 GPU Blit or L2 NVMe SSD prefix caches.

---

## 3. Environment Variable Tuning Reference

### Performance & Quantization

| Variable | Default | Description |
| :--- | :---: | :--- |
| `TV_QWEN4_Q4_FAST` | `0` | `0`: 100% bit-exact original GGUF quantization (`UD-Q4_K_M`). `1`: Repacks dense `Q8_0` layers to 4-lane `Q4_0` at load time. `2`: Repacks dense `Q8_0` + `output.weight` to `Q4_0` for peak throughput (`154–212 tok/s` on M5 Max) and lower VRAM footprint (~18.6 GiB). |
| `TV_LOW_MEM_32G` | `0` | Set to `1` on 32 GB systems (e.g., Apple M2 Max 32 GB) to stream Top-8 MoE experts on demand while keeping dense/attention layers resident (~3–4 GiB active memory). |
| `TV_QWEN4_KV_INT8` | `0` | Set to `1` to enable INT8 Full-Attention KV cache quantization (halves KV memory for 64K–262K contexts). |
| `TV_QWEN4_SPARSE_INDEXER` | `0` | Set to `1` to activate the 10-layer `indexer.top_k = 2048` sparse attention selector on long contexts (`pos > 2048`). |
| `TV_QWEN4_MAX_SEQ_LEN` | `32768` | Maximum sequence length budget for paged KV allocation (grows dynamically in 4,096-token pages). |
| `TV_METAL_QUANT` | `fp16` | For dense HuggingFace/GGUF models on Metal: set to `q4` for `Q4_0` resident Metal execution. |
| `TV_METAL_KV_INT8` | `0` | For dense resident Metal models: set to `1` for INT8 KV cache compression. |
| `TV_CUDA_QUANT` | `fp16` | For dense HuggingFace/GGUF models on NVIDIA CUDA (`SM70` V100 through `SM120` Blackwell): set to `q4` for `Q4_0` resident CUDA execution. |
| `TV_CUDA_DRIVER_LIB` | auto | Optional explicit path to `libcuda.so.1` for Zero-SDK runtime loading. |
| `TV_NVRTC_LIB` | auto | Optional explicit path to `libnvrtc.so` for Zero-SDK runtime PTX compilation (falls back to `nvcc --ptx` automatically). |
| `TV_CUDA_CACHE_DIR` | `~/.cache/tensvode/cuda-ptx` | Content-addressed on-disk PTX cache directory for compiled CUDA kernels. |
| `TV_METAL4_NAX` | `auto` | Enabled automatically on Apple10+ / Metal 4 GPUs (M5 Max+) to accelerate prefill dense GEMMs and MoE SGMM via `mpp::tensor_ops::matmul2d`. Set to `0` to force the Metal 3 `simdgroup_half8x8` path for A/B benchmarking. |
| `TV_INKLING2_PROFILE` | `0` | Set to `1` to print per-tile prefill (`[ink2-prefill]`) and per-step decode (`[ink2-prof]`) GPU hardware timestamps. |
| `TV_REQUIRE_REAL_MODEL` | `0` | Set to `1` (or pass `--require-real-model` / `TV_STRICT_MODEL=1`) to refuse server readiness when `--model` is omitted (prevents built-in demo `tensvode-tier0` from entering formal PRX evaluations). |
| `TV_RUN_ID` | unset | Optional experiment run identifier (or pass `--run-id <id>`) echoed in J1/J3 identity receipts for PRX correlation and rollback auditing. |

### Reasoning & Structured Generation

| Variable | Default | Description |
| :--- | :---: | :--- |
| `TV_QWEN4_THINK_BUDGET` | unset | Hard token cap for `<think>...</think>` reasoning blocks (e.g., `768`). When exceeded, Tensvode injects `</think>\n` cleanly and transitions immediately into answer or tool-call generation. |
| `TV_QWEN4_JSON_GRAMMAR` | `0` | Set to `1` to enforce `<tool_call>` / JSON grammar vocabulary masking during CLI inference. |

### NVMe SSD KV Persistence (L2 Warm Cache)

| Variable | Default | Description |
| :--- | :---: | :--- |
| `TV_QWEN4_SSD_CACHE_DIR` | unset | Directory path to enable cross-process NVMe SSD prefix KV persistence (L1 GPU Blit → L2 NVMe SSD). |
| `TV_QWEN4_SSD_ENCRYPT` | `0` | `0` (default): Plaintext contiguous extent I/O with 4-way 64-bit integrity checksums (`7.60 GB/s` W / `10.02 GB/s` R on M5 Max). `1`: 8-core parallel ChaCha20-Poly1305 AEAD encryption (`2.63 GB/s` W / `3.08 GB/s` R). |
| `TV_QWEN4_SSD_SYNC` | `0` | Set to `1` to force full `fsync` on every data slab write (compact metadata index always uses atomic rename). |

### Dynamic Accelerator Library Overrides

| Variable | Backend | Description |
| :--- | :---: | :--- |
| `TV_CANN_ACL_LIB` | Huawei Ascend CANN | Explicit path to `libascendcl.so` (defaults to `$ASCEND_TOOLKIT_HOME` / `/usr/local/Ascend/...`). |
| `TV_ROCM_HIP_LIB` | AMD ROCm / HIP | Explicit path to `libamdhip64.so`. |
| `TV_INTEL_ZE_LIB` | Intel Level Zero | Explicit path to `libze_loader.so.1`. |

---

## 4. `tv-train` RSI Pipeline & Joint J1/J2/J3 Verification

- `tv-train ingest --dataset <prx.jsonl> [--manifest <manifest.json>] --training-only` — Validates `prx-trajectory-v1` schema, roles, tool-call pairing, duplicate IDs, cross-split `group_id` leakage, and optional SHA-256 dataset manifest.
- `tv-train sft --model <hf-dir> --dataset <prx.jsonl> --steps <N> [--resume-ckpt <file>] [--save-ckpt <file>]` — Real-model assistant-only masked SFT with `TVCKPT17` deterministic resume.
- `tv-train lora --model <hf-dir> --dataset <prx.jsonl> --out <adapter-dir> [--target-layer lm_head|gqa_blocks.last.o_proj|gqa_blocks.<L>.o_proj] [--rank 4] [--steps 20] [--lr 0.02]` — Frozen-base real LoRA training with exact analytical backpropagation (including Transformer attention output projection `gqa_blocks.<last>.o_proj`), emitting base-bound `tv-lora-v1` bundles (`tv-adapter-manifest.json` + `adapter_weights.bin`).
- `tv-train export --candidate <adapter-dir> --base-model <hf-dir> --out <export-dir> --strict` and `tv-train verify --artifact <export-dir> --base-model <hf-dir> --reference-candidate <adapter-dir> --strict` — Separate-process export and cryptographic/numerical reload verification.
- `tv-train eval --task generation|classification --model <hf-dir> [--adapter <adapter-dir>] --dataset <eval.jsonl>` — Independent held-out evaluation.
- `scripts/verify_rsi_j1_j2_j3.py` — Automated reusable end-to-end J1/J2/J3 verification suite (parameterized via `--tv`, `--tv-train`, `--ink2-model`, `--hf-model`, `--wrong-base-model`, `--target-layer`).

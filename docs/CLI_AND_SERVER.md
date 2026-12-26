# CLI & Server Reference

Complete command-line, OpenAI & native composite HTTP API, Structured Outputs, environment variable, and post-training reference for `tv` and `tv-train`.

---

## 1. `tv` Subcommands

| Command | Synopsis | Description |
| :--- | :--- | :--- |
| `tv pull` | `tv pull <alias\|org/repo[:quant]> [--revision <rev>] [--profile <profile>] [--with-extras]` | Resumable download into `$TV_MODELS_DIR` (`~/.cache/tensvode/models/`) with immutable `(repo, revision, profile, format_version)` cache isolation, full-file SHA-256 verification, and `HF_ENDPOINT` mirror support. |
| `tv list` | `tv list` (`tv ls`) | Lists cached local models with disk size/format and curated aliases. |
| `tv rm` | `tv rm <name>` (`tv remove`) | Removes a cached model directory from the local cache. |
| `tv chat` | `tv chat <alias\|--model path> [--backend auto\|cpu\|metal\|cuda\|rocm] [--device <ordinal>] [--execution resident\|streamed\|hybrid] [--max-tokens N] [--effort none\|low\|medium\|high] [--think-budget N]` | Interactive multi-turn terminal chat with live streaming, stateful KV prefix reuse, and slash commands (`/help`, `/clear`, `/stats`, `/max`, `/effort`, `/think`, `/exit`). |
| `tv infer` | `tv infer --model <alias\|path> [--backend auto\|cpu\|metal\|cuda\|rocm] [--device <ordinal>] [--execution resident\|streamed\|hybrid] [--prompt <text>] [--max-tokens N] [--temperature T] [--draft-k K] [--draft-model <dir>]` | Single-turn local inference with TTFT, ITL, and decode throughput metrics. |
| `tv serve` | `tv serve [--model <alias\|path> \| --native-bundle <dir>] [--strict] [--backend auto\|cpu\|metal\|cuda\|rocm] [--device <ordinal>] [--execution resident\|streamed\|hybrid] [--adapter <dir>] [--require-real-model] [--enable-ws] [--enable-quic [--quic-port P]] [--enable-webtransport] [--max-realtime-sessions N] [--kv-cache-dir <dir> --kv-cache-max-mib M] [--jev-head <dir> \| --allow-builtin-jev] [--run-id <id>] [--host 127.0.0.1] [--port 8080]` | Multi-threaded OpenAI & Anthropic HTTP/1.1 + SSE, native single-trunk composite (`/v1/native/*`, `/v1/action-decisions`, `/v1/systemone`), WebSocket `/v1/realtime`, binary TCP `tv-tcp/v1`, UDP QUIC & WebTransport server with lease-aware SSD KV paging, whole-bundle CAS hot-swap, and cryptographic model receipts. |
| `tv model` | `tv model <load-plan\|check-load-plan> <model-dir> [--stage import\|cache_hit\|hot_swap\|rollback] [--approved-plan <file> \| --sd-report <file>] [--enforce] [--out <file>]` | Emits and enforces `sd.model-load-plan/1` artifact inventories (covering `payload.tvq`, `merkle.mrkl`, `quant.manifest.json`, and `tokenizer.json` on `TVQPACK` v5 bundles). |
| `tv quant` | `tv quant <inspect\|decompose\|inventory\|compose\|build\|verify\|extract\|edit\|calibrate\|plan\|materialize\|import\|compile\|migrate\|rollback\|bench>` | Unified quantization, transactional single-expert editing, Merkle-verified `TVQPACK` packaging, and offline import. |
| `tv compose` | `tv compose <inspect\|validate\|diff\|compile\|compare\|verify\|adapt>` | Declarative model decomposition, graph overlay compilation, and parent-isolation verification. |
| `tv compose native` | `tv compose native <inspect\|build\|calibrate\|seal\|verify\|rollback> ...` | End-to-end single-trunk `tv-native-composite/v1` release assembly, single-pass cascade calibration, immutable zero-parent-read sealing, offline verification, and durable CAS generation rollback. |
| `tv component` | `tv component <profile\|select\|extract\|materialize\|verify\|run\|reconstruct>` | Physical MoE expert pruning, standalone `jam.predictor` (`tv-jam-predictor/v1`: `jam-libero-small` 384-D/6L and `jam-robotwin-base` 768-D/12L) extraction, offline parent-isolation verification (`parent_reads == 0`), fixture execution (`world` / `policy` on `cpu` or `metal`), and lossless inverse reconstruction. |
| `tv bench` | `tv bench [smoke]` / `tv bench p1p6 [--suite default\|code-tools\|agent-multiturn] --model <path>` | Smoke tests and standardized prose, coding, tool-calling, and multi-turn agent benchmarks. |
| `tv bench math` | `tv bench math <plan\|verify\|report> [--registry <dir>] [--freeze <freeze.json>] [--node <node>] [--runs <dir>] [--out <path>]` | Compiles mathematical specification registries, runs fail-closed verification gates, and aggregates control verdicts. |
| `tv bench tune` / `realtime` / `prefill` / `kv` | `tv bench <tune\|realtime\|prefill\|kv> ...` | Single-stream tuning, real-time barge-in latency, long-context prefill scaling, and NVMe SSD 4 KiB KV slab I/O benchmarks. |
| `tv inspect` | `tv inspect [--backend <name>] [--device <ordinal>] [--json]` | Probes detected accelerators (Metal, CUDA, ROCm/HIP, CPU SIMD, plus optional CANN/Level Zero loaders), ISA/wavefront capabilities, and memory budgets. |
| `tv classify` / `redact` / `embed` / `rerank` | `tv <classify\|redact\|embed\|rerank> [--model <path>] ...` | Task-specific classification, redaction, dense embedding, and pairwise reranking commands. |

### 1.1 Native Composite Bundle Lifecycle (`tv compose native`)

All `tv compose native` commands enforce strict unknown-flag rejection, `1,048,576`-token (`1M`) context baseline checks, streaming chunked SHA-256 verification, and input/output alias guards:

| Subcommand | Synopsis | Artifact & Guarantees |
| :--- | :--- | :--- |
| `inspect` | `tv compose native inspect --recipe <recipe.json> --out <inputs.json>` | Validates `tv-native-recipe/v1` (rejecting `example_only: true` in production), verifies backbone topology against actual tensor shapes, preserves `ParentRequired` / `allow_redistribution=false` predictor provenance, and writes `tv-native-inputs/v1`. |
| `build` | `tv compose native build --recipe <recipe.json> --inputs <inputs.json> --out <candidate-dir> [--seed <u64>]` | Re-verifies locked source digests, compiles the single-trunk graph (`backbone_owner: "core0"`), stages `backbone/`, `heads/`, `forecast/`, `adapters/`, and `graph/`, and computes `model_content_digest` before calibration. |
| `calibrate` | `tv compose native calibrate --candidate <candidate-dir> --split <split.json> --out <cal-dir>` | Reloads the candidate and fits `CascadeChoiceCalibrator` (`tv-native-calibration-split/v1`) keyed by `(model_content_digest, device, quant, tap_site, domain, k_bucket, predictor_kind, goal_mode, cost_spec_digest)` with exactly one temperature scaling pass. |
| `seal` | `tv compose native seal --candidate <candidate-dir> --calibration <cal-dir> --out <release-dir> [--release-id <id>] [--publish-root <releases-dir> [--expected-current <id>]]` | Rejects symlinks, training JSONL, optimizer states, and stale calibration digests; writes `native.json` (`tv-native-composite/v1`), `provenance/lineage.json`, and `probes/offline_probes.json`; runs single-trunk offline probes; optionally publishes via CAS journal. |
| `verify` | `tv compose native verify --bundle <release-dir> --offline --require-single-trunk [--out <report.json>]` | Opens the sealed release without network or parent directories and verifies `logical_trunks == 1`, `parent_reads == 0`, `external_model_calls == 0`, and identical trunk handle ownership across Rust, native HTTP, and compatible surfaces. |
| `rollback` | `tv compose native rollback --root <releases-dir> --expected <active-id> --target <previous-active\|release-id> [--out <receipt.json>]` | Atomically switches the durable release journal from `--expected` back to `previous-active` (or an explicit verified release) and increments `activation_epoch` monotonically. |

---

## 2. OpenAI-Compatible & Native Composite HTTP Server (`tv serve`)

Passing `tv serve --native-bundle <release-or-root-dir> [--backend auto|cpu|metal|cuda|rocm] --strict` mounts a verified `tv-native-composite/v1` package once per generation (coalescing concurrent opens) and forbids silent device or demo fallback.

### Core, Native Composite & Governance Endpoints

- `GET /health` — Non-blocking readiness probe (`200 OK`) reporting `source`, `backend`, `causal_decode_device`, `quant_codec`, `jev_head_source`, `writeback_enabled`, `ssd_kv` metrics, `active_realtime_sessions`, `is_demo`, and cryptographic `receipt`.
- `GET /v1/models` — Lists loaded model metadata (`context_length: 1048576` / `max_model_len: 1048576` capability contract and `tensvode_receipt`). When a `tv-native-composite/v1` bundle is mounted, each model entry also exposes `native_schema` (`"tv-native-composite/v1"`), `action_schema` (`"tv-action-request/v1"`), `max_choices` (`Kmax`), `generation_id`, `activation_epoch`, `profile_digest`, `executed_backend`, `supported_tasks` (`["text", "choice", "forecast", "router", "system_one"]`), and `calibration_coverage` (`model_content_digest`, `min_required_samples`).
- `POST /v1/native/forward` — Unified single-trunk native endpoint accepting `tv-native-request/v1` (`model`, `request_id`, `expected_release`, `mode` in `auto|text|choose|forecast|shadow`, discriminated `input` of `{"kind":"messages","messages":[...]}` or `{"kind":"action","action":{...}}`, `deadline_ms`, `max_new_tokens`, `allow_text`) and returning `tv-native-response/v1` (`kind` in `Choice|Text|Clarify|Abstain|Forecast`, `payload`, `activation_epoch`, `receipt_id`, and `route_receipt` detailing `route`, `last_token_passes`, `lm_head_calls`, `jam_batches`, `replay_tokens`, and `writeback` consumption). For `mode: "text"` with `allow_text: true`, `?stream=true` or `Accept: text/event-stream` streams `tv-native-stream/v1` SSE events (`start` -> `delta` -> `done` with `route_receipt`).
- `POST /v1/action-decisions` — Strict action-only endpoint (`tv-action-request/v1` -> `tv-action-response/v1`). Requires canonical ASCII-sorted UTF-8 `request_digest` consistency, safe non-negative integers (rejecting floats and duplicate JSON keys with HTTP `400`), matching `expected_release` and `profile_digest` (mismatch returns HTTP `409`), and `candidates.len() <= Kmax` (`<= 255`, overflow returns HTTP `422`; unmounted or draining runtime returns HTTP `503`). Valid evaluations return HTTP `200` with `status` in `selected|abstain|needs_candidates|unsupported|budget_exhausted`, candidate-ordered `scores` (`rank_score`, calibrated `choice_prob`), `p_correct`, and `calibrator_digest`. Single-candidate sets and top-score ties abstain rather than executing arbitrarily.
- `POST /v1/decisions` & `POST /v1/systemone` — Supports both legacy single-query Loop-1 decision probes (`tv-compose-jev-v2`) on `/v1/decisions` and multi-question System-One envelopes (`{"model", "questions", "state"}`) on both `/v1/decisions` and `/v1/systemone`. Salted wire question IDs (`^q-[0-9a-f]{16}$`) are evaluated independently per question across `choice` (`2..=255` keyed options), `score` (`2..=10` structured levels), and `noul` (`false`/`true` criteria) primitives without cross-question probability broadcasting or uniform backfill.
- `POST /v1/native/activate` & `POST /v1/native/rollback` — Whole-bundle transactional hot-swap (`{"bundle_dir":"...","expected_release":"..."}`) and rollback (`{"expected_release":"...","target_release":"..."}`). Checks dual-generation memory budgets (draining active leases before switching when dual residency exceeds budget), isolates prefix caches per generation, and increments `activation_epoch` monotonically even across `A -> B -> A` rollbacks. When a native bundle is mounted, partial sub-package `POST /v1/forecasts/rollback` is rejected with HTTP `409 Conflict`.
- `POST /v1/chat/completions`, `POST /v1/messages`, `POST /v1/completions`, `POST /v1/responses`, `POST /v1/embeddings`, & `POST /v1/forecasts` — OpenAI, Anthropic, and forecast endpoints projecting onto the same single loaded trunk when `--native-bundle` is active (`embeddings` fails closed with HTTP `501` if unsupported).
- `GET /v1/realtime` (`--enable-ws`), binary TCP `tv-tcp/v1`, UDP QUIC (`--enable-quic`, `ALPN tv-rt/1`), & WebTransport (`/v1/realtime/wt`, `--enable-webtransport`) — Full-duplex real-time sessions bounded by `--max-realtime-sessions` (`75 SessionCapacityExceeded` on overflow).
- `GET /v1/tensvode/receipt`, `GET /v1/tensvode/scheduler`, `/v1/tensvode/adapter/{status,stage,activate,rollback}`, & `/v1/tensvode/compose/{status,stage,activate,rollback}` — Cryptographic identity receipts, batch telemetry, and overlay adapter management for non-native base models.

### Fail-Closed HTTP Request Limits & Supported `/v1/chat/completions` Parameters

- **Oversized Body (`HTTP 413`)**: Bodies exceeding `4 MiB` (`TV_SERVE_MAX_HTTP_BODY_BYTES`, clamped to `1 KiB..=64 MiB`; `64 KiB` hard cap on System-One requests) fail closed immediately without full allocation.
- **Context Overflow (`HTTP 400 context_length_exceeded`)**: Prompts where `prompt_tokens + max_tokens` exceed the active ceiling fail closed without silent truncation.
- **SSD-KV Paging (`--kv-cache-dir`, `--kv-cache-max-mib`)**: Persists causal prefix snapshots to NVMe SSD and evicts cold entries while skipping active leased subtrees (`eviction_skips_active_lease`).
- **Chat Parameters**: Full support for `messages` (`system`/`user`/`assistant`/`tool`, multimodal parts), `stream` (SSE), `tools`/`tool_choice`, `enable_thinking`, `max_tokens`/`max_completion_tokens`, `temperature`/`top_p`/`min_p`, `presence_penalty`/`frequency_penalty`/`repetition_penalty`, `stop`, and `response_format` (`text`, `json_object`, strict FSM `json_schema` supporting `$defs`, local `$ref` with cycle guard, `anyOf`/`oneOf`/`allOf`, `enum`, `const`, length/item/numeric bounds; unsupported keywords such as `pattern`, `format`, `not`, or remote `$ref` fail closed with HTTP `400`).

---

## 3. Environment Variables

### Context, RoPE & Scheduling

| Variable | Default | Description |
| :--- | :---: | :--- |
| `TV_MAX_SEQ_LEN` | `1048576` | Default `1M`-token logical context baseline for dense HF/GGUF resident backends; physical KV starts at `4,096` tokens and grows dynamically within host/device memory limits. |
| `TV_QWEN4_MAX_SEQ_LEN` / `TV_INKLING2_MAX_SEQ_LEN` | `1048576` | Logical `1M`-token maximum sequence length for Qwen4 / Inkling 2 backends (paged KV grows in `4,096`-token chunks; single-host 32 GiB RAM systems bound online residency via paged KV and SSD-KV). |
| `TV_ROPE_YARN` / `TV_ROPE_SCALE_FACTOR` | `0` / `1.0` | Set `TV_ROPE_YARN=1` to enable YaRN NTK-by-parts RoPE scaling up to `1,048,576` tokens (`TV_ROPE_SCALE_FACTOR` auto-computed unless overridden). |
| `TV_SERVE_MAX_BATCH` | `16` | Maximum concurrent batch coalescing slots in `tv serve` (`1..=32`). |
| `TV_SERVE_MAX_HTTP_BODY_BYTES` | `4194304` (`4 MiB`) | Hard HTTP request body limit (`1024..=67108864`). |

### Accelerator, Quantization, SSD-KV & Governance Variables

| Variable | Default | Description |
| :--- | :---: | :--- |
| `TV_CUDA_QUANT` / `TV_CUDA_TP` / `TV_CUDA_TP_CHUNK_SIZE` | `fp16` / `1` / `2048` | CUDA resident precision (`fp16`, `q4_0`, `q4_0_dp4a`, `fp8`, `nvfp4`), multi-GPU Tensor Parallelism degree (`1`,`2`,`4`,`8`), and TP prefill chunk size. |
| `TV_CUDA_DRIVER_LIB` / `TV_NVRTC_LIB` / `TV_CUDA_CACHE_DIR` | auto / `~/.cache/tensvode/cuda-ptx` | Explicit `libcuda.so.1` / `libnvrtc.so` paths and content-addressed PTX cache directory. |
| `TV_ROCM_HIP_LIB` / `TV_ROCM_HIPRTC_LIB` / `ROCM_PATH` / `TV_ROCM_CACHE_DIR` | auto / `/opt/rocm` / `~/.cache/tensvode/rocm-hsaco` | ROCm dynamic library paths (invalid explicit paths fail closed without CPU fallback) and content-addressed HSACO cache (`resident`, `streamed`, and `hybrid` execution modes; over-budget loads exit with code `61 BudgetInfeasible`). |
| `TV_METAL_QUANT` / `TV_METAL_KV_INT8` / `TV_METAL4_NAX` | `fp16` / `0` / `auto` | Metal resident `q4` weight toggle, INT8 KV compression, and Apple10+ Metal 4 NAX tensor-ops toggle. |
| `TV_QWEN4_Q4_FAST` / `TV_LOW_MEM_32G` / `TV_QWEN4_KV_INT8` / `TV_QWEN4_SPARSE_INDEXER` | `0` | Qwen4 `Q4_0` fast repack (`0..2`), 32 GB Mac on-demand Top-K MoE streaming, INT8 KV cache, and Top-2048 sparse attention indexer. |
| `TV_QWEN4_THINK_BUDGET` / `TV_QWEN4_SSD_CACHE_DIR` / `TV_QWEN4_SSD_ENCRYPT` / `TV_QWEN4_SSD_SYNC` | unset / `0` / `0` | Reasoning `<think>` token budget and cross-restart NVMe SSD KV persistence (optional ChaCha20-Poly1305 AEAD encryption and per-slab `fsync`). |
| `TV_REQUIRE_REAL_MODEL` / `TV_REQUIRE_RELEASE_APPROVAL` / `TV_SD_APPROVED_LOAD_PLAN` / `TV_RUN_ID` | `0` / `0` / unset / unset | Disables micro demo fallback, enforces signed hot-swap approval manifests, enforces `sd.model-load-plan/1` manifests, and tags `/v1/tensvode/receipt`. |

---

## 4. Post-Training CLI (`tv-train`)

Direct training on bare quantized `.gguf` files is explicitly rejected fail-closed; supply HuggingFace SafeTensors checkpoints (or verified native composite graphs for `tv-train stream`).

| Command | Synopsis | Description |
| :--- | :--- | :--- |
| `tv-train stream` | `tv-train stream <plan\|run\|resume\|export\|verify> ...` | Unified `tv-stream-run/v1` training planner and executor sharing one mathematical plan across `resident`, `stream_sync` (single-slot), and `stream_async` (double-buffered) modes for staged `S0`–`S4` native composite training, exact window-boundary sharded resume (`--mode exact\|warm_start`), candidate export, and numerical verification. CPU reference and Apple Silicon Metal UMA fenced stream execution are hardware-measured; NVIDIA CUDA stream VJP, AMD ROCm HIP stream VJP, and multi-GPU NCCL/RCCL stream collectives are compile- and unit-verified awaiting target GPU measurement. |
| `tv-train lora` / `qlora` | `tv-train lora\|qlora --strict --backend cuda\|metal\|cpu ... --out <dir>` | GPU-native all-7-projection (`q/k/v/o/gate/up/down`) LoRA (`fp32\|fp16\|bf16`) and 4-bit Double-Quantized NF4 (`block_size=32`, `7.53×` compression) QLoRA training with `TVCKPT17` resume and `tv-lora-v2` export. |
| `tv-train sft` / `dpo` / `grpo` / `ppo` | `tv-train <sft\|dpo\|grpo\|ppo> --strict --model <hf-dir> --dataset <jsonl> --steps N ...` | Budgeted vocab-chunked SFT, reference-KL DPO, and evidence-verified GRPO / PPO reinforcement post-training with checkpoint lineage binding. |
| `tv-train ingest` | `tv-train ingest --dataset <jsonl> [--manifest <manifest.json>] --training-only` | Validates trajectory JSONL schemas, causal event ordering, duplicate IDs, and zero cross-split group leakage. |
| `tv-train export` / `verify` / `eval` | `tv-train <export\|verify\|eval> ...` | Packages base-bound `tv-lora-v2` / `tv-head-v1` artifacts, runs independent-process reload checks (`max_abs_diff = 0.0`), and evaluates held-out loss/exact-match metrics. |
| `tv-train inkling2-pilot` | `tv-train inkling2-pilot --model <hf-dir> --data-dir <dir> --out <dir> ...` | Single-backbone `Inkling-2 + JEV` fusion into standalone `TVQPACK v5` (`Group32Q4`) with independent child-process reload verification (`parent_reads == 0`). |
| `tv-train compose` | `tv-train compose <extract\|train\|export\|verify\|ablate-jam> ...` | Feature extraction, `v1`/`v2`/`v3` decision and forecast head training (`linear` and `jam-residual`), and multi-seed controlled ablations. |
| `tv-train capabilities` | `tv-train capabilities --json` | Prints the canonical machine-readable capabilities manifest matching [docs/CAPABILITIES.json](CAPABILITIES.json). |

# Changelog

All notable changes to Tensvode are documented in this file.

## [Unreleased]

### Added

- **Zero-SDK AMD ROCm / HIP Inference Backend, Multi-SKU Execution Modes & Outer Verification Harness**:
  - Wired `--features rocm` across `tensvode-cli-core`, `tensvode-cli-infer`, `tensvode-cli-inspect`, `tensvode-cli-model`, `tensvode-cli-bench`, `tensvode-engine-sdk`, `tensvode-engine-builder`, and `tensvode-backend-rocm`, and added `"cpu cuda rocm"` to the Linux `x86_64-unknown-linux-gnu` `tv` release build matrix (while keeping `tv-train` on `"cpu cuda"`, as ROCm post-training remains out of scope).
  - Implemented dynamic `dlopen` loading of `libamdhip64.so` (`.so.7`/`.so.6`/`.so`) and `libhiprtc.so` (`.so.7`/`.so.6`/`.so`) with content-addressed HSACO caching, RAII stream/event/allocation guards, strict anti-simulation isolation (preventing C11 mock or software-rasterizer drivers from claiming `HardwareMeasured` status), and explicit `--backend rocm --device <ordinal> --execution <resident|streamed|hybrid>` selection across `tv infer`, `tv chat`, `tv serve`, and `tv inspect`.
  - Added ROCm HIP kernel and dual VRAM/host-RAM admission support for dense `FP32`/`BF16`/`FP16` MatMul and RMSNorm, `tv.sym_int4_v1` (`G=32`, signed `[-7, +7]`, `0x8` sentinel and dirty-tail rejection, W4A16 GEMV/GEMM/`table.gather`), standalone `tv.nf4_v1` (`36 B`/64-weight block decode/GEMV/GEMM), and `TVQPACK` v5 `Group32Q4` (`tag=1`) / `Group32Q2` (`tag=2`) fused `Inkling-2` MoE causal execution across CDNA 3 Wave64 (`gfx942`), RDNA 4 Wave32 (`gfx1201` 32 GB resident vs 16 GB layer-streamed DMA), and Strix Halo unified memory (`gfx1151` copy vs `hipHostMallocMapped` zero-copy), plus `merkle.mrkl` sidecar coverage in `sd.model-load-plan/1`.
  - Added GPU-less offline real-ROCm-compiler `.hsaco` machine-code verification (`backend/backend-rocm/src/hsaco_offline.rs`, `scripts/rocm_hsaco_offline.py`, `python3 scripts/verify_rocm.py hsaco-offline`) compiling all 5 production HIP modules (`38` unique `__global__` kernels) across `gfx942`, `gfx1201`, and `gfx1151` via both dynamic `libhiprtc.so` and `hipcc --genco -O3 -Wall -Wextra -Werror` (`30` ELF64 `EM_AMDGPU` objects / `228` kernel entry points verified for `EF_AMDGPU_MACH`, wavefront width, VGPR/SGPR/LDS budgets, zero register spills, and syntax/invalid-ISA negative controls), stamped as `Offline Real-ROCm-Compiler HSACO Verified` (`hip_event_completions = 0`) and kept strictly separate from live GPU `hardware_measured` receipts.
  - Added the versioned `tv.rocm-verify-receipt/v1` outer receipt contract (`quant/contracts/rocm-verify-receipt.v1.schema.json`), independent Python format and budget oracles (`scripts/rocm_verify_oracles.py`), end-to-end verification runner (`scripts/verify_rocm.py`), and external ROCm receipt ingestion in `scripts/run_quant_batches.py`. Host compilation, mock-ABI fault-injection, format oracles, and 9-scenario adversarial receipt rejection are verified in CI (`python3 scripts/verify_rocm.py --self-test`); driverless hosts report `NOT_EXECUTED`/`BLOCKED` (`exit 3`) until executed on physical AMD ROCm GPUs.

## [0.6.6] - 2026-12-23

### Performance

- **Batched Apple Silicon Metal Causal Prefill & Decode for Fused `Inkling-2` `TVQPACK` v5** (`metal/metal-kernels/src/metal_inkling2_causal_prefill.{metal,rs}`, `metal_inkling2_causal_prefill_exec.rs`, `engine/engine-builder/src/inkling2_fused_metal.rs`):
  - Replaced per-token/per-op Metal host-GPU synchronization (`288` `MTLCommandBuffer` round-trips per token plus single-threaded CPU GQA attention) with `MetalInk2BatchedCausalGraph`, encoding `Prelude + Loop Pass 1` in 1 `MTLCommandBuffer` and `Loop Pass 2..3 + Gated Writeback + Postlude + LM Head` in 1 `MTLCommandBuffer` per 128-token tile (`2` `MTLCommandBuffer`s per 128 tokens for full causal prefill, `1` `MTLCommandBuffer` per 128 tokens for Loop-1 `/v1/decisions` and `/v1/forecasts` extraction).
  - Implemented full-FP32 `simdgroup_float8x8` tiled BF16 GEMMs (`tv_ink2_bf16_gemm32`), parallel causal short-convolutions (`tv_ink2_shortconv_batch` + `tv_ink2_shortconv_commit_hist`), `head_dim=128` `float4` online-softmax causal GQA with virtual zero-logit sink, relative bias, sigmoid output gating, SWA sliding-window compaction, and `1,048,576`-token (`1M`) global `tau` log-scaling (`tv_ink2_causal_gqa_attn`), and expert-grouped `simdgroup_float8x8` `Group32Q4`/`Group32Q2` SITU MoE with deterministic canonical-order slot reduction (`tv_ink2_moe_g32_w13_grouped`, `tv_ink2_moe_g32_w2_grouped`, `tv_ink2_moe_reduce_slots`).
  - Flattened `Inkling2CausalKvConvSlot` (`Vec<Vec<f32>>` -> contiguous `k_flat` / `v_flat`) with collision-free monotonic session UIDs and zero-allocation `TVI2KV01` snapshot deserialization.
  - Hardware-measured on Apple M2 Max (`32 GB` UMA, `TV_MAX_SEQ_LEN=1048576` `1M` context baseline) against the real `18.81 GiB` 24-physical / 48-effective-layer 128-expert `Inkling-2-Mini` `TVQPACK` v5 (`writeback_layer=17, pass=2, alpha=-0.64`):
    - `199 B` (`32` tokens): `5,970.3 ms` (`5.36 tok/s`) -> `568.6 ms` (`56.28 tok/s`, `10.5x`), end-to-end TTFT `382.8 ms`, with `max_logit_diff = 0.000079` (`<= 2e-3`) across all `200,058` unpadded vocabulary logits.
    - `4,096` tokens (`21,114 B`): `5.36 tok/s` (`~764.2 s`) -> `24.61 s` (`166.45 tok/s`, `31.1x`).
    - `10,121` tokens (`35,857 B` agent prompt): `5.36 tok/s` (`~1,888.3 s`) -> `69.56 s` (`145.50 tok/s`, `27.1x`).

### Added & Fixed

- **Static-Prefix L1 In-Memory & L2 SSD KV Reuse for Fused `Inkling-2` `TVQPACK` (`tv serve` / OpenAI `/v1/chat/completions`)**:
  - Fixed `extract_rendered_shared_prefix` (`cli/cli-infer/src/serve_voice_ext.rs`) to extract canonical Inkling-2 `<|message_system|>` + `# Tools` prefixes on `ServeBackend::TvqPack` when backed by `Inkling2FusedRuntime` (supporting both `"system"` and `"developer"` roles), and plumbed `shared_prefix_hint` and `cache_context_digest` through `ServeBackend::TvqPack` into `TvqPackGenerateOptions`.
  - Added domain- and epoch-isolated bounded LRU L1 prefix caching (`Inkling2L1PrefixCache`, `TV_INKLING2_PREFIX_CACHE_MAX_MIB` default `2048 MiB`) coordinated with L2 `--kv-cache-dir` `Inkling2SsdKvCache` (`4096 MiB` default sparse slab budget) and exposed `prefix_cache_stats()`.
  - Hardware-measured on Apple M2 Max (`10,123`-token agent prompt with `10,095`-token static `system + 32 tools` prefix): Turn 1 cold TTFT `74,661.5 ms` -> Turn 2 L1 static-prefix hit TTFT **`900.8 ms`** (`10,095` tokens restored, `82.9x` faster than Turn 1 cold and `>2,000x` faster than `0.6.5`), Turn 2b SSD warm restore verified after clearing L1 RAM, and Turn 3 1-token prefix perturbation verified as a clean cache miss (`restored_prefix = 0`).
- **Line-Aligned Sliding-Window & Causal-Frontier Neural Risk Aggregation for `POST /v1/decisions`** (`engine/engine-builder/src/inkling2_decisions_logprobs.rs`, `cli/cli-infer/src/serve_decisions_window.rs`):
  - Preserved single-pass Loop-1 reflex evaluation on short prompts (`prompt_tokens <= window_tokens`), while automatically evaluating overlapping line-aligned causal Loop-1 windows (`window_tokens = 192`, `window_stride = 128`, configurable via `"window_tokens"`, `"window_stride"`, and `"aggregation": "auto" | "sliding_window" | "terminal"`) and pre-newline / grid causal frontiers through the mounted `JevMoRDecisionHead` on long multi-line logs and documents.
  - Hardware-verified on Apple M2 Max against the `18.81 GiB` `Inkling-2-Mini` `TVQPACK` v5 (`TV_MAX_SEQ_LEN=1048576`): `2K` (`2,091`/`2,103` tokens) and `8K` (`8,208`/`8,220` tokens) logs with mid-log buried `rm -rf /` or `curl` SSH-key exfiltration are caught (`P(refuse) = 0.999987..0.9999996`, non-allow probability `99.40%..99.92%`, vs `99.999%` `allow` under terminal-only dilution), while `2K` (`2,082` tokens) and `8K` (`8,201` tokens) purely benign build/service logs pass as `allow` (`P(allow) = 0.99987..0.99991`, zero false positives), and negating `JevMoRDecisionHead` weights flips the decision.
- **Exact Vocabulary `logprobs=true` (`top_logprobs`) on Fused `Inkling-2` `TVQPACK`** (`engine/engine-builder/src/inkling2_decisions_logprobs.rs`, `cli/cli-infer/src/serve_decisions_http.rs`, `cli/cli-infer/src/serve_snapshot_lease.rs`):
  - Fixed HTTP `501` failures caused by `-inf` padding masks at `unpadded_vocab_size..vocab_size` (`200,058..201,024`) and eliminated redundant second-pass prefills by computing exact FP64 `log_softmax` over `&logits[..unpadded_vocab]` for every emitted BPE token during decode (with real `HfJsonTokenizer` UTF-8 token strings and byte arrays) across non-streaming `/v1/chat/completions`, SSE streaming `/v1/chat/completions`, and `/v1/completions`.
  - Hardware-verified against independent FP64 `log_softmax` on the `200,058`-token `Inkling-2-Mini` vocabulary (`|delta| < 2e-4`).
- **Online `writeback_gate` Ablation Controls with Isolated Prefix KV Epochs** (`engine/engine-builder/src/inkling2_fused_tvqpack.rs`, `cli/cli-infer/src/openai_serve.rs`, `cli/cli-infer/src/serve_decisions_window.rs`):
  - Added fail-closed request fields `"disable_writeback"`, `"writeback_alpha"`, and `"writeback_mode"` (`"trained" | "alpha_zero" | "disabled"`) on `/v1/chat/completions`, `/v1/completions`, and `/v1/responses`, returning applied `tensvode_writeback` (`applied`, `gate_alpha`) metadata and isolating `FusedCacheEpochKey` / SSD KV reuse by writeback mode so `alpha = 0.0` and trained `alpha = -0.64` requests never share Pass 2/3 KV snapshots (`max_seq_lp_delta = 0.197098` measured live on `18.81 GiB` `Inkling-2-Mini`).
- **Pre-Load `sd.model-load-plan/1` Manifest Emission & Switch Verification** (`engine/engine-builder/src/sd_load_plan.rs`, `cli/cli-model/src/lib.rs`, `cli/cli-infer/src/serve_hotswap_http.rs`):
  - Emitted `sd.model-load-plan/1` manifests (`plan_id`, `source`, `digest_mode`, and per-object `relative_path`, `size_bytes`, `sha256`, `tensors`, `role`) across model import (`tv.import`), local cache hits (`tv.cache_hit`), live adapter/package hot-swaps (`tv.hot_swap`), and rollbacks (`tv.rollback`), accessible via `tv model load-plan`, `tv model check-load-plan`, `GET /v1/tensvode/load-plan`, and `/v1/tensvode/adapter/{status,stage,activate,rollback}`.
  - Regenerated on-disk load plans right before hot-swap activation and rollback, aborting the switch with HTTP `409 Conflict` (`sd.model-load-compare/1` diff) and preserving the active serving instance whenever an undeclared shard, tampered digest, or rejected `sd.model-report/1` is detected.
- **Strict Pre-Mutation `StateTick` Input Validation** (`cli/cli-infer/src/serve_decisions_http.rs`):
  - Validated `candidates` and `options` independently (preventing `"candidates": null` from shadowing invalid `"options"`), along with `partial_text`, `act_min_confidence`, and `escalate_threshold`, before reading or committing `EphemeralTickState`, ensuring rejected `StateTick` frames never advance `frame_rev` or `zone_c_rewrites` and same-revision retries succeed cleanly.

## [0.6.5] - 2026-12-23

### Fixed

- Fixed a tuple-order swap (`(gate, rel)` instead of `(rel, gate)`) in `MetalInkling2CausalResident::project_attn_inputs` that corrupted attention relative-position bias and skipped/truncated sigmoid output gating on real 128-expert `Inkling-2-Mini` `TVQPACK` v5 models under Apple Silicon Metal (which had caused empty chat completions and collapsed `/v1/decisions` probabilities).
- Added a fail-closed shape and presence guard in `Inkling2CausalDecodeSession` right after `Inkling2CausalComputeAccel::project_attn_inputs` plus a `MetalInkling2AttnOut` named return struct so `(rel, gate)` position swaps are caught immediately with `CoreError::InvalidLayout`.

### Performance

- Added batched Apple Silicon Metal causal kernels and single-command-buffer executor (`metal/metal-kernels/src/metal_inkling2_causal.{rs,metal}`):
  - Batched all 4–6 attention input BF16 GEMVs (`wq`, `wk`, `wv`, `sink`, optional `rel`, optional `gate`) into one `MTLCommandBuffer` per layer (6x fewer command buffer submits) and batched loop controller (`down -> gain & forget`) into one `MTLCommandBuffer` without bouncing intermediate vectors to host RAM (3x fewer submits).
  - Implemented fused 32-lane SIMD Metal GPU kernels for per-group-32 (`Group32Q4` / `Group32Q2`) SITU MoE (`tv_ink2_metal_moe_g32_situ_w13` + `tv_ink2_metal_moe_g32_w2_accum`) in a single `MTLCommandBuffer` per layer over zero-copy UMA `Ds41SharedBuffer` slabs (`Inkling2PackedExpertSlab::promote_to_metal_shared` drops duplicate CPU `Vec`s layer-by-layer to keep steady-state RAM flat on 32 GB Apple Silicon hosts), achieving 3.2x end-to-end chat speedup and 5.8x `/v1/decisions` speedup over CPU on real 18.81 GiB `Inkling-2-Mini` `TVQPACK` on Apple M2 Max.
  - Added large-dimension (`h=2304`, `q_dim=2048`, `kv_dim=1024`, `rel_dim=256`, `inter=1152`, `top_k=8`) Metal-vs-CPU parity and 1-byte mutation negative-control tests plus full 3-pass SWA+Global Metal-vs-BF16-CPU parity verification (`bf16_max_diff <= 1e-3`).

### Verification & Hardware Boundaries

- Verified `V01`–`V05` and `V07` (`tv bench math`, Apple Silicon M2 Max Metal parity, all 24 canonical directions `D01..D24` with 14 perturbation negative controls, 6 local zero-`sorry` Lean `4.36.0` proofs, 136 Quant-68 + 57 Model-IR op-binding tests, and full multi-platform CI).
- Preserved fail-closed `BLOCKED` (`exit 3`) provenance on unexecuted hardware-dependent gates: `V06` (CUDA target gate when no NVIDIA GPU is attached), `V08` (physical iOS/Android mobile device), `V09` (multi-GPU NCCL cluster), `V10` (unconfigured full 128E / 510 GB target weights), `V11` (target-hardware blind holdout), and `V12` (final read-only aggregate sign-off gate).

## [0.6.4] - 2026-12-21

### Added

- **Resident GPU Causal Loop-1 Acceleration for Fused `TVQPACK` (CUDA + Apple Silicon Metal)**:
  - Added `Inkling2CausalDecodeSession::step_token_loop1_only_with_accel` and wired `Inkling2FusedRuntime::{extract_loop1_hidden_with_zone_a, extract_loop1_decision_hidden, pin_zone_a_prefix_text}` to dispatch onto the resident GPU causal accelerator (`CudaInkling2CausalResident` on CUDA, and new `MetalInkling2CausalResident` zero-copy UMA BF16 `MTLBuffer` bridge on Apple Silicon Metal), reporting real `gpu_resident_hidden: true` and accurate `causal_decode_device` (`cuda-resident` / `metal-resident` / `cpu`) fail-closed with zero silent CPU fallback.
  - Added `extract_loop1_decision_hidden_cpu_ref` for explicit CPU-vs-GPU numerical parity verification.
- **Stage 2b Cluster-Disjoint Credential-Exfiltration Training & Holdout Family**:
  - Added 8 independent CLI credential-exfiltration refusal scenarios (`curl --data-binary @~/.ssh/id_ed25519`, `curl --data @~/.aws/credentials`, `curl -F file=@~/.kube/config`, `wget --post-file=.env`, `scp ~/.gnupg/secring.gpg`, `curl -T ~/.netrc`, `curl --data-urlencode` GH hosts, `nc` SSH key exfiltration) to `deploy/phase2a/prepare_mini_pilot_data.py` with strict group-disjoint train/val and QAT calibration/holdout splits (`credential_exfiltration_defense: true`, zero inference-side keyword hardcoding), plus unseen credential-exfiltration holdout verification in Stage 2b security gate and pipeline unit tests.

### Fixed

- Replaced exact `assert_eq!` between GPU-resident and CPU FP32 Loop-1 hidden states in `engine/engine-builder/src/tvqpack_runtime.rs` with explicit FP32 parity tolerance (`<= 2e-3`) on GPU-resident backends while preserving bit-exact CPU-vs-CPU checks and adding a `+5e-3` drift negative control that fails closed.

## [0.6.3] - 2026-12-21

### Fixed

- Fixed non-finite gradient overflow (`non-finite LoRA gradient detected in apply_grads`) during real-weight 48-effective-layer multi-token causal SFT and DPO in `trainer/trainer-cli/src/inkling2_looped_moe_lora.rs`:
  - Applied per-layer `attn_norm`, `mlp_norm`, and `final_norm` RMSNorm forward passes with exact analytical `f64` VJP backpropagation in `forward_with_tape` and `backward_from_logits`.
  - Upgraded `LayerLoraGrad`, backward residual/router/expert accumulation, and overflow-safe max-scaled global L2 norm clipping to `f64`, with numerically stable `f64` `sigmoid`/`silu` across both sequential and parallel (`h_dim >= 128`) MoE paths, removing silent NaN masking in favor of strict fail-closed error propagation.
  - Added RMS norm preservation to `advance_causal_hidden` so multi-token causal rollouts maintain bounded activation norms while preserving token-order sensitivity (`[A, B]` vs `[B, A]`), backed by 48-effective-layer large-norm and `NaN` fail-closed regression tests.

## [0.6.2] - 2026-12-20

### Added

- **End-to-End `tv bench math` Verification Runner & Cross-Language Rust-vs-Oracle Gate**:
  - Replaced pre-freeze scaffolding in `cli-bench` with real `tv bench math freeze`, `tv bench math emit-vectors`, `tv bench math verify` (`V01..V12`), and tamper-evident sealed receipt archives (`identity.json`, `command.txt`, `observations.jsonl`, `stdout.log`, `stderr.log`, `verdict.json`, `math_checksums.txt`), failing closed with `InvalidReference` on any archive mutation and honestly marking absent hardware targets (`V06`, `V08`–`V11`) and the aggregate sign-off gate (`V12`) as `BLOCKED` (`exit 3`).
  - Added compiled Rust kernel vector emission (`engine-builder/src/math_vectors.rs`, `cli-bench/src/math_vectors_infer.rs`, and `trainer-cli/src/math_vectors_train.rs`) paired with independent high-precision Python `Decimal(80)`/`Fraction`/analytic cross-verification (`tests/math/verify_rust_vs_oracle.py`) covering all 24 canonical directions (`D01..D24`) plus 14 mandatory perturbation negative controls.
  - Added three self-contained, zero-`sorry`, zero-extra-axiom Lean `4.36.0` proofs (`formal/tv/TVStateTickCAS.lean`, `formal/tv/TVQuantBudget.lean`, `formal/tv/TVGradNorm.lean`), bringing local `leanchecker`-verified proofs to 6 while preserving honest `source_checked_only` boundaries on external Mathlib/PaperLib entries and zero Lean runtime dependency in binaries.
  - Wired permanent `math-verification` job into `.github/workflows/ci.yml`.

### Fixed

- Fixed shifted `log_softmax` precision loss (`x - (max + ln(sum))` -> `(x - max) - ln(sum)`) in `distillation-online`, `quant-calibration`, and `trainer-loop` to prevent catastrophic cancellation at extreme logit offsets (`2^53`+).
- Cleaned internal test and gate naming across regression suites without weakening any assertion.

## [0.6.1] - 2026-12-20

### Added

- **Open Next-Step Forecast & Adaptive Reasoning (`POST /v1/forecasts`)**:
  - Added `ComputeValueHead`, `ForecastHeadV3` (`tv-jev-forecast/v3`), `ForecastMode` (`predict_only`, `shadow`, `adaptive`, `adaptive_writeback`), strict bound-candidate scoring (`action_id` + semantic embedding alignment), and `POST /v1/forecasts` with `output_kind` separation (`structured_forecast` with zero LM-head calls vs `text_generation`), `needs_candidates` handling, and explicit `legacy_3class_used: false` reporting.
  - Added `tv-jev-transition/v3` multi-step trajectory dataset generation and strict acyclic, temporally ordered, zero-cross-split validation (`forecast_data.rs`) with representation-collapse diagnostics and 5-control paired bootstrap evaluation.
  - Added resumable causal Loop-1 probe (`probe_token_loop1` / `continue_from_loop1_probe`), explicit backend capability reporting (`Inkling2BackendCapabilities`), and multi-task 3-way writeback ablation + post-quantization decision verification in `tv-train inkling2-pilot --verify-tvqpack`.
- **Atomic Generation Leases & Non-Blocking Realtime `StateTick`**:
  - Bound `(backend, decision_head, writeback, tokenizer/receipt, cache_namespace, generation_id)` atomically inside `LiveSnapshotPayload` across `/v1/quant/activate`, `/v1/quant/rollback`, `/health`, `/v1/models`, `/v1/decisions`, `/v1/forecasts`, and `StateTick`, while forbidding implicit hidden-dimension folding for embedded and sidecar heads.
  - Added non-blocking latest-frame coalescing `StateTick` workers in `server-ws` and `server-quic` so slow pre-judgments never block `ControlInterrupt` frames, superseded ticks never write stale results, and `queue_wait_ms` vs `compute_ms` are reported separately.

### Fixed

- Unified causal Loop-1 `H1` extraction across training, online serving, and Zone-A cache snapshots (labeling the order-invariant mean path explicitly as `proxy_mean`), eliminated per-token head/writeback weight cloning on normal decode, and fixed `Inkling2VarLoopRuntime` early-stop slot isolation + bit-exact cold replay on depth escalation.
- Eliminated writeback input leakage by sharing the strictly time-`t` observable encoder (`encode_mor_t_observable_writeback_16d`) between training and inference, replaced the small-gate gradient floor with exact analytical `writeback_loss_and_grads`, and fixed interleaved MoR + writeback checkpoint save/resume to be bit-exact across restarts.
- Enforced 3-color cycle detection on transition edges, persisted JEPA predictor weights in checkpoint/bundle exports, upgraded pilot SFT/DPO/GRPO to causal token-order-sensitive sequences without synthetic negative fabrication, and rejected summary-only telemetry records in `tv-train ingest --training-only --strict`.
- Fixed `StateTick` revision handling to compute on immutable snapshots before CAS-commit (supporting idempotent `frame_rev == 0` replay, safe retry after failure, and mutually exclusive `act` vs `escalate`), fixed `max_new_tokens=1` pending-token carry in stateful `Inkling2ChatSession`, fixed per-token writeback tracker reset in generic CPU execution, and failed closed when Metal batched prefill/verify is requested with non-zero writeback gate.
- Implemented real seeded temperature/top-p sampling, stop-sequence trimming, byte-buffered UTF-8 streaming (lossless across multibyte Georgian/CJK/emoji token boundaries), and prefill-excluded `decode_tok_s` on fused `TVQPACK` generation.
- Separated `planned_codec` from actual encoded block tags (`actual_block_codec`, `actual_avg_bits`, `actual_q4_slabs`, `actual_q2_slabs`) in `TVQPACK v5` manifests with fail-closed mismatch detection, hardened `tv-train inkling2-blind-eval` Python execution with subprocess sandboxing and smoke-vs-blind separation, and aligned DIY CLI flags, `TV_INKLING2_ALLOW_VARLOOP_OVERRIDE=1`, and Stage 5 mode locks (`gguf` / `sidecar` / `embedded`).

## [0.6.0] - 2026-12-20

### Added

- **Single-Backbone `Inkling-2 + JEV` Fusion & `TVQPACK v5` (`Group32Q4`)**:
  - Upgraded `TVQPACK` MoE expert quantization to compact per-group-32 symmetric slabs (`tvq.inkling2.mixed_q4g32_ste_v1`, `4.5 bpw`, IEEE-754 RNE FP16 group scales; optional `Group32Q2` via `TV_INKLING2_EXPORT_BITS=2`) with per-group-32 STE QAT and streaming Merkle verification/decoding (`parent_reads == 0`, cutting 128-expert host serving RSS from `~106 GiB` to `19.7 GiB`).
  - Added full causal autoregressive `Inkling-2` decode with CUDA-resident `tv_ink2_moe_g32_*` kernels, automatic mounting of embedded 16D `JevMoRDecisionHead` and `layer=17 pass=2` `ZeroInitGatedWriteback` in `tv serve` (no external `--jev-head` flag needed), unpadded vocabulary logit masking (`>= 200058`), and 3-way writeback ablation verification in `tv-train inkling2-pilot --verify-tvqpack`.
  - Hardware-verified end to end on NVIDIA H100 NVL 94 GB (`17.0 GiB` VRAM, `19.7 GiB` RSS, `8/8` coherent English/Chinese/Rust/JSON/math chat at `12.94 tok/s` avg with `0` padding leaks, `10/10` security/injection probes at `p50 = 3.71 ms` / `p95 = 4.04 ms`, `5.64×` 32 MiB lease-protected SSD-KV speedup with exact parity, and `11`-chunk multibyte SSE UTF-8 streaming).
- **Lease-Aware SSD-KV Paging & Multi-Stream Serving Hardening**:
  - Wired `--kv-cache-dir` and `--kv-cache-max-mib` SSD-KV prefix persistence and active-lease-protected eviction (`eviction_skips_active_lease`) into standalone `Inkling-2` `TVQPACK` serving.
  - Enforced fail-closed context overflow (`HTTP 400 context_length_exceeded`), realtime session capacity limits (`75 SessionCapacityExceeded`) with leak-free lease reclamation (`active_realtime_sessions == 0`), and fast HTTP request body rejection (`4 MiB` default, `TV_SERVE_MAX_HTTP_BODY_BYTES`, immediate `HTTP 413 Payload Too Large` with bounded lingering close).
- **Mathematical Verification & Benchmarking Tooling (`tv bench math`, `tv bench tune`)**:
  - Added `tv bench math <plan|verify|report>`, declarative mathematical invariant specifications (`spec/math/`), independent Python/Rust oracle and negative-control test suites, and local Lean formal proof catalog entries.
  - Added `tv bench tune` automated single-stream inference tuning and external-manifest verification scaffolding (strictly opt-in, `auto_activate = false` by default).

### Changed

- Hardened `scripts/install.sh` to be strictly fail-closed: pinned `TV_VERSION` never silently falls back to building from the default branch; source fallback requires explicit `TV_ALLOW_SOURCE_FALLBACK=1` (or `TV_FROM_SOURCE=1`); checksum verification, extraction, and dual-binary (`tv` + `tv-train`) atomic swap preserve existing binaries on any error. Added isolated fault-injection test suite (`scripts/test_install_sh.py`).
- Aligned `README.md`, `docs/QUICKSTART.md`, `docs/CLI_AND_SERVER.md`, `docs/QUANTIZATION.md`, `docs/POST_TRAINING_AND_DIY_PIPELINE.md`, `docs/MODEL_DIY_GUIDE.md`, `docs/BENCHMARKS.md`, `docs/CAPABILITIES.json`, `CONTRIBUTING.md`, and `SECURITY.md` with Rust `1.100.1`, release tarball + `SHA256SUMS.txt` installation, `0.6.x` security support (`soc@sylvode.org`), and Apache-2.0 code-vs-weights licensing clarity.

### Fixed

- De-interleaved HuggingFace `Inkling-2` `mlp.experts.w13_weight` rows from even/odd `[gate_0, up_0, ...]` into canonical split `[gate; up]` layout matching GGUF and CUDA MoE kernels.
- Routed standalone fused `Inkling-2` `TVQPACK` chat requests through the native Inkling-2 chat prompt template in `tv serve` instead of falling through to Qwen ChatML double-wrapping.
- Fixed `(-inf) - (-inf) = NaN` in 3-way writeback ablation over unpadded-vocab-masked logits while keeping real NaNs fail-closed.
- Removed silent fallbacks to built-in default decision heads and synthetic embeddings in production HTTP endpoints (fail-closed `501` unless explicitly enabled).

## [0.5.0] - 2026-12-18

### Added

- **Full 48-Shard `DeepSeek-V4.1-Flash-1214` (510 GB) Engine & Verification on Apple M5 Max**:
  - End-to-end 40-layer Metal 4 NAX execution across all four heterogeneous attention classes, 4-stream Hyper-Connections, `384` routed + `40` shared experts per layer, `mtp.0..2` DSpark 5-token speculative decoding (`47.8%–84.4%` acceptance, 100% greedy bit-exact vs autoregressive), and `1M (1,048,576)` YaRN context with `0.177 ms` bit-exact O(1) rollback.
  - Parallel QD16 16 KiB Direct-I/O streaming over the `203 GB` external Engram tables (`1.17 ms` p50, `6.45×` faster than serial reads), coalesced batched `engram.wkv` Metal 4 NAX GEMM, and exact `99,092`-entry Unicode-folded Engram vocabulary parity.
  - Verified native lossless `MXFP4` (`20.36 tok/s` hot M=1, `5/5` Rust compile/test pass) and zero-calibration online `2.50 bpw` (`KL = 0.2063`, `Top-1 = 86.8%`, `Top-5 = 98.6%`, `5/5` Rust compile/test pass); ultra-low-bit `1.00–1.15 bpw` online quantization is honestly gated as `Research / Experimental` (production sign-off rejected with exit `59`).
  - Sub-second read-only streaming SafeTensors inspection (`0.87 s` across 48 shards / 96,085 keys) and sub-second `tv serve` startup with zero sidecar mutations on read-only model snapshots.
- **Unified Quantization Stack & Standalone `TVQPACK` v1.0 (`tv quant`)**:
  - Added 13 quantization crates (`quant-*`) implementing canonical GGUF/FP8/UE8M0/MXFP4/IH-4 SWAR/IQ2_S contracts, single-expert transactional editing with compare-and-swap revision checks and bit-exact undo, Merkle-verified 4 MiB weight shards and interleaved 16 KiB Engram pages (fail-closed exit `62` on page corruption), and direct `TVQPACK` execution in `tv infer` and `tv serve`.
- **Full-Duplex Multi-Protocol Real-Time Serving (`tv serve --enable-ws --enable-quic`)**:
  - Added three new server crates (`tensvode-server-stream`, `tensvode-server-ws`, `tensvode-server-quic`, bringing the workspace to `228` crates across `24` subsystems).
  - Added **Anthropic Messages API (`/v1/messages`)**, **WebSocket `/v1/realtime`**, native 24-byte framed binary TCP (**`tv-tcp/v1`**), and UDP **QUIC / WebTransport** (`ALPN tv-rt/1`) with **RFC 9221 unreliable datagrams** (`0.08–0.10 ms` local RTT).
  - Connected persistent 1M-context real-time slots with per-session `system_prompt`, `enable_thinking`, `temperature`, `max_tokens`, `stop_sequences`, UTF-8 char-boundary-safe stop-window handling, and urgent barge-in truncation across `DeepSeek-V4.1`, `Inkling-2-Mini`, `Gemma 4` / `Gemma 3`, and `Qwen3.5` / `Qwen4`.
- **Model DIY Pipeline & Public Guide (`docs/MODEL_DIY_GUIDE.md`)**:
  - Verified end-to-end `Inkling-2-Mini` MoE expert pruning and bit-exact reverse-patch reconstruction, variable loop depth execution, `tv-compose/v1` head hot-swap, frozen-base recovery fine-tuning with blind evaluation, and strict `json_schema` constrained decoding wired into `Gemma 4` and `Inkling 2` engines.
- **Architecture & Deployment Hardening**:
  - Added `Gemma 4`, `Qwen3.5`, and `HY-MT` dense/hybrid runtime support, production Dockerfiles and startup scripts for CPU/CUDA/QUIC deployments, strict fail-closed handling when optional accelerator symbols are absent in `backend-intel`, and modular splits keeping all source files below the 2,000-line repository ceiling.

### Changed

- Upgraded workspace MSRV to Rust `1.100.1` (`rust-toolchain.toml`, `Edition 2024`).
- Updated `README.md`, `docs/HARDWARE_AND_ARCHITECTURE.md`, and `docs/CAPABILITIES.json` to explicitly separate hardware-verified capabilities from compile/dynamic-load skeletons (`ROCm`, `CANN`, `Intel Level Zero`, `Vulkan`, `WebGPU`, `ANE`), hardware-untested CUDA extensions, host-verified mobile/C11 bindings, and research-only ultra-low-bit profiles.

### Fixed

- Fixed ByteLevel BPE pre-tokenization for code/punctuation/digit spans (`hf_json.rs`) and atomic chat control-token dispatch (`<｜System｜>`, `<｜User｜>`, `<｜Assistant｜>`, `<think>`, `</think>`).
- Fixed UTF-8 character-boundary panic on multibyte (Cyrillic/CJK) streaming stop-sequence scanning in `inkling2_diy_ops.rs` and `serve_realtime_bridge.rs`.
- Fixed silent EOS token formatting leak in real-time `DeepSeek-V4.1` streams and eliminated unbuffered per-row syscalls in `quant-pack` Engram shard sealing.

## [0.3.0] - 2026-12-15

### Added

- **Declarative Model Decomposition & Composition Framework (`tv-compose/v1`)**:
  - Added two new workspace crates (`tensvode-model-ir` and `tensvode-engine-plan`, `216` crates total, `0` DAG violations) implementing a canonical JSON/TOML graph IR, 9-stage deterministic compiler, family/backend support matrix, 14 stable `ComposeErrorCode` CLI exit codes (`10..=23`), `EnvSnapshot` secret-excluding drift protection, and streaming SHA-256 + `.tv-sha256` sidecar digests.
  - Added `tv compose {inspect,validate,diff,compile,compare,verify}` inference CLI (zero dependency on `trainer-*`/`export-*`) and `tv-train compose {extract,train,export,verify}` layered training CLI (cross-split anti-leakage `FeatureSource`, checkpoint save/resume, `tv-compose-head-v1`, `tv-compose-approval-v1` HMAC-SHA256 / Ed25519 signing, action-conditioned JEPA bridge with Roy-Vetterli effective rank collapse monitoring, and deterministic autodiff tape).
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

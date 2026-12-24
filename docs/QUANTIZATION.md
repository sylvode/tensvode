# Tensvode Unified Quantization and `TVQPACK` Guide

Tensvode provides a unified quantization, decomposition, transactional editing, and native inference pipeline centered on the `TVQPACK` v1.0 container format. Models can be inspected, decomposed into logical parameters keyed by stable source expert IDs, edited with atomic revision rollback, quantized into mixed-precision candidates, packaged as self-contained `TVQPACK` bundles, and served offline without retaining the original source directory.

## Supported Formats and Precision Contracts

- **Standard GGUF Wire Formats**: `Q4_0` (18 bytes / 32 elements, FP16 scale, split-half nibbles), `Q8_0` (34 bytes / 32 elements, FP16 scale), `Q4_K` (144 bytes / 256 elements), four-quadrant interleaved `Q6_K` (210 bytes / 256 elements), `IQ2_S` (type 22, 82 bytes / 256 elements, 2.5625 bpw), `IQ4_NL`, `IQ4_XS`, `BF16` (GGUF type 30), and GGML `NVFP4` (`G=64`, 36 bytes, `UE4M3 * 0.5`). Unproven legacy 20-byte `Q4_0` or 36-byte `Q8_0` files are never silently guessed; they are rejected with exit code `51` unless migrated with explicit provenance.
- **TV Native Formats**: symmetric integers `tv.sym_int{2,3,4,6,8}_v1` (`[-m, m]` with reserved most-negative sentinel and store-then-read FP16 scales; on `tv.sym_int4_v1` `G=32`, signed codes `[-7, +7]` reject sentinel `0x8`, non-zero tail padding nibbles beyond `K`, and negative/`-0.0`/non-finite FP16 scales across CPU, Metal, CUDA, and ROCm W4A16 GEMV/GEMM/`table.gather`), separated affine zero-point (`tv.affine_zp_v1`) and affine float-bias (`tv.affine_bias_v1`), 1-bit sign (`tv.bin1_v1`), single and double-quantized `NF4` (`tv.nf4_v1` 36-byte blocks of `4 B` LE FP32 `absmax` + `32 B` 16-entry codebook nibbles per 64 weights, plus `tv.nf4_dq_v1` nested `u8 * super_scale + offset` scales), Blackwell micro-scaled `NVFP4` (`tv.nvfp4.g16_e4m3_global_v1`), and single-step IEEE-754 RNE `FP16`/`BF16`/`FP8 E4M3FN`/`FP8 E5M2`/`UE8M0`/`FP4 E2M1`.
- **Ultra-Low-Bit Mixed Precision (`0.5..4.5 bpw`, 0.5 bpw steps)**:
  - `tv.ds_ih4_swar_v1`: zero-LUT pure-ALU 4D implicit lattice SWAR encoding (`2..18 bits` per 4 weights) decoded in registers via an 8-op 4-point Walsh-Hadamard butterfly without shared-memory bank conflicts.
  - `tv.ds_pair_v1`: 2D output-row paired vector quantization (`b=1..9`, 16-bit index width to prevent truncation at `b=9`), supporting direct comparison against `tv.ds_ih4_swar_v1`.
  - Both formats combine with block Walsh-Hadamard rotation (`signs_then_hadamard.v1` default), AWQ paired channel scaling, sparse multi-stage residuals with 512-group `u32` `popcnt` rank indices, low-rank transform-domain error correction, and FP64 reverse `LDLQ` / Cholesky `GPTQ` error feedback.

## `TVQPACK` v1.0 Container and On-Demand SSD Streaming

A `TVQPACK` package directory contains:

- `quant.manifest.json` (`<= 1 MiB`): root manifest binding `graph_ref`, `binding_id`, `required_capabilities`, `excluded_branches`, `index_root_sha256`, shard metadata, Engram page table references, optional `parent_dependency` for delta packages, and optional Ed25519 signature.
- `index/*.qidx`: bounded B-Tree segment index (`<= 256 KiB` per page, depth `<= 4`) keyed by `(ParamKey, variant_id, SegmentRole, stage, part)`.
- `weights/*.tvq` and `tables/*.tvp`: payload shards aligned to `64 B` (regular compute), `4,096 B` (Direct-I/O and 4 KiB Engram pages), or `16,384 B` (Apple Silicon `bytesNoCopy` and 16 KiB Engram pages).
- `integrity/*.mrkl`: 4 MiB shard Merkle trees (`0x00`/`0x01` domain tags) for full-package and streaming slice verification, plus dual small-page Merkle trees (`0x20`/`0x21` domain tags, `tv.engram.pages.v1`) for 264-byte Engram table rows (`15 rows / 4 KiB page` or `62 rows / 16 KiB page`).
- `assets/`: optional bundled model metadata (`config.json`, `tokenizer.json`, `chat_template.jinja`) carried forward across `decompose`, `compose`, `build`, `materialize`, and `import --mode copy` for self-contained offline serving.

Any corrupted leaf, non-zero alignment tail padding, cross-layer page swap, or invalid signature fails closed with exit code `62` (`E_QUANT_MERKLE_VERIFY`) before unverified bytes enter compute kernels.

## `TVQPACK` v5 Per-Group-32 Streaming Format (`Inkling-2 + JEV` Fusion)

For standalone single-backbone `Inkling-2 + JevMoRDecisionHead + ZeroInitGatedWriteback` packages (`schema = "tv-tvqpack-inkling2/v1"`), Tensvode uses **TVQPACK v5** compact packed expert slabs:

- **Default Codec (`tvq.inkling2.mixed_q4g32_ste_v1`, `Group32Q4`)**: Symmetric 4-bit per-group-32 quantization (`32` weights per IEEE-754 RNE FP16 scale, `4.5 bpw`) over all 128 routed experts across 24 physical layers while keeping attention projections, routers, cross-pass loop controllers, embeddings, and the embedded `JEV` decision head + writeback gate at full protected precision. On real `Inkling-2-Mini` expert weights (`RMS = 0.02083`), `Group32Q4` achieves `RMSE = 0.00196` (`SNR = +20.53 dB`, first-token `KL = 0.0015` vs the native GGUF baseline).
- **Optional Ultra-Compact Codec (`tvq.inkling2.mixed_q2g32_ste_v1`, `Group32Q2`)**: Enabled explicitly via `TV_INKLING2_EXPORT_BITS=2` (`2.5 bpw`, per-group-32 symmetric 2-bit with FP16 group scales).
- **Per-Group-32 STE QAT**: Stage 4 expert QAT applies straight-through estimation directly through the matching per-group-32 quantizer before streaming export.
- **Zero-Expansion Compact Serving**: Streaming Merkle verification (`merkle.mrkl` 16 KiB page digests included in `sd.model-load-plan/1`) and v5 slab loading keep MoE experts packed in memory and upload them directly to the CUDA, Apple Silicon Metal, and AMD ROCm (`tv_ink2_moe_g32_*`) kernels without FP32 host expansion, reducing 128-expert `Inkling-2-Mini` serving host RSS from `~106 GiB` to **`19.7 GiB`** (`17.0 GiB` VRAM measured on H100 NVL, `43 s` cold load). Loader admission cross-checks declared `quant.manifest.json` slab summaries against physical `Group32Q4` (`tag=1`, `(code - 7.5) * f16_scale`) and `Group32Q2` (`tag=2`, `(code - 1.5) * f16_scale`) headers and evaluates checked dual VRAM/host-RAM phase budgets (`resident` on 192 GB `gfx942` / 32 GB `gfx1201` / `gfx1151` unified memory vs explicit `streamed` layer DMA on 16 GB `gfx1201`). ROCm format oracles and mock-ABI isolation are verified on host (`scripts/verify_rocm.py --self-test`), while `hardware_measured` status requires sealed physical AMD GPU receipts matching `quant/contracts/rocm-verify-receipt.v1.schema.json`. Backward-compatible loaders continue to read v1–v4 packages.

## DeepSeek-V4.1-Flash-1214 End-to-End Workflow

The `DeepSeek-V4.1-Flash-1214` pipeline streams official multi-shard SafeTensors headers in `u64` without whole-file allocation (handling `F8_E8M0` scales and 101.54 GB Engram shards in bounded memory), separates the four heterogeneous attention classes (`L0/L1` SWA-128 without YaRN, `L2/8/14` ratio-2 compressor with `wgate`, `L20` ratio-1 compressor without `wgate` and candidate block generator, `L24/28/32/36` secondary indexers sharing `L20` keys), preserves conjugate inverse RoPE and 4-stream staggered Sinkhorn hyper-connections, extracts resident Engram dense projections (`q_weight`, `k_weight`, `wkv`) away from paged SSD table rows, binds the asymmetric 3-layer DSpark MTP draft head, and enforces span-isolated prompt tokenization.

```sh
# 1. Inspect, decompose, edit, and verify rollback on an offline snapshot
tv quant inspect --source ds-official --json --offline
tv quant decompose --source ds-official --family deepseek-v41-flash-1214 --out ds-work --offline
tv quant inventory --source ds-work --out ds-inventory.json
tv quant compose --workspace ds-work --revision 0 --out ds-base
tv quant build --source ds-base --preserve-source --engram-page-size 16384 --standalone --out ds-r1
tv quant verify --package ds-r1 --reference ds-official --report r1.json

tv quant extract --workspace ds-work --revision 0 --layer 14 --expert 91 --out ds-work/donors/l14-e91
tv quant edit --workspace ds-work --patch cases/ds41/edit.json --dry-run
tv quant edit --workspace ds-work --patch cases/ds41/edit.json --expect-revision 0 --commit
tv quant edit --workspace ds-work --undo 1 --expect-revision 1 --commit

# 2. Calibrate, plan mixed-precision profiles, build standalone/delta packages
tv quant calibrate --source ds-base --splits cases/ds41/splits.json --out stats-ds --offline
tv quant plan --source ds-base --stats stats-ds --policy cases/ds41/r3.json --out r3-plan.json
tv quant build --source ds-base --plan r3-plan.json --allow-requantize --standalone --out ds-r3
tv quant materialize --package ds-delta --parent ds-r1 --out ds-expanded

# 3. Clean-environment offline import, device compile, and serving
tv quant import --package ds-r3 --mode copy --out tv-store/ds-r3 --offline
tv quant compile --package tv-store/ds-r3 --device metal --fallback deny --out ds-cache
tv infer --model tv-store/ds-r3 --prompt "Write a binary search function in Rust with unit tests." --temperature 0 --max-tokens 256
tv serve --model tv-store/ds-r3 --require-real-model --host 127.0.0.1 --port 18080
```

Production candidates (`R1`, `R3`) require both a paired-cluster-bootstrap 95% confidence upper bound of `delta_nll <= +0.03 nat` and a code execution pass-rate drop of `<= 2.0 pp` relative to the native reference. Ultra-low-bit candidates (`R4` at `1.15 bpw`, `R5` at `1.00 bpw`) are locked to `release_scope = "research"` whenever they exceed those thresholds.

## Recovery Training and Isolated Disk Reload Evaluation

Direct LoRA or SFT training on bare GGUF files remains unsupported and fails closed. Recovery training (`tv-train quant-recover`) operates on locked SafeTensors or signed `TVQPACK` base contracts with zero-folding-drift FP16-scale QAT/STE, `TVCKPT17` sharded checkpoints (verifying every shard before advancing the data cursor), and mandatory isolated child-process disk reload evaluation across four arms (master baseline, unrecovered PTQ, short-budget control, and full recovered package).

## HTTP Control Plane (`/v1/quant/*`) and Rollback Runbook

When running `tv serve`, controlled quantization governance is exposed through six routes:

- `GET /v1/quant/capabilities` — tenant-filtered receipt-backed models, variants, and hardware backends.
- `POST /v1/quant/plans` — budget planning over server-registered `artifact_id` values (arbitrary host paths are rejected with HTTP 422).
- `POST /v1/quant/stages` — ops-authorized staging verified by a `stage`-domain Ed25519 ticket, dual-residency memory headroom check, and warmup probe.
- `POST /v1/quant/activate` — `activate`-domain Ed25519 ticket + `expected_generation` CAS switching new OpenAI and Anthropic requests while pinning in-flight streams to their active snapshot until completion and lease release.
- `POST /v1/quant/rollback` — `rollback`-domain Ed25519 ticket + `expected_generation` CAS reverting to the previous validated generation.
- `GET /v1/quant/jobs/{id}` — tenant-isolated job status (cross-tenant lookups return HTTP 404).

### Legacy Migration and Emergency Rollback

1. Migrate proven legacy artifacts read-only using `tv quant migrate`, recording original SHA-256, provenance digest, `first_diff_idx`, `max_abs_err`, and verified rollback target in `migrate_ledger.json`. Source files are never mutated in place.
2. If an active package encounters an SSD integrity fault (`E_QUANT_MERKLE_VERIFY`, exit `62`) or unrecoverable short read (`E_QUANT_IO_ALIGNMENT`, exit `63`), the runtime trips the circuit breaker for new admissions, returns a structured error to affected requests without silent zero-fill, quarantines the faulted binding, and rolls back to the last validated generation via `POST /v1/quant/rollback` or `tv quant rollback`.

## Exit Codes (`31`, `32`, `50..=64`)

| Exit Code | Error Variant | Machine Code | HTTP | Meaning |
|---:|---|---|---:|---|
| 31 | `ArtifactVerify` (delta parent) | `E_DELTA_PARENT_VERIFY` | 422 | Missing, corrupted, or mismatched delta `parent_dependency` |
| 32 | `ArtifactVerify` (holdout) | `HOLDOUT_EXPOSED` | 403 | Forbidden holdout/test/blind split access or source-cluster leakage |
| 50 | `UnknownFormat` | `E_QUANT_FORMAT_UNKNOWN` | 422 | Unregistered `FormatKey`, unsupported major version, or unknown GGUF type ID |
| 51 | `AmbiguousLegacy` | `E_QUANT_LEGACY_AMBIGUOUS` | 409 | Unproven legacy artifact or ambiguous mixed model directory |
| 52 | `BlockGeometry` | `E_QUANT_BLOCK_GEOMETRY` | 422 | Dimension overflow, non-zero padding tail, or reserved symmetric code |
| 53 | `ScaleUnderflowOrNan` | `E_QUANT_NUMERICAL_SCALE` | 422 | Non-finite value/scale (`UE8M0 0xFF`), negative-zero scale, or non-zero group underflow |
| 54 | `DomainMismatch` | `E_QUANT_DOMAIN_MISMATCH` | 422 | Cross-domain misuse, double-folded scaling, or misaligned Hadamard block |
| 55 | `ProjectionDesync` | `E_QUANT_PROJ_DESYNC` | 422 | Mismatched channel selection or `origin_id` across `gate`/`up`/`down` |
| 56 | `ResidualChainBroken` | `E_QUANT_RESIDUAL_CHAIN` | 422 | Broken sparse residual parent chain, skipped stage, or `popcnt` rank mismatch |
| 57 | `CodebookInvalid` | `E_QUANT_CODEBOOK_INVALID` | 422 | Empty codebook, out-of-range index, `b=9` `u8` truncation, or cross-layer reuse |
| 58 | `ClosureIncomplete` | `E_QUANT_CLOSURE_INCOMPLETE` | 422 | Missing closure dependency, broken cross-layer edge, or leaked host path |
| 59 | `LossyNotAuthorized` | `E_QUANT_LOSSY_DENIED` | 403 | Secondary lossy re-encoding or production promotion without authorization |
| 60 | `KernelUnsupported` | `E_QUANT_KERNEL_UNSUPPORTED` | 501 | No matching hardware kernel under `fallback=deny` or unattributed forced ANE |
| 61 | `BudgetInfeasible` | `E_QUANT_BUDGET_INFEASIBLE` | 507 | Memory domain or per-GPU peak exceeds ceiling |
| 62 | `MerkleVerifyFailed` | `E_QUANT_MERKLE_VERIFY` | 422 | Manifest signature, 4 MiB shard leaf, or small-page Merkle verification failure |
| 63 | `IoAlignmentOrShortRead` | `E_QUANT_IO_ALIGNMENT` | 503 | Alignment violation (`4 KiB`/`16 KiB`) or exhausted short-read retries |
| 64 | `SnapshotLeaseConflict` | `E_QUANT_LEASE_CONFLICT` | 409 | Edit revision / generation CAS conflict or active-lease eviction attempt |

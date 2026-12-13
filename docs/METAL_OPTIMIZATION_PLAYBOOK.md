# Apple Silicon Metal Optimization Playbook

Empirically verified kernel design, memory-bandwidth, and verification rules for Tensvode's
Apple Silicon Metal backends (compatible from Apple8 / M2 Max 32 GB through Metal 4 / M5 Max 128 GB;
pure Metal 2.4/3.0 with zero `bfloat` and zero Apple9-only features).

## 1. Shared Primitive Composition

Avoid duplicating low-level quantization and math primitives per model family.
All resident and batched verification shader libraries compose
[`metal_shared_msl.rs`](../metal/metal-kernels/src/metal_shared_msl.rs):

- `TV_FP4_LUT[16]` and `TV_UE4M3_LUT[256]`: constant-cache GGML NVFP4 tables (1-cycle broadcast
  in Apple Silicon constant memory; measured faster than pure-ALU E2M1 bit-math due to lower ALU
  and register pressure).
- `tv_q8_dot_pair` and `tv_fp4_dot_quad`: aligned vectorized `float4` / `packed_char4` dot helpers.
- `tv_decode_fp4x16` and `tv_unpack_k4_scales`: shared NVFP4 and K-quant (Q4_K / Q5_K) unpackers.

## 2. Hard Apple Silicon MSL Rules

1. **Zero dynamic-indexed local arrays**: Never index `float acc[8]` or `uint slot[8]` with a
   runtime loop variable in MSL. The Apple GPU compiler spills dynamically indexed local arrays
   to thread-local DRAM stack (measured `+35 ms` regression on batched `M=8` verification). Use
   explicit scalar registers (`a0..a7`) or compile-time constant indices.
2. **Whole-function register allocation**: Metal allocates registers per kernel entry point, not
   per branch. Split register live ranges inside fused kernels (for example, accumulate `gate` and
   reuse the same weight `float4` registers for `up`) and specialize common paths (`cnt == 1`,
   `cnt == 2`, `batch_m == 4`, `batch_m == 8`).
3. **2-Stage parallel expert-deduplicated MoE down-projection**: Never loop serially over `U`
   unique experts inside a single down-projection threadgroup. Stage 1 dispatches `(ceil(out_dim/8), max_u)`
   with 2 rows/SIMD-group (8 rows/TG) writing weighted partials into an L2-resident `[M * top_k, out_dim]`
   buffer (~589 KB); Stage 2 reduces `top_k` partials + short-conv + residual in `< 5 us`.
4. **Row-per-SIMD-group bandwidth tuning**:
   - Wide vocab GEMV (`lm_head` Q8_0): 4 rows/SG (`16 rows/TG`) hits **557 GB/s** (91% of M5 Max
     `614 GB/s` peak).
   - Batched `Q8_0` GEMM (`M=4..8`): 1 row/SG (`4 rows/TG`) with branchless `M=4` and `M=8` paths
     sustains **552–563 GB/s** on `QKV`, `Wo`, and `LM` at `M=4`.
5. **Single-`MTLCommandBuffer` concurrent encoding**:
   - Encode every forward pass into ONE `MTLDispatchTypeConcurrent` encoder with minimal
     `memoryBarrierWithScope: 1` barriers.
   - Fuse target short-conv ring commit and speculative drafter context injection into the same
     concurrent command buffer so disjoint GPU buffers execute in parallel with zero extra CPU sync.
6. **Lossless SWA & short-conv ring rollback**:
   - Allocate sliding-window KV caches with `capacity = sliding_window + MAX_VERIFY_BATCH`, initialize
     `pos_cache = u32::MAX`, and filter with `k_pos <= pos_m && (pos_m - k_pos) < window_limit`.
   - Allocate short-conv history rings with `hist_stride = (n_conv - 1) + MAX_VERIFY_BATCH` so
     speculative verification writes `[hlen..hlen + M]` without touching committed `[0..hlen]`.

## 3. Diagnostic & Anti-Vacuous-Pass Discipline

1. **Cold-DRAM per-stage measurement first**: Before tuning a kernel, measure cold-DRAM GPU hardware
   timestamps (`GPUStartTime`/`GPUEndTime`) across distinct physical layers (never loop a single
   L2-cached layer). Pivot architectural strategy when a stage runs below 60% of hardware bandwidth
   instead of micro-tweaking within a bottlenecked layout.
2. **Non-vacuous greedy parity gate**: Every speculative or fused optimization must pass
   [`scripts/bench_roofline_parity.py`](../scripts/bench_roofline_parity.py): non-empty outputs of
   expected token length and exact greedy parity against pure autoregressive decoding (`--temperature 0`).

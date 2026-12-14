# Apple Silicon Metal Optimization Playbook

Empirically verified kernel design, memory-bandwidth, and verification rules for Tensvode's
Apple Silicon Metal backends (compatible from Apple8 / M2 Max 32 GB through Metal 4 NAX / M5 Max
128 GB; pure Metal 2.4/3.0 baseline with runtime Metal 4.0 `mpp::tensor_ops::matmul2d` upgrade
on Apple10+ GPUs).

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
7. **Metal 4 Neural Accelerators (NAX) runtime path (`compile_with_optional_metal4_nax`)**:
   - Check `supportsFamily(1010)` (`Apple10`) && `supportsFamily(5002)` (`Metal4`), compile with
     `MTLLanguageVersion4_0` (`0x40000`), and include `<metal_tensor>` plus
     `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` behind `#ifdef TV_USE_METAL4_NAX`.
   - Always specify `matmul2d_descriptor::mode::multiply_accumulate` (default `mode::multiply`
     overwrites the accumulator on every `K` tile).
   - Use `_Pragma("clang loop unroll(full)")` (never `#pragma`) inside preprocessor `#define`
     macros; iterate `cT.get_multidimensional_index(i)` (`[col_n, row_m]`) directly in registers
     to eliminate epilogue threadgroup SRAM (`8 KB` total TG SRAM, `39.5 TFLOPS` on M5 Max).
8. **Apple Metal TBAA strict-aliasing & Apple8 register pressure**:
   - Never alias `threadgroup half` and `threadgroup float` storage around `simdgroup_load/store`;
     keep a dedicated small `threadgroup float tg_ep[...]` epilogue staging tile.
   - In `64x64` 4-SG `simdgroup_half8x8` tiles, stream `bj` column-by-column inside the `nj` loop
     to keep register pressure low on Apple8 (M2 Max `maxTPTG = 832`).
   - Store high-bandwidth MoE prefill scratch (`moe_hidden`, `moe_down_parts`) as `half` to cut
     intermediate DRAM traffic in half (`10.75 GB/tile` saved on `B = 2048`).
   - For single-token decode GEMV (`M = 1`), prefer pure bit-ALU NVFP4 decode (`ink2_decode_ue4m3`
     + `ink2_decode_fp4x8`) over divergent constant-table LUT gathers to avoid constant-cache
     serialization across lanes.

## 3. Diagnostic & Anti-Vacuous-Pass Discipline

1. **Cold-DRAM per-stage measurement first**: Before tuning a kernel, measure cold-DRAM GPU hardware
   timestamps (`GPUStartTime`/`GPUEndTime`) across distinct physical layers (never loop a single
   L2-cached layer). Pivot architectural strategy when a stage runs below 60% of hardware bandwidth
   instead of micro-tweaking within a bottlenecked layout.
2. **Non-vacuous greedy parity gate**: Every speculative or fused optimization must pass
   [`scripts/bench_roofline_parity.py`](../scripts/bench_roofline_parity.py): non-empty outputs of
   expected token length and exact greedy parity against pure autoregressive decoding (`--temperature 0`).

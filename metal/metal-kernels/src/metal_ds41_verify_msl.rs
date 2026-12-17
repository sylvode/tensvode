//! Phase 2C Apple Silicon Metal 4 NAX + Batched `M = 1..8` Speculative Verification &
//! Multi-Token Expert-Deduplicated MSL kernels for DeepSeek-V4.1-Flash-1214.
//!
//! Compiled via `compile_with_optional_metal4_nax` so Apple M5 Max (`Apple10` / Metal 4)
//! automatically activates `mpp::tensor_ops::matmul2d(8, 32, 32)` Tensor Core paths while
//! Apple M1..M4 GPUs fall back cleanly to multi-token register-reused SIMD kernels.

/// Supplemental batched `M = 1..8` MSL kernels appended after `MSL_DS41_REAL_GEMV_SOURCE`
/// helper definitions (compiled in a dedicated Metal 4 NAX `MTLLibrary`).
#[allow(dead_code)]
pub const MSL_DS41_VERIFY_KERNELS: &str = concat!(
    include_str!("metal_ds41_verify_msl/gemm_nax.metal"),
    include_str!("metal_ds41_verify_msl/ih4_wo_a.metal"),
    include_str!("metal_ds41_verify_msl/pipe_attn_moe.metal"),
);

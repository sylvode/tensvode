//! Apple Silicon Metal GPU dispatch adapter for [`crate::ds41_real_forward`].

use tensvode_core_error::CoreResult;

pub(crate) fn try_metal_fp8_block32_gemv(
    weights: &[u8],
    scales: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> CoreResult<Vec<f32>> {
    tensvode_metal_core::gpu_ds41_fp8_32x32_gemv(weights, scales, x, rows, cols)
}

pub(crate) fn try_metal_mxfp4_gemv(
    i8_packed: &[u8],
    scales: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> CoreResult<Vec<f32>> {
    tensvode_metal_core::gpu_ds41_mxfp4_gemv(i8_packed, scales, x, rows, cols)
}

pub(crate) fn try_metal_bf16_gemv(
    w_bf16: &[u16],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> CoreResult<Vec<f32>> {
    tensvode_metal_core::gpu_ds41_bf16_gemv(w_bf16, x, rows, cols)
}

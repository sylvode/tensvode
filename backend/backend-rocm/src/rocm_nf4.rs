//! Standalone AMD ROCm / HIP operators for `tv.nf4_v1` (`36 B` per `64` elements: `4 B` LE FP32
//! non-negative finite `absmax` + `32 B` packed low/high nibbles over the locked 16-entry
//! `NF4_CODEBOOK`) and double-quantized `tv.nf4_dq_v1` (`effective_scale[i] = u8 * super_scale + offset`).

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::sync::Arc;
use tensvode_backend_device::ExecutionChannel;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

use crate::RocmBackendHandle;
use crate::hip_memory::{HipDeviceBuffer, validate_positive_dim_u32};
use crate::hip_module::HipKernelLaunchConfig;
use crate::hip_queue::{HipStream, combine_primary_and_cleanup};
use crate::rocm_kernels::ROCM_DEVICE_PRELUDE_CPP;

/// Locked 16-entry NormalFloat4 (`NF4`) quantile lookup table matching `quant-codec`.
pub const NF4_CODEBOOK: [f32; 16] = [
    -1.0,
    -0.696_192_8,
    -0.525_073_05,
    -0.394_917_5,
    -0.284_441_38,
    -0.184_773_43,
    -0.091_050_04,
    0.0,
    0.079_580_3,
    0.160_930_2,
    0.246_112_3,
    0.337_915_24,
    0.440_709_83,
    0.562_617,
    0.722_956_84,
    1.0,
];

pub const NF4_BLOCK_ELEMENTS: usize = 64;
pub const NF4_BLOCK_BYTES: usize = 36;

pub const ROCM_NF4_MODULE_LABEL: &str = "tv_rocm_nf4_v1";

pub const ROCM_NF4_KERNEL_NAMES: &[&str] = &[
    "tv_rocm_nf4_decode_f32",
    "tv_rocm_nf4_gemv_f32",
    "tv_rocm_nf4_gemm_f32",
    "tv_rocm_nf4_dq_lookup_f32",
    "tv_rocm_nf4_dq_gemv_f32",
    "tv_rocm_nf4_dq_gemm_f32",
];

const ROCM_NF4_BODY_CPP: &str = r#"
__device__ inline float tv_nf4_lut(unsigned int nib) {
    const float lut[16] = {
        -1.0f, -0.6961928f, -0.52507305f, -0.3949175f,
        -0.28444138f, -0.18477343f, -0.09105004f, 0.0f,
        0.0795803f, 0.1609302f, 0.2461123f, 0.33791524f,
        0.44070983f, 0.562617f, 0.72295684f, 1.0f
    };
    return lut[nib & 0x0fu];
}

__device__ inline float tv_read_le_f32(const unsigned char* p) {
    unsigned int u = (unsigned int)p[0]
        | ((unsigned int)p[1] << 8)
        | ((unsigned int)p[2] << 16)
        | ((unsigned int)p[3] << 24);
    return tv_bits_to_f32(u);
}

extern "C" __global__ void tv_rocm_nf4_decode_f32(
    const unsigned char* __restrict__ raw_blocks,
    float* __restrict__ out,
    unsigned int num_elements
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) { return; }
    unsigned int blk_idx = idx >> 6;
    unsigned int elem_in_blk = idx & 63u;
    const unsigned char* blk = raw_blocks + (unsigned long long)blk_idx * 36ull;
    float absmax = tv_read_le_f32(blk);
    unsigned char byte = blk[4u + (elem_in_blk >> 1)];
    unsigned int nib = ((elem_in_blk & 1u) == 0u) ? (byte & 0x0fu) : ((byte >> 4) & 0x0fu);
    out[idx] = tv_nf4_lut(nib) * absmax;
}

extern "C" __global__ void tv_rocm_nf4_gemv_f32(
    const unsigned char* __restrict__ w_blocks,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    unsigned int out_rows,
    unsigned int in_cols,
    unsigned int blocks_per_row,
    unsigned int has_bias
) {
    unsigned int row = blockIdx.x;
    if (row >= out_rows || (unsigned long long)blocks_per_row * 64ull > (unsigned long long)in_cols) { return; }
    unsigned int tid = threadIdx.x;
    __shared__ double s_acc[256];
    double acc = 0.0;
    for (unsigned int b = tid; b < blocks_per_row; b += blockDim.x) {
        const unsigned char* blk =
            w_blocks + ((unsigned long long)row * blocks_per_row + b) * 36ull;
        double absmax = (double)tv_read_le_f32(blk);
        unsigned int base_col = b * 64u;
        double b_sum = 0.0;
        for (unsigned int j = 0u; j < 32u; ++j) {
            unsigned char byte = blk[4u + j];
            float w0 = tv_nf4_lut(byte & 0x0fu);
            float w1 = tv_nf4_lut((byte >> 4) & 0x0fu);
            b_sum += (double)w0 * (double)x[base_col + 2u * j]
                   + (double)w1 * (double)x[base_col + 2u * j + 1u];
        }
        acc += b_sum * absmax;
    }
    s_acc[tid] = acc;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            s_acc[tid] += s_acc[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        double tot = s_acc[0];
        if (has_bias != 0u && bias != 0) {
            tot += (double)bias[row];
        }
        y[row] = (float)tot;
    }
}

extern "C" __global__ void tv_rocm_nf4_gemm_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w_blocks,
    const float* __restrict__ bias,
    float* __restrict__ y,
    unsigned int batch_m,
    unsigned int out_rows,
    unsigned int in_cols,
    unsigned int blocks_per_row,
    unsigned int has_bias
) {
    unsigned int col = blockIdx.x;
    unsigned int row_m = blockIdx.y;
    if (col >= out_rows || row_m >= batch_m) { return; }
    unsigned int tid = threadIdx.x;
    __shared__ double s_acc[256];
    const float* x_row = x + (unsigned long long)row_m * in_cols;
    double acc = 0.0;
    for (unsigned int b = tid; b < blocks_per_row; b += blockDim.x) {
        const unsigned char* blk =
            w_blocks + ((unsigned long long)col * blocks_per_row + b) * 36ull;
        double absmax = (double)tv_read_le_f32(blk);
        unsigned int base_col = b * 64u;
        double b_sum = 0.0;
        for (unsigned int j = 0u; j < 32u; ++j) {
            unsigned char byte = blk[4u + j];
            float w0 = tv_nf4_lut(byte & 0x0fu);
            float w1 = tv_nf4_lut((byte >> 4) & 0x0fu);
            b_sum += (double)w0 * (double)x_row[base_col + 2u * j]
                   + (double)w1 * (double)x_row[base_col + 2u * j + 1u];
        }
        acc += b_sum * absmax;
    }
    s_acc[tid] = acc;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            s_acc[tid] += s_acc[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        double tot = s_acc[0];
        if (has_bias != 0u && bias != 0) {
            tot += (double)bias[col];
        }
        y[(unsigned long long)row_m * out_rows + col] = (float)tot;
    }
}

extern "C" __global__ void tv_rocm_nf4_dq_lookup_f32(
    const unsigned char* __restrict__ packed_nibbles,
    const float* __restrict__ eff_scales,
    float* __restrict__ out,
    unsigned int num_elements,
    unsigned int block_size
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) { return; }
    unsigned char byte = packed_nibbles[idx >> 1];
    unsigned int nib = ((idx & 1u) == 0u) ? (byte & 0x0fu) : ((byte >> 4) & 0x0fu);
    float scale = eff_scales[idx / block_size];
    out[idx] = tv_nf4_lut(nib) * scale;
}

extern "C" __global__ void tv_rocm_nf4_dq_gemv_f32(
    const unsigned char* __restrict__ packed_nibbles,
    const float* __restrict__ eff_scales,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    unsigned int out_rows,
    unsigned int in_cols,
    unsigned int block_size,
    unsigned int has_bias
) {
    unsigned int row = blockIdx.x;
    if (row >= out_rows || block_size == 0u) { return; }
    unsigned int tid = threadIdx.x;
    __shared__ double s_acc[256];
    double acc = 0.0;
    unsigned long long row_base = (unsigned long long)row * in_cols;
    for (unsigned int c = tid; c < in_cols; c += blockDim.x) {
        unsigned long long idx = row_base + c;
        unsigned char byte = packed_nibbles[idx >> 1];
        unsigned int nib = ((idx & 1ull) == 0ull) ? (byte & 0x0fu) : ((byte >> 4) & 0x0fu);
        float scale = eff_scales[idx / block_size];
        acc += (double)(tv_nf4_lut(nib) * scale) * (double)x[c];
    }
    s_acc[tid] = acc;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            s_acc[tid] += s_acc[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        double tot = s_acc[0];
        if (has_bias != 0u && bias != 0) {
            tot += (double)bias[row];
        }
        y[row] = (float)tot;
    }
}

extern "C" __global__ void tv_rocm_nf4_dq_gemm_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ packed_nibbles,
    const float* __restrict__ eff_scales,
    const float* __restrict__ bias,
    float* __restrict__ y,
    unsigned int batch_m,
    unsigned int out_rows,
    unsigned int in_cols,
    unsigned int block_size,
    unsigned int has_bias
) {
    unsigned int col = blockIdx.x;
    unsigned int row_m = blockIdx.y;
    if (col >= out_rows || row_m >= batch_m) { return; }
    unsigned int tid = threadIdx.x;
    __shared__ double s_acc[256];
    const float* x_row = x + (unsigned long long)row_m * in_cols;
    unsigned long long w_base = (unsigned long long)col * in_cols;
    double acc = 0.0;
    for (unsigned int c = tid; c < in_cols; c += blockDim.x) {
        unsigned long long idx = w_base + c;
        unsigned char byte = packed_nibbles[idx >> 1];
        unsigned int nib = ((idx & 1ull) == 0ull) ? (byte & 0x0fu) : ((byte >> 4) & 0x0fu);
        float scale = eff_scales[idx / block_size];
        acc += (double)(tv_nf4_lut(nib) * scale) * (double)x_row[c];
    }
    s_acc[tid] = acc;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            s_acc[tid] += s_acc[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        double tot = s_acc[0];
        if (has_bias != 0u && bias != 0) {
            tot += (double)bias[col];
        }
        y[(unsigned long long)row_m * out_rows + col] = (float)tot;
    }
}
"#;

#[must_use]
pub fn build_rocm_nf4_kernels_source() -> String {
    let mut s = String::with_capacity(ROCM_DEVICE_PRELUDE_CPP.len() + ROCM_NF4_BODY_CPP.len() + 8);
    s.push_str(ROCM_DEVICE_PRELUDE_CPP);
    s.push('\n');
    s.push_str(ROCM_NF4_BODY_CPP);
    s
}

/// Deterministic minimum-index NF4 nibble quantizer matching `quant-codec`.
#[must_use]
pub fn nearest_nf4_nibble_rocm(normalized: f32) -> u8 {
    let mut best_idx = 0_u8;
    let mut best_err = f32::INFINITY;
    for (idx, &code) in NF4_CODEBOOK.iter().enumerate() {
        let err = (normalized - code).abs();
        if err < best_err {
            best_err = err;
            best_idx = idx as u8;
        }
    }
    best_idx
}

/// Encodes finite `values` (length divisible by 64) into `tv.nf4_v1` `36 B` blocks.
pub fn encode_nf4_blocks_rocm(values: &[f32]) -> CoreResult<Vec<u8>> {
    if values.is_empty() || !values.len().is_multiple_of(NF4_BLOCK_ELEMENTS) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "encode_nf4_blocks_rocm",
            "NF4 encoding requires positive length divisible by 64",
        ));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "encode_nf4_blocks_rocm",
            "non-finite f32 weight rejected",
        ));
    }
    let mut out = Vec::with_capacity((values.len() / NF4_BLOCK_ELEMENTS) * NF4_BLOCK_BYTES);
    for blk in values.chunks_exact(NF4_BLOCK_ELEMENTS) {
        let absmax = blk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        out.extend_from_slice(&absmax.to_le_bytes());
        for pair in blk.chunks_exact(2) {
            let n0 = if absmax == 0.0 {
                7_u8
            } else {
                nearest_nf4_nibble_rocm((pair[0] / absmax).clamp(-1.0, 1.0))
            };
            let n1 = if absmax == 0.0 {
                7_u8
            } else {
                nearest_nf4_nibble_rocm((pair[1] / absmax).clamp(-1.0, 1.0))
            };
            out.push((n0 & 0x0f) | ((n1 & 0x0f) << 4));
        }
    }
    Ok(out)
}

fn validate_nf4_blocks(
    raw_blocks: &[u8],
    num_elements: usize,
    ctx: &'static str,
) -> CoreResult<usize> {
    if num_elements == 0 || !num_elements.is_multiple_of(NF4_BLOCK_ELEMENTS) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            ctx,
            format!("num_elements {num_elements} must be a positive multiple of 64"),
        ));
    }
    let num_blocks = num_elements / NF4_BLOCK_ELEMENTS;
    let expected_bytes = num_blocks.checked_mul(NF4_BLOCK_BYTES).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            ctx,
            "NF4 byte length overflow",
        )
    })?;
    if raw_blocks.len() != expected_bytes {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            ctx,
            format!(
                "raw byte length {} != expected {expected_bytes}",
                raw_blocks.len()
            ),
        ));
    }
    for (b, blk) in raw_blocks.chunks_exact(NF4_BLOCK_BYTES).enumerate() {
        let absmax = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        if !absmax.is_finite() || absmax.is_sign_negative() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                ctx,
                format!("invalid NF4 absmax scale {absmax} at block {b}"),
            ));
        }
    }
    Ok(num_blocks)
}

/// Decodes `tv.nf4_v1` `36 B` blocks on AMD ROCm GPU (`tv_rocm_nf4_decode_f32`).
#[cfg(unix)]
pub fn decode_nf4_blocks_rocm(
    backend: &RocmBackendHandle,
    raw_blocks: &[u8],
    num_elements: usize,
) -> CoreResult<Vec<f32>> {
    let _ = validate_nf4_blocks(raw_blocks, num_elements, "decode_nf4_blocks_rocm")?;
    let elem_u32 = validate_positive_dim_u32(num_elements, "NF4 num_elements exceeds u32")?;

    backend.ensure_dispatch_permitted(ExecutionChannel::PublicDispatch)?;
    let drv = backend.live_driver()?;
    let ordinal = backend.device_ordinal();
    let src = build_rocm_nf4_kernels_source();
    let module = backend.get_or_load_module(ROCM_NF4_MODULE_LABEL, &src, ROCM_NF4_KERNEL_NAMES)?;

    let stream = HipStream::new(Arc::clone(drv), ordinal)?;
    let d_raw = HipDeviceBuffer::from_host_bytes(Arc::clone(drv), ordinal, raw_blocks)?;
    let d_out = HipDeviceBuffer::alloc(Arc::clone(drv), ordinal, num_elements * 4)?;

    let op_res = (|| -> CoreResult<Vec<f32>> {
        let (mut pr, mut po, mut ne) = (d_raw.device_ptr_u64(), d_out.device_ptr_u64(), elem_u32);
        let mut params: [*mut c_void; 3] = [
            (&raw mut pr).cast(),
            (&raw mut po).cast(),
            (&raw mut ne).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_1d(elem_u32.div_ceil(256), 256, 0)?;
        // SAFETY: `params` matches `tv_rocm_nf4_decode_f32`.
        let launch =
            unsafe { module.launch_timed("tv_rocm_nf4_decode_f32", cfg, &stream, &mut params)? };
        let _ = backend.record_timed_launch("nf4.decode_blocks_f32", &launch);
        d_out.read_f32_vec(num_elements)
    })();

    let mut cleanup = Vec::new();
    if let Err(e) = d_out.close() {
        cleanup.push(e);
    }
    if let Err(e) = d_raw.close() {
        cleanup.push(e);
    }
    if let Err(e) = stream.close() {
        cleanup.push(e);
    }
    combine_primary_and_cleanup(op_res, cleanup)
}

/// Direct `tv.nf4_v1` matrix-vector product (`W_nf4[N, K] * x[K] + bias -> y[N]`, `K % 64 == 0`).
#[cfg(unix)]
pub fn gemv_nf4_f32_rocm(
    backend: &RocmBackendHandle,
    w_nf4_blocks: &[u8],
    x_f32: &[f32],
    bias: Option<&[f32]>,
    out_rows: usize,
    in_cols: usize,
) -> CoreResult<Vec<f32>> {
    if out_rows == 0 || in_cols == 0 || !in_cols.is_multiple_of(NF4_BLOCK_ELEMENTS) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gemv_nf4_f32_rocm",
            "NF4 GEMV requires non-zero out_rows and in_cols divisible by 64",
        ));
    }
    let total_elems = out_rows.checked_mul(in_cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gemv_nf4_f32_rocm",
            "out_rows * in_cols overflow",
        )
    })?;
    let _ = validate_nf4_blocks(w_nf4_blocks, total_elems, "gemv_nf4_f32_rocm")?;
    if x_f32.len() != in_cols || x_f32.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "gemv_nf4_f32_rocm",
            "invalid or non-finite x_f32 activation vector",
        ));
    }
    if let Some(b) = bias
        && (b.len() != out_rows || b.iter().any(|v| !v.is_finite()))
    {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "gemv_nf4_f32_rocm",
            "invalid or non-finite bias vector",
        ));
    }

    let n_u32 = validate_positive_dim_u32(out_rows, "NF4 out_rows exceeds u32")?;
    let k_u32 = validate_positive_dim_u32(in_cols, "NF4 in_cols exceeds u32")?;
    let bpr_u32 = validate_positive_dim_u32(in_cols / NF4_BLOCK_ELEMENTS, "NF4 bpr exceeds u32")?;

    backend.ensure_dispatch_permitted(ExecutionChannel::PublicDispatch)?;
    let drv = backend.live_driver()?;
    let ordinal = backend.device_ordinal();
    let src = build_rocm_nf4_kernels_source();
    let module = backend.get_or_load_module(ROCM_NF4_MODULE_LABEL, &src, ROCM_NF4_KERNEL_NAMES)?;

    let stream = HipStream::new(Arc::clone(drv), ordinal)?;
    let d_w = HipDeviceBuffer::from_host_bytes(Arc::clone(drv), ordinal, w_nf4_blocks)?;
    let d_x = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, x_f32)?;
    let d_bias = match bias {
        Some(b) => Some(HipDeviceBuffer::from_f32_slice(
            Arc::clone(drv),
            ordinal,
            b,
        )?),
        None => None,
    };
    let d_y = HipDeviceBuffer::alloc(Arc::clone(drv), ordinal, out_rows * 4)?;

    let op_res = (|| -> CoreResult<Vec<f32>> {
        let mut pw = d_w.device_ptr_u64();
        let mut px = d_x.device_ptr_u64();
        let mut pb = d_bias
            .as_ref()
            .map_or(0_u64, HipDeviceBuffer::device_ptr_u64);
        let mut py = d_y.device_ptr_u64();
        let (mut nr, mut kc, mut bpr) = (n_u32, k_u32, bpr_u32);
        let mut has_b = u32::from(d_bias.is_some());
        let mut params: [*mut c_void; 8] = [
            (&raw mut pw).cast(),
            (&raw mut px).cast(),
            (&raw mut pb).cast(),
            (&raw mut py).cast(),
            (&raw mut nr).cast(),
            (&raw mut kc).cast(),
            (&raw mut bpr).cast(),
            (&raw mut has_b).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_1d(n_u32, 256, 0)?;
        // SAFETY: `params` matches `tv_rocm_nf4_gemv_f32`.
        let launch =
            unsafe { module.launch_timed("tv_rocm_nf4_gemv_f32", cfg, &stream, &mut params)? };
        let _ = backend.record_timed_launch("nf4.gemv_f32", &launch);
        d_y.read_f32_vec(out_rows)
    })();

    let mut cleanup = Vec::new();
    if let Err(e) = d_y.close() {
        cleanup.push(e);
    }
    if let Some(db) = d_bias
        && let Err(e) = db.close()
    {
        cleanup.push(e);
    }
    if let Err(e) = d_x.close() {
        cleanup.push(e);
    }
    if let Err(e) = d_w.close() {
        cleanup.push(e);
    }
    if let Err(e) = stream.close() {
        cleanup.push(e);
    }
    combine_primary_and_cleanup(op_res, cleanup)
}

/// Direct `tv.nf4_v1` matrix-matrix product (`X[M, K] * W_nf4[N, K]^T + bias -> Y[M, N]`).
#[cfg(unix)]
pub fn gemm_nf4_f32_rocm(
    backend: &RocmBackendHandle,
    x_f32: &[f32],
    w_nf4_blocks: &[u8],
    bias: Option<&[f32]>,
    batch_m: usize,
    out_rows: usize,
    in_cols: usize,
) -> CoreResult<Vec<f32>> {
    if batch_m == 0 || out_rows == 0 || in_cols == 0 || !in_cols.is_multiple_of(NF4_BLOCK_ELEMENTS)
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gemm_nf4_f32_rocm",
            "NF4 GEMM requires positive batch_m, out_rows, and in_cols divisible by 64",
        ));
    }
    let total_w = out_rows.checked_mul(in_cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gemm_nf4_f32_rocm",
            "W size overflow",
        )
    })?;
    let exp_x = batch_m.checked_mul(in_cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gemm_nf4_f32_rocm",
            "X size overflow",
        )
    })?;
    let out_elems = batch_m.checked_mul(out_rows).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gemm_nf4_f32_rocm",
            "Y size overflow",
        )
    })?;
    let _ = validate_nf4_blocks(w_nf4_blocks, total_w, "gemm_nf4_f32_rocm")?;
    if x_f32.len() != exp_x || x_f32.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "gemm_nf4_f32_rocm",
            "invalid or non-finite X batch activations",
        ));
    }
    if let Some(b) = bias
        && (b.len() != out_rows || b.iter().any(|v| !v.is_finite()))
    {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "gemm_nf4_f32_rocm",
            "invalid or non-finite bias vector",
        ));
    }

    let m_u32 = validate_positive_dim_u32(batch_m, "NF4 batch_m exceeds u32")?;
    let n_u32 = validate_positive_dim_u32(out_rows, "NF4 out_rows exceeds u32")?;
    let k_u32 = validate_positive_dim_u32(in_cols, "NF4 in_cols exceeds u32")?;
    let bpr_u32 = validate_positive_dim_u32(in_cols / NF4_BLOCK_ELEMENTS, "NF4 bpr exceeds u32")?;

    backend.ensure_dispatch_permitted(ExecutionChannel::PublicDispatch)?;
    let drv = backend.live_driver()?;
    let ordinal = backend.device_ordinal();
    let src = build_rocm_nf4_kernels_source();
    let module = backend.get_or_load_module(ROCM_NF4_MODULE_LABEL, &src, ROCM_NF4_KERNEL_NAMES)?;

    let stream = HipStream::new(Arc::clone(drv), ordinal)?;
    let d_x = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, x_f32)?;
    let d_w = HipDeviceBuffer::from_host_bytes(Arc::clone(drv), ordinal, w_nf4_blocks)?;
    let d_bias = match bias {
        Some(b) => Some(HipDeviceBuffer::from_f32_slice(
            Arc::clone(drv),
            ordinal,
            b,
        )?),
        None => None,
    };
    let d_y = HipDeviceBuffer::alloc(Arc::clone(drv), ordinal, out_elems * 4)?;

    let op_res = (|| -> CoreResult<Vec<f32>> {
        let mut px = d_x.device_ptr_u64();
        let mut pw = d_w.device_ptr_u64();
        let mut pb = d_bias
            .as_ref()
            .map_or(0_u64, HipDeviceBuffer::device_ptr_u64);
        let mut py = d_y.device_ptr_u64();
        let (mut bm, mut nr, mut kc, mut bpr) = (m_u32, n_u32, k_u32, bpr_u32);
        let mut has_b = u32::from(d_bias.is_some());
        let mut params: [*mut c_void; 9] = [
            (&raw mut px).cast(),
            (&raw mut pw).cast(),
            (&raw mut pb).cast(),
            (&raw mut py).cast(),
            (&raw mut bm).cast(),
            (&raw mut nr).cast(),
            (&raw mut kc).cast(),
            (&raw mut bpr).cast(),
            (&raw mut has_b).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_2d(n_u32, m_u32, 256, 1, 0)?;
        // SAFETY: `params` matches `tv_rocm_nf4_gemm_f32`.
        let launch =
            unsafe { module.launch_timed("tv_rocm_nf4_gemm_f32", cfg, &stream, &mut params)? };
        let _ = backend.record_timed_launch("nf4.gemm_f32", &launch);
        d_y.read_f32_vec(out_elems)
    })();

    let mut cleanup = Vec::new();
    if let Err(e) = d_y.close() {
        cleanup.push(e);
    }
    if let Some(db) = d_bias
        && let Err(e) = db.close()
    {
        cleanup.push(e);
    }
    if let Err(e) = d_w.close() {
        cleanup.push(e);
    }
    if let Err(e) = d_x.close() {
        cleanup.push(e);
    }
    if let Err(e) = stream.close() {
        cleanup.push(e);
    }
    combine_primary_and_cleanup(op_res, cleanup)
}

/// Double-quantized NF4 tensor descriptor (`tv.nf4_dq_v1`) for ROCm GPU execution.
#[derive(Clone, Debug, PartialEq)]
pub struct RocmNf4DoubleQuantTensor {
    pub num_elements: usize,
    pub block_size: usize,
    pub packed_nibbles: Vec<u8>,
    pub quant_sub_scales: Vec<u8>,
    pub super_scale: f32,
    pub scale_offset: f32,
}

impl RocmNf4DoubleQuantTensor {
    /// Validates block geometry and unpacks `effective_scale[i] = f32::from(q[i]) * super_scale + offset`,
    /// failing closed on non-finite or negative scales or dirty odd-tail padding nibbles.
    pub fn unpack_validated_scales(&self) -> CoreResult<Vec<f32>> {
        if self.num_elements == 0 || self.block_size == 0 || self.quant_sub_scales.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "tv.nf4_dq_v1",
                "num_elements, block_size, and quant_sub_scales must be non-empty",
            ));
        }
        let expected_nib_bytes = self.num_elements.div_ceil(2);
        let expected_groups = self.num_elements.div_ceil(self.block_size);
        if self.packed_nibbles.len() != expected_nib_bytes
            || self.quant_sub_scales.len() != expected_groups
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "tv.nf4_dq_v1",
                "NF4 DQ nibble or quant_sub_scales length mismatch",
            ));
        }
        if self.num_elements % 2 == 1 && (self.packed_nibbles[expected_nib_bytes - 1] >> 4) != 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "tv.nf4_dq_v1",
                "non-zero high padding nibble in odd-length NF4 DQ payload",
            ));
        }
        if !self.super_scale.is_finite()
            || self.super_scale.is_sign_negative()
            || !self.scale_offset.is_finite()
        {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "tv.nf4_dq_v1",
                "invalid super_scale or scale_offset in NF4 DQ tensor",
            ));
        }
        let mut eff = Vec::with_capacity(self.quant_sub_scales.len());
        for (i, &q) in self.quant_sub_scales.iter().enumerate() {
            let s = f32::from(q) * self.super_scale + self.scale_offset;
            if !s.is_finite() || s.is_sign_negative() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "tv.nf4_dq_v1",
                    format!("negative or non-finite effective NF4 DQ scale {s} at group {i}"),
                ));
            }
            eff.push(s);
        }
        Ok(eff)
    }
}

/// Decodes a double-quantized `tv.nf4_dq_v1` tensor on AMD ROCm GPU (`tv_rocm_nf4_dq_lookup_f32`).
#[cfg(unix)]
pub fn decode_nf4_double_quant_rocm(
    backend: &RocmBackendHandle,
    tensor: &RocmNf4DoubleQuantTensor,
) -> CoreResult<Vec<f32>> {
    let eff_scales = tensor.unpack_validated_scales()?;
    let elem_u32 = validate_positive_dim_u32(tensor.num_elements, "NF4 DQ num_elements > u32")?;
    let blk_u32 = validate_positive_dim_u32(tensor.block_size, "NF4 DQ block_size > u32")?;

    backend.ensure_dispatch_permitted(ExecutionChannel::PublicDispatch)?;
    let drv = backend.live_driver()?;
    let ordinal = backend.device_ordinal();
    let src = build_rocm_nf4_kernels_source();
    let module = backend.get_or_load_module(ROCM_NF4_MODULE_LABEL, &src, ROCM_NF4_KERNEL_NAMES)?;

    let stream = HipStream::new(Arc::clone(drv), ordinal)?;
    let d_nib = HipDeviceBuffer::from_host_bytes(Arc::clone(drv), ordinal, &tensor.packed_nibbles)?;
    let d_sc = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, &eff_scales)?;
    let d_out = HipDeviceBuffer::alloc(Arc::clone(drv), ordinal, tensor.num_elements * 4)?;

    let op_res = (|| -> CoreResult<Vec<f32>> {
        let (mut pn, mut ps, mut po, mut ne, mut bs) = (
            d_nib.device_ptr_u64(),
            d_sc.device_ptr_u64(),
            d_out.device_ptr_u64(),
            elem_u32,
            blk_u32,
        );
        let mut params: [*mut c_void; 5] = [
            (&raw mut pn).cast(),
            (&raw mut ps).cast(),
            (&raw mut po).cast(),
            (&raw mut ne).cast(),
            (&raw mut bs).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_1d(elem_u32.div_ceil(256), 256, 0)?;
        // SAFETY: `params` matches `tv_rocm_nf4_dq_lookup_f32`.
        let launch =
            unsafe { module.launch_timed("tv_rocm_nf4_dq_lookup_f32", cfg, &stream, &mut params)? };
        let _ = backend.record_timed_launch("nf4_dq.lookup_f32", &launch);
        d_out.read_f32_vec(tensor.num_elements)
    })();

    let mut cleanup = Vec::new();
    if let Err(e) = d_out.close() {
        cleanup.push(e);
    }
    if let Err(e) = d_sc.close() {
        cleanup.push(e);
    }
    if let Err(e) = d_nib.close() {
        cleanup.push(e);
    }
    if let Err(e) = stream.close() {
        cleanup.push(e);
    }
    combine_primary_and_cleanup(op_res, cleanup)
}

/// Direct `tv.nf4_dq_v1` GEMV (`W_dq[N, K] * x[K] + bias -> y[N]`) on AMD ROCm GPU.
#[cfg(unix)]
pub fn gemv_nf4_double_quant_f32_rocm(
    backend: &RocmBackendHandle,
    weights: &RocmNf4DoubleQuantTensor,
    x_f32: &[f32],
    bias: Option<&[f32]>,
    out_rows: usize,
    in_cols: usize,
) -> CoreResult<Vec<f32>> {
    let eff_scales = weights.unpack_validated_scales()?;
    let expected_elems = out_rows.checked_mul(in_cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "tv.nf4_dq_v1",
            "N*K overflow",
        )
    })?;
    if out_rows == 0 || in_cols == 0 || weights.num_elements != expected_elems {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "tv.nf4_dq_v1",
            "NF4 DQ matrix dimensions do not match num_elements",
        ));
    }
    if x_f32.len() != in_cols || x_f32.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "tv.nf4_dq_v1",
            "invalid or non-finite x_f32 vector",
        ));
    }
    if let Some(b) = bias
        && (b.len() != out_rows || b.iter().any(|v| !v.is_finite()))
    {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "tv.nf4_dq_v1",
            "invalid or non-finite bias vector",
        ));
    }
    let n_u32 = validate_positive_dim_u32(out_rows, "NF4 DQ out_rows > u32")?;
    let k_u32 = validate_positive_dim_u32(in_cols, "NF4 DQ in_cols > u32")?;
    let blk_u32 = validate_positive_dim_u32(weights.block_size, "NF4 DQ block_size > u32")?;

    backend.ensure_dispatch_permitted(ExecutionChannel::PublicDispatch)?;
    let drv = backend.live_driver()?;
    let ordinal = backend.device_ordinal();
    let src = build_rocm_nf4_kernels_source();
    let module = backend.get_or_load_module(ROCM_NF4_MODULE_LABEL, &src, ROCM_NF4_KERNEL_NAMES)?;

    let stream = HipStream::new(Arc::clone(drv), ordinal)?;
    let d_nib =
        HipDeviceBuffer::from_host_bytes(Arc::clone(drv), ordinal, &weights.packed_nibbles)?;
    let d_sc = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, &eff_scales)?;
    let d_x = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, x_f32)?;
    let d_bias = match bias {
        Some(b) => Some(HipDeviceBuffer::from_f32_slice(
            Arc::clone(drv),
            ordinal,
            b,
        )?),
        None => None,
    };
    let d_y = HipDeviceBuffer::alloc(Arc::clone(drv), ordinal, out_rows * 4)?;

    let op_res = (|| -> CoreResult<Vec<f32>> {
        let mut pn = d_nib.device_ptr_u64();
        let mut ps = d_sc.device_ptr_u64();
        let mut px = d_x.device_ptr_u64();
        let mut pb = d_bias
            .as_ref()
            .map_or(0_u64, HipDeviceBuffer::device_ptr_u64);
        let mut py = d_y.device_ptr_u64();
        let (mut nr, mut kc, mut bs) = (n_u32, k_u32, blk_u32);
        let mut has_b = u32::from(d_bias.is_some());
        let mut params: [*mut c_void; 9] = [
            (&raw mut pn).cast(),
            (&raw mut ps).cast(),
            (&raw mut px).cast(),
            (&raw mut pb).cast(),
            (&raw mut py).cast(),
            (&raw mut nr).cast(),
            (&raw mut kc).cast(),
            (&raw mut bs).cast(),
            (&raw mut has_b).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_1d(n_u32, 256, 0)?;
        // SAFETY: `params` matches `tv_rocm_nf4_dq_gemv_f32`.
        let launch =
            unsafe { module.launch_timed("tv_rocm_nf4_dq_gemv_f32", cfg, &stream, &mut params)? };
        let _ = backend.record_timed_launch("nf4_dq.gemv_f32", &launch);
        d_y.read_f32_vec(out_rows)
    })();

    let mut cleanup = Vec::new();
    if let Err(e) = d_y.close() {
        cleanup.push(e);
    }
    if let Some(db) = d_bias
        && let Err(e) = db.close()
    {
        cleanup.push(e);
    }
    if let Err(e) = d_x.close() {
        cleanup.push(e);
    }
    if let Err(e) = d_sc.close() {
        cleanup.push(e);
    }
    if let Err(e) = d_nib.close() {
        cleanup.push(e);
    }
    if let Err(e) = stream.close() {
        cleanup.push(e);
    }
    combine_primary_and_cleanup(op_res, cleanup)
}

/// Direct `tv.nf4_dq_v1` GEMM (`X[M, K] * W_dq[N, K]^T + bias -> Y[M, N]`) on AMD ROCm GPU.
#[cfg(unix)]
pub fn gemm_nf4_double_quant_f32_rocm(
    backend: &RocmBackendHandle,
    x_f32: &[f32],
    weights: &RocmNf4DoubleQuantTensor,
    bias: Option<&[f32]>,
    batch_m: usize,
    out_rows: usize,
    in_cols: usize,
) -> CoreResult<Vec<f32>> {
    let eff_scales = weights.unpack_validated_scales()?;
    let expected_w = out_rows.checked_mul(in_cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "tv.nf4_dq_v1",
            "N*K overflow",
        )
    })?;
    let expected_x = batch_m.checked_mul(in_cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "tv.nf4_dq_v1",
            "M*K overflow",
        )
    })?;
    let out_elems = batch_m.checked_mul(out_rows).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "tv.nf4_dq_v1",
            "M*N overflow",
        )
    })?;
    if batch_m == 0 || out_rows == 0 || in_cols == 0 || weights.num_elements != expected_w {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "tv.nf4_dq_v1",
            "NF4 DQ GEMM dimensions invalid",
        ));
    }
    if x_f32.len() != expected_x || x_f32.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "tv.nf4_dq_v1",
            "invalid or non-finite X batch activations",
        ));
    }
    if let Some(b) = bias
        && (b.len() != out_rows || b.iter().any(|v| !v.is_finite()))
    {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "tv.nf4_dq_v1",
            "invalid or non-finite bias vector",
        ));
    }
    let m_u32 = validate_positive_dim_u32(batch_m, "NF4 DQ batch_m > u32")?;
    let n_u32 = validate_positive_dim_u32(out_rows, "NF4 DQ out_rows > u32")?;
    let k_u32 = validate_positive_dim_u32(in_cols, "NF4 DQ in_cols > u32")?;
    let blk_u32 = validate_positive_dim_u32(weights.block_size, "NF4 DQ block_size > u32")?;

    backend.ensure_dispatch_permitted(ExecutionChannel::PublicDispatch)?;
    let drv = backend.live_driver()?;
    let ordinal = backend.device_ordinal();
    let src = build_rocm_nf4_kernels_source();
    let module = backend.get_or_load_module(ROCM_NF4_MODULE_LABEL, &src, ROCM_NF4_KERNEL_NAMES)?;

    let stream = HipStream::new(Arc::clone(drv), ordinal)?;
    let d_x = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, x_f32)?;
    let d_nib =
        HipDeviceBuffer::from_host_bytes(Arc::clone(drv), ordinal, &weights.packed_nibbles)?;
    let d_sc = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, &eff_scales)?;
    let d_bias = match bias {
        Some(b) => Some(HipDeviceBuffer::from_f32_slice(
            Arc::clone(drv),
            ordinal,
            b,
        )?),
        None => None,
    };
    let d_y = HipDeviceBuffer::alloc(Arc::clone(drv), ordinal, out_elems * 4)?;

    let op_res = (|| -> CoreResult<Vec<f32>> {
        let mut px = d_x.device_ptr_u64();
        let mut pn = d_nib.device_ptr_u64();
        let mut ps = d_sc.device_ptr_u64();
        let mut pb = d_bias
            .as_ref()
            .map_or(0_u64, HipDeviceBuffer::device_ptr_u64);
        let mut py = d_y.device_ptr_u64();
        let (mut bm, mut nr, mut kc, mut bs) = (m_u32, n_u32, k_u32, blk_u32);
        let mut has_b = u32::from(d_bias.is_some());
        let mut params: [*mut c_void; 10] = [
            (&raw mut px).cast(),
            (&raw mut pn).cast(),
            (&raw mut ps).cast(),
            (&raw mut pb).cast(),
            (&raw mut py).cast(),
            (&raw mut bm).cast(),
            (&raw mut nr).cast(),
            (&raw mut kc).cast(),
            (&raw mut bs).cast(),
            (&raw mut has_b).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_2d(n_u32, m_u32, 256, 1, 0)?;
        // SAFETY: `params` matches `tv_rocm_nf4_dq_gemm_f32`.
        let launch =
            unsafe { module.launch_timed("tv_rocm_nf4_dq_gemm_f32", cfg, &stream, &mut params)? };
        let _ = backend.record_timed_launch("nf4_dq.gemm_f32", &launch);
        d_y.read_f32_vec(out_elems)
    })();

    let mut cleanup = Vec::new();
    if let Err(e) = d_y.close() {
        cleanup.push(e);
    }
    if let Some(db) = d_bias
        && let Err(e) = db.close()
    {
        cleanup.push(e);
    }
    if let Err(e) = d_sc.close() {
        cleanup.push(e);
    }
    if let Err(e) = d_nib.close() {
        cleanup.push(e);
    }
    if let Err(e) = d_x.close() {
        cleanup.push(e);
    }
    if let Err(e) = stream.close() {
        cleanup.push(e);
    }
    combine_primary_and_cleanup(op_res, cleanup)
}

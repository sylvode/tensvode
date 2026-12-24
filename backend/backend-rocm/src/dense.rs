//! Self-contained header-free HIP C++ dense operators (`tv_rocm_matmul_f32`,
//! `tv_rocm_gemv_bf16_f32`, `tv_rocm_gemm_bf16_f32`, `tv_rocm_rmsnorm_f32`, `tv_rocm_swiglu_f32`,
//! `tv_rocm_elementwise_add_f32`, `tv_rocm_rope_f32`, `tv_rocm_log_softmax_f32`) with pre-FFI
//! validation and reverse-order RAII resource cleanup.

#![allow(unsafe_code)]

#[cfg(unix)]
pub use crate::rocm_gqa::causal_gqa_f32_rocm;
pub use crate::rocm_gqa::{RocmCausalGqaParams, causal_gqa_cpu_reference};

use core::ffi::c_void;
use std::sync::Arc;
use tensvode_backend_device::ExecutionChannel;
use tensvode_core_dtype::{bf16_to_f32, f32_to_bf16};
use tensvode_core_error::{CoreError, CoreResult};

use crate::RocmBackendHandle;
use crate::hip_memory::{HipDeviceBuffer, validate_positive_dim_u32, validate_positive_finite_eps};
use crate::hip_module::HipKernelLaunchConfig;
use crate::hip_queue::{HipStream, combine_primary_and_cleanup};
use crate::rocm_kernels::{HIP_CAUSAL_GQA_SWA_KERNEL, ROCM_DEVICE_PRELUDE_CPP};

pub const ROCM_DENSE_MODULE_LABEL: &str = "tv_rocm_dense_v1";

pub const ROCM_DENSE_KERNEL_NAMES: &[&str] = &[
    "tv_rocm_self_test_fma_f32",
    "tv_rocm_matmul_f32",
    "tv_rocm_gemv_bf16_f32",
    "tv_rocm_gemm_bf16_f32",
    "tv_rocm_rmsnorm_f32",
    "tv_rocm_swiglu_f32",
    "tv_rocm_elementwise_add_f32",
    "tv_rocm_rope_f32",
    "tv_rocm_log_softmax_f32",
    "tv_rocm_causal_gqa_f32",
];

const ROCM_DENSE_BODY_CPP: &str = r#"
extern "C" __global__ void tv_rocm_self_test_fma_f32(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ out, float scale, unsigned int n
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) { out[idx] = a[idx] * scale + b[idx]; }
}

extern "C" __global__ void tv_rocm_matmul_f32(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ out, unsigned int m, unsigned int k, unsigned int n
) {
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || col >= n) { return; }
    double acc = 0.0;
    const float* a_row = a + (unsigned long long)row * k;
    for (unsigned int p = 0u; p < k; ++p) {
        acc += (double)a_row[p] * (double)b[(unsigned long long)p * n + col];
    }
    out[(unsigned long long)row * n + col] = (float)acc;
}

extern "C" __global__ void tv_rocm_gemv_bf16_f32(
    const unsigned short* __restrict__ w_bf16, const float* __restrict__ x,
    float* __restrict__ out, unsigned int rows, unsigned int cols
) {
    unsigned int row = blockIdx.x;
    if (row >= rows) { return; }
    unsigned int tid = threadIdx.x;
    __shared__ float s_sum[256];
    const unsigned short* w_row = w_bf16 + (unsigned long long)row * cols;
    float acc = 0.0f;
    for (unsigned int c = tid; c < cols; c += blockDim.x) { acc += tv_bf16_to_f32(w_row[c]) * x[c]; }
    s_sum[tid] = acc;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) { s_sum[tid] += s_sum[tid + s]; }
        __syncthreads();
    }
    if (tid == 0u) { out[row] = s_sum[0]; }
}

extern "C" __global__ void tv_rocm_gemm_bf16_f32(
    const float* __restrict__ x, const unsigned short* __restrict__ w_bf16,
    const float* __restrict__ bias, float* __restrict__ out,
    unsigned int m, unsigned int n, unsigned int k, unsigned int has_bias
) {
    unsigned int col = blockIdx.x, row = blockIdx.y;
    if (row >= m || col >= n) { return; }
    unsigned int tid = threadIdx.x;
    __shared__ float s_sum[256];
    const float* x_row = x + (unsigned long long)row * k;
    const unsigned short* w_row = w_bf16 + (unsigned long long)col * k;
    float acc = 0.0f;
    for (unsigned int c = tid; c < k; c += blockDim.x) { acc += x_row[c] * tv_bf16_to_f32(w_row[c]); }
    s_sum[tid] = acc;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) { s_sum[tid] += s_sum[tid + s]; }
        __syncthreads();
    }
    if (tid == 0u) {
        float v = s_sum[0] + ((has_bias != 0u && bias != 0) ? bias[col] : 0.0f);
        out[(unsigned long long)row * n + col] = v;
    }
}

extern "C" __global__ void tv_rocm_rmsnorm_f32(
    const float* __restrict__ x, const float* __restrict__ weight,
    float* __restrict__ out, unsigned int rows, unsigned int hidden, float eps
) {
    unsigned int row = blockIdx.x;
    if (row >= rows) { return; }
    unsigned int tid = threadIdx.x;
    __shared__ double s_sq[256];
    const float* row_in = x + (unsigned long long)row * hidden;
    float* row_out = out + (unsigned long long)row * hidden;
    double sq = 0.0;
    for (unsigned int c = tid; c < hidden; c += blockDim.x) {
        double v = (double)row_in[c];
        sq += v * v;
    }
    s_sq[tid] = sq;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) { s_sq[tid] += s_sq[tid + s]; }
        __syncthreads();
    }
    double inv_rms = 1.0 / sqrt(s_sq[0] / (double)hidden + (double)eps);
    for (unsigned int c = tid; c < hidden; c += blockDim.x) {
        row_out[c] = (float)((double)row_in[c] * inv_rms * (double)weight[c]);
    }
}

extern "C" __global__ void tv_rocm_swiglu_f32(
    const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ out, unsigned int count
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        float g = gate[idx];
        out[idx] = (g / (1.0f + expf(-g))) * up[idx];
    }
}

extern "C" __global__ void tv_rocm_elementwise_add_f32(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ out, unsigned int count
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) { out[idx] = a[idx] + b[idx]; }
}

extern "C" __global__ void tv_rocm_rope_f32(
    const float* __restrict__ x, const unsigned int* __restrict__ positions,
    float* __restrict__ out, unsigned int batch_tokens,
    unsigned int num_heads, unsigned int head_dim, float theta
) {
    unsigned int half = head_dim >> 1;
    unsigned int total_pairs = batch_tokens * num_heads * half;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) { return; }
    unsigned int pair_i = idx % half;
    unsigned int th = idx / half;
    unsigned int h = th % num_heads;
    unsigned int t = th / num_heads;
    unsigned long long base = ((unsigned long long)t * num_heads + h) * head_dim;
    float inv_freq = expf(-(float)(2u * pair_i) / (float)head_dim * logf(theta));
    float angle = (float)positions[t] * inv_freq;
    float c = cosf(angle), s = sinf(angle);
    float x0 = x[base + pair_i], x1 = x[base + half + pair_i];
    out[base + pair_i] = x0 * c - x1 * s;
    out[base + half + pair_i] = x1 * c + x0 * s;
}

extern "C" __global__ void tv_rocm_log_softmax_f32(
    const float* __restrict__ logits, float* __restrict__ out,
    unsigned int rows, unsigned int cols
) {
    unsigned int row = blockIdx.x;
    if (row >= rows) { return; }
    unsigned int tid = threadIdx.x;
    __shared__ float s_max[256];
    __shared__ double s_sum[256];
    const float* r_in = logits + (unsigned long long)row * cols;
    float* r_out = out + (unsigned long long)row * cols;
    float local_max = -1.0e30f;
    for (unsigned int c = tid; c < cols; c += blockDim.x) {
        if (r_in[c] > local_max) { local_max = r_in[c]; }
    }
    s_max[tid] = local_max;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s && s_max[tid + s] > s_max[tid]) { s_max[tid] = s_max[tid + s]; }
        __syncthreads();
    }
    float row_max = s_max[0];
    double local_sum = 0.0;
    for (unsigned int c = tid; c < cols; c += blockDim.x) { local_sum += (double)expf(r_in[c] - row_max); }
    s_sum[tid] = local_sum;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) { s_sum[tid] += s_sum[tid + s]; }
        __syncthreads();
    }
    float lse = row_max + logf((float)s_sum[0]);
    for (unsigned int c = tid; c < cols; c += blockDim.x) { r_out[c] = r_in[c] - lse; }
}
"#;

/// Builds the full header-free HIP C++ source for dense + causal GQA kernels.
#[must_use]
pub fn build_rocm_dense_kernels_source() -> String {
    let mut s = String::with_capacity(
        ROCM_DEVICE_PRELUDE_CPP.len()
            + ROCM_DENSE_BODY_CPP.len()
            + HIP_CAUSAL_GQA_SWA_KERNEL.len()
            + 16,
    );
    s.push_str(ROCM_DEVICE_PRELUDE_CPP);
    s.push('\n');
    s.push_str(ROCM_DENSE_BODY_CPP);
    s.push('\n');
    s.push_str(HIP_CAUSAL_GQA_SWA_KERNEL);
    s
}

/// Helper converting an FP32 matrix `[rows, cols]` to RNE BF16 words.
#[must_use]
pub fn encode_f32_slice_to_bf16_words(values: &[f32]) -> Vec<u16> {
    values.iter().copied().map(f32_to_bf16).collect()
}

/// Runs the minimal bootstrap device self-test (`tv_rocm_self_test_fma_f32`) over
/// [`ExecutionChannel::ControlledSelfTest`], verifying both numeric parity and input perturbation
/// sensitivity before promoting a handle to `SelfTestPassed`.
#[cfg(unix)]
pub(crate) fn execute_bootstrap_self_test(backend: &RocmBackendHandle) -> CoreResult<u64> {
    backend.ensure_dispatch_permitted(ExecutionChannel::ControlledSelfTest)?;
    let drv = backend.live_driver()?;
    let ordinal = backend.device_ordinal();
    let src = build_rocm_dense_kernels_source();
    let module =
        backend.get_or_load_module(ROCM_DENSE_MODULE_LABEL, &src, ROCM_DENSE_KERNEL_NAMES)?;

    let a1 = [1.5_f32, -2.25, 3.75, -4.5, 0.125, 8.0, -0.5, 2.0];
    let b1 = [0.5_f32, 1.25, -0.75, 2.5, -0.125, -3.0, 1.5, -1.0];
    let scale = 2.0_f32;

    let run_once = |a: &[f32], b: &[f32]| -> CoreResult<Vec<f32>> {
        let stream = HipStream::new(Arc::clone(drv), ordinal)?;
        let d_a = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, a)?;
        let d_b = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, b)?;
        let d_out = HipDeviceBuffer::alloc(Arc::clone(drv), ordinal, a.len() * 4)?;

        let op_res = (|| -> CoreResult<Vec<f32>> {
            let (mut pa, mut pb, mut po) = (
                d_a.device_ptr_u64(),
                d_b.device_ptr_u64(),
                d_out.device_ptr_u64(),
            );
            let (mut sc, mut n_u32) = (scale, a.len() as u32);
            let mut params: [*mut c_void; 5] = [
                (&raw mut pa).cast(),
                (&raw mut pb).cast(),
                (&raw mut po).cast(),
                (&raw mut sc).cast(),
                (&raw mut n_u32).cast(),
            ];
            let cfg = HipKernelLaunchConfig::new_1d(1, 64, 0)?;
            // SAFETY: `params` matches `tv_rocm_self_test_fma_f32`.
            let launch = unsafe {
                module.launch_timed("tv_rocm_self_test_fma_f32", cfg, &stream, &mut params)?
            };
            let _ = backend.record_timed_launch("bootstrap.self_test_fma_f32", &launch);
            d_out.read_f32_vec(a.len())
        })();

        let mut cleanup = Vec::new();
        if let Err(e) = d_out.close() {
            cleanup.push(e);
        }
        if let Err(e) = d_b.close() {
            cleanup.push(e);
        }
        if let Err(e) = d_a.close() {
            cleanup.push(e);
        }
        if let Err(e) = stream.close() {
            cleanup.push(e);
        }
        combine_primary_and_cleanup(op_res, cleanup)
    };

    let out1 = run_once(&a1, &b1)?;
    for i in 0..a1.len() {
        let exp = a1[i] * scale + b1[i];
        if !out1[i].is_finite() || (out1[i] - exp).abs() > 1e-5 {
            return Err(CoreError::NumericalFault(
                "ROCm bootstrap self-test parity failed",
            ));
        }
    }
    let mut a2 = a1;
    a2[3] += 1.0;
    let out2 = run_once(&a2, &b1)?;
    if (out2[3] - out1[3] - 2.0).abs() > 1e-5 {
        return Err(CoreError::NumericalFault(
            "ROCm bootstrap self-test sensitivity failed",
        ));
    }
    Ok(2)
}

/// Launches `tv_rocm_matmul_f32` (`[m, k] x [k, n] -> [m, n]`) via `hipModuleLaunchKernel`.
#[cfg(unix)]
pub fn matmul_f32_rocm(
    backend: &RocmBackendHandle,
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> CoreResult<Vec<f32>> {
    let m_u32 = validate_positive_dim_u32(m, "matmul dimension m must be non-zero u32")?;
    let k_u32 = validate_positive_dim_u32(k, "matmul dimension k must be non-zero u32")?;
    let n_u32 = validate_positive_dim_u32(n, "matmul dimension n must be non-zero u32")?;
    let exp_a = m
        .checked_mul(k)
        .ok_or(CoreError::InvalidLayout("matmul m*k overflow"))?;
    let exp_b = k
        .checked_mul(n)
        .ok_or(CoreError::InvalidLayout("matmul k*n overflow"))?;
    let out_elems = m
        .checked_mul(n)
        .ok_or(CoreError::InvalidLayout("matmul m*n overflow"))?;
    let out_bytes = out_elems
        .checked_mul(4)
        .ok_or(CoreError::InvalidLayout("matmul bytes overflow"))?;
    if a.len() != exp_a || b.len() != exp_b {
        return Err(CoreError::InvalidLayout(
            "matmul input slice lengths mismatch",
        ));
    }

    backend.ensure_dispatch_permitted(ExecutionChannel::PublicDispatch)?;
    let drv = backend.live_driver()?;
    let ordinal = backend.device_ordinal();
    let src = build_rocm_dense_kernels_source();
    let module =
        backend.get_or_load_module(ROCM_DENSE_MODULE_LABEL, &src, ROCM_DENSE_KERNEL_NAMES)?;

    let stream = HipStream::new(Arc::clone(drv), ordinal)?;
    let d_a = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, a)?;
    let d_b = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, b)?;
    let mut d_out = HipDeviceBuffer::alloc(Arc::clone(drv), ordinal, out_bytes)?;

    let op_res = (|| -> CoreResult<Vec<f32>> {
        let (mut pa, mut pb, mut po) = (
            d_a.device_ptr_u64(),
            d_b.device_ptr_u64(),
            d_out.device_ptr_u64(),
        );
        let (mut mm, mut kk, mut nn) = (m_u32, k_u32, n_u32);
        let mut params: [*mut c_void; 6] = [
            (&raw mut pa).cast(),
            (&raw mut pb).cast(),
            (&raw mut po).cast(),
            (&raw mut mm).cast(),
            (&raw mut kk).cast(),
            (&raw mut nn).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_2d(n_u32.div_ceil(16), m_u32.div_ceil(16), 16, 16, 0)?;
        // SAFETY: `params` matches `tv_rocm_matmul_f32`.
        let launch =
            unsafe { module.launch_timed("tv_rocm_matmul_f32", cfg, &stream, &mut params)? };
        let _ = backend.record_timed_launch("dense.matmul_f32", &launch);
        d_out.read_f32_vec(out_elems)
    })();

    let mut cleanup = Vec::new();
    let _ = d_out.zeroize();
    if let Err(e) = d_out.close() {
        cleanup.push(e);
    }
    if let Err(e) = d_b.close() {
        cleanup.push(e);
    }
    if let Err(e) = d_a.close() {
        cleanup.push(e);
    }
    if let Err(e) = stream.close() {
        cleanup.push(e);
    }
    combine_primary_and_cleanup(op_res, cleanup)
}

/// Launches `tv_rocm_gemv_bf16_f32` (`W_bf16[rows, cols] * x_f32[cols] -> out_f32[rows]`).
#[cfg(unix)]
pub fn gemv_bf16_f32_rocm(
    backend: &RocmBackendHandle,
    w_bf16: &[u16],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> CoreResult<Vec<f32>> {
    let rows_u32 = validate_positive_dim_u32(rows, "gemv_bf16 rows must be non-zero u32")?;
    let cols_u32 = validate_positive_dim_u32(cols, "gemv_bf16 cols must be non-zero u32")?;
    let exp_w = rows
        .checked_mul(cols)
        .ok_or(CoreError::InvalidLayout("gemv_bf16 overflow"))?;
    let out_bytes = rows
        .checked_mul(4)
        .ok_or(CoreError::InvalidLayout("gemv_bf16 bytes overflow"))?;
    if w_bf16.len() != exp_w || x.len() != cols {
        return Err(CoreError::InvalidLayout(
            "gemv_bf16 weight/input slice lengths mismatch",
        ));
    }
    if w_bf16.iter().any(|&b| !bf16_to_f32(b).is_finite()) || x.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NumericalFault(
            "non-finite input rejected in gemv_bf16_f32_rocm",
        ));
    }

    backend.ensure_dispatch_permitted(ExecutionChannel::PublicDispatch)?;
    let drv = backend.live_driver()?;
    let ordinal = backend.device_ordinal();
    let src = build_rocm_dense_kernels_source();
    let module =
        backend.get_or_load_module(ROCM_DENSE_MODULE_LABEL, &src, ROCM_DENSE_KERNEL_NAMES)?;

    let stream = HipStream::new(Arc::clone(drv), ordinal)?;
    let d_w = HipDeviceBuffer::from_u16_slice(Arc::clone(drv), ordinal, w_bf16)?;
    let d_x = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, x)?;
    let d_out = HipDeviceBuffer::alloc(Arc::clone(drv), ordinal, out_bytes)?;

    let op_res = (|| -> CoreResult<Vec<f32>> {
        let (mut pw, mut px, mut po) = (
            d_w.device_ptr_u64(),
            d_x.device_ptr_u64(),
            d_out.device_ptr_u64(),
        );
        let (mut ru, mut cu) = (rows_u32, cols_u32);
        let mut params: [*mut c_void; 5] = [
            (&raw mut pw).cast(),
            (&raw mut px).cast(),
            (&raw mut po).cast(),
            (&raw mut ru).cast(),
            (&raw mut cu).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_1d(rows_u32, 256, 0)?;
        // SAFETY: `params` matches `tv_rocm_gemv_bf16_f32`.
        let launch =
            unsafe { module.launch_timed("tv_rocm_gemv_bf16_f32", cfg, &stream, &mut params)? };
        let _ = backend.record_timed_launch("dense.gemv_bf16_f32", &launch);
        d_out.read_f32_vec(rows)
    })();

    let mut cleanup = Vec::new();
    if let Err(e) = d_out.close() {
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

/// Launches `tv_rocm_gemm_bf16_f32` (`X_f32[m, k] * W_bf16[n, k]^T + bias -> Out_f32[m, n]`).
#[cfg(unix)]
pub fn gemm_bf16_f32_rocm(
    backend: &RocmBackendHandle,
    x: &[f32],
    w_bf16: &[u16],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
) -> CoreResult<Vec<f32>> {
    let m_u32 = validate_positive_dim_u32(m, "gemm_bf16 m must be non-zero u32")?;
    let n_u32 = validate_positive_dim_u32(n, "gemm_bf16 n must be non-zero u32")?;
    let k_u32 = validate_positive_dim_u32(k, "gemm_bf16 k must be non-zero u32")?;
    let exp_x = m
        .checked_mul(k)
        .ok_or(CoreError::InvalidLayout("gemm_bf16 m*k overflow"))?;
    let exp_w = n
        .checked_mul(k)
        .ok_or(CoreError::InvalidLayout("gemm_bf16 n*k overflow"))?;
    let out_elems = m
        .checked_mul(n)
        .ok_or(CoreError::InvalidLayout("gemm_bf16 m*n overflow"))?;
    let out_bytes = out_elems
        .checked_mul(4)
        .ok_or(CoreError::InvalidLayout("gemm_bf16 bytes overflow"))?;
    if x.len() != exp_x || w_bf16.len() != exp_w {
        return Err(CoreError::InvalidLayout(
            "gemm_bf16 x/w_bf16 lengths mismatch",
        ));
    }
    if let Some(b) = bias
        && (b.len() != n || b.iter().any(|v| !v.is_finite()))
    {
        return Err(CoreError::InvalidLayout("gemm_bf16 invalid bias slice"));
    }

    backend.ensure_dispatch_permitted(ExecutionChannel::PublicDispatch)?;
    let drv = backend.live_driver()?;
    let ordinal = backend.device_ordinal();
    let src = build_rocm_dense_kernels_source();
    let module =
        backend.get_or_load_module(ROCM_DENSE_MODULE_LABEL, &src, ROCM_DENSE_KERNEL_NAMES)?;

    let stream = HipStream::new(Arc::clone(drv), ordinal)?;
    let d_x = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, x)?;
    let d_w = HipDeviceBuffer::from_u16_slice(Arc::clone(drv), ordinal, w_bf16)?;
    let d_bias = match bias {
        Some(b) => Some(HipDeviceBuffer::from_f32_slice(
            Arc::clone(drv),
            ordinal,
            b,
        )?),
        None => None,
    };
    let d_out = HipDeviceBuffer::alloc(Arc::clone(drv), ordinal, out_bytes)?;

    let op_res = (|| -> CoreResult<Vec<f32>> {
        let mut px = d_x.device_ptr_u64();
        let mut pw = d_w.device_ptr_u64();
        let mut pb = d_bias
            .as_ref()
            .map_or(0_u64, HipDeviceBuffer::device_ptr_u64);
        let mut po = d_out.device_ptr_u64();
        let (mut mm, mut nn, mut kk, mut hb) = (m_u32, n_u32, k_u32, u32::from(d_bias.is_some()));
        let mut params: [*mut c_void; 8] = [
            (&raw mut px).cast(),
            (&raw mut pw).cast(),
            (&raw mut pb).cast(),
            (&raw mut po).cast(),
            (&raw mut mm).cast(),
            (&raw mut nn).cast(),
            (&raw mut kk).cast(),
            (&raw mut hb).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_2d(n_u32, m_u32, 256, 1, 0)?;
        // SAFETY: `params` matches `tv_rocm_gemm_bf16_f32`.
        let launch =
            unsafe { module.launch_timed("tv_rocm_gemm_bf16_f32", cfg, &stream, &mut params)? };
        let _ = backend.record_timed_launch("dense.gemm_bf16_f32", &launch);
        d_out.read_f32_vec(out_elems)
    })();

    let mut cleanup = Vec::new();
    if let Err(e) = d_out.close() {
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

/// Launches `tv_rocm_rmsnorm_f32` supporting arbitrary `hidden` (`17`, `2048`, `4096`, ...).
#[cfg(unix)]
pub fn rmsnorm_f32_rocm(
    backend: &RocmBackendHandle,
    x: &[f32],
    weight: &[f32],
    eps: f32,
    hidden: usize,
) -> CoreResult<Vec<f32>> {
    validate_positive_finite_eps(eps)?;
    let hidden_u32 = validate_positive_dim_u32(hidden, "rmsnorm hidden must be non-zero u32")?;
    if x.is_empty() || !x.len().is_multiple_of(hidden) || weight.len() != hidden {
        return Err(CoreError::InvalidLayout(
            "rmsnorm input/weight dimensions are invalid",
        ));
    }
    let rows_u32 =
        validate_positive_dim_u32(x.len() / hidden, "rmsnorm rows must be non-zero u32")?;

    backend.ensure_dispatch_permitted(ExecutionChannel::PublicDispatch)?;
    let drv = backend.live_driver()?;
    let ordinal = backend.device_ordinal();
    let src = build_rocm_dense_kernels_source();
    let module =
        backend.get_or_load_module(ROCM_DENSE_MODULE_LABEL, &src, ROCM_DENSE_KERNEL_NAMES)?;

    let stream = HipStream::new(Arc::clone(drv), ordinal)?;
    let d_x = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, x)?;
    let d_w = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, weight)?;
    let mut d_out = HipDeviceBuffer::alloc(Arc::clone(drv), ordinal, core::mem::size_of_val(x))?;

    let op_res = (|| -> CoreResult<Vec<f32>> {
        let (mut px, mut pw, mut po) = (
            d_x.device_ptr_u64(),
            d_w.device_ptr_u64(),
            d_out.device_ptr_u64(),
        );
        let (mut ru, mut hu, mut ep) = (rows_u32, hidden_u32, eps);
        let mut params: [*mut c_void; 6] = [
            (&raw mut px).cast(),
            (&raw mut pw).cast(),
            (&raw mut po).cast(),
            (&raw mut ru).cast(),
            (&raw mut hu).cast(),
            (&raw mut ep).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_1d(rows_u32, 256, 0)?;
        // SAFETY: `params` matches `tv_rocm_rmsnorm_f32`.
        let launch =
            unsafe { module.launch_timed("tv_rocm_rmsnorm_f32", cfg, &stream, &mut params)? };
        let _ = backend.record_timed_launch("dense.rmsnorm_f32", &launch);
        d_out.read_f32_vec(x.len())
    })();

    let mut cleanup = Vec::new();
    let _ = d_out.zeroize();
    if let Err(e) = d_out.close() {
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

/// Launches `tv_rocm_swiglu_f32` (`silu(gate) * up`).
#[cfg(unix)]
pub fn swiglu_f32_rocm(
    backend: &RocmBackendHandle,
    gate: &[f32],
    up: &[f32],
) -> CoreResult<Vec<f32>> {
    if gate.is_empty() || gate.len() != up.len() {
        return Err(CoreError::InvalidLayout(
            "swiglu slices must have equal non-zero length",
        ));
    }
    let count_u32 = validate_positive_dim_u32(gate.len(), "swiglu count exceeds u32")?;
    backend.ensure_dispatch_permitted(ExecutionChannel::PublicDispatch)?;
    let drv = backend.live_driver()?;
    let ordinal = backend.device_ordinal();
    let src = build_rocm_dense_kernels_source();
    let module =
        backend.get_or_load_module(ROCM_DENSE_MODULE_LABEL, &src, ROCM_DENSE_KERNEL_NAMES)?;

    let stream = HipStream::new(Arc::clone(drv), ordinal)?;
    let d_g = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, gate)?;
    let d_u = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, up)?;
    let d_out = HipDeviceBuffer::alloc(Arc::clone(drv), ordinal, core::mem::size_of_val(gate))?;

    let op_res = (|| -> CoreResult<Vec<f32>> {
        let (mut pg, mut pu, mut po, mut cnt) = (
            d_g.device_ptr_u64(),
            d_u.device_ptr_u64(),
            d_out.device_ptr_u64(),
            count_u32,
        );
        let mut params: [*mut c_void; 4] = [
            (&raw mut pg).cast(),
            (&raw mut pu).cast(),
            (&raw mut po).cast(),
            (&raw mut cnt).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_1d(count_u32.div_ceil(256), 256, 0)?;
        // SAFETY: `params` matches `tv_rocm_swiglu_f32`.
        let launch =
            unsafe { module.launch_timed("tv_rocm_swiglu_f32", cfg, &stream, &mut params)? };
        let _ = backend.record_timed_launch("dense.swiglu_f32", &launch);
        d_out.read_f32_vec(gate.len())
    })();

    let mut cleanup = Vec::new();
    if let Err(e) = d_out.close() {
        cleanup.push(e);
    }
    if let Err(e) = d_u.close() {
        cleanup.push(e);
    }
    if let Err(e) = d_g.close() {
        cleanup.push(e);
    }
    if let Err(e) = stream.close() {
        cleanup.push(e);
    }
    combine_primary_and_cleanup(op_res, cleanup)
}

/// Launches `tv_rocm_elementwise_add_f32` (`a + b`).
#[cfg(unix)]
pub fn elementwise_add_f32_rocm(
    backend: &RocmBackendHandle,
    a: &[f32],
    b: &[f32],
) -> CoreResult<Vec<f32>> {
    if a.is_empty() || a.len() != b.len() {
        return Err(CoreError::InvalidLayout(
            "elementwise_add slices must have equal non-zero length",
        ));
    }
    let count_u32 = validate_positive_dim_u32(a.len(), "elementwise_add count exceeds u32")?;
    backend.ensure_dispatch_permitted(ExecutionChannel::PublicDispatch)?;
    let drv = backend.live_driver()?;
    let ordinal = backend.device_ordinal();
    let src = build_rocm_dense_kernels_source();
    let module =
        backend.get_or_load_module(ROCM_DENSE_MODULE_LABEL, &src, ROCM_DENSE_KERNEL_NAMES)?;

    let stream = HipStream::new(Arc::clone(drv), ordinal)?;
    let d_a = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, a)?;
    let d_b = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, b)?;
    let d_out = HipDeviceBuffer::alloc(Arc::clone(drv), ordinal, core::mem::size_of_val(a))?;

    let op_res = (|| -> CoreResult<Vec<f32>> {
        let (mut pa, mut pb, mut po, mut cnt) = (
            d_a.device_ptr_u64(),
            d_b.device_ptr_u64(),
            d_out.device_ptr_u64(),
            count_u32,
        );
        let mut params: [*mut c_void; 4] = [
            (&raw mut pa).cast(),
            (&raw mut pb).cast(),
            (&raw mut po).cast(),
            (&raw mut cnt).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_1d(count_u32.div_ceil(256), 256, 0)?;
        // SAFETY: `params` matches `tv_rocm_elementwise_add_f32`.
        let launch = unsafe {
            module.launch_timed("tv_rocm_elementwise_add_f32", cfg, &stream, &mut params)?
        };
        let _ = backend.record_timed_launch("dense.elementwise_add_f32", &launch);
        d_out.read_f32_vec(a.len())
    })();

    let mut cleanup = Vec::new();
    if let Err(e) = d_out.close() {
        cleanup.push(e);
    }
    if let Err(e) = d_b.close() {
        cleanup.push(e);
    }
    if let Err(e) = d_a.close() {
        cleanup.push(e);
    }
    if let Err(e) = stream.close() {
        cleanup.push(e);
    }
    combine_primary_and_cleanup(op_res, cleanup)
}

/// Launches NeoX half-split rotary embedding (`tv_rocm_rope_f32`) matching `tensvode-model-rope`.
#[cfg(unix)]
pub fn rope_f32_rocm(
    backend: &RocmBackendHandle,
    x: &[f32],
    positions: &[u32],
    num_heads: usize,
    head_dim: usize,
    theta: f32,
) -> CoreResult<Vec<f32>> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) || !theta.is_finite() || theta <= 0.0 {
        return Err(CoreError::InvalidLayout(
            "RoPE requires positive even head_dim and finite theta",
        ));
    }
    let batch_u32 = validate_positive_dim_u32(positions.len(), "RoPE positions must be non-empty")?;
    let heads_u32 = validate_positive_dim_u32(num_heads, "RoPE num_heads must be non-zero")?;
    let hd_u32 = validate_positive_dim_u32(head_dim, "RoPE head_dim exceeds u32")?;
    let expected = positions
        .len()
        .checked_mul(num_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or(CoreError::InvalidLayout("RoPE total elements overflow"))?;
    if x.len() != expected {
        return Err(CoreError::InvalidLayout("RoPE input length mismatch"));
    }
    let total_pairs = validate_positive_dim_u32(expected / 2, "RoPE pair count exceeds u32")?;

    backend.ensure_dispatch_permitted(ExecutionChannel::PublicDispatch)?;
    let drv = backend.live_driver()?;
    let ordinal = backend.device_ordinal();
    let src = build_rocm_dense_kernels_source();
    let module =
        backend.get_or_load_module(ROCM_DENSE_MODULE_LABEL, &src, ROCM_DENSE_KERNEL_NAMES)?;

    let stream = HipStream::new(Arc::clone(drv), ordinal)?;
    let d_x = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, x)?;
    let d_pos = HipDeviceBuffer::from_u32_slice(Arc::clone(drv), ordinal, positions)?;
    let d_out = HipDeviceBuffer::alloc(Arc::clone(drv), ordinal, core::mem::size_of_val(x))?;

    let op_res = (|| -> CoreResult<Vec<f32>> {
        let (mut px, mut pp, mut po) = (
            d_x.device_ptr_u64(),
            d_pos.device_ptr_u64(),
            d_out.device_ptr_u64(),
        );
        let (mut bt, mut nh, mut hd, mut th) = (batch_u32, heads_u32, hd_u32, theta);
        let mut params: [*mut c_void; 7] = [
            (&raw mut px).cast(),
            (&raw mut pp).cast(),
            (&raw mut po).cast(),
            (&raw mut bt).cast(),
            (&raw mut nh).cast(),
            (&raw mut hd).cast(),
            (&raw mut th).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_1d(total_pairs.div_ceil(256), 256, 0)?;
        // SAFETY: `params` matches `tv_rocm_rope_f32`.
        let launch = unsafe { module.launch_timed("tv_rocm_rope_f32", cfg, &stream, &mut params)? };
        let _ = backend.record_timed_launch("dense.rope_f32", &launch);
        d_out.read_f32_vec(x.len())
    })();

    let mut cleanup = Vec::new();
    if let Err(e) = d_out.close() {
        cleanup.push(e);
    }
    if let Err(e) = d_pos.close() {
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

/// Launches row-wise numerically stable log-softmax (`tv_rocm_log_softmax_f32`).
#[cfg(unix)]
pub fn log_softmax_f32_rocm(
    backend: &RocmBackendHandle,
    logits: &[f32],
    rows: usize,
    cols: usize,
) -> CoreResult<Vec<f32>> {
    let rows_u32 = validate_positive_dim_u32(rows, "log_softmax rows must be non-zero u32")?;
    let cols_u32 = validate_positive_dim_u32(cols, "log_softmax cols must be non-zero u32")?;
    let expected = rows
        .checked_mul(cols)
        .ok_or(CoreError::InvalidLayout("log_softmax overflow"))?;
    if logits.len() != expected {
        return Err(CoreError::InvalidLayout(
            "log_softmax input length mismatch",
        ));
    }
    if logits.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NumericalFault(
            "non-finite logit rejected in log_softmax_f32_rocm",
        ));
    }

    backend.ensure_dispatch_permitted(ExecutionChannel::PublicDispatch)?;
    let drv = backend.live_driver()?;
    let ordinal = backend.device_ordinal();
    let src = build_rocm_dense_kernels_source();
    let module =
        backend.get_or_load_module(ROCM_DENSE_MODULE_LABEL, &src, ROCM_DENSE_KERNEL_NAMES)?;

    let stream = HipStream::new(Arc::clone(drv), ordinal)?;
    let d_in = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, logits)?;
    let d_out = HipDeviceBuffer::alloc(Arc::clone(drv), ordinal, core::mem::size_of_val(logits))?;

    let op_res = (|| -> CoreResult<Vec<f32>> {
        let (mut pi, mut po, mut ru, mut cu) = (
            d_in.device_ptr_u64(),
            d_out.device_ptr_u64(),
            rows_u32,
            cols_u32,
        );
        let mut params: [*mut c_void; 4] = [
            (&raw mut pi).cast(),
            (&raw mut po).cast(),
            (&raw mut ru).cast(),
            (&raw mut cu).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_1d(rows_u32, 256, 0)?;
        // SAFETY: `params` matches `tv_rocm_log_softmax_f32`.
        let launch =
            unsafe { module.launch_timed("tv_rocm_log_softmax_f32", cfg, &stream, &mut params)? };
        let _ = backend.record_timed_launch("dense.log_softmax_f32", &launch);
        d_out.read_f32_vec(expected)
    })();

    let mut cleanup = Vec::new();
    if let Err(e) = d_out.close() {
        cleanup.push(e);
    }
    if let Err(e) = d_in.close() {
        cleanup.push(e);
    }
    if let Err(e) = stream.close() {
        cleanup.push(e);
    }
    combine_primary_and_cleanup(op_res, cleanup)
}

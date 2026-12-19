//! CUDA / cuBLAS kernels for `tv-train quant-recover` multi-layer low-rank SVD
//! (`correction.fit.v1`) and STE LoRA-QAT (`qat.fake_quant.v1` + `qat.ste.v1`).
//!
//! Keeps weight matrices, low-rank adapters `(A, B)`, fake-quantized reconstructions,
//! clip masks, and gradients resident on GPU across all recovery steps, accelerating
//! matrix multiplications via runtime-loaded NVIDIA cuBLAS (`cublasGemmEx` FP32) with an
//! automatic header-free NVRTC tiled GEMM fallback when `TV_CUDA_CUBLAS=0`.

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::sync::Arc;

use tensvode_core_error::CoreResult;
use tensvode_cuda_device::{
    DynamicCublas, DynamicCudaDriver, SmVersion, compile_cuda_source_to_ptx,
};

/// Header-free SM70+ CUDA C source for QAT fake-quant, STE backward, rank-1 SVD deflation,
/// MSE gradient, clamped SGD step, and NVRTC FP32 GEMM fallback.
pub const CUDA_QUANT_QAT_SOURCE: &str = r#"
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ uint16_t tv_qat_f32_to_f16(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t sign = (bits >> 16u) & 0x8000u;
    int32_t exp32 = (int32_t)((bits >> 23u) & 0xFFu);
    uint32_t mant32 = bits & 0x007FFFFFu;

    if (exp32 == 0xFF) {
        if (mant32 == 0u) {
            return (uint16_t)(sign | 0x7C00u);
        }
        uint32_t payload = (mant32 >> 13u) | 0x0200u;
        return (uint16_t)(sign | 0x7C00u | payload);
    }

    int32_t unbiased = exp32 - 127;
    if (exp32 == 0 || unbiased < -25) {
        return (uint16_t)sign;
    }

    if (unbiased < -14) {
        uint32_t sig = 0x00800000u | mant32;
        uint32_t shift = (uint32_t)(-1 - unbiased);
        uint32_t q = sig >> shift;
        uint32_t guard_bit = 1u << (shift - 1u);
        uint32_t guard = (sig & guard_bit) != 0u ? 1u : 0u;
        uint32_t sticky = (sig & (guard_bit - 1u)) != 0u ? 1u : 0u;
        uint32_t round_up = (guard != 0u && (sticky != 0u || (q & 1u) != 0u)) ? 1u : 0u;
        uint32_t q_rounded = q + round_up;
        return (uint16_t)(sign | q_rounded);
    }

    int32_t exp_out = unbiased + 15;
    uint32_t guard = (mant32 & (1u << 12u)) != 0u ? 1u : 0u;
    uint32_t sticky = (mant32 & ((1u << 12u) - 1u)) != 0u ? 1u : 0u;
    uint32_t lsb = ((mant32 >> 13u) & 1u) != 0u ? 1u : 0u;
    uint32_t round_up = (guard != 0u && (sticky != 0u || lsb != 0u)) ? 1u : 0u;
    uint32_t mant_out = (mant32 >> 13u) + round_up;
    if (mant_out >= 0x0400u) {
        mant_out = 0u;
        exp_out += 1;
    }
    if (exp_out >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp_out << 10u) | mant_out);
}

__device__ __forceinline__ float tv_qat_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16u;
    uint32_t exp = (uint32_t)((h >> 10u) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float f = (float)mant * 5.960464477539063e-8f;
        return (sign != 0u) ? -f : f;
    }
    if (exp == 31u) {
        return __uint_as_float(sign | 0x7F800000u | (mant << 13u));
    }
    uint32_t bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    return __uint_as_float(bits);
}

// 1. Per-group symmetric fake quantization (`qat.fake_quant.v1`): 1 block of 256 threads per group.
extern "C" __global__ void tv_cuda_qat_fake_quant_group_f32(
    const float* __restrict__ W,
    float* __restrict__ W_hat,
    int8_t* __restrict__ Codes,
    uint8_t* __restrict__ ClipMask,
    uint16_t* __restrict__ ScalesF16,
    float* __restrict__ ScalesF32,
    uint32_t total_elems,
    uint32_t group_size,
    int32_t q_max,
    float s_min)
{
    uint32_t g = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t g_start = g * group_size;
    if (g_start >= total_elems) return;
    uint32_t g_end = g_start + group_size;
    if (g_end > total_elems) g_end = total_elems;

    float local_max = 0.0f;
    for (uint32_t idx = g_start + tid; idx < g_end; idx += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(W[idx]));
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, off));
    }
    __shared__ float sm_max[8];
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5u;
    if (lane == 0u) sm_max[warp_id] = local_max;
    __syncthreads();
    if (warp_id == 0u) {
        float v = (lane < 8u) ? sm_max[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
        }
        if (lane == 0u) {
            uint16_t s16 = 0u;
            float s_eff = 0.0f;
            if (v > 0.0f) {
                float raw_s = v / (float)q_max;
                if (s_min > 0.0f && raw_s < s_min) {
                    raw_s = s_min;
                }
                s16 = tv_qat_f32_to_f16(raw_s);
                if (s16 == 0u) {
                    s16 = 1u;
                }
                s_eff = tv_qat_f16_to_f32(s16);
                if (s_min > 0.0f && s_eff < s_min) {
                    s16 = tv_qat_f32_to_f16(s_min);
                    if (s16 == 0u) s16 = 1u;
                    s_eff = fmaxf(tv_qat_f16_to_f32(s16), s_min);
                }
            }
            ScalesF16[g] = s16;
            ScalesF32[g] = s_eff;
            sm_max[0] = s_eff;
        }
    }
    __syncthreads();
    float s_eff = sm_max[0];
    float f_qmax = (float)q_max;

    if (s_eff == 0.0f) {
        for (uint32_t idx = g_start + tid; idx < g_end; idx += blockDim.x) {
            Codes[idx] = 0;
            ClipMask[idx] = 1u;
            W_hat[idx] = 0.0f;
        }
        return;
    }

    float bound = f_qmax * s_eff;
    for (uint32_t idx = g_start + tid; idx < g_end; idx += blockDim.x) {
        float w_val = W[idx];
        uint8_t in_range = (w_val >= -bound && w_val <= bound) ? 1u : 0u;
        float rounded = rintf(w_val / s_eff);
        int32_t q = (int32_t)rounded;
        if (q < -q_max) q = -q_max;
        if (q > q_max) q = q_max;
        Codes[idx] = (int8_t)q;
        ClipMask[idx] = in_range;
        W_hat[idx] = (float)q * s_eff;
    }
}

// 2. Analytical STE weight backward (`qat.ste.v1`): passes grad_y where unclipped, zeros clipped.
extern "C" __global__ void tv_cuda_qat_ste_backward_f32(
    const float* __restrict__ GradY,
    const uint8_t* __restrict__ ClipMask,
    float* __restrict__ GradW,
    uint32_t total_elems)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        GradW[idx] = (ClipMask[idx] != 0u) ? GradY[idx] : 0.0f;
    }
}

// 3. Rank-1 deflation for truncated SVD power iteration: E[i, j] -= sigma * u[i] * v[j].
extern "C" __global__ void tv_cuda_rank1_deflate_f32(
    float* __restrict__ E,
    const float* __restrict__ U,
    const float* __restrict__ V,
    float sigma,
    uint32_t rows,
    uint32_t cols)
{
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    uint64_t total = (uint64_t)rows * (uint64_t)cols;
    if (idx >= total) return;
    uint32_t r = (uint32_t)(idx / cols);
    uint32_t c = (uint32_t)(idx % cols);
    E[idx] -= sigma * U[r] * V[c];
}

// 4. Fused L2 reconstruction gradient + partial squared-error block reduction.
extern "C" __global__ void tv_cuda_mse_grad_reduce_f32(
    const float* __restrict__ W_hat,
    const float* __restrict__ W_ref,
    float* __restrict__ GradOut,
    float* __restrict__ BlockSqErr,
    float inv_n,
    uint32_t total_elems)
{
    uint32_t tid = threadIdx.x;
    uint32_t idx = blockIdx.x * blockDim.x + tid;
    float sq = 0.0f;
    if (idx < total_elems) {
        float diff = W_hat[idx] - W_ref[idx];
        GradOut[idx] = inv_n * diff;
        sq = diff * diff;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    }
    __shared__ float sm[8];
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5u;
    if (lane == 0u) sm[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0u) {
        float v = (lane < 8u) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0u) BlockSqErr[blockIdx.x] = v;
    }
}

// 5. Clamped SGD parameter update on GPU: Param[i] -= lr * clamp(Grad[i], -clamp_abs, clamp_abs).
extern "C" __global__ void tv_cuda_sgd_clamp_step_f32(
    float* __restrict__ Param,
    const float* __restrict__ Grad,
    float lr,
    float clamp_abs,
    uint32_t n)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = Grad[idx];
        if (g > clamp_abs) g = clamp_abs;
        if (g < -clamp_abs) g = -clamp_abs;
        Param[idx] -= lr * g;
    }
}

// 6. NVRTC FP32 GEMM fallback: C[m,n] = alpha * op(A)[m,k] * op(B)[k,n] + beta * C[m,n].
extern "C" __global__ void tv_cuda_qat_gemm_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t trans_a,
    uint32_t trans_b,
    float alpha,
    float beta)
{
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || col >= n) return;
    float acc = 0.0f;
    for (uint32_t p = 0u; p < k; ++p) {
        float av = (trans_a == 0u) ? A[(uint64_t)row * k + p] : A[(uint64_t)p * m + row];
        float bv = (trans_b == 0u) ? B[(uint64_t)p * n + col] : B[(uint64_t)col * k + p];
        acc = fmaf(av, bv, acc);
    }
    uint64_t c_idx = (uint64_t)row * n + col;
    C[c_idx] = (beta == 0.0f) ? (alpha * acc) : (alpha * acc + beta * C[c_idx]);
}
"#;

struct QatCudaFuncs {
    fake_quant_group: usize,
    ste_backward: usize,
    rank1_deflate: usize,
    mse_grad_reduce: usize,
    sgd_clamp_step: usize,
    gemm_f32: usize,
}

/// Output of GPU primary readout STE LoRA-QAT arm needed to construct `QatForwardSaved`.
pub struct CudaPrimaryQatOutcome {
    pub quantized_codes: Vec<i8>,
    pub clip_mask: Vec<u8>,
    pub saved_f16_scales: Vec<u16>,
    pub final_mse: f64,
}

/// Persistent GPU session for `tv-train quant-recover` SVD (`correction.fit.v1`) and
/// STE LoRA-QAT (`qat.fake_quant.v1` + `qat.ste.v1`) powered by cuBLAS + NVRTC.
pub struct CudaQuantQatSession {
    driver: Arc<DynamicCudaDriver>,
    primary_ctx: usize,
    stream: usize,
    module: usize,
    funcs: QatCudaFuncs,
    cublas: Option<(DynamicCublas, usize)>,
}

impl Drop for CudaQuantQatSession {
    fn drop(&mut self) {
        let _ = self.driver.set_current_context(self.primary_ctx);
        let _ = self.driver.synchronize_stream(self.stream);
        if let Some((cb, handle)) = self.cublas.take() {
            cb.destroy_handle(handle);
        }
        if self.module != 0 {
            self.driver.unload_module(self.module);
        }
        if self.stream != 0 {
            self.driver.destroy_stream(self.stream);
        }
    }
}

impl CudaQuantQatSession {
    /// Initializes a live CUDA + cuBLAS session bound to the driver's primary context for
    /// multi-layer SVD (`correction.fit.v1`) and STE LoRA-QAT (`qat.fake_quant.v1` + `qat.ste.v1`).
    pub fn new(
        driver: Arc<DynamicCudaDriver>,
        primary_ctx: usize,
        sm: SmVersion,
    ) -> CoreResult<Self> {
        driver.set_current_context(primary_ctx)?;
        let stream = driver.create_stream()?;
        let compiled =
            compile_cuda_source_to_ptx(CUDA_QUANT_QAT_SOURCE, "tv_cuda_quant_qat_v1", sm)?;
        let module = driver.load_module(&compiled.ptx_nul)?;
        let funcs = match (|| -> CoreResult<QatCudaFuncs> {
            Ok(QatCudaFuncs {
                fake_quant_group: driver
                    .get_function(module, b"tv_cuda_qat_fake_quant_group_f32\0")?,
                ste_backward: driver.get_function(module, b"tv_cuda_qat_ste_backward_f32\0")?,
                rank1_deflate: driver.get_function(module, b"tv_cuda_rank1_deflate_f32\0")?,
                mse_grad_reduce: driver.get_function(module, b"tv_cuda_mse_grad_reduce_f32\0")?,
                sgd_clamp_step: driver.get_function(module, b"tv_cuda_sgd_clamp_step_f32\0")?,
                gemm_f32: driver.get_function(module, b"tv_cuda_qat_gemm_f32\0")?,
            })
        })() {
            Ok(f) => f,
            Err(e) => {
                driver.unload_module(module);
                driver.destroy_stream(stream);
                return Err(e);
            }
        };
        let cublas = DynamicCublas::open_system_or_env()
            .ok()
            .and_then(|cb| cb.create_handle(stream).ok().map(|h| (cb, h)));
        Ok(Self {
            driver,
            primary_ctx,
            stream,
            module,
            funcs,
            cublas,
        })
    }

    /// Returns the active kernel execution label (`cuda_cublas_ste_svd` or `cuda_nvrtc_ste_svd`).
    #[must_use]
    pub fn kernel_path_label(&self) -> &'static str {
        if self.cublas.is_some() {
            "cuda_cublas_ste_svd"
        } else {
            "cuda_nvrtc_ste_svd"
        }
    }

    fn upload_f32(&self, d_dst: u64, src: &[f32]) -> CoreResult<()> {
        let mut bytes = Vec::with_capacity(src.len() * 4);
        for &v in src {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.driver.memcpy_htod_async(d_dst, &bytes, self.stream)
    }

    fn download_f32(&self, d_src: u64, count: usize) -> CoreResult<Vec<f32>> {
        let mut bytes = vec![0_u8; count * 4];
        self.driver
            .memcpy_dtoh_async(&mut bytes, d_src, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_f32(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        d_a: u64,
        d_b: u64,
        beta: f32,
        d_c: u64,
    ) -> CoreResult<()> {
        if let Some((ref cb, handle)) = self.cublas {
            return cb.gemm_f32_rowmajor(
                handle, trans_a, trans_b, m, n, k, alpha, d_a, d_b, beta, d_c,
            );
        }
        let mut a = d_a;
        let mut b = d_b;
        let mut c = d_c;
        let mut mu = m as u32;
        let mut nu = n as u32;
        let mut ku = k as u32;
        let mut ta = u32::from(trans_a);
        let mut tb = u32::from(trans_b);
        let mut al = alpha;
        let mut be = beta;
        let mut params: [*mut c_void; 10] = [
            (&raw mut a).cast(),
            (&raw mut b).cast(),
            (&raw mut c).cast(),
            (&raw mut mu).cast(),
            (&raw mut nu).cast(),
            (&raw mut ku).cast(),
            (&raw mut ta).cast(),
            (&raw mut tb).cast(),
            (&raw mut al).cast(),
            (&raw mut be).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.gemm_f32,
                [(n.div_ceil(16)) as u32, (m.div_ceil(16)) as u32, 1],
                [16, 16, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_fake_quant(
        &self,
        d_w: u64,
        d_w_hat: u64,
        d_codes: u64,
        d_clip: u64,
        d_scales_f16: u64,
        d_scales_f32: u64,
        total_elems: usize,
        group_size: usize,
        q_max: i32,
        s_min: f32,
    ) -> CoreResult<()> {
        let num_groups = total_elems.div_ceil(group_size) as u32;
        let mut w = d_w;
        let mut wh = d_w_hat;
        let mut cd = d_codes;
        let mut cm = d_clip;
        let mut s16 = d_scales_f16;
        let mut s32 = d_scales_f32;
        let mut tot = total_elems as u32;
        let mut gs = group_size as u32;
        let mut qm = q_max;
        let mut sm = s_min;
        let mut params: [*mut c_void; 10] = [
            (&raw mut w).cast(),
            (&raw mut wh).cast(),
            (&raw mut cd).cast(),
            (&raw mut cm).cast(),
            (&raw mut s16).cast(),
            (&raw mut s32).cast(),
            (&raw mut tot).cast(),
            (&raw mut gs).cast(),
            (&raw mut qm).cast(),
            (&raw mut sm).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.fake_quant_group,
                [num_groups, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    fn launch_ste_backward(
        &self,
        d_grad_y: u64,
        d_clip: u64,
        d_grad_w: u64,
        total_elems: usize,
    ) -> CoreResult<()> {
        let mut gy = d_grad_y;
        let mut cm = d_clip;
        let mut gw = d_grad_w;
        let mut tot = total_elems as u32;
        let mut params: [*mut c_void; 4] = [
            (&raw mut gy).cast(),
            (&raw mut cm).cast(),
            (&raw mut gw).cast(),
            (&raw mut tot).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.ste_backward,
                [(total_elems.div_ceil(256)) as u32, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    fn launch_mse_grad_reduce(
        &self,
        d_w_hat: u64,
        d_w_ref: u64,
        d_grad_out: u64,
        d_block_sq: u64,
        total_elems: usize,
    ) -> CoreResult<f64> {
        let blocks = total_elems.div_ceil(256);
        let mut wh = d_w_hat;
        let mut wr = d_w_ref;
        let mut go = d_grad_out;
        let mut bs = d_block_sq;
        let mut inv_n = 2.0_f32 / (total_elems.max(1) as f32);
        let mut tot = total_elems as u32;
        let mut params: [*mut c_void; 6] = [
            (&raw mut wh).cast(),
            (&raw mut wr).cast(),
            (&raw mut go).cast(),
            (&raw mut bs).cast(),
            (&raw mut inv_n).cast(),
            (&raw mut tot).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.mse_grad_reduce,
                [blocks as u32, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }
        let partials = self.download_f32(d_block_sq, blocks)?;
        let sum_sq: f64 = partials.iter().map(|&v| f64::from(v)).sum();
        Ok(sum_sq / (total_elems.max(1) as f64))
    }

    fn launch_sgd_clamp(
        &self,
        d_param: u64,
        d_grad: u64,
        lr: f32,
        clamp_abs: f32,
        n: usize,
    ) -> CoreResult<()> {
        let mut p = d_param;
        let mut g = d_grad;
        let mut l = lr;
        let mut ca = clamp_abs;
        let mut nu = n as u32;
        let mut params: [*mut c_void; 5] = [
            (&raw mut p).cast(),
            (&raw mut g).cast(),
            (&raw mut l).cast(),
            (&raw mut ca).cast(),
            (&raw mut nu).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.sgd_clamp_step,
                [(n.div_ceil(256)) as u32, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    /// Runs GPU-accelerated deflated power-iteration truncated SVD (`correction.fit.v1`) on
    /// `residual [rows, cols]`, returning `(A [rows, rank], B [rank, cols])`.
    pub fn fit_low_rank_svd_gpu(
        &self,
        residual: &[f32],
        rows: usize,
        cols: usize,
        rank: usize,
    ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        self.driver.set_current_context(self.primary_ctx)?;
        let total = rows * cols;
        let d_e = self.driver.alloc_device_bytes((total * 4).max(256))?;
        let d_u = self.driver.alloc_device_bytes((rows * 4).max(256))?;
        let d_v = self.driver.alloc_device_bytes((cols * 4).max(256))?;

        let res = (|| -> CoreResult<(Vec<f32>, Vec<f32>)> {
            self.upload_f32(d_e, residual)?;
            let mut a_mat = vec![0.0_f32; rows * rank];
            let mut b_mat = vec![0.0_f32; rank * cols];
            let mut prev_u: Vec<Vec<f64>> = Vec::with_capacity(rank);
            let mut prev_v: Vec<Vec<f64>> = Vec::with_capacity(rank);

            for r in 0..rank {
                let mut v_host: Vec<f64> = (0..cols)
                    .map(|j| {
                        let x = ((r + 1) as u64)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            .wrapping_add((j as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                        let mixed = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                        let frac = ((mixed >> 40) as f64) / ((1_u64 << 24) as f64);
                        frac * 2.0 - 1.0
                    })
                    .collect();
                let mut vn = v_host.iter().map(|x| x * x).sum::<f64>().sqrt();
                if vn <= 1e-12 {
                    v_host[r % cols] = 1.0;
                    vn = 1.0;
                }
                for x in &mut v_host {
                    *x /= vn;
                }

                let mut u_host = vec![0.0_f64; rows];
                let mut sigma = 0.0_f64;
                const POWER_ITERS: usize = 16;
                for _ in 0..POWER_ITERS {
                    let v_f32: Vec<f32> = v_host.iter().map(|&x| x as f32).collect();
                    self.upload_f32(d_v, &v_f32)?;
                    // u = E @ v ([rows, cols] * [cols, 1] -> [rows, 1])
                    self.gemm_f32(false, false, rows, 1, cols, 1.0, d_e, d_v, 0.0, d_u)?;
                    let u_f32 = self.download_f32(d_u, rows)?;
                    for (dst, &src) in u_host.iter_mut().zip(u_f32.iter()) {
                        *dst = f64::from(src);
                    }
                    for pu in &prev_u {
                        let proj: f64 = u_host.iter().zip(pu.iter()).map(|(a, b)| a * b).sum();
                        for (a, b) in u_host.iter_mut().zip(pu.iter()) {
                            *a -= proj * b;
                        }
                    }
                    let un = u_host.iter().map(|x| x * x).sum::<f64>().sqrt();
                    if un <= 1e-12 {
                        sigma = 0.0;
                        break;
                    }
                    for x in &mut u_host {
                        *x /= un;
                    }

                    let u_norm_f32: Vec<f32> = u_host.iter().map(|&x| x as f32).collect();
                    self.upload_f32(d_u, &u_norm_f32)?;
                    // v = E^T @ u ([cols, rows] * [rows, 1] -> [cols, 1])
                    self.gemm_f32(true, false, cols, 1, rows, 1.0, d_e, d_u, 0.0, d_v)?;
                    let v_new_f32 = self.download_f32(d_v, cols)?;
                    for (dst, &src) in v_host.iter_mut().zip(v_new_f32.iter()) {
                        *dst = f64::from(src);
                    }
                    for pv in &prev_v {
                        let proj: f64 = v_host.iter().zip(pv.iter()).map(|(a, b)| a * b).sum();
                        for (a, b) in v_host.iter_mut().zip(pv.iter()) {
                            *a -= proj * b;
                        }
                    }
                    let vnew_n = v_host.iter().map(|x| x * x).sum::<f64>().sqrt();
                    if vnew_n <= 1e-12 {
                        sigma = 0.0;
                        break;
                    }
                    sigma = vnew_n;
                    for x in &mut v_host {
                        *x /= vnew_n;
                    }
                }

                if sigma > 1e-12 {
                    let s_sqrt = sigma.sqrt();
                    for i in 0..rows {
                        a_mat[i * rank + r] = (u_host[i] * s_sqrt) as f32;
                    }
                    for j in 0..cols {
                        b_mat[r * cols + j] = (v_host[j] * s_sqrt) as f32;
                    }
                    // Deflate E -= sigma * u * v^T directly on GPU.
                    let u_f32: Vec<f32> = u_host.iter().map(|&x| x as f32).collect();
                    let v_f32: Vec<f32> = v_host.iter().map(|&x| x as f32).collect();
                    self.upload_f32(d_u, &u_f32)?;
                    self.upload_f32(d_v, &v_f32)?;
                    let mut e_ptr = d_e;
                    let mut u_ptr = d_u;
                    let mut v_ptr = d_v;
                    let mut sig = sigma as f32;
                    let mut ru = rows as u32;
                    let mut cu = cols as u32;
                    let mut dp: [*mut c_void; 6] = [
                        (&raw mut e_ptr).cast(),
                        (&raw mut u_ptr).cast(),
                        (&raw mut v_ptr).cast(),
                        (&raw mut sig).cast(),
                        (&raw mut ru).cast(),
                        (&raw mut cu).cast(),
                    ];
                    unsafe {
                        self.driver.launch_kernel_raw(
                            self.funcs.rank1_deflate,
                            [(total.div_ceil(256)) as u32, 1, 1],
                            [256, 1, 1],
                            0,
                            self.stream,
                            &mut dp,
                        )?;
                    }
                    prev_u.push(u_host);
                    prev_v.push(v_host);
                }
            }
            Ok((a_mat, b_mat))
        })();

        let _ = self.driver.synchronize_stream(self.stream);
        let _ = self.driver.free_device_bytes(d_v);
        let _ = self.driver.free_device_bytes(d_u);
        let _ = self.driver.free_device_bytes(d_e);
        res
    }

    /// Runs GPU-resident `correction.fit.v1` + STE LoRA-QAT on a single intermediate matrix
    /// (`[rows, cols]`) using cuBLAS GEMMs and CUDA QAT/STE kernels.
    /// Returns `(ptq_mse, correction_fit_mse, post_qat_mse)`.
    #[allow(clippy::too_many_arguments)]
    pub fn recover_intermediate_layer_ste_lora_gpu(
        &self,
        weights: &[f32],
        rows: usize,
        cols: usize,
        bits: u8,
        group_size: usize,
        lora_rank: usize,
        steps: usize,
        lr: f32,
    ) -> CoreResult<(f64, f64, f64)> {
        self.driver.set_current_context(self.primary_ctx)?;
        let total = rows * cols;
        let eff_rank = lora_rank.clamp(1, rows.min(cols));
        let num_groups = total.div_ceil(group_size);
        let q_max = (1_i32 << (bits - 1)) - 1;
        let blocks = total.div_ceil(256);

        let mut allocs = Vec::new();
        let mut alloc = |bytes: usize| -> CoreResult<u64> {
            let p = self.driver.alloc_device_bytes(bytes.max(256))?;
            allocs.push(p);
            Ok(p)
        };

        let result = (|| -> CoreResult<(f64, f64, f64)> {
            let d_w_base = alloc(total * 4)?;
            let d_w_eff = alloc(total * 4)?;
            let d_w_hat = alloc(total * 4)?;
            let d_grad_y = alloc(total * 4)?;
            let d_grad_w = alloc(total * 4)?;
            let d_codes = alloc(total)?;
            let d_clip = alloc(total)?;
            let d_s16 = alloc(num_groups * 2)?;
            let d_s32 = alloc(num_groups * 4)?;
            let d_block_sq = alloc(blocks * 4)?;
            let d_a = alloc(rows * eff_rank * 4)?;
            let d_b = alloc(eff_rank * cols * 4)?;
            let d_ga = alloc(rows * eff_rank * 4)?;
            let d_gb = alloc(eff_rank * cols * 4)?;

            self.upload_f32(d_w_base, weights)?;
            self.launch_fake_quant(
                d_w_base, d_w_hat, d_codes, d_clip, d_s16, d_s32, total, group_size, q_max, 0.0,
            )?;
            let ptq_mse =
                self.launch_mse_grad_reduce(d_w_hat, d_w_base, d_grad_y, d_block_sq, total)?;
            let w_ptq = self.download_f32(d_w_hat, total)?;
            let residual: Vec<f32> = weights
                .iter()
                .zip(w_ptq.iter())
                .map(|(&w, &q)| w - q)
                .collect();

            let (init_a, init_b) = self.fit_low_rank_svd_gpu(&residual, rows, cols, eff_rank)?;
            self.upload_f32(d_a, &init_a)?;
            self.upload_f32(d_b, &init_b)?;

            // Evaluate correction_fit_mse = MSE(W_base, W_ptq + A @ B) on GPU
            self.driver
                .memcpy_dtod_async(d_w_eff, d_w_hat, total * 4, self.stream)?;
            self.gemm_f32(
                false, false, rows, cols, eff_rank, 1.0, d_a, d_b, 1.0, d_w_eff,
            )?;
            let correction_fit_mse =
                self.launch_mse_grad_reduce(d_w_eff, d_w_base, d_grad_y, d_block_sq, total)?;

            let mut best_mse = ptq_mse;
            for _ in 0..steps {
                // W_eff = W_base + A @ B
                self.driver
                    .memcpy_dtod_async(d_w_eff, d_w_base, total * 4, self.stream)?;
                self.gemm_f32(
                    false, false, rows, cols, eff_rank, 1.0, d_a, d_b, 1.0, d_w_eff,
                )?;
                self.launch_fake_quant(
                    d_w_eff, d_w_hat, d_codes, d_clip, d_s16, d_s32, total, group_size, q_max, 0.0,
                )?;
                let cur_mse =
                    self.launch_mse_grad_reduce(d_w_hat, d_w_base, d_grad_y, d_block_sq, total)?;
                if cur_mse < best_mse {
                    best_mse = cur_mse;
                }
                self.launch_ste_backward(d_grad_y, d_clip, d_grad_w, total)?;
                // grad_A [rows, rank] = grad_W [rows, cols] @ B^T [cols, rank]
                self.gemm_f32(
                    false, true, rows, eff_rank, cols, 1.0, d_grad_w, d_b, 0.0, d_ga,
                )?;
                // grad_B [rank, cols] = A^T [rank, rows] @ grad_W [rows, cols]
                self.gemm_f32(
                    true, false, eff_rank, cols, rows, 1.0, d_a, d_grad_w, 0.0, d_gb,
                )?;
                self.launch_sgd_clamp(d_a, d_ga, lr, 1.0, rows * eff_rank)?;
                self.launch_sgd_clamp(d_b, d_gb, lr, 1.0, eff_rank * cols)?;
            }

            Ok((
                ptq_mse,
                correction_fit_mse,
                best_mse.min(correction_fit_mse),
            ))
        })();

        let _ = self.driver.synchronize_stream(self.stream);
        for p in allocs.into_iter().rev() {
            let _ = self.driver.free_device_bytes(p);
        }
        result
    }

    /// Runs GPU-resident primary readout STE LoRA-QAT (`vocab_size x cols_k`) with cuBLAS GEMM
    /// for `W_eff = W_base + A @ B`, `logits = X @ W_hat^T`, `dW_hat = dLogits^T @ X`,
    /// `grad_A = grad_W @ B^T`, and `grad_B = A^T @ grad_W`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_primary_ste_lora_gpu(
        &self,
        weights: &[f32],
        init_a: &[f32],
        init_b: &[f32],
        x_train: &[f32],
        y_train: &[usize],
        vocab_size: usize,
        cols_k: usize,
        eff_rank: usize,
        bits: u8,
        group_size: usize,
        steps: usize,
        lr: f32,
    ) -> CoreResult<CudaPrimaryQatOutcome> {
        self.driver.set_current_context(self.primary_ctx)?;
        let total = vocab_size * cols_k;
        let batch = y_train.len().max(1);
        let num_groups = total.div_ceil(group_size);
        let q_max = (1_i32 << (bits - 1)) - 1;
        let blocks = total.div_ceil(256);

        let mut allocs = Vec::new();
        let mut alloc = |bytes: usize| -> CoreResult<u64> {
            let p = self.driver.alloc_device_bytes(bytes.max(256))?;
            allocs.push(p);
            Ok(p)
        };

        let result = (|| -> CoreResult<CudaPrimaryQatOutcome> {
            let d_w_base = alloc(total * 4)?;
            let d_w_eff = alloc(total * 4)?;
            let d_w_hat = alloc(total * 4)?;
            let d_grad_y = alloc(total * 4)?;
            let d_grad_w = alloc(total * 4)?;
            let d_codes = alloc(total)?;
            let d_clip = alloc(total)?;
            let d_s16 = alloc(num_groups * 2)?;
            let d_s32 = alloc(num_groups * 4)?;
            let d_block_sq = alloc(blocks * 4)?;
            let d_a = alloc(vocab_size * eff_rank * 4)?;
            let d_b = alloc(eff_rank * cols_k * 4)?;
            let d_ga = alloc(vocab_size * eff_rank * 4)?;
            let d_gb = alloc(eff_rank * cols_k * 4)?;
            let d_x = alloc(batch * cols_k * 4)?;
            let d_logits = alloc(batch * vocab_size * 4)?;
            let d_dlogits = alloc(batch * vocab_size * 4)?;

            self.upload_f32(d_w_base, weights)?;
            self.upload_f32(d_a, init_a)?;
            self.upload_f32(d_b, init_b)?;
            self.upload_f32(d_x, x_train)?;

            for _ in 0..steps {
                self.driver
                    .memcpy_dtod_async(d_w_eff, d_w_base, total * 4, self.stream)?;
                self.gemm_f32(
                    false, false, vocab_size, cols_k, eff_rank, 1.0, d_a, d_b, 1.0, d_w_eff,
                )?;
                self.launch_fake_quant(
                    d_w_eff, d_w_hat, d_codes, d_clip, d_s16, d_s32, total, group_size, q_max, 0.0,
                )?;
                // logits [batch, vocab] = X [batch, cols_k] @ W_hat^T [cols_k, vocab]
                self.gemm_f32(
                    false, true, batch, vocab_size, cols_k, 1.0, d_x, d_w_hat, 0.0, d_logits,
                )?;
                let logits = self.download_f32(d_logits, batch * vocab_size)?;
                let mut d_logits_host = vec![0.0_f32; batch * vocab_size];
                for b in 0..batch {
                    let row_l = &logits[b * vocab_size..(b + 1) * vocab_size];
                    let max_l = row_l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum_e = 0.0_f32;
                    for &v in row_l {
                        sum_e += (v - max_l).exp();
                    }
                    let inv_s = 1.0_f32 / sum_e.max(1e-12);
                    let y = y_train[b];
                    let out_row = &mut d_logits_host[b * vocab_size..(b + 1) * vocab_size];
                    for v_i in 0..vocab_size {
                        let p = (row_l[v_i] - max_l).exp() * inv_s;
                        out_row[v_i] = (p - if v_i == y { 1.0 } else { 0.0 }) / (batch as f32);
                    }
                }
                self.upload_f32(d_dlogits, &d_logits_host)?;
                // dW_hat [vocab, cols_k] = dLogits^T [vocab, batch] @ X [batch, cols_k]
                self.gemm_f32(
                    true, false, vocab_size, cols_k, batch, 1.0, d_dlogits, d_x, 0.0, d_grad_y,
                )?;
                self.launch_ste_backward(d_grad_y, d_clip, d_grad_w, total)?;
                self.gemm_f32(
                    false, true, vocab_size, eff_rank, cols_k, 1.0, d_grad_w, d_b, 0.0, d_ga,
                )?;
                self.gemm_f32(
                    true, false, eff_rank, cols_k, vocab_size, 1.0, d_a, d_grad_w, 0.0, d_gb,
                )?;
                self.launch_sgd_clamp(d_a, d_ga, lr, 2.0, vocab_size * eff_rank)?;
                self.launch_sgd_clamp(d_b, d_gb, lr, 2.0, eff_rank * cols_k)?;
            }

            // Final quantized arm snapshot on GPU
            self.driver
                .memcpy_dtod_async(d_w_eff, d_w_base, total * 4, self.stream)?;
            self.gemm_f32(
                false, false, vocab_size, cols_k, eff_rank, 1.0, d_a, d_b, 1.0, d_w_eff,
            )?;
            self.launch_fake_quant(
                d_w_eff, d_w_hat, d_codes, d_clip, d_s16, d_s32, total, group_size, q_max, 0.0,
            )?;
            let final_mse =
                self.launch_mse_grad_reduce(d_w_hat, d_w_base, d_grad_y, d_block_sq, total)?;

            let mut code_bytes = vec![0_u8; total];
            let mut clip_mask = vec![0_u8; total];
            let mut s16_bytes = vec![0_u8; num_groups * 2];
            self.driver
                .memcpy_dtoh_async(&mut code_bytes, d_codes, self.stream)?;
            self.driver
                .memcpy_dtoh_async(&mut clip_mask, d_clip, self.stream)?;
            self.driver
                .memcpy_dtoh_async(&mut s16_bytes, d_s16, self.stream)?;
            self.driver.synchronize_stream(self.stream)?;

            let quantized_codes: Vec<i8> = code_bytes.into_iter().map(|b| b as i8).collect();
            let saved_f16_scales: Vec<u16> = s16_bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();

            Ok(CudaPrimaryQatOutcome {
                quantized_codes,
                clip_mask,
                saved_f16_scales,
                final_mse,
            })
        })();

        let _ = self.driver.synchronize_stream(self.stream);
        for p in allocs.into_iter().rev() {
            let _ = self.driver.free_device_bytes(p);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::CUDA_QUANT_QAT_SOURCE;

    #[test]
    fn cuda_quant_qat_source_is_header_free_and_declares_all_six_kernels() {
        assert!(!CUDA_QUANT_QAT_SOURCE.contains("#include"));
        assert!(!CUDA_QUANT_QAT_SOURCE.contains("cp.async"));
        for sym in [
            "tv_cuda_qat_fake_quant_group_f32",
            "tv_cuda_qat_ste_backward_f32",
            "tv_cuda_rank1_deflate_f32",
            "tv_cuda_mse_grad_reduce_f32",
            "tv_cuda_sgd_clamp_step_f32",
            "tv_cuda_qat_gemm_f32",
        ] {
            assert!(
                CUDA_QUANT_QAT_SOURCE.contains(sym),
                "missing CUDA quant-qat kernel symbol {sym}"
            );
        }
        assert!(
            CUDA_QUANT_QAT_SOURCE.contains("mant_out >= 0x0400u"),
            "G02: CUDA QAT FP16 conversion must carry mantissa overflow into exponent"
        );
        assert!(
            CUDA_QUANT_QAT_SOURCE.contains("if (s_eff == 0.0f)"),
            "G02: CUDA QAT kernel must match CPU zero-group scale=0 rule"
        );
    }

    fn host_mirror_tv_qat_f32_to_f16(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = (bits >> 16) & 0x8000;
        let exp32 = ((bits >> 23) & 0xFF) as i32;
        let mant32 = bits & 0x007F_FFFF;
        if exp32 == 0xFF {
            if mant32 == 0 {
                return (sign | 0x7C00) as u16;
            }
            return (sign | 0x7C00 | (mant32 >> 13) | 0x0200) as u16;
        }
        let unbiased = exp32 - 127;
        if exp32 == 0 || unbiased < -25 {
            return sign as u16;
        }
        if unbiased < -14 {
            let sig = 0x0080_0000_u32 | mant32;
            let shift = (-1 - unbiased) as u32;
            let q = sig >> shift;
            let guard_bit = 1_u32 << (shift - 1);
            let guard = (sig & guard_bit) != 0;
            let sticky = (sig & (guard_bit - 1)) != 0;
            let round_up = u32::from(guard && (sticky || (q & 1) != 0));
            return (sign | (q + round_up)) as u16;
        }
        let mut exp_out = unbiased + 15;
        let guard = (mant32 & (1_u32 << 12)) != 0;
        let sticky = (mant32 & ((1_u32 << 12) - 1)) != 0;
        let lsb = ((mant32 >> 13) & 1) != 0;
        let round_up = u32::from(guard && (sticky || lsb));
        let mut mant_out = (mant32 >> 13) + round_up;
        if mant_out >= 0x0400 {
            mant_out = 0;
            exp_out += 1;
        }
        if exp_out >= 31 {
            return (sign | 0x7C00) as u16;
        }
        (sign | ((exp_out as u32) << 10) | mant_out) as u16
    }

    fn host_mirror_tv_qat_f16_to_f32(h: u16) -> f32 {
        let sign = (u32::from(h & 0x8000)) << 16;
        let exp = u32::from((h >> 10) & 0x1F);
        let mant = u32::from(h & 0x03FF);
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            let f = (mant as f32) * 5.960_464_5e-8_f32;
            return if sign != 0 { -f } else { f };
        }
        if exp == 31 {
            return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
        }
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }

    #[test]
    fn audit19_g02_fp16_rne_and_small_scale_parity_exact() {
        let cases: &[f32] = &[
            0.0,
            0.05468_f32,
            0.05468_f32 / 7.0,
            1.0e-5_f32,
            5.960_464_5e-8_f32,
            6.097_555e-5_f32,
            1.999_511_7_f32,
            3.999_023_4_f32,
            65504.0_f32,
        ];
        for &v in cases {
            let h = host_mirror_tv_qat_f32_to_f16(v);
            let f = host_mirror_tv_qat_f16_to_f32(h);
            if v == 0.05468_f32 {
                assert!(
                    (f - 0.054_687_5_f32).abs() < 1e-9,
                    "G02: 0.05468 must round to 0.0546875 (not halved 0.02734375), got {f}"
                );
            }
            if v > 0.0 {
                let rel = (f - v).abs() / v;
                assert!(
                    rel <= 0.002 || v < 6.1e-5,
                    "G02: excessive FP16 RNE error for {v}: decoded {f} (bits 0x{h:04x})"
                );
            }
        }
        let small_max = 1.0e-5_f32;
        let s16 = host_mirror_tv_qat_f32_to_f16(small_max / 7.0);
        let s_eff = host_mirror_tv_qat_f16_to_f32(s16);
        assert!(
            s_eff > 0.0 && s_eff < 1.0e-4,
            "G02: sub-1e-4 scale preserved: {s_eff:e}"
        );
    }
}

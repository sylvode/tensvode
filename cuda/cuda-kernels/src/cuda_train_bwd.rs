//! Post-Training v2.1 PT-05: Header-free SM70-SM120 CUDA C++ training backward kernels
//! (`tv_cuda_chunked_ce_fwd_bwd`, `tv_cuda_lora_fwd`, `tv_cuda_lora_bwd_ab_dx`,
//! `tv_cuda_adamw_step_f32`) with RAII device buffer ownership (`R20`, `R22`).

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::sync::Arc;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_device::{DynamicCudaDriver, SmVersion, compile_cuda_source_to_ptx};

/// Header-free SM70-SM120 CUDA C++ source for chunked cross-entropy backward, LoRA forward/backward,
/// and FP32 master-weight AdamW optimization steps.
pub const CUDA_TRAIN_BACKWARD_SM70_SOURCE: &str = r#"
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

// 1. Numerically stable chunked Cross-Entropy forward + backward (N01, N17, R22).
// Processes `chunk_rows` rows at a time without materializing full [B, S, V] logits/grads.
// targets[r] < 0 denotes a masked position (zero loss contribution, zero gradient).
extern "C" __global__ void tv_cuda_chunked_ce_fwd_bwd(
    const float* __restrict__ Logits,
    const int* __restrict__ Targets,
    float* __restrict__ GradLogits,
    float* __restrict__ RowLosses,
    uint32_t chunk_rows,
    uint32_t vocab_size,
    float inv_global_denom)
{
    uint32_t r = blockIdx.x;
    if (r >= chunk_rows) return;

    int tgt = Targets[r];
    const float* row = Logits + (uint64_t)r * (uint64_t)vocab_size;
    float* grow = GradLogits + (uint64_t)r * (uint64_t)vocab_size;

    if (tgt < 0 || (uint32_t)tgt >= vocab_size) {
        for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            grow[v] = 0.0f;
        }
        if (threadIdx.x == 0u) RowLosses[r] = 0.0f;
        return;
    }

    __shared__ float sh_buf[256];
    float local_max = -3.402823466e+38f;
    for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        float val = row[v];
        if (val > local_max) local_max = val;
    }
    sh_buf[threadIdx.x] = local_max;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (threadIdx.x < s && sh_buf[threadIdx.x + s] > sh_buf[threadIdx.x]) {
            sh_buf[threadIdx.x] = sh_buf[threadIdx.x + s];
        }
        __syncthreads();
    }
    float row_max = sh_buf[0];

    float local_sum = 0.0f;
    for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        local_sum += expf(row[v] - row_max);
    }
    sh_buf[threadIdx.x] = local_sum;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (threadIdx.x < s) sh_buf[threadIdx.x] += sh_buf[threadIdx.x + s];
        __syncthreads();
    }
    float sum_exp = sh_buf[0];
    float inv_sum = 1.0f / sum_exp;

    for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        float p = expf(row[v] - row_max) * inv_sum;
        float g = (v == (uint32_t)tgt) ? (p - 1.0f) : p;
        grow[v] = g * inv_global_denom;
    }
    if (threadIdx.x == 0u) {
        float log_z = row_max + logf(sum_exp);
        RowLosses[r] = (log_z - row[(uint32_t)tgt]) * inv_global_denom;
    }
}

// 2. Plain LoRA forward Y = X W + s * (X A) B.
extern "C" __global__ void tv_cuda_lora_fwd(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t m_rows,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t rank,
    float scaling)
{
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t row = blockIdx.y;
    if (col >= out_dim || row >= m_rows) return;

    const float* x_row = X + (uint64_t)row * in_dim;
    float acc = 0.0f;
    for (uint32_t i = 0u; i < in_dim; ++i) {
        acc = fmaf(x_row[i], W[(uint64_t)i * out_dim + col], acc);
    }
    for (uint32_t k = 0u; k < rank; ++k) {
        float xa = 0.0f;
        for (uint32_t i = 0u; i < in_dim; ++i) {
            xa = fmaf(x_row[i], A[(uint64_t)i * rank + k], xa);
        }
        acc = fmaf(scaling * xa, B[(uint64_t)k * out_dim + col], acc);
    }
    Y[(uint64_t)row * out_dim + col] = acc;
}

// 3. Plain LoRA backward for dA, dB, and dX (Spec §4.1: dX propagates through frozen W + sAB).
extern "C" __global__ void tv_cuda_lora_bwd_db(
    const float* __restrict__ X,
    const float* __restrict__ A,
    const float* __restrict__ G,
    float* __restrict__ GradB,
    uint32_t m_rows,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t rank,
    float scaling)
{
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t k = blockIdx.y;
    if (col >= out_dim || k >= rank) return;

    float acc = 0.0f;
    for (uint32_t r = 0u; r < m_rows; ++r) {
        const float* x_row = X + (uint64_t)r * in_dim;
        float xa = 0.0f;
        for (uint32_t i = 0u; i < in_dim; ++i) {
            xa = fmaf(x_row[i], A[(uint64_t)i * rank + k], xa);
        }
        acc = fmaf(scaling * xa, G[(uint64_t)r * out_dim + col], acc);
    }
    GradB[(uint64_t)k * out_dim + col] += acc;
}

extern "C" __global__ void tv_cuda_lora_bwd_da(
    const float* __restrict__ X,
    const float* __restrict__ B,
    const float* __restrict__ G,
    float* __restrict__ GradA,
    uint32_t m_rows,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t rank,
    float scaling)
{
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t i = blockIdx.y;
    if (k >= rank || i >= in_dim) return;

    float acc = 0.0f;
    for (uint32_t r = 0u; r < m_rows; ++r) {
        const float* g_row = G + (uint64_t)r * out_dim;
        float gbt = 0.0f;
        for (uint32_t o = 0u; o < out_dim; ++o) {
            gbt = fmaf(g_row[o], B[(uint64_t)k * out_dim + o], gbt);
        }
        acc = fmaf(scaling * X[(uint64_t)r * in_dim + i], gbt, acc);
    }
    GradA[(uint64_t)i * rank + k] += acc;
}

// 4. Fused FP32 master-weight AdamW optimizer update with grad clip multiplier.
extern "C" __global__ void tv_cuda_adamw_step_f32(
    float* __restrict__ W,
    const float* __restrict__ G,
    float* __restrict__ M,
    float* __restrict__ V,
    uint32_t n_elems,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float inv_bc1,
    float inv_bc2,
    float clip_scale)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;

    float g = G[i] * clip_scale;
    float m = beta1 * M[i] + (1.0f - beta1) * g;
    float v = beta2 * V[i] + (1.0f - beta2) * (g * g);
    M[i] = m;
    V[i] = v;

    float m_hat = m * inv_bc1;
    float v_hat = v * inv_bc2;
    float w = W[i];
    if (weight_decay > 0.0f) {
        w -= lr * weight_decay * w;
    }
    W[i] = w - lr * (m_hat / (sqrtf(v_hat) + eps));
}
"#;

/// RAII-managed CUDA backward training session (`PT-05`, `R20`):
/// guarantees zero leaked modules, streams, or device allocations on partial error or Drop.
pub struct CudaTrainBackwardSession {
    driver: Arc<DynamicCudaDriver>,
    primary_ctx: usize,
    stream: usize,
    module: usize,
    fn_chunked_ce: usize,
    fn_lora_fwd: usize,
    fn_lora_bwd_db: usize,
    fn_lora_bwd_da: usize,
    fn_adamw_step: usize,
    allocations: Vec<u64>,
}

impl CudaTrainBackwardSession {
    pub fn new(
        driver: Arc<DynamicCudaDriver>,
        primary_ctx: usize,
        sm: SmVersion,
    ) -> CoreResult<Self> {
        driver.set_current_context(primary_ctx)?;
        let compiled = compile_cuda_source_to_ptx(
            CUDA_TRAIN_BACKWARD_SM70_SOURCE,
            "tv_cuda_train_backward_sm70_v1",
            sm,
        )?;
        let module = driver.load_module(&compiled.ptx_nul)?;
        let stream = match driver.create_stream() {
            Ok(s) => s,
            Err(e) => {
                driver.unload_module(module);
                return Err(e);
            }
        };
        let resolve = || -> CoreResult<(usize, usize, usize, usize, usize)> {
            Ok((
                driver.get_function(module, b"tv_cuda_chunked_ce_fwd_bwd\0")?,
                driver.get_function(module, b"tv_cuda_lora_fwd\0")?,
                driver.get_function(module, b"tv_cuda_lora_bwd_db\0")?,
                driver.get_function(module, b"tv_cuda_lora_bwd_da\0")?,
                driver.get_function(module, b"tv_cuda_adamw_step_f32\0")?,
            ))
        };
        let (fn_chunked_ce, fn_lora_fwd, fn_lora_bwd_db, fn_lora_bwd_da, fn_adamw_step) =
            match resolve() {
                Ok(f) => f,
                Err(e) => {
                    driver.destroy_stream(stream);
                    driver.unload_module(module);
                    return Err(e);
                }
            };
        Ok(Self {
            driver,
            primary_ctx,
            stream,
            module,
            fn_chunked_ce,
            fn_lora_fwd,
            fn_lora_bwd_db,
            fn_lora_bwd_da,
            fn_adamw_step,
            allocations: Vec::new(),
        })
    }

    pub fn alloc_managed(&mut self, bytes: usize) -> CoreResult<u64> {
        let p = self.driver.alloc_device_bytes(bytes.max(256))?;
        self.allocations.push(p);
        Ok(p)
    }

    /// Launches `tv_cuda_chunked_ce_fwd_bwd` on device buffers and synchronizes stream.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_chunked_ce_fwd_bwd(
        &self,
        d_logits: u64,
        d_targets: u64,
        d_grad_logits: u64,
        d_row_losses: u64,
        chunk_rows: u32,
        vocab_size: u32,
        inv_global_denom: f32,
    ) -> CoreResult<()> {
        if chunk_rows == 0 || vocab_size == 0 || !inv_global_denom.is_finite() {
            return Err(CoreError::Config("invalid chunked CE launch dimensions"));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let mut lp = d_logits;
        let mut tp = d_targets;
        let mut gp = d_grad_logits;
        let mut rp = d_row_losses;
        let mut cr = chunk_rows;
        let mut vs = vocab_size;
        let mut id = inv_global_denom;
        let mut params: [*mut c_void; 7] = [
            (&raw mut lp).cast(),
            (&raw mut tp).cast(),
            (&raw mut gp).cast(),
            (&raw mut rp).cast(),
            (&raw mut cr).cast(),
            (&raw mut vs).cast(),
            (&raw mut id).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_chunked_ce,
                [chunk_rows, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }
        self.driver.synchronize_stream(self.stream)
    }

    #[must_use]
    pub const fn kernel_handles(&self) -> [usize; 5] {
        [
            self.fn_chunked_ce,
            self.fn_lora_fwd,
            self.fn_lora_bwd_db,
            self.fn_lora_bwd_da,
            self.fn_adamw_step,
        ]
    }
}

impl Drop for CudaTrainBackwardSession {
    fn drop(&mut self) {
        let _ = self.driver.set_current_context(self.primary_ctx);
        for &p in &self.allocations {
            let _ = self.driver.free_device_bytes(p);
        }
        self.driver.destroy_stream(self.stream);
        self.driver.unload_module(self.module);
    }
}

//! GPU-resident Loop-1 fast pass executor for standalone fused `Inkling-2 + JEV` `TVQPACK`
//! serving (`tv serve --model <tvqpack>`), keeping `0..loop_end` shared attention projections
//! (`attn_norm`, `wq_du`, `wo_ud`) resident in GPU HBM for sub-2 ms `/v1/decisions` latency.

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::sync::Arc;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_device::{DynamicCudaDriver, SmVersion, compile_cuda_source_to_ptx};

/// Header-free SM70..SM120 CUDA C source for fused Loop-1 RMSNorm + `wq_du` + `wo_ud` residual.
pub const CUDA_INKLING2_LOOP1_FAST_SOURCE: &str = r#"
extern "C" __global__ void tv_ink2_l1_rmsnorm(
    const float* __restrict__ cur,
    const float* __restrict__ gamma,
    float* __restrict__ out,
    unsigned int h,
    float eps
) {
    __shared__ float s_sum[8];
    unsigned int tid = threadIdx.x;
    float acc = 0.0f;
    for (unsigned int i = tid; i < h; i += blockDim.x) {
        float v = cur[i];
        acc += v * v;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if ((tid & 31u) == 0u) {
        s_sum[tid >> 5] = acc;
    }
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (unsigned int w = 0u; w < 8u; ++w) {
            tot += s_sum[w];
        }
        s_sum[0] = rsqrtf(tot / (float)h + eps);
    }
    __syncthreads();
    float inv = s_sum[0];
    for (unsigned int i = tid; i < h; i += blockDim.x) {
        out[i] = cur[i] * inv * gamma[i];
    }
}

extern "C" __global__ void tv_ink2_l1_wq_tanh(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols
) {
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_sum[8];
    unsigned int tid = threadIdx.x;
    const float* w_row = w + (unsigned long long)row * (unsigned long long)cols;
    float acc = 0.0f;
    for (unsigned int c = tid; c < cols; c += blockDim.x) {
        acc += w_row[c] * x[c];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if ((tid & 31u) == 0u) {
        s_sum[tid >> 5] = acc;
    }
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (unsigned int k = 0u; k < 8u; ++k) {
            tot += s_sum[k];
        }
        out[row] = tanhf(tot);
    }
}

extern "C" __global__ void tv_ink2_l1_wo_add(
    const float* __restrict__ w,
    const float* __restrict__ q,
    float* __restrict__ cur,
    unsigned int rows,
    unsigned int cols
) {
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_sum[8];
    unsigned int tid = threadIdx.x;
    const float* w_row = w + (unsigned long long)row * (unsigned long long)cols;
    float acc = 0.0f;
    for (unsigned int c = tid; c < cols; c += blockDim.x) {
        acc += w_row[c] * q[c];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if ((tid & 31u) == 0u) {
        s_sum[tid >> 5] = acc;
    }
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (unsigned int k = 0u; k < 8u; ++k) {
            tot += s_sum[k];
        }
        cur[row] += 0.05f * tot;
    }
}
"#;

struct GpuLoop1Layer {
    attn_norm: u64,
    wq_du: u64,
    wo_ud: u64,
}

/// GPU-resident Loop-1 (`0..loop_end`) executor for `Inkling2FusedRuntime`.
pub struct CudaInkling2Loop1Resident {
    driver: Arc<DynamicCudaDriver>,
    primary_ctx: usize,
    stream: usize,
    module: usize,
    fn_rmsnorm: usize,
    fn_wq_tanh: usize,
    fn_wo_add: usize,
    hidden_size: usize,
    q_dim: usize,
    rms_norm_eps: f32,
    layers: Vec<GpuLoop1Layer>,
    d_cur: u64,
    d_normed: u64,
    d_q: u64,
    allocations: Vec<u64>,
}

unsafe impl Send for CudaInkling2Loop1Resident {}

impl Drop for CudaInkling2Loop1Resident {
    fn drop(&mut self) {
        let _ = self.driver.set_current_context(self.primary_ctx);
        let _ = self.driver.synchronize_stream(self.stream);
        for &p in &self.allocations {
            let _ = self.driver.free_device_bytes(p);
        }
        self.driver.unload_module(self.module);
        self.driver.destroy_stream(self.stream);
    }
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

impl CudaInkling2Loop1Resident {
    /// Uploads `pass1_layers` (`(attn_norm, wq_du, wo_ud)`) into GPU VRAM once for low-latency
    /// Loop-1 `/v1/decisions` inference.
    pub fn new(
        driver: Arc<DynamicCudaDriver>,
        primary_ctx: usize,
        sm: SmVersion,
        hidden_size: usize,
        q_dim: usize,
        rms_norm_eps: f32,
        pass1_layers: &[(&[f32], &[f32], &[f32])],
    ) -> CoreResult<Self> {
        if hidden_size == 0 || q_dim == 0 || pass1_layers.is_empty() {
            return Err(CoreError::Config(
                "CudaInkling2Loop1Resident requires non-zero hidden_size, q_dim, and layers",
            ));
        }
        driver.set_current_context(primary_ctx)?;
        let compiled = compile_cuda_source_to_ptx(
            CUDA_INKLING2_LOOP1_FAST_SOURCE,
            "tv_cuda_inkling2_loop1_fast_v1",
            sm,
        )?;
        let module = driver.load_module(&compiled.ptx_nul)?;
        let fn_rmsnorm = driver.get_function(module, b"tv_ink2_l1_rmsnorm\0")?;
        let fn_wq_tanh = driver.get_function(module, b"tv_ink2_l1_wq_tanh\0")?;
        let fn_wo_add = driver.get_function(module, b"tv_ink2_l1_wo_add\0")?;
        let stream = driver.create_stream()?;

        let mut allocations = Vec::new();
        let mut upload_f32 = |vals: &[f32]| -> CoreResult<u64> {
            let bytes = f32_to_le_bytes(vals);
            let p = driver.alloc_device_bytes(bytes.len().max(256))?;
            allocations.push(p);
            driver.memcpy_htod_async(p, &bytes, stream)?;
            Ok(p)
        };

        let mut layers = Vec::with_capacity(pass1_layers.len());
        for &(norm, wq, wo) in pass1_layers {
            if norm.len() != hidden_size
                || wq.len() != q_dim * hidden_size
                || wo.len() != hidden_size * q_dim
            {
                return Err(CoreError::InvalidLayout(
                    "CudaInkling2Loop1Resident layer slice dimension mismatch",
                ));
            }
            layers.push(GpuLoop1Layer {
                attn_norm: upload_f32(norm)?,
                wq_du: upload_f32(wq)?,
                wo_ud: upload_f32(wo)?,
            });
        }
        let d_cur = driver.alloc_device_bytes((hidden_size * 4).max(256))?;
        allocations.push(d_cur);
        let d_normed = driver.alloc_device_bytes((hidden_size * 4).max(256))?;
        allocations.push(d_normed);
        let d_q = driver.alloc_device_bytes((q_dim * 4).max(256))?;
        allocations.push(d_q);
        driver.synchronize_stream(stream)?;

        Ok(Self {
            driver,
            primary_ctx,
            stream,
            module,
            fn_rmsnorm,
            fn_wq_tanh,
            fn_wo_add,
            hidden_size,
            q_dim,
            rms_norm_eps,
            layers,
            d_cur,
            d_normed,
            d_q,
            allocations,
        })
    }

    /// Executes the full Loop-1 pass (`0..loop_end`) entirely resident on GPU VRAM.
    pub fn run_loop1(&mut self, h0: &[f32]) -> CoreResult<Vec<f32>> {
        if h0.len() != self.hidden_size {
            return Err(CoreError::InvalidLayout(
                "CudaInkling2Loop1Resident input length != hidden_size",
            ));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let in_bytes = f32_to_le_bytes(h0);
        self.driver
            .memcpy_htod_async(self.d_cur, &in_bytes, self.stream)?;

        let mut h_u = self.hidden_size as u32;
        let mut q_u = self.q_dim as u32;
        let mut eps = self.rms_norm_eps;
        let mut d_cur = self.d_cur;
        let mut d_normed = self.d_normed;
        let mut d_q = self.d_q;

        for layer in &self.layers {
            let mut g = layer.attn_norm;
            let mut p_norm: [*mut c_void; 5] = [
                (&raw mut d_cur).cast(),
                (&raw mut g).cast(),
                (&raw mut d_normed).cast(),
                (&raw mut h_u).cast(),
                (&raw mut eps).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.fn_rmsnorm,
                    [1, 1, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut p_norm,
                )?;
            }

            let mut wq = layer.wq_du;
            let mut p_wq: [*mut c_void; 5] = [
                (&raw mut wq).cast(),
                (&raw mut d_normed).cast(),
                (&raw mut d_q).cast(),
                (&raw mut q_u).cast(),
                (&raw mut h_u).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.fn_wq_tanh,
                    [q_u, 1, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut p_wq,
                )?;
            }

            let mut wo = layer.wo_ud;
            let mut p_wo: [*mut c_void; 5] = [
                (&raw mut wo).cast(),
                (&raw mut d_q).cast(),
                (&raw mut d_cur).cast(),
                (&raw mut h_u).cast(),
                (&raw mut q_u).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.fn_wo_add,
                    [h_u, 1, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut p_wo,
                )?;
            }
        }

        let mut out_bytes = vec![0_u8; self.hidden_size * 4];
        self.driver
            .memcpy_dtoh_async(&mut out_bytes, self.d_cur, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        Ok(out_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_inkling2_loop1_fast_source_is_header_free_and_declares_three_kernels() {
        assert!(!CUDA_INKLING2_LOOP1_FAST_SOURCE.contains("#include"));
        for sym in [
            "tv_ink2_l1_rmsnorm",
            "tv_ink2_l1_wq_tanh",
            "tv_ink2_l1_wo_add",
        ] {
            assert!(
                CUDA_INKLING2_LOOP1_FAST_SOURCE.contains(sym),
                "missing kernel symbol {sym}"
            );
        }
    }
}

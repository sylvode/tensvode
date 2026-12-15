//! Post-Training v2.1 PT-04 / PT-05 / PT-10: RAII-managed Volta SM70 through Blackwell SM120
//! CUDA backward training session (`CudaTrainBackwardSession`) with 19 pure-FP32 NVRTC kernels
//! covering chunked CE, dense/LoRA matmuls & chain-rule `dX`/`dA`/`dB`, RMSNorm fwd/bwd, SwiGLU
//! fwd/bwd, RoPE fwd/bwd, deterministic causal GQA fwd/bwd, DPO log-prob scaled bwd, and AdamW.

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_device::{DynamicCudaDriver, SmVersion, compile_cuda_source_to_ptx};

pub use crate::cuda_train_bwd_src::CUDA_TRAIN_BACKWARD_SM70_SOURCE;

/// RAII-managed CUDA backward training session (`PT-04`, `PT-05`, `PT-10`, `R20`):
/// guarantees zero leaked modules, streams, or device allocations on partial error or `Drop`.
pub struct CudaTrainBackwardSession {
    driver: Arc<DynamicCudaDriver>,
    primary_ctx: usize,
    sm: SmVersion,
    stream: usize,
    module: usize,
    fn_chunked_ce: usize,
    fn_lora_fwd: usize,
    fn_lora_bwd_db: usize,
    fn_lora_bwd_da: usize,
    fn_adamw_step: usize,
    fn_matmul: usize,
    fn_matmul_nt: usize,
    fn_matmul_tn: usize,
    fn_lora_bwd_dx: usize,
    fn_rmsnorm_fwd: usize,
    fn_rmsnorm_bwd: usize,
    fn_swiglu_fwd: usize,
    fn_swiglu_bwd: usize,
    fn_vec_add: usize,
    fn_rope: usize,
    fn_gqa_fwd: usize,
    fn_gqa_bwd_q: usize,
    fn_gqa_bwd_kv: usize,
    fn_logp_scaled_bwd: usize,
    fn_grpo_kl_bwd: usize,
    fn_gqa_flash_fwd: usize,
    fn_gqa_flash_bwd_dq: usize,
    fn_gqa_flash_bwd_dkv: usize,
    fn_scale_f32: usize,
    allocations: Vec<u64>,
    allocated_bytes: usize,
    sync_count: AtomicU64,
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
            "tv_cuda_train_backward_sm70_v4",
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
        let resolve = || -> CoreResult<[usize; 24]> {
            Ok([
                driver.get_function(module, b"tv_cuda_chunked_ce_fwd_bwd\0")?,
                driver.get_function(module, b"tv_cuda_lora_fwd\0")?,
                driver.get_function(module, b"tv_cuda_lora_bwd_db\0")?,
                driver.get_function(module, b"tv_cuda_lora_bwd_da\0")?,
                driver.get_function(module, b"tv_cuda_adamw_step_f32\0")?,
                driver.get_function(module, b"tv_cuda_matmul_f32\0")?,
                driver.get_function(module, b"tv_cuda_matmul_nt_f32\0")?,
                driver.get_function(module, b"tv_cuda_matmul_tn_f32\0")?,
                driver.get_function(module, b"tv_cuda_lora_bwd_dx\0")?,
                driver.get_function(module, b"tv_cuda_rmsnorm_fwd\0")?,
                driver.get_function(module, b"tv_cuda_rmsnorm_bwd\0")?,
                driver.get_function(module, b"tv_cuda_swiglu_fwd\0")?,
                driver.get_function(module, b"tv_cuda_swiglu_bwd\0")?,
                driver.get_function(module, b"tv_cuda_vec_add_f32\0")?,
                driver.get_function(module, b"tv_cuda_rope_f32\0")?,
                driver.get_function(module, b"tv_cuda_causal_gqa_fwd\0")?,
                driver.get_function(module, b"tv_cuda_causal_gqa_bwd_q\0")?,
                driver.get_function(module, b"tv_cuda_causal_gqa_bwd_kv\0")?,
                driver.get_function(module, b"tv_cuda_logp_scaled_bwd\0")?,
                driver.get_function(module, b"tv_cuda_grpo_kl_bwd\0")?,
                driver.get_function(module, b"tv_cuda_gqa_flash_fwd\0")?,
                driver.get_function(module, b"tv_cuda_gqa_flash_bwd_dq\0")?,
                driver.get_function(module, b"tv_cuda_gqa_flash_bwd_dkv\0")?,
                driver.get_function(module, b"tv_cuda_scale_f32\0")?,
            ])
        };
        let fns = match resolve() {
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
            sm,
            stream,
            module,
            fn_chunked_ce: fns[0],
            fn_lora_fwd: fns[1],
            fn_lora_bwd_db: fns[2],
            fn_lora_bwd_da: fns[3],
            fn_adamw_step: fns[4],
            fn_matmul: fns[5],
            fn_matmul_nt: fns[6],
            fn_matmul_tn: fns[7],
            fn_lora_bwd_dx: fns[8],
            fn_rmsnorm_fwd: fns[9],
            fn_rmsnorm_bwd: fns[10],
            fn_swiglu_fwd: fns[11],
            fn_swiglu_bwd: fns[12],
            fn_vec_add: fns[13],
            fn_rope: fns[14],
            fn_gqa_fwd: fns[15],
            fn_gqa_bwd_q: fns[16],
            fn_gqa_bwd_kv: fns[17],
            fn_logp_scaled_bwd: fns[18],
            fn_grpo_kl_bwd: fns[19],
            fn_gqa_flash_fwd: fns[20],
            fn_gqa_flash_bwd_dq: fns[21],
            fn_gqa_flash_bwd_dkv: fns[22],
            fn_scale_f32: fns[23],
            allocations: Vec::new(),
            allocated_bytes: 0,
            sync_count: AtomicU64::new(0),
        })
    }

    #[must_use]
    pub const fn sm_version(&self) -> SmVersion {
        self.sm
    }

    #[must_use]
    pub const fn allocated_vram_bytes(&self) -> usize {
        self.allocated_bytes
    }

    /// TV-15: Returns the total number of explicit stream synchronizations executed by this session.
    #[must_use]
    pub fn sync_count(&self) -> u64 {
        self.sync_count.load(Ordering::Relaxed)
    }

    /// TV-15: Synchronizes the CUDA stream at host readback, step error-check, or lifecycle bounds.
    pub fn sync_stream(&self) -> CoreResult<()> {
        self.driver.set_current_context(self.primary_ctx)?;
        self.sync_count.fetch_add(1, Ordering::Relaxed);
        self.driver.synchronize_stream(self.stream)
    }

    pub fn alloc_managed(&mut self, bytes: usize) -> CoreResult<u64> {
        let actual = bytes.max(256);
        let p = self.driver.alloc_device_bytes(actual)?;
        self.allocations.push(p);
        self.allocated_bytes = self.allocated_bytes.saturating_add(actual);
        Ok(p)
    }

    pub fn upload_f32(&self, d_dst: u64, src: &[f32]) -> CoreResult<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let bytes = unsafe {
            core::slice::from_raw_parts(src.as_ptr().cast::<u8>(), core::mem::size_of_val(src))
        };
        self.driver.memcpy_htod_async(d_dst, bytes, self.stream)?;
        self.sync_stream()
    }

    pub fn upload_i32(&self, d_dst: u64, src: &[i32]) -> CoreResult<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let bytes = unsafe {
            core::slice::from_raw_parts(src.as_ptr().cast::<u8>(), core::mem::size_of_val(src))
        };
        self.driver.memcpy_htod_async(d_dst, bytes, self.stream)?;
        self.sync_stream()
    }

    pub fn upload_u16(&self, d_dst: u64, src: &[u16]) -> CoreResult<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let bytes = unsafe {
            core::slice::from_raw_parts(src.as_ptr().cast::<u8>(), core::mem::size_of_val(src))
        };
        self.driver.memcpy_htod_async(d_dst, bytes, self.stream)?;
        self.sync_stream()
    }

    pub fn upload_u8(&self, d_dst: u64, src: &[u8]) -> CoreResult<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.driver.set_current_context(self.primary_ctx)?;
        self.driver.memcpy_htod_async(d_dst, src, self.stream)?;
        self.sync_stream()
    }

    #[must_use]
    pub(crate) fn driver_arc(&self) -> Arc<DynamicCudaDriver> {
        Arc::clone(&self.driver)
    }

    #[must_use]
    pub(crate) const fn primary_ctx(&self) -> usize {
        self.primary_ctx
    }

    #[must_use]
    pub(crate) const fn sm(&self) -> SmVersion {
        self.sm
    }

    #[must_use]
    pub(crate) const fn stream(&self) -> usize {
        self.stream
    }

    pub fn download_f32(&self, d_src: u64, dst: &mut [f32]) -> CoreResult<()> {
        if dst.is_empty() {
            return Ok(());
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let bytes = unsafe {
            core::slice::from_raw_parts_mut(
                dst.as_mut_ptr().cast::<u8>(),
                core::mem::size_of_val(dst),
            )
        };
        self.driver.memcpy_dtoh_async(bytes, d_src, self.stream)?;
        self.sync_stream()
    }

    pub fn zero_device_f32(&self, d_dst: u64, elems: usize) -> CoreResult<()> {
        if elems == 0 {
            return Ok(());
        }
        self.driver.set_current_context(self.primary_ctx)?;
        self.driver
            .memset_d8_async(d_dst, 0, elems * 4, self.stream)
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
        Ok(())
    }

    /// Launches `tv_cuda_lora_fwd`: `Y = X W + scaling * (X A) B`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_lora_fwd(
        &self,
        d_x: u64,
        d_w: u64,
        d_a: u64,
        d_b: u64,
        d_y: u64,
        m_rows: u32,
        in_dim: u32,
        out_dim: u32,
        rank: u32,
        scaling: f32,
    ) -> CoreResult<()> {
        if m_rows == 0 || in_dim == 0 || out_dim == 0 || rank == 0 || !scaling.is_finite() {
            return Err(CoreError::Config(
                "invalid tv_cuda_lora_fwd launch dimensions",
            ));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let mut xp = d_x;
        let mut wp = d_w;
        let mut ap = d_a;
        let mut bp = d_b;
        let mut yp = d_y;
        let mut mr = m_rows;
        let mut id = in_dim;
        let mut od = out_dim;
        let mut rk = rank;
        let mut sc = scaling;
        let mut params: [*mut c_void; 10] = [
            (&raw mut xp).cast(),
            (&raw mut wp).cast(),
            (&raw mut ap).cast(),
            (&raw mut bp).cast(),
            (&raw mut yp).cast(),
            (&raw mut mr).cast(),
            (&raw mut id).cast(),
            (&raw mut od).cast(),
            (&raw mut rk).cast(),
            (&raw mut sc).cast(),
        ];
        let gx = out_dim.div_ceil(256);
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_lora_fwd,
                [gx, m_rows, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }
        Ok(())
    }

    /// Launches `tv_cuda_lora_bwd_db`: accumulates `dB += scaling * (X A)^T G`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_lora_bwd_db(
        &self,
        d_x: u64,
        d_a: u64,
        d_g: u64,
        d_grad_b: u64,
        m_rows: u32,
        in_dim: u32,
        out_dim: u32,
        rank: u32,
        scaling: f32,
    ) -> CoreResult<()> {
        if m_rows == 0 || in_dim == 0 || out_dim == 0 || rank == 0 || !scaling.is_finite() {
            return Err(CoreError::Config(
                "invalid tv_cuda_lora_bwd_db launch dimensions",
            ));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let mut xp = d_x;
        let mut ap = d_a;
        let mut gp = d_g;
        let mut gbp = d_grad_b;
        let mut mr = m_rows;
        let mut id = in_dim;
        let mut od = out_dim;
        let mut rk = rank;
        let mut sc = scaling;
        let mut params: [*mut c_void; 9] = [
            (&raw mut xp).cast(),
            (&raw mut ap).cast(),
            (&raw mut gp).cast(),
            (&raw mut gbp).cast(),
            (&raw mut mr).cast(),
            (&raw mut id).cast(),
            (&raw mut od).cast(),
            (&raw mut rk).cast(),
            (&raw mut sc).cast(),
        ];
        let gx = out_dim.div_ceil(256);
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_lora_bwd_db,
                [gx, rank, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }
        Ok(())
    }

    /// Launches `tv_cuda_lora_bwd_da`: accumulates `dA += scaling * X^T (G B^T)`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_lora_bwd_da(
        &self,
        d_x: u64,
        d_b: u64,
        d_g: u64,
        d_grad_a: u64,
        m_rows: u32,
        in_dim: u32,
        out_dim: u32,
        rank: u32,
        scaling: f32,
    ) -> CoreResult<()> {
        if m_rows == 0 || in_dim == 0 || out_dim == 0 || rank == 0 || !scaling.is_finite() {
            return Err(CoreError::Config(
                "invalid tv_cuda_lora_bwd_da launch dimensions",
            ));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let mut xp = d_x;
        let mut bp = d_b;
        let mut gp = d_g;
        let mut gap = d_grad_a;
        let mut mr = m_rows;
        let mut id = in_dim;
        let mut od = out_dim;
        let mut rk = rank;
        let mut sc = scaling;
        let mut params: [*mut c_void; 9] = [
            (&raw mut xp).cast(),
            (&raw mut bp).cast(),
            (&raw mut gp).cast(),
            (&raw mut gap).cast(),
            (&raw mut mr).cast(),
            (&raw mut id).cast(),
            (&raw mut od).cast(),
            (&raw mut rk).cast(),
            (&raw mut sc).cast(),
        ];
        let gx = rank.div_ceil(32);
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_lora_bwd_da,
                [gx, in_dim, 1],
                [32, 1, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }
        Ok(())
    }

    /// Launches `tv_cuda_lora_bwd_dx`: exact chain-rule `dX = G W^T + scaling * (G B^T) A^T`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_lora_bwd_dx(
        &self,
        d_w: u64,
        d_a: u64,
        d_b: u64,
        d_g: u64,
        d_dx: u64,
        m_rows: u32,
        in_dim: u32,
        out_dim: u32,
        rank: u32,
        scaling: f32,
    ) -> CoreResult<()> {
        if m_rows == 0 || in_dim == 0 || out_dim == 0 || rank == 0 || !scaling.is_finite() {
            return Err(CoreError::Config(
                "invalid tv_cuda_lora_bwd_dx launch dimensions",
            ));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let mut wp = d_w;
        let mut ap = d_a;
        let mut bp = d_b;
        let mut gp = d_g;
        let mut dxp = d_dx;
        let mut mr = m_rows;
        let mut id = in_dim;
        let mut od = out_dim;
        let mut rk = rank;
        let mut sc = scaling;
        let mut params: [*mut c_void; 10] = [
            (&raw mut wp).cast(),
            (&raw mut ap).cast(),
            (&raw mut bp).cast(),
            (&raw mut gp).cast(),
            (&raw mut dxp).cast(),
            (&raw mut mr).cast(),
            (&raw mut id).cast(),
            (&raw mut od).cast(),
            (&raw mut rk).cast(),
            (&raw mut sc).cast(),
        ];
        let gx = in_dim.div_ceil(256);
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_lora_bwd_dx,
                [gx, m_rows, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }
        Ok(())
    }

    /// Launches `tv_cuda_matmul_f32`: `Y[M,N] = (accum ? Y : 0) + (bias ? bias : 0) + X[M,K] @ W[K,N]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_matmul_f32(
        &self,
        d_x: u64,
        d_w: u64,
        d_bias_or_zero: u64,
        d_y: u64,
        m_rows: u32,
        k_dim: u32,
        n_dim: u32,
        accum: bool,
    ) -> CoreResult<()> {
        if m_rows == 0 || k_dim == 0 || n_dim == 0 {
            return Err(CoreError::Config("invalid tv_cuda_matmul_f32 dimensions"));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let mut xp = d_x;
        let mut wp = d_w;
        let mut bp = d_bias_or_zero;
        let mut yp = d_y;
        let mut mr = m_rows;
        let mut kd = k_dim;
        let mut nd = n_dim;
        let mut ac = u32::from(accum);
        let mut params: [*mut c_void; 8] = [
            (&raw mut xp).cast(),
            (&raw mut wp).cast(),
            (&raw mut bp).cast(),
            (&raw mut yp).cast(),
            (&raw mut mr).cast(),
            (&raw mut kd).cast(),
            (&raw mut nd).cast(),
            (&raw mut ac).cast(),
        ];
        let gx = n_dim.div_ceil(16);
        let gy = m_rows.div_ceil(16);
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_matmul,
                [gx, gy, 1],
                [16, 16, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }
        Ok(())
    }

    /// Launches `tv_cuda_matmul_nt_f32`: `DX[M,K] = (accum ? DX : 0) + G[M,N] @ W[K,N]^T`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_matmul_nt_f32(
        &self,
        d_g: u64,
        d_w: u64,
        d_dx: u64,
        m_rows: u32,
        k_dim: u32,
        n_dim: u32,
        accum: bool,
    ) -> CoreResult<()> {
        if m_rows == 0 || k_dim == 0 || n_dim == 0 {
            return Err(CoreError::Config(
                "invalid tv_cuda_matmul_nt_f32 dimensions",
            ));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let mut gp = d_g;
        let mut wp = d_w;
        let mut dxp = d_dx;
        let mut mr = m_rows;
        let mut kd = k_dim;
        let mut nd = n_dim;
        let mut ac = u32::from(accum);
        let mut params: [*mut c_void; 7] = [
            (&raw mut gp).cast(),
            (&raw mut wp).cast(),
            (&raw mut dxp).cast(),
            (&raw mut mr).cast(),
            (&raw mut kd).cast(),
            (&raw mut nd).cast(),
            (&raw mut ac).cast(),
        ];
        let gx = k_dim.div_ceil(16);
        let gy = m_rows.div_ceil(16);
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_matmul_nt,
                [gx, gy, 1],
                [16, 16, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }
        Ok(())
    }

    /// Launches `tv_cuda_matmul_tn_f32`: `DW[K,N] = (accum ? DW : 0) + X[M,K]^T @ G[M,N]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_matmul_tn_f32(
        &self,
        d_x: u64,
        d_g: u64,
        d_dw: u64,
        m_rows: u32,
        k_dim: u32,
        n_dim: u32,
        accum: bool,
    ) -> CoreResult<()> {
        if m_rows == 0 || k_dim == 0 || n_dim == 0 {
            return Err(CoreError::Config(
                "invalid tv_cuda_matmul_tn_f32 dimensions",
            ));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let mut xp = d_x;
        let mut gp = d_g;
        let mut dwp = d_dw;
        let mut mr = m_rows;
        let mut kd = k_dim;
        let mut nd = n_dim;
        let mut ac = u32::from(accum);
        let mut params: [*mut c_void; 7] = [
            (&raw mut xp).cast(),
            (&raw mut gp).cast(),
            (&raw mut dwp).cast(),
            (&raw mut mr).cast(),
            (&raw mut kd).cast(),
            (&raw mut nd).cast(),
            (&raw mut ac).cast(),
        ];
        let gx = n_dim.div_ceil(16);
        let gy = k_dim.div_ceil(16);
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_matmul_tn,
                [gx, gy, 1],
                [16, 16, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }
        Ok(())
    }

    /// Launches `tv_cuda_rmsnorm_fwd`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rmsnorm_fwd(
        &self,
        d_x: u64,
        d_gamma: u64,
        d_out: u64,
        d_inv_rms: u64,
        m_rows: u32,
        hidden_dim: u32,
        eps: f32,
    ) -> CoreResult<()> {
        if m_rows == 0 || hidden_dim == 0 || !eps.is_finite() {
            return Err(CoreError::Config("invalid tv_cuda_rmsnorm_fwd dimensions"));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let mut xp = d_x;
        let mut gp = d_gamma;
        let mut op = d_out;
        let mut rp = d_inv_rms;
        let mut mr = m_rows;
        let mut hd = hidden_dim;
        let mut ep = eps;
        let mut params: [*mut c_void; 7] = [
            (&raw mut xp).cast(),
            (&raw mut gp).cast(),
            (&raw mut op).cast(),
            (&raw mut rp).cast(),
            (&raw mut mr).cast(),
            (&raw mut hd).cast(),
            (&raw mut ep).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_rmsnorm_fwd,
                [m_rows, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }
        Ok(())
    }

    /// Launches `tv_cuda_rmsnorm_bwd`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rmsnorm_bwd(
        &self,
        d_x: u64,
        d_gamma: u64,
        d_inv_rms: u64,
        d_dout: u64,
        d_dx: u64,
        m_rows: u32,
        hidden_dim: u32,
    ) -> CoreResult<()> {
        if m_rows == 0 || hidden_dim == 0 {
            return Err(CoreError::Config("invalid tv_cuda_rmsnorm_bwd dimensions"));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let mut xp = d_x;
        let mut gp = d_gamma;
        let mut rp = d_inv_rms;
        let mut dop = d_dout;
        let mut dxp = d_dx;
        let mut mr = m_rows;
        let mut hd = hidden_dim;
        let mut params: [*mut c_void; 7] = [
            (&raw mut xp).cast(),
            (&raw mut gp).cast(),
            (&raw mut rp).cast(),
            (&raw mut dop).cast(),
            (&raw mut dxp).cast(),
            (&raw mut mr).cast(),
            (&raw mut hd).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_rmsnorm_bwd,
                [m_rows, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }
        Ok(())
    }

    /// Launches `tv_cuda_swiglu_fwd`.
    pub fn launch_swiglu_fwd(
        &self,
        d_gate: u64,
        d_up: u64,
        d_act: u64,
        n_elems: u32,
    ) -> CoreResult<()> {
        if n_elems == 0 {
            return Err(CoreError::Config("invalid tv_cuda_swiglu_fwd length"));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let mut gp = d_gate;
        let mut up = d_up;
        let mut ap = d_act;
        let mut ne = n_elems;
        let mut params: [*mut c_void; 4] = [
            (&raw mut gp).cast(),
            (&raw mut up).cast(),
            (&raw mut ap).cast(),
            (&raw mut ne).cast(),
        ];
        let gx = n_elems.div_ceil(256);
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_swiglu_fwd,
                [gx, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }
        Ok(())
    }

    /// Launches `tv_cuda_swiglu_bwd`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_swiglu_bwd(
        &self,
        d_gate: u64,
        d_up: u64,
        d_dact: u64,
        d_dgate: u64,
        d_dup: u64,
        n_elems: u32,
    ) -> CoreResult<()> {
        if n_elems == 0 {
            return Err(CoreError::Config("invalid tv_cuda_swiglu_bwd length"));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let mut gp = d_gate;
        let mut up = d_up;
        let mut dap = d_dact;
        let mut dgp = d_dgate;
        let mut dup = d_dup;
        let mut ne = n_elems;
        let mut params: [*mut c_void; 6] = [
            (&raw mut gp).cast(),
            (&raw mut up).cast(),
            (&raw mut dap).cast(),
            (&raw mut dgp).cast(),
            (&raw mut dup).cast(),
            (&raw mut ne).cast(),
        ];
        let gx = n_elems.div_ceil(256);
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_swiglu_bwd,
                [gx, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }
        Ok(())
    }

    /// Launches `tv_cuda_vec_add_f32`: `Out = A + B` (safe in-place when `d_out == d_a`).
    pub fn launch_vec_add_f32(
        &self,
        d_a: u64,
        d_b: u64,
        d_out: u64,
        n_elems: u32,
    ) -> CoreResult<()> {
        if n_elems == 0 {
            return Err(CoreError::Config("invalid tv_cuda_vec_add_f32 length"));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let mut ap = d_a;
        let mut bp = d_b;
        let mut op = d_out;
        let mut ne = n_elems;
        let mut params: [*mut c_void; 4] = [
            (&raw mut ap).cast(),
            (&raw mut bp).cast(),
            (&raw mut op).cast(),
            (&raw mut ne).cast(),
        ];
        let gx = n_elems.div_ceil(256);
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_vec_add,
                [gx, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }
        Ok(())
    }

    /// Launches `tv_cuda_rope_f32` (safe in-place when `d_out == d_x`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rope_f32(
        &self,
        d_x: u64,
        d_out: u64,
        seq_len: u32,
        num_heads: u32,
        head_dim: u32,
        rope_theta: f32,
        is_backward: bool,
    ) -> CoreResult<()> {
        if seq_len == 0 || num_heads == 0 || head_dim == 0 || head_dim % 2 != 0 {
            return Err(CoreError::Config("invalid tv_cuda_rope_f32 dimensions"));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let mut xp = d_x;
        let mut op = d_out;
        let mut sl = seq_len;
        let mut nh = num_heads;
        let mut hd = head_dim;
        let mut rt = rope_theta;
        let mut bw = u32::from(is_backward);
        let mut params: [*mut c_void; 7] = [
            (&raw mut xp).cast(),
            (&raw mut op).cast(),
            (&raw mut sl).cast(),
            (&raw mut nh).cast(),
            (&raw mut hd).cast(),
            (&raw mut rt).cast(),
            (&raw mut bw).cast(),
        ];
        let total = seq_len * num_heads * (head_dim / 2);
        let gx = total.div_ceil(256);
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_rope,
                [gx, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }
        Ok(())
    }

    /// Launches `tv_cuda_causal_gqa_fwd`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_causal_gqa_fwd(
        &self,
        d_q: u64,
        d_k: u64,
        d_v: u64,
        d_probs: u64,
        d_out: u64,
        seq_len: u32,
        num_q: u32,
        num_kv: u32,
        head_dim: u32,
        scale: f32,
    ) -> CoreResult<()> {
        if seq_len == 0 || num_q == 0 || num_kv == 0 || num_q % num_kv != 0 || head_dim == 0 {
            return Err(CoreError::Config(
                "invalid tv_cuda_causal_gqa_fwd dimensions",
            ));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let mut qp = d_q;
        let mut kp = d_k;
        let mut vp = d_v;
        let mut pp = d_probs;
        let mut op = d_out;
        let mut sl = seq_len;
        let mut nq = num_q;
        let mut nkv = num_kv;
        let mut hd = head_dim;
        let mut sc = scale;
        let mut params: [*mut c_void; 10] = [
            (&raw mut qp).cast(),
            (&raw mut kp).cast(),
            (&raw mut vp).cast(),
            (&raw mut pp).cast(),
            (&raw mut op).cast(),
            (&raw mut sl).cast(),
            (&raw mut nq).cast(),
            (&raw mut nkv).cast(),
            (&raw mut hd).cast(),
            (&raw mut sc).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_gqa_fwd,
                [seq_len, num_q, 1],
                [128, 1, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }
        Ok(())
    }

    /// Launches deterministic two-pass causal GQA backward (`bwd_q` + `bwd_kv`, zero atomics).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_causal_gqa_bwd(
        &self,
        d_q: u64,
        d_k: u64,
        d_v: u64,
        d_probs: u64,
        d_dout: u64,
        d_dscore: u64,
        d_dq: u64,
        d_dk: u64,
        d_dv: u64,
        seq_len: u32,
        num_q: u32,
        num_kv: u32,
        head_dim: u32,
        scale: f32,
    ) -> CoreResult<()> {
        if seq_len == 0 || num_q == 0 || num_kv == 0 || num_q % num_kv != 0 || head_dim == 0 {
            return Err(CoreError::Config(
                "invalid tv_cuda_causal_gqa_bwd dimensions",
            ));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        {
            let mut kp = d_k;
            let mut vp = d_v;
            let mut pp = d_probs;
            let mut dop = d_dout;
            let mut dsp = d_dscore;
            let mut dqp = d_dq;
            let mut sl = seq_len;
            let mut nq = num_q;
            let mut nkv = num_kv;
            let mut hd = head_dim;
            let mut sc = scale;
            let mut params: [*mut c_void; 11] = [
                (&raw mut kp).cast(),
                (&raw mut vp).cast(),
                (&raw mut pp).cast(),
                (&raw mut dop).cast(),
                (&raw mut dsp).cast(),
                (&raw mut dqp).cast(),
                (&raw mut sl).cast(),
                (&raw mut nq).cast(),
                (&raw mut nkv).cast(),
                (&raw mut hd).cast(),
                (&raw mut sc).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.fn_gqa_bwd_q,
                    [seq_len, num_q, 1],
                    [128, 1, 1],
                    0,
                    self.stream,
                    &mut params,
                )?;
            }
        }
        {
            let mut qp = d_q;
            let mut pp = d_probs;
            let mut dop = d_dout;
            let mut dsp = d_dscore;
            let mut dkp = d_dk;
            let mut dvp = d_dv;
            let mut sl = seq_len;
            let mut nq = num_q;
            let mut nkv = num_kv;
            let mut hd = head_dim;
            let mut params: [*mut c_void; 10] = [
                (&raw mut qp).cast(),
                (&raw mut pp).cast(),
                (&raw mut dop).cast(),
                (&raw mut dsp).cast(),
                (&raw mut dkp).cast(),
                (&raw mut dvp).cast(),
                (&raw mut sl).cast(),
                (&raw mut nq).cast(),
                (&raw mut nkv).cast(),
                (&raw mut hd).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.fn_gqa_bwd_kv,
                    [seq_len, num_kv, 1],
                    [128, 1, 1],
                    0,
                    self.stream,
                    &mut params,
                )?;
            }
        }
        Ok(())
    }

    /// Launches `tv_cuda_gqa_flash_fwd`: FlashAttention-style O(H * S) causal GQA forward storing
    /// only `Out[S, H_q * D]` and `Lse[H_q, S]` (eliminates O(H * S^2) `Probs`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_gqa_flash_fwd(
        &self,
        d_q: u64,
        d_k: u64,
        d_v: u64,
        d_out: u64,
        d_lse: u64,
        seq_len: u32,
        num_q: u32,
        num_kv: u32,
        head_dim: u32,
        scale: f32,
    ) -> CoreResult<()> {
        if seq_len == 0
            || num_q == 0
            || num_kv == 0
            || num_q % num_kv != 0
            || head_dim == 0
            || !scale.is_finite()
        {
            return Err(CoreError::Config(
                "invalid tv_cuda_gqa_flash_fwd dimensions",
            ));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let mut qp = d_q;
        let mut kp = d_k;
        let mut vp = d_v;
        let mut op = d_out;
        let mut lp = d_lse;
        let mut sl = seq_len;
        let mut nq = num_q;
        let mut nkv = num_kv;
        let mut hd = head_dim;
        let mut sc = scale;
        let mut params: [*mut c_void; 10] = [
            (&raw mut qp).cast(),
            (&raw mut kp).cast(),
            (&raw mut vp).cast(),
            (&raw mut op).cast(),
            (&raw mut lp).cast(),
            (&raw mut sl).cast(),
            (&raw mut nq).cast(),
            (&raw mut nkv).cast(),
            (&raw mut hd).cast(),
            (&raw mut sc).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_gqa_flash_fwd,
                [seq_len, num_q, 1],
                [64, 1, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }
        Ok(())
    }

    /// Launches FlashAttention-style O(H * S) deterministic two-pass causal GQA backward
    /// (`tv_cuda_gqa_flash_bwd_dq` + `tv_cuda_gqa_flash_bwd_dkv`, zero atomics, zero O(H * S^2)).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_gqa_flash_bwd(
        &self,
        d_q: u64,
        d_k: u64,
        d_v: u64,
        d_out: u64,
        d_lse: u64,
        d_delta: u64,
        d_dout: u64,
        d_dq: u64,
        d_dk: u64,
        d_dv: u64,
        seq_len: u32,
        num_q: u32,
        num_kv: u32,
        head_dim: u32,
        scale: f32,
    ) -> CoreResult<()> {
        if seq_len == 0
            || num_q == 0
            || num_kv == 0
            || num_q % num_kv != 0
            || head_dim == 0
            || !scale.is_finite()
        {
            return Err(CoreError::Config(
                "invalid tv_cuda_gqa_flash_bwd dimensions",
            ));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        {
            let mut qp = d_q;
            let mut kp = d_k;
            let mut vp = d_v;
            let mut op = d_out;
            let mut lp = d_lse;
            let mut dop = d_dout;
            let mut dqp = d_dq;
            let mut dtp = d_delta;
            let mut sl = seq_len;
            let mut nq = num_q;
            let mut nkv = num_kv;
            let mut hd = head_dim;
            let mut sc = scale;
            let mut params: [*mut c_void; 13] = [
                (&raw mut qp).cast(),
                (&raw mut kp).cast(),
                (&raw mut vp).cast(),
                (&raw mut op).cast(),
                (&raw mut lp).cast(),
                (&raw mut dop).cast(),
                (&raw mut dqp).cast(),
                (&raw mut dtp).cast(),
                (&raw mut sl).cast(),
                (&raw mut nq).cast(),
                (&raw mut nkv).cast(),
                (&raw mut hd).cast(),
                (&raw mut sc).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.fn_gqa_flash_bwd_dq,
                    [seq_len, num_q, 1],
                    [64, 1, 1],
                    0,
                    self.stream,
                    &mut params,
                )?;
            }
        }
        {
            let mut qp = d_q;
            let mut kp = d_k;
            let mut vp = d_v;
            let mut lp = d_lse;
            let mut dtp = d_delta;
            let mut dop = d_dout;
            let mut dkp = d_dk;
            let mut dvp = d_dv;
            let mut sl = seq_len;
            let mut nq = num_q;
            let mut nkv = num_kv;
            let mut hd = head_dim;
            let mut sc = scale;
            let mut params: [*mut c_void; 13] = [
                (&raw mut qp).cast(),
                (&raw mut kp).cast(),
                (&raw mut vp).cast(),
                (&raw mut lp).cast(),
                (&raw mut dtp).cast(),
                (&raw mut dop).cast(),
                (&raw mut dkp).cast(),
                (&raw mut dvp).cast(),
                (&raw mut sl).cast(),
                (&raw mut nq).cast(),
                (&raw mut nkv).cast(),
                (&raw mut hd).cast(),
                (&raw mut sc).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.fn_gqa_flash_bwd_dkv,
                    [seq_len, num_kv, 1],
                    [64, 1, 1],
                    0,
                    self.stream,
                    &mut params,
                )?;
            }
        }
        Ok(())
    }

    /// Launches `tv_cuda_logp_scaled_bwd`: computes per-row `log p(tgt)` and optional scaled logit grad.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_logp_scaled_bwd(
        &self,
        d_logits: u64,
        d_targets: u64,
        d_grad_logits_or_zero: u64,
        d_row_logps: u64,
        n_rows: u32,
        vocab_size: u32,
        upstream_scale: f32,
    ) -> CoreResult<()> {
        if n_rows == 0 || vocab_size == 0 || !upstream_scale.is_finite() {
            return Err(CoreError::Config(
                "invalid tv_cuda_logp_scaled_bwd dimensions",
            ));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let mut lp = d_logits;
        let mut tp = d_targets;
        let mut gp = d_grad_logits_or_zero;
        let mut rp = d_row_logps;
        let mut nr = n_rows;
        let mut vs = vocab_size;
        let mut us = upstream_scale;
        let mut params: [*mut c_void; 7] = [
            (&raw mut lp).cast(),
            (&raw mut tp).cast(),
            (&raw mut gp).cast(),
            (&raw mut rp).cast(),
            (&raw mut nr).cast(),
            (&raw mut vs).cast(),
            (&raw mut us).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_logp_scaled_bwd,
                [n_rows, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }
        Ok(())
    }

    /// Launches `tv_cuda_grpo_kl_bwd`: clipped GRPO surrogate + exact full-vocab reverse KL backward.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_grpo_kl_bwd(
        &self,
        d_policy_logits: u64,
        d_ref_logits: u64,
        d_targets: u64,
        d_old_logps: u64,
        d_advantages: u64,
        d_grad_logits: u64,
        d_row_metrics: u64,
        n_rows: u32,
        vocab_size: u32,
        clip_delta: f32,
        beta_kl: f32,
        inv_valid_tokens: f32,
    ) -> CoreResult<()> {
        if n_rows == 0
            || vocab_size == 0
            || !clip_delta.is_finite()
            || !beta_kl.is_finite()
            || !inv_valid_tokens.is_finite()
        {
            return Err(CoreError::Config(
                "invalid tv_cuda_grpo_kl_bwd launch arguments",
            ));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let mut plp = d_policy_logits;
        let mut rlp = d_ref_logits;
        let mut tp = d_targets;
        let mut olp = d_old_logps;
        let mut ap = d_advantages;
        let mut gp = d_grad_logits;
        let mut mp = d_row_metrics;
        let mut nr = n_rows;
        let mut vs = vocab_size;
        let mut cd = clip_delta;
        let mut bk = beta_kl;
        let mut iv = inv_valid_tokens;
        let mut params: [*mut c_void; 12] = [
            (&raw mut plp).cast(),
            (&raw mut rlp).cast(),
            (&raw mut tp).cast(),
            (&raw mut olp).cast(),
            (&raw mut ap).cast(),
            (&raw mut gp).cast(),
            (&raw mut mp).cast(),
            (&raw mut nr).cast(),
            (&raw mut vs).cast(),
            (&raw mut cd).cast(),
            (&raw mut bk).cast(),
            (&raw mut iv).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_grpo_kl_bwd,
                [n_rows, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }
        Ok(())
    }

    /// Launches `tv_cuda_adamw_step_f32`: fused FP32 master-weight AdamW step with grad clipping.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_adamw_step_f32(
        &self,
        d_w: u64,
        d_g: u64,
        d_m: u64,
        d_v: u64,
        n_elems: u32,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        inv_bc1: f32,
        inv_bc2: f32,
        clip_scale: f32,
    ) -> CoreResult<()> {
        if n_elems == 0
            || !lr.is_finite()
            || !inv_bc1.is_finite()
            || !inv_bc2.is_finite()
            || !clip_scale.is_finite()
        {
            return Err(CoreError::Config(
                "invalid tv_cuda_adamw_step_f32 launch arguments",
            ));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let mut wp = d_w;
        let mut gp = d_g;
        let mut mp = d_m;
        let mut vp = d_v;
        let mut ne = n_elems;
        let mut lr_v = lr;
        let mut b1 = beta1;
        let mut b2 = beta2;
        let mut ep = eps;
        let mut wd = weight_decay;
        let mut ib1 = inv_bc1;
        let mut ib2 = inv_bc2;
        let mut cs = clip_scale;
        let mut params: [*mut c_void; 13] = [
            (&raw mut wp).cast(),
            (&raw mut gp).cast(),
            (&raw mut mp).cast(),
            (&raw mut vp).cast(),
            (&raw mut ne).cast(),
            (&raw mut lr_v).cast(),
            (&raw mut b1).cast(),
            (&raw mut b2).cast(),
            (&raw mut ep).cast(),
            (&raw mut wd).cast(),
            (&raw mut ib1).cast(),
            (&raw mut ib2).cast(),
            (&raw mut cs).cast(),
        ];
        let gx = n_elems.div_ceil(256);
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_adamw_step,
                [gx, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }
        Ok(())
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

    /// TV-14: Launches `tv_cuda_scale_f32`: in-place `X[i] *= scale`.
    pub fn launch_scale_f32(&self, d_x: u64, scale: f32, n_elems: u32) -> CoreResult<()> {
        if n_elems == 0 || !scale.is_finite() {
            return Err(CoreError::Config("invalid tv_cuda_scale_f32 arguments"));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let mut xp = d_x;
        let mut sc = scale;
        let mut ne = n_elems;
        let mut params: [*mut c_void; 3] = [
            (&raw mut xp).cast(),
            (&raw mut sc).cast(),
            (&raw mut ne).cast(),
        ];
        let gx = n_elems.div_ceil(256);
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_scale_f32,
                [gx, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    /// TV-14: Batched LoRA forward reusing `H = X @ A` ONCE per batch across tiled GEMMs:
    /// `Y = X W + (scaling * (X A)) B`. Eliminates `out_dim` redundant recomputations of `X A`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_lora_fwd_batched(
        &self,
        d_x: u64,
        d_w: u64,
        d_a: u64,
        d_b: u64,
        d_mid: u64,
        d_y: u64,
        m_rows: u32,
        in_dim: u32,
        out_dim: u32,
        rank: u32,
        scaling: f32,
    ) -> CoreResult<()> {
        self.launch_matmul_f32(d_x, d_w, 0, d_y, m_rows, in_dim, out_dim, false)?;
        self.launch_matmul_f32(d_x, d_a, 0, d_mid, m_rows, in_dim, rank, false)?;
        self.launch_scale_f32(d_mid, scaling, m_rows * rank)?;
        self.launch_matmul_f32(d_mid, d_b, 0, d_y, m_rows, rank, out_dim, true)
    }

    /// TV-14: Batched LoRA backward reusing `H = scaling * (X A)` and `dH = scaling * (G B^T)`
    /// ONCE per batch across 16x16 tiled GEMMs for `dB`, `dA`, and optional chain-rule `dX`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_lora_bwd_batched(
        &self,
        d_x: u64,
        d_w: u64,
        d_a: u64,
        d_b: u64,
        d_g: u64,
        d_mid: u64,
        d_grad_a: u64,
        d_grad_b: u64,
        d_dx_or_zero: u64,
        m_rows: u32,
        in_dim: u32,
        out_dim: u32,
        rank: u32,
        scaling: f32,
    ) -> CoreResult<()> {
        // 1. dB += (scaling * (X A))^T @ G
        self.launch_matmul_f32(d_x, d_a, 0, d_mid, m_rows, in_dim, rank, false)?;
        self.launch_scale_f32(d_mid, scaling, m_rows * rank)?;
        self.launch_matmul_tn_f32(d_mid, d_g, d_grad_b, m_rows, rank, out_dim, true)?;
        // 2. dH = scaling * (G @ B^T); dA += X^T @ dH
        self.launch_matmul_nt_f32(d_g, d_b, d_mid, m_rows, rank, out_dim, false)?;
        self.launch_scale_f32(d_mid, scaling, m_rows * rank)?;
        self.launch_matmul_tn_f32(d_x, d_mid, d_grad_a, m_rows, in_dim, rank, true)?;
        // 3. Optional dX = G @ W^T + dH @ A^T
        if d_dx_or_zero != 0 {
            self.launch_matmul_nt_f32(d_g, d_w, d_dx_or_zero, m_rows, in_dim, out_dim, false)?;
            self.launch_matmul_nt_f32(d_mid, d_a, d_dx_or_zero, m_rows, in_dim, rank, true)?;
        }
        Ok(())
    }

    #[must_use]
    pub const fn all_kernel_handles(&self) -> [usize; 24] {
        [
            self.fn_chunked_ce,
            self.fn_lora_fwd,
            self.fn_lora_bwd_db,
            self.fn_lora_bwd_da,
            self.fn_adamw_step,
            self.fn_matmul,
            self.fn_matmul_nt,
            self.fn_matmul_tn,
            self.fn_lora_bwd_dx,
            self.fn_rmsnorm_fwd,
            self.fn_rmsnorm_bwd,
            self.fn_swiglu_fwd,
            self.fn_swiglu_bwd,
            self.fn_vec_add,
            self.fn_rope,
            self.fn_gqa_fwd,
            self.fn_gqa_bwd_q,
            self.fn_gqa_bwd_kv,
            self.fn_logp_scaled_bwd,
            self.fn_grpo_kl_bwd,
            self.fn_gqa_flash_fwd,
            self.fn_gqa_flash_bwd_dq,
            self.fn_gqa_flash_bwd_dkv,
            self.fn_scale_f32,
        ]
    }
}

impl Drop for CudaTrainBackwardSession {
    fn drop(&mut self) {
        let _ = self.driver.set_current_context(self.primary_ctx);
        // TV-15: Synchronize stream before freeing any managed device allocations (zero premature free!).
        let _ = self.driver.synchronize_stream(self.stream);
        for &p in &self.allocations {
            let _ = self.driver.free_device_bytes(p);
        }
        self.driver.destroy_stream(self.stream);
        self.driver.unload_module(self.module);
    }
}

#[cfg(test)]
mod tests {
    use super::CUDA_TRAIN_BACKWARD_SM70_SOURCE;

    #[test]
    fn sm70_backward_source_is_header_free_pure_fp32_and_contains_all_24_kernels() {
        let src = CUDA_TRAIN_BACKWARD_SM70_SOURCE;
        assert!(!src.contains("#include"));
        assert!(!src.contains("__nv_bfloat16"));
        assert!(!src.contains("cp.async"));
        assert!(!src.contains("atomicAdd"));
        for sym in [
            "tv_cuda_chunked_ce_fwd_bwd",
            "tv_cuda_lora_fwd",
            "tv_cuda_lora_bwd_db",
            "tv_cuda_lora_bwd_da",
            "tv_cuda_adamw_step_f32",
            "tv_cuda_matmul_f32",
            "tv_cuda_matmul_nt_f32",
            "tv_cuda_matmul_tn_f32",
            "tv_cuda_lora_bwd_dx",
            "tv_cuda_rmsnorm_fwd",
            "tv_cuda_rmsnorm_bwd",
            "tv_cuda_swiglu_fwd",
            "tv_cuda_swiglu_bwd",
            "tv_cuda_vec_add_f32",
            "tv_cuda_rope_f32",
            "tv_cuda_causal_gqa_fwd",
            "tv_cuda_causal_gqa_bwd_q",
            "tv_cuda_causal_gqa_bwd_kv",
            "tv_cuda_logp_scaled_bwd",
            "tv_cuda_grpo_kl_bwd",
            "tv_cuda_gqa_flash_fwd",
            "tv_cuda_gqa_flash_bwd_dq",
            "tv_cuda_gqa_flash_bwd_dkv",
            "tv_cuda_scale_f32",
        ] {
            assert!(src.contains(sym), "missing CUDA kernel symbol: {sym}");
        }
    }
}

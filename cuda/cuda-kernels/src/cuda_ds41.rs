//! Multi-GPU NVIDIA CUDA DeepSeek-V4.1 (`DS41`) resident batched GEMM & Expert-Parallel (`EP`)
//! MoE runtime (`SM70` Volta through `SM121` Blackwell, zero compile-time CUDA SDK).
//!
//! Features:
//! - Strictly header-free NVRTC CUDA C++ kernels (`CUDA_DS41_BATCH_SOURCE`) for:
//!   - Exact DeepSeek-V4.1 dynamic FP8 E4M3 + UE8M0 power-of-two `act_quant` (`block_size=32`)
//!   - Batched `M = 1..=8` masked multi-token weight-reusing GEMM for:
//!     - `FP8 Block32 + UE8M0`
//!     - `MXFP4 (I8 packed E2M1) + UE8M0`
//!     - `BF16`
//!     - Zero-LUT pure-ALU 4D Hadamard Butterfly `IH-4 SWAR` (`B_4 in {2,4,6,8,10,12,14,16,18}`)
//!   - Fused `SwiGLU` (`swiglu_limit=10.0` + per-token route weights + BF16 rounding)
//!   - Masked multi-token expert accumulation
//! - **Multi-GPU Expert Parallelism (`EP = 1..=8`)**:
//!   - Retains primary `CUcontext`, compiles/loads PTX, and maintains a per-GPU VRAM LRU weight
//!     cache keyed by ABA-free monotonic buffer IDs.
//!   - Shards routed experts (`expert_id % num_gpus`) across all active NVIDIA GPUs, launching
//!     all GPUs asynchronously on independent `CUstream`s in parallel so VRAM capacity AND MoE
//!     bandwidth scale cleanly with GPU count.

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_cuda_device::{DynamicCudaDriver, compile_cuda_source_to_ptx};

/// Maximum speculative verification / batched MoE token count supported by CUDA DS41 kernels.
pub const CUDA_DS41_MAX_BATCH: usize = 8;

/// Header-free NVRTC CUDA C++ kernel module for DeepSeek-V4.1 batched FP8/MXFP4/BF16/IH-4 SWAR
/// Header-free NVRTC CUDA C++ kernel module for DeepSeek-V4.1 batched FP8/MXFP4/BF16/IH-4 SWAR
/// linear projections and fused SwiGLU MoE (`SM70`..`SM121`).
pub const CUDA_DS41_BATCH_SOURCE: &str = include_str!("cuda_ds41/kernel_src.cu");

#[path = "cuda_ds41/single_stream_graph.rs"]
pub mod single_stream_graph;
#[path = "cuda_ds41/worker_cache.rs"]
mod worker_cache;
pub use single_stream_graph::{
    CUDA_DS41_CONTEXT_BASELINE_1M, CUDA_DS41_DEFAULT_LAYERS, CUDA_DS41_INITIAL_KV_CAPACITY,
    CudaDs41GraphCache, CudaDs41GraphInvalidationReason, CudaDs41GraphKey, CudaDs41GraphOps,
    CudaDs41GraphStats, CudaDs41LiveSingleStreamSession, CudaDs41SingleStreamConfig,
    CudaDs41SingleStreamPipe, LiveCudaDriverGraphOps,
};
use worker_cache::{Ds41CudaFuncs, GpuScratchBuf, GpuWeightCache, GpuWorkerState};

/// Kernel format discriminator for resident CUDA DS41 linear weights.
#[derive(Clone, Copy, Debug)]
pub enum CudaDs41LinearRef<'a> {
    Fp8Block32 {
        id: u64,
        weights: &'a [u8],
        scales: &'a [u8],
        rows: usize,
        cols: usize,
    },
    Mxfp4 {
        id: u64,
        packed: &'a [u8],
        scales: &'a [u8],
        rows: usize,
        cols: usize,
    },
    Bf16 {
        id: u64,
        data: &'a [u8],
        rows: usize,
        cols: usize,
    },
    Ih4Swar {
        id: u64,
        swar_words_bytes: &'a [u8],
        scales_bytes: &'a [u8],
        rows: usize,
        cols: usize,
        group_size: usize,
        bits_per_4: u8,
    },
}

impl CudaDs41LinearRef<'_> {
    #[must_use]
    pub const fn rows(&self) -> usize {
        match *self {
            Self::Fp8Block32 { rows, .. }
            | Self::Mxfp4 { rows, .. }
            | Self::Bf16 { rows, .. }
            | Self::Ih4Swar { rows, .. } => rows,
        }
    }

    #[must_use]
    pub const fn cols(&self) -> usize {
        match *self {
            Self::Fp8Block32 { cols, .. }
            | Self::Mxfp4 { cols, .. }
            | Self::Bf16 { cols, .. }
            | Self::Ih4Swar { cols, .. } => cols,
        }
    }

    #[must_use]
    pub const fn cache_id(&self) -> u64 {
        match *self {
            Self::Fp8Block32 { id, .. }
            | Self::Mxfp4 { id, .. }
            | Self::Bf16 { id, .. }
            | Self::Ih4Swar { id, .. } => id,
        }
    }

    #[must_use]
    pub const fn needs_fp8_act_quant(&self) -> bool {
        matches!(self, Self::Fp8Block32 { .. } | Self::Mxfp4 { .. })
    }

    /// Slices rows `[r0..r1)` for Row-Sharded Multi-GPU Tensor-Parallel (`TP`) execution.
    /// Requires `r0 % 32 == 0` so FP8 Block32 `row / 32` scale offsets remain byte-exact.
    #[must_use]
    pub fn slice_rows(&self, r0: usize, r1: usize, gpu_rank: usize) -> Option<Self> {
        let total = self.rows();
        if r0 >= r1 || r1 > total || !r0.is_multiple_of(32) {
            return None;
        }
        let local_rows = r1 - r0;
        let shard_id = |base: u64| -> u64 {
            if base == 0 {
                0
            } else {
                (base.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ ((gpu_rank as u64 + 1) << 48)
                    ^ (r0 as u64))
                    .max(1)
            }
        };
        match *self {
            Self::Fp8Block32 {
                id,
                weights,
                scales,
                cols,
                ..
            } => {
                let s_cols = cols.div_ceil(32);
                let w_start = r0.checked_mul(cols)?;
                let w_end = r1.checked_mul(cols)?;
                let s_start = (r0 / 32).checked_mul(s_cols)?;
                let s_end = (r0 / 32 + local_rows.div_ceil(32)).checked_mul(s_cols)?;
                Some(Self::Fp8Block32 {
                    id: shard_id(id),
                    weights: weights.get(w_start..w_end)?,
                    scales: scales.get(s_start..s_end)?,
                    rows: local_rows,
                    cols,
                })
            }
            Self::Mxfp4 {
                id,
                packed,
                scales,
                cols,
                ..
            } => {
                let row_p = cols.div_ceil(2);
                let row_s = cols.div_ceil(32);
                Some(Self::Mxfp4 {
                    id: shard_id(id),
                    packed: packed.get(r0.checked_mul(row_p)?..r1.checked_mul(row_p)?)?,
                    scales: scales.get(r0.checked_mul(row_s)?..r1.checked_mul(row_s)?)?,
                    rows: local_rows,
                    cols,
                })
            }
            Self::Bf16 { id, data, cols, .. } => {
                let row_b = cols.checked_mul(2)?;
                Some(Self::Bf16 {
                    id: shard_id(id),
                    data: data.get(r0.checked_mul(row_b)?..r1.checked_mul(row_b)?)?,
                    rows: local_rows,
                    cols,
                })
            }
            Self::Ih4Swar {
                id,
                swar_words_bytes,
                scales_bytes,
                cols,
                group_size,
                bits_per_4,
                ..
            } => {
                let quads_per_row = cols / 4;
                let words_per_row = (quads_per_row * usize::from(bits_per_4)).div_ceil(32);
                let groups_per_row = cols.div_ceil(group_size);
                let w_row_b = words_per_row.checked_mul(4)?;
                let s_row_b = groups_per_row.checked_mul(2)?;
                Some(Self::Ih4Swar {
                    id: shard_id(id),
                    swar_words_bytes: swar_words_bytes
                        .get(r0.checked_mul(w_row_b)?..r1.checked_mul(w_row_b)?)?,
                    scales_bytes: scales_bytes
                        .get(r0.checked_mul(s_row_b)?..r1.checked_mul(s_row_b)?)?,
                    rows: local_rows,
                    cols,
                    group_size,
                    bits_per_4,
                })
            }
        }
    }
}

/// One deduplicated routed expert dispatch for multi-GPU Expert-Parallel (`EP`) CUDA MoE.
#[derive(Clone, Copy, Debug)]
pub struct CudaDs41DedupExpertRef<'a> {
    pub expert_id: usize,
    pub w1: CudaDs41LinearRef<'a>,
    pub w2: CudaDs41LinearRef<'a>,
    pub w3: CudaDs41LinearRef<'a>,
    pub token_mask: u32,
    pub route_weights: [f32; CUDA_DS41_MAX_BATCH],
}

/// Shared expert triplet reference for CUDA MoE.
#[derive(Clone, Copy, Debug)]
pub struct CudaDs41SharedExpertRef<'a> {
    pub w1: CudaDs41LinearRef<'a>,
    pub w2: CudaDs41LinearRef<'a>,
    pub w3: CudaDs41LinearRef<'a>,
}

/// Runtime telemetry reported by [`CudaDs41MultiGpuRuntime`].
#[derive(Clone, Debug)]
pub struct CudaDs41RuntimeInfo {
    pub gpu_count: usize,
    pub gpu_names: Vec<String>,
    pub sm_codes: Vec<u32>,
    pub compiler_used: String,
    pub per_gpu_vram_budget_bytes: Vec<usize>,
}

/// Multi-GPU NVIDIA CUDA Expert-Parallel (`EP`) runtime for DeepSeek-V4.1.
pub struct CudaDs41MultiGpuRuntime {
    driver: Arc<DynamicCudaDriver>,
    workers: Vec<Mutex<GpuWorkerState>>,
    info: CudaDs41RuntimeInfo,
}

unsafe impl Send for CudaDs41MultiGpuRuntime {}
unsafe impl Sync for CudaDs41MultiGpuRuntime {}

impl Drop for CudaDs41MultiGpuRuntime {
    fn drop(&mut self) {
        for w in &self.workers {
            if let Ok(mut g) = w.lock() {
                g.destroy(&self.driver);
            }
        }
    }
}

impl CudaDs41MultiGpuRuntime {
    /// Initializes a live multi-GPU DS41 CUDA runtime across up to `max_gpus` visible NVIDIA GPUs.
    pub fn try_new(max_gpus: Option<usize>) -> CoreResult<Self> {
        let driver = Arc::new(DynamicCudaDriver::open_system_or_env()?);
        let profiles = driver.enumerate_device_profiles()?;
        if profiles.is_empty() {
            return Err(CoreError::Unsupported("no live NVIDIA CUDA devices found"));
        }
        let env_cap = std::env::var("TV_DS41_CUDA_GPUS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 1);
        let n_gpus = max_gpus
            .or(env_cap)
            .unwrap_or(profiles.len())
            .clamp(1, profiles.len().min(8));
        let vram_env_mib = std::env::var("TV_DS41_CUDA_VRAM_MIB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&m| m >= 128);

        let mut ptx_by_sm: HashMap<u32, (Vec<u8>, String)> = HashMap::new();
        let mut workers = Vec::with_capacity(n_gpus);
        let mut gpu_names = Vec::with_capacity(n_gpus);
        let mut sm_codes = Vec::with_capacity(n_gpus);
        let mut budgets = Vec::with_capacity(n_gpus);
        let mut compiler_used = String::new();

        for (ordinal, prof) in profiles.iter().enumerate().take(n_gpus) {
            let ctx = driver.retain_and_set_primary_context(ordinal)?;
            let stream = driver.create_stream()?;
            let sm = prof.sm;
            let sm_code = sm.sm_code();
            let (ptx_nul, comp) = if let Some(hit) = ptx_by_sm.get(&sm_code) {
                hit.clone()
            } else {
                let compiled =
                    compile_cuda_source_to_ptx(CUDA_DS41_BATCH_SOURCE, "tv_cuda_ds41_batch", sm)?;
                ptx_by_sm.insert(
                    sm_code,
                    (compiled.ptx_nul.clone(), compiled.compiler_used.clone()),
                );
                (compiled.ptx_nul, compiled.compiler_used)
            };
            if compiler_used.is_empty() {
                compiler_used = comp;
            }
            let module = driver.load_module(&ptx_nul)?;
            let funcs = Ds41CudaFuncs {
                act_quant: driver.get_function(module, b"tv_cuda_ds41_act_quant_fp8_ue8m0\0")?,
                fp8_gemm: driver.get_function(module, b"tv_cuda_ds41_batch_fp8_block32_gemm\0")?,
                mxfp4_gemm: driver.get_function(module, b"tv_cuda_ds41_batch_mxfp4_gemm\0")?,
                bf16_gemm: driver.get_function(module, b"tv_cuda_ds41_batch_bf16_gemm\0")?,
                ih4_gemm: driver.get_function(module, b"tv_cuda_ds41_batch_ih4_swar_gemm\0")?,
                wo_a_fp8: driver.get_function(module, b"tv_cuda_ds41_batch_wo_a_fp8\0")?,
                wo_a_bf16: driver.get_function(module, b"tv_cuda_ds41_batch_wo_a_bf16\0")?,
                wo_a_ih4: driver.get_function(module, b"tv_cuda_ds41_batch_wo_a_ih4\0")?,
                swiglu_mul: driver.get_function(module, b"tv_cuda_ds41_batch_swiglu_mul\0")?,
                zero_f32: driver.get_function(module, b"tv_cuda_ds41_zero_f32\0")?,
                accum_add: driver.get_function(module, b"tv_cuda_ds41_batch_accum_add\0")?,
                rmsnorm_bf16: driver.get_function(module, b"tv_cuda_ds41_rmsnorm_bf16\0")?,
                hc_pre_rmsnorm: driver
                    .get_function(module, b"tv_cuda_ds41_hc_pre_and_rmsnorm\0")?,
                hc_post_comb: driver.get_function(module, b"tv_cuda_ds41_hc_post_comb_bf16\0")?,
                rope_inplace: driver.get_function(module, b"tv_cuda_ds41_rope_inplace\0")?,
                kv_ring_commit: driver.get_function(module, b"tv_cuda_ds41_kv_ring_commit\0")?,
            };
            let budget = if let Some(mib) = vram_env_mib {
                mib.saturating_mul(1024 * 1024)
            } else if let Some((free_b, _)) = driver.mem_info() {
                (free_b / 4).saturating_mul(3).max(256 * 1024 * 1024)
            } else {
                8_usize * 1024 * 1024 * 1024
            };
            let name = driver
                .device_name(ordinal)
                .unwrap_or_else(|| prof.descriptor.name.clone());
            gpu_names.push(name);
            sm_codes.push(sm_code);
            budgets.push(budget);
            workers.push(Mutex::new(GpuWorkerState {
                ordinal,
                ctx,
                stream,
                module,
                funcs,
                weights: GpuWeightCache::new(budget),
                d_x: GpuScratchBuf::empty(),
                d_xq: GpuScratchBuf::empty(),
                d_y: GpuScratchBuf::empty(),
                d_gate: GpuScratchBuf::empty(),
                d_up: GpuScratchBuf::empty(),
                d_act: GpuScratchBuf::empty(),
                d_act_q: GpuScratchBuf::empty(),
                d_exp_out: GpuScratchBuf::empty(),
                d_accum: GpuScratchBuf::empty(),
            }));
        }

        Ok(Self {
            driver,
            workers,
            info: CudaDs41RuntimeInfo {
                gpu_count: n_gpus,
                gpu_names,
                sm_codes,
                compiler_used,
                per_gpu_vram_budget_bytes: budgets,
            },
        })
    }

    #[must_use]
    pub const fn info(&self) -> &CudaDs41RuntimeInfo {
        &self.info
    }

    #[must_use]
    pub const fn gpu_count(&self) -> usize {
        self.info.gpu_count
    }

    /// Returns `true` when the loaded NVIDIA driver supports `cuStreamBeginCapture` / `cuGraphLaunch`.
    #[must_use]
    pub fn supports_cuda_graph_capture(&self) -> bool {
        self.driver.supports_graph_capture()
    }

    /// Creates a live 40-layer zero-sync single-stream + CUDA Graph session bound to GPU 0.
    pub fn create_single_stream_session(
        &self,
        cfg: CudaDs41SingleStreamConfig,
    ) -> CoreResult<CudaDs41LiveSingleStreamSession> {
        let st = self.workers[0].lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "CudaDs41MultiGpuRuntime::create_single_stream_session",
                "CUDA worker mutex poisoned",
            )
        })?;
        CudaDs41LiveSingleStreamSession::new(Arc::clone(&self.driver), st.ctx, st.stream, cfg)
    }

    /// Enqueues one device-resident layer preamble/epilogue sequence (`hc_pre_rmsnorm` -> `rope` ->
    /// `kv_ring_commit` -> `rmsnorm` -> `hc_post_comb`) on GPU 0's single stream for CUDA Graph capture.
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_single_stream_layer_primitives(
        &self,
        d_h4_in: u64,
        d_pre_mix: u64,
        d_norm_w: u64,
        d_x_norm: u64,
        d_q_or_kv: u64,
        d_sincos: u64,
        d_win_kv: u64,
        d_step_pos: u64,
        d_sub_out: u64,
        d_post_mix: u64,
        d_comb_mix: u64,
        d_h4_out: u64,
        dim: usize,
        n_heads: usize,
        head_dim: usize,
        half_rd: usize,
        win_size: usize,
        m_tokens: usize,
        eps: f32,
    ) -> CoreResult<()> {
        let st = self.workers[0].lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "CudaDs41MultiGpuRuntime::enqueue_single_stream_layer_primitives",
                "CUDA worker mutex poisoned",
            )
        })?;
        self.driver.set_current_context(st.ctx)?;
        st.launch_hc_pre_rmsnorm(
            &self.driver,
            d_h4_in,
            d_pre_mix,
            d_norm_w,
            d_x_norm,
            dim,
            m_tokens,
            eps,
        )?;
        st.launch_rope_inplace(
            &self.driver,
            d_q_or_kv,
            d_sincos,
            n_heads,
            head_dim,
            half_rd,
            m_tokens,
            false,
        )?;
        st.launch_kv_ring_commit(
            &self.driver,
            d_q_or_kv,
            d_win_kv,
            d_step_pos,
            head_dim,
            win_size,
            m_tokens,
        )?;
        st.launch_rmsnorm_bf16(
            &self.driver,
            d_sub_out,
            d_norm_w,
            d_x_norm,
            dim,
            m_tokens,
            eps,
        )?;
        st.launch_hc_post_comb(
            &self.driver,
            d_h4_in,
            d_x_norm,
            d_post_mix,
            d_comb_mix,
            d_h4_out,
            dim,
            m_tokens,
        )
    }

    /// Executes a batched `M = 1..=8` linear projection `Y[M, rows] = X[M, cols] @ W[rows, cols]^T`
    /// on GPU `gpu_rank % gpu_count`, keeping `W` resident in GPU VRAM.
    pub fn batch_gemm_on_gpu(
        &self,
        gpu_rank: usize,
        w: CudaDs41LinearRef<'_>,
        x_flat: &[f32],
        m_tokens: usize,
        round_bf16: bool,
    ) -> CoreResult<Vec<f32>> {
        if m_tokens == 0 || m_tokens > CUDA_DS41_MAX_BATCH {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41MultiGpuRuntime::batch_gemm_on_gpu",
                "m_tokens must be in 1..=8",
            ));
        }
        let rows = w.rows();
        let cols = w.cols();
        if x_flat.len() != m_tokens * cols {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41MultiGpuRuntime::batch_gemm_on_gpu",
                "x_flat length mismatch",
            ));
        }
        let g = gpu_rank % self.workers.len();
        let mut st = self.workers[g].lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "CudaDs41MultiGpuRuntime::batch_gemm_on_gpu",
                "CUDA worker mutex poisoned",
            )
        })?;
        self.driver.set_current_context(st.ctx)?;
        let stream = st.stream;
        let x_bytes = x_flat.len() * 4;
        let y_bytes = m_tokens * rows * 4;
        let d_x = st.d_x.ensure(&self.driver, stream, x_bytes)?;
        let d_y = st.d_y.ensure(&self.driver, stream, y_bytes)?;
        let x_view = f32_as_le_bytes_view(x_flat);
        self.driver
            .memcpy_htod_async(d_x, x_view.as_ref(), stream)?;

        let d_in = if w.needs_fp8_act_quant() {
            let d_xq = st.d_xq.ensure(&self.driver, stream, x_bytes)?;
            st.launch_act_quant(&self.driver, d_x, d_xq, cols, m_tokens)?;
            d_xq
        } else {
            d_x
        };
        let full_mask = if m_tokens >= 8 {
            0xFF_u32
        } else {
            (1_u32 << m_tokens) - 1
        };
        st.launch_linear(&self.driver, w, d_in, d_y, m_tokens, full_mask, round_bf16)?;

        let out = dtoh_f32_sync(&self.driver, d_y, m_tokens * rows, stream)?;
        Ok(out)
    }

    /// Executes multiple batched `M = 1..=8` linear projections sharing the SAME `x_flat[M, cols]`
    /// in ONE GPU stream submission (`1` H2D upload, at most `1` `act_quant`, back-to-back kernel
    /// launches into packed `d_y`, `1` D2H sync).
    pub fn batch_gemm_group_on_gpu(
        &self,
        gpu_rank: usize,
        ws: &[(CudaDs41LinearRef<'_>, bool)],
        x_flat: &[f32],
        m_tokens: usize,
    ) -> CoreResult<Vec<Vec<f32>>> {
        if m_tokens == 0 || m_tokens > CUDA_DS41_MAX_BATCH {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41MultiGpuRuntime::batch_gemm_group_on_gpu",
                "m_tokens must be in 1..=8",
            ));
        }
        if ws.is_empty() {
            return Ok(Vec::new());
        }
        let cols = ws[0].0.cols();
        if x_flat.len() != m_tokens * cols || ws.iter().any(|(w, _)| w.cols() != cols) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41MultiGpuRuntime::batch_gemm_group_on_gpu",
                "shared input cols mismatch",
            ));
        }
        let g = gpu_rank % self.workers.len();
        let mut st = self.workers[g].lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "CudaDs41MultiGpuRuntime::batch_gemm_group_on_gpu",
                "CUDA worker mutex poisoned",
            )
        })?;
        self.driver.set_current_context(st.ctx)?;
        let stream = st.stream;
        let x_bytes = x_flat.len() * 4;
        let mut total_out_elems = 0_usize;
        for &(w, _) in ws {
            total_out_elems = total_out_elems.saturating_add(m_tokens.saturating_mul(w.rows()));
        }
        let y_bytes = total_out_elems * 4;
        let d_x = st.d_x.ensure(&self.driver, stream, x_bytes)?;
        let d_xq = st.d_xq.ensure(&self.driver, stream, x_bytes)?;
        let d_y = st.d_y.ensure(&self.driver, stream, y_bytes)?;

        let x_view = f32_as_le_bytes_view(x_flat);
        self.driver
            .memcpy_htod_async(d_x, x_view.as_ref(), stream)?;
        let need_aq = ws.iter().any(|(w, _)| w.needs_fp8_act_quant());
        if need_aq {
            st.launch_act_quant(&self.driver, d_x, d_xq, cols, m_tokens)?;
        }
        let full_mask = if m_tokens >= 8 {
            0xFF_u32
        } else {
            (1_u32 << m_tokens) - 1
        };
        let mut elem_off = 0_usize;
        for &(w, round_bf16) in ws {
            let d_in = if w.needs_fp8_act_quant() { d_xq } else { d_x };
            let d_out = d_y.saturating_add((elem_off * 4) as u64);
            st.launch_linear(
                &self.driver,
                w,
                d_in,
                d_out,
                m_tokens,
                full_mask,
                round_bf16,
            )?;
            elem_off = elem_off.saturating_add(m_tokens * w.rows());
        }
        let packed = dtoh_f32_sync(&self.driver, d_y, total_out_elems, stream)?;
        let mut outs = Vec::with_capacity(ws.len());
        let mut off = 0_usize;
        for &(w, _) in ws {
            let len = m_tokens * w.rows();
            outs.push(packed[off..off + len].to_vec());
            off += len;
        }
        Ok(outs)
    }

    /// Executes a Row-Sharded Multi-GPU Tensor-Parallel (`TP`) batched linear projection
    /// (`lm_head` `[129,280, 5,120]` / `wq_b` `[32,768, 1,536]`) across ALL active NVIDIA GPUs
    /// concurrently, caching only each GPU's own 32-row-aligned slice in VRAM (`0.000e0` diff vs 1-GPU).
    pub fn batch_gemm_tp(
        &self,
        w: CudaDs41LinearRef<'_>,
        x_flat: &[f32],
        m_tokens: usize,
        round_bf16: bool,
    ) -> CoreResult<Vec<f32>> {
        let n_gpus = self.workers.len();
        let rows = w.rows();
        if n_gpus <= 1 || rows < 128 {
            return self.batch_gemm_on_gpu(0, w, x_flat, m_tokens, round_bf16);
        }
        if m_tokens == 0 || m_tokens > CUDA_DS41_MAX_BATCH {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41MultiGpuRuntime::batch_gemm_tp",
                "m_tokens must be in 1..=8",
            ));
        }
        let cols = w.cols();
        if x_flat.len() != m_tokens * cols {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41MultiGpuRuntime::batch_gemm_tp",
                "x_flat length mismatch",
            ));
        }
        let chunk_rows = rows.div_ceil(n_gpus).next_multiple_of(32);
        let mut slices: Vec<(usize, usize, usize, CudaDs41LinearRef<'_>)> =
            Vec::with_capacity(n_gpus);
        let mut r0 = 0_usize;
        for g in 0..n_gpus {
            if r0 >= rows {
                break;
            }
            let r1 = if g + 1 == n_gpus {
                rows
            } else {
                (r0 + chunk_rows).min(rows)
            };
            let Some(sh) = w.slice_rows(r0, r1, g) else {
                return self.batch_gemm_on_gpu(0, w, x_flat, m_tokens, round_bf16);
            };
            slices.push((g, r0, r1, sh));
            r0 = r1;
        }
        if slices.len() <= 1 {
            return self.batch_gemm_on_gpu(0, w, x_flat, m_tokens, round_bf16);
        }

        let x_view = f32_as_le_bytes_view(x_flat);
        let x_raw = x_view.as_ref();
        let full_mask = if m_tokens >= 8 {
            0xFF_u32
        } else {
            (1_u32 << m_tokens) - 1
        };

        let parts: Vec<CoreResult<(usize, usize, Vec<f32>)>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(slices.len());
            for (g, sr0, sr1, shard_ref) in slices {
                let driver = &self.driver;
                let worker_mtx = &self.workers[g];
                let x_bytes_ref = x_raw;
                handles.push(
                    scope.spawn(move || -> CoreResult<(usize, usize, Vec<f32>)> {
                        let mut st = worker_mtx.lock().map_err(|_| {
                            CoreError::quant(
                                QuantErrorCode::SnapshotLeaseConflict,
                                "CudaDs41MultiGpuRuntime::batch_gemm_tp",
                                "CUDA worker mutex poisoned",
                            )
                        })?;
                        driver.set_current_context(st.ctx)?;
                        let stream = st.stream;
                        let local_rows = sr1 - sr0;
                        let d_x = st.d_x.ensure(driver, stream, x_bytes_ref.len())?;
                        let d_xq = st.d_xq.ensure(driver, stream, x_bytes_ref.len())?;
                        let d_y = st.d_y.ensure(driver, stream, m_tokens * local_rows * 4)?;
                        driver.memcpy_htod_async(d_x, x_bytes_ref, stream)?;
                        let d_in = if shard_ref.needs_fp8_act_quant() {
                            st.launch_act_quant(driver, d_x, d_xq, cols, m_tokens)?;
                            d_xq
                        } else {
                            d_x
                        };
                        st.launch_linear(
                            driver, shard_ref, d_in, d_y, m_tokens, full_mask, round_bf16,
                        )?;
                        let part = dtoh_f32_sync(driver, d_y, m_tokens * local_rows, stream)?;
                        Ok((sr0, local_rows, part))
                    }),
                );
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(CoreError::IoError(
                            "CUDA DS41 TP worker thread panicked".into(),
                        ))
                    })
                })
                .collect()
        });

        let mut out = vec![0.0_f32; m_tokens * rows];
        for p in parts {
            let (sr0, local_rows, part) = p?;
            for t in 0..m_tokens {
                let dst_off = t * rows + sr0;
                let src_off = t * local_rows;
                out[dst_off..dst_off + local_rows]
                    .copy_from_slice(&part[src_off..src_off + local_rows]);
            }
        }
        Ok(out)
    }

    /// Executes fused `act_quant(o_flat) -> grouped block-diagonal wo_a -> [act_quant] -> wo_b`
    /// for `M = 1..=8` tokens in ONE GPU stream submission (zero intermediate host roundtrip!).
    #[allow(clippy::too_many_arguments)]
    pub fn batch_wo_ab_on_gpu(
        &self,
        gpu_rank: usize,
        wo_a: CudaDs41LinearRef<'_>,
        o_groups: usize,
        o_rank: usize,
        group_in: usize,
        wo_b: CudaDs41LinearRef<'_>,
        o_flat: &[f32],
        m_tokens: usize,
    ) -> CoreResult<Vec<f32>> {
        if m_tokens == 0 || m_tokens > CUDA_DS41_MAX_BATCH {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41MultiGpuRuntime::batch_wo_ab_on_gpu",
                "m_tokens must be in 1..=8",
            ));
        }
        let o_flat_len = o_groups.saturating_mul(group_in);
        let mid_len = o_groups.saturating_mul(o_rank);
        let dim = wo_b.rows();
        if o_flat.len() != m_tokens * o_flat_len
            || wo_a.rows() != mid_len
            || wo_a.cols() != group_in
            || wo_b.cols() != mid_len
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41MultiGpuRuntime::batch_wo_ab_on_gpu",
                "wo_a/wo_b shape mismatch",
            ));
        }
        if matches!(wo_a, CudaDs41LinearRef::Mxfp4 { .. }) {
            return Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "CudaDs41MultiGpuRuntime::batch_wo_ab_on_gpu",
                "MXFP4 wo_a is not supported",
            ));
        }
        let g = gpu_rank % self.workers.len();
        let mut st = self.workers[g].lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "CudaDs41MultiGpuRuntime::batch_wo_ab_on_gpu",
                "CUDA worker mutex poisoned",
            )
        })?;
        self.driver.set_current_context(st.ctx)?;
        let stream = st.stream;
        let in_bytes = o_flat.len() * 4;
        let mid_bytes = m_tokens * mid_len * 4;
        let out_bytes = m_tokens * dim * 4;

        let d_x = st.d_x.ensure(&self.driver, stream, in_bytes)?;
        let d_xq = st.d_xq.ensure(&self.driver, stream, in_bytes)?;
        let d_mid = st.d_gate.ensure(&self.driver, stream, mid_bytes)?;
        let d_mid_q = st.d_up.ensure(&self.driver, stream, mid_bytes)?;
        let d_y = st.d_y.ensure(&self.driver, stream, out_bytes)?;

        let x_view = f32_as_le_bytes_view(o_flat);
        self.driver
            .memcpy_htod_async(d_x, x_view.as_ref(), stream)?;
        st.launch_act_quant(&self.driver, d_x, d_xq, o_flat_len, m_tokens)?;

        let cached_a = st.weights.get_or_upload(&self.driver, stream, wo_a)?;
        let mut p_ptr = cached_a.primary;
        let mut a_ptr = cached_a.aux;
        let mut xq_ptr = d_xq;
        let mut mid_ptr = d_mid;
        let mut og_u32 = o_groups as u32;
        let mut or_u32 = o_rank as u32;
        let mut gi_u32 = group_in as u32;
        let mut m_u32 = m_tokens as u32;
        let grid_x = (mid_len as u32).div_ceil(4).max(1);
        match wo_a {
            CudaDs41LinearRef::Fp8Block32 { .. } => {
                let mut params: [*mut c_void; 8] = [
                    (&raw mut p_ptr).cast(),
                    (&raw mut a_ptr).cast(),
                    (&raw mut xq_ptr).cast(),
                    (&raw mut mid_ptr).cast(),
                    (&raw mut og_u32).cast(),
                    (&raw mut or_u32).cast(),
                    (&raw mut gi_u32).cast(),
                    (&raw mut m_u32).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        st.funcs.wo_a_fp8,
                        [grid_x, 1, 1],
                        [128, 1, 1],
                        0,
                        stream,
                        &mut params,
                    )?;
                }
            }
            CudaDs41LinearRef::Bf16 { .. } => {
                let mut params: [*mut c_void; 7] = [
                    (&raw mut p_ptr).cast(),
                    (&raw mut xq_ptr).cast(),
                    (&raw mut mid_ptr).cast(),
                    (&raw mut og_u32).cast(),
                    (&raw mut or_u32).cast(),
                    (&raw mut gi_u32).cast(),
                    (&raw mut m_u32).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        st.funcs.wo_a_bf16,
                        [grid_x, 1, 1],
                        [128, 1, 1],
                        0,
                        stream,
                        &mut params,
                    )?;
                }
            }
            CudaDs41LinearRef::Ih4Swar {
                group_size,
                bits_per_4,
                ..
            } => {
                let mut gs = group_size as u32;
                let mut b4 = u32::from(bits_per_4);
                let quads_per_row = group_in / 4;
                let mut words_per_row =
                    (quads_per_row * usize::from(bits_per_4)).div_ceil(32) as u32;
                let mut groups_per_row = group_in.div_ceil(group_size) as u32;
                let mut params: [*mut c_void; 12] = [
                    (&raw mut p_ptr).cast(),
                    (&raw mut a_ptr).cast(),
                    (&raw mut xq_ptr).cast(),
                    (&raw mut mid_ptr).cast(),
                    (&raw mut og_u32).cast(),
                    (&raw mut or_u32).cast(),
                    (&raw mut gi_u32).cast(),
                    (&raw mut gs).cast(),
                    (&raw mut b4).cast(),
                    (&raw mut words_per_row).cast(),
                    (&raw mut groups_per_row).cast(),
                    (&raw mut m_u32).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        st.funcs.wo_a_ih4,
                        [grid_x, 1, 1],
                        [128, 1, 1],
                        0,
                        stream,
                        &mut params,
                    )?;
                }
            }
            CudaDs41LinearRef::Mxfp4 { .. } => unreachable!(),
        }

        let d_b_in = if wo_b.needs_fp8_act_quant() {
            st.launch_act_quant(&self.driver, d_mid, d_mid_q, mid_len, m_tokens)?;
            d_mid_q
        } else {
            d_mid
        };
        let full_mask = if m_tokens >= 8 {
            0xFF_u32
        } else {
            (1_u32 << m_tokens) - 1
        };
        st.launch_linear(&self.driver, wo_b, d_b_in, d_y, m_tokens, full_mask, true)?;
        let out = dtoh_f32_sync(&self.driver, d_y, m_tokens * dim, stream)?;
        if wo_a.cache_id() == 0 {
            if cached_a.primary != 0 {
                let _ = self.driver.free_device_bytes(cached_a.primary);
            }
            if cached_a.aux != 0 {
                let _ = self.driver.free_device_bytes(cached_a.aux);
            }
        }
        Ok(out)
    }

    /// Executes Multi-GPU Expert-Parallel (`EP`) deduplicated MoE across ALL active NVIDIA GPUs
    /// concurrently!
    ///
    /// - Routed experts are sharded deterministically by `expert_id % gpu_count`, keeping each
    ///   expert's `w1/w2/w3` permanently resident in its assigned GPU's VRAM.
    /// - Shared expert runs on GPU 0 alongside GPU 0's routed slice.
    /// - All active GPUs execute asynchronously in parallel via `std::thread::scope`, reducing
    ///   their `[M, dim]` partials cleanly into the final BF16-rounded `[M, dim]` MoE output!
    pub fn batch_moe_dedup_ep(
        &self,
        x_flat: &[f32],
        m_tokens: usize,
        unique_routed: &[CudaDs41DedupExpertRef<'_>],
        shared: CudaDs41SharedExpertRef<'_>,
        swiglu_limit: f32,
    ) -> CoreResult<Vec<f32>> {
        if m_tokens == 0 || m_tokens > CUDA_DS41_MAX_BATCH {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41MultiGpuRuntime::batch_moe_dedup_ep",
                "m_tokens must be in 1..=8",
            ));
        }
        let dim = shared.w1.cols();
        if x_flat.len() != m_tokens * dim {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41MultiGpuRuntime::batch_moe_dedup_ep",
                "x_flat length mismatch",
            ));
        }
        let n_gpus = self.workers.len();
        let mut buckets: Vec<Vec<CudaDs41DedupExpertRef<'_>>> = vec![Vec::new(); n_gpus];
        for &exp in unique_routed {
            buckets[exp.expert_id % n_gpus].push(exp);
        }
        let x_view = f32_as_le_bytes_view(x_flat);
        let x_raw = x_view.as_ref();
        let full_mask = if m_tokens >= 8 {
            0xFF_u32
        } else {
            (1_u32 << m_tokens) - 1
        };

        let partials: Vec<CoreResult<Option<Vec<f32>>>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_gpus);
            for (g, bucket) in buckets.into_iter().enumerate() {
                let run_shared = g == 0;
                if bucket.is_empty() && !run_shared {
                    handles.push(scope.spawn(move || Ok(None)));
                    continue;
                }
                let driver = &self.driver;
                let worker_mtx = &self.workers[g];
                let x_bytes_ref = x_raw;
                handles.push(scope.spawn(move || -> CoreResult<Option<Vec<f32>>> {
                    let mut st = worker_mtx.lock().map_err(|_| {
                        CoreError::quant(
                            QuantErrorCode::SnapshotLeaseConflict,
                            "CudaDs41MultiGpuRuntime::batch_moe_dedup_ep",
                            "CUDA worker mutex poisoned",
                        )
                    })?;
                    driver.set_current_context(st.ctx)?;
                    let stream = st.stream;
                    let x_bytes = x_bytes_ref.len();
                    let out_elems = m_tokens * dim;
                    let out_bytes = out_elems * 4;
                    let mut max_inter = if run_shared { shared.w1.rows() } else { 0 };
                    for e in &bucket {
                        max_inter = max_inter.max(e.w1.rows());
                    }
                    let inter_bytes = m_tokens * max_inter.max(1) * 4;

                    let d_x = st.d_x.ensure(driver, stream, x_bytes)?;
                    let d_xq = st.d_xq.ensure(driver, stream, x_bytes)?;
                    let d_gate = st.d_gate.ensure(driver, stream, inter_bytes)?;
                    let d_up = st.d_up.ensure(driver, stream, inter_bytes)?;
                    let d_act = st.d_act.ensure(driver, stream, inter_bytes)?;
                    let d_act_q = st.d_act_q.ensure(driver, stream, inter_bytes)?;
                    let d_exp_out = st.d_exp_out.ensure(driver, stream, out_bytes)?;
                    let d_accum = st.d_accum.ensure(driver, stream, out_bytes)?;

                    driver.memcpy_htod_async(d_x, x_bytes_ref, st.stream)?;
                    st.launch_zero(driver, d_accum, out_elems)?;

                    let need_x_aq = (run_shared
                        && (shared.w1.needs_fp8_act_quant() || shared.w3.needs_fp8_act_quant()))
                        || bucket
                            .iter()
                            .any(|e| e.w1.needs_fp8_act_quant() || e.w3.needs_fp8_act_quant());
                    if need_x_aq {
                        st.launch_act_quant(driver, d_x, d_xq, dim, m_tokens)?;
                    }

                    for exp in &bucket {
                        let inter = exp.w1.rows();
                        let x1 = if exp.w1.needs_fp8_act_quant() {
                            d_xq
                        } else {
                            d_x
                        };
                        let x3 = if exp.w3.needs_fp8_act_quant() {
                            d_xq
                        } else {
                            d_x
                        };
                        st.launch_linear(
                            driver,
                            exp.w1,
                            x1,
                            d_gate,
                            m_tokens,
                            exp.token_mask,
                            true,
                        )?;
                        st.launch_linear(driver, exp.w3, x3, d_up, m_tokens, exp.token_mask, true)?;
                        st.launch_swiglu_mul(
                            driver,
                            d_gate,
                            d_up,
                            d_act,
                            inter,
                            m_tokens,
                            exp.token_mask,
                            swiglu_limit,
                            exp.route_weights,
                        )?;
                        let d_w2_in = if exp.w2.needs_fp8_act_quant() {
                            st.launch_act_quant(driver, d_act, d_act_q, inter, m_tokens)?;
                            d_act_q
                        } else {
                            d_act
                        };
                        st.launch_linear(
                            driver,
                            exp.w2,
                            d_w2_in,
                            d_exp_out,
                            m_tokens,
                            exp.token_mask,
                            true,
                        )?;
                        st.launch_accum_add(
                            driver,
                            d_accum,
                            d_exp_out,
                            dim,
                            m_tokens,
                            exp.token_mask,
                        )?;
                    }

                    if run_shared {
                        let inter = shared.w1.rows();
                        let x1 = if shared.w1.needs_fp8_act_quant() {
                            d_xq
                        } else {
                            d_x
                        };
                        let x3 = if shared.w3.needs_fp8_act_quant() {
                            d_xq
                        } else {
                            d_x
                        };
                        st.launch_linear(driver, shared.w1, x1, d_gate, m_tokens, full_mask, true)?;
                        st.launch_linear(driver, shared.w3, x3, d_up, m_tokens, full_mask, true)?;
                        st.launch_swiglu_mul(
                            driver,
                            d_gate,
                            d_up,
                            d_act,
                            inter,
                            m_tokens,
                            full_mask,
                            swiglu_limit,
                            [1.0; CUDA_DS41_MAX_BATCH],
                        )?;
                        let d_w2_in = if shared.w2.needs_fp8_act_quant() {
                            st.launch_act_quant(driver, d_act, d_act_q, inter, m_tokens)?;
                            d_act_q
                        } else {
                            d_act
                        };
                        st.launch_linear(
                            driver, shared.w2, d_w2_in, d_exp_out, m_tokens, full_mask, true,
                        )?;
                        st.launch_accum_add(driver, d_accum, d_exp_out, dim, m_tokens, full_mask)?;
                    }

                    let partial = dtoh_f32_sync(driver, d_accum, out_elems, stream)?;
                    Ok(Some(partial))
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(CoreError::IoError(
                            "CUDA DS41 EP worker thread panicked".into(),
                        ))
                    })
                })
                .collect()
        });

        let mut total = vec![0.0_f32; m_tokens * dim];
        for p in partials {
            if let Some(vec) = p? {
                for (dst, &src) in total.iter_mut().zip(vec.iter()) {
                    *dst += src;
                }
            }
        }
        for v in &mut total {
            *v = bf16_round_f32(*v);
        }
        Ok(total)
    }
}

static GLOBAL_CUDA_DS41_RT: OnceLock<Option<CudaDs41MultiGpuRuntime>> = OnceLock::new();

/// Returns a reference to the process-wide multi-GPU NVIDIA CUDA DS41 runtime if a live CUDA
/// driver + NVRTC/nvcc compiler + >=1 NVIDIA GPU are present (cached via `OnceLock`).
#[must_use]
pub fn global_cuda_ds41_runtime() -> Option<&'static CudaDs41MultiGpuRuntime> {
    if std::env::var("TV_DS41_DISABLE_CUDA")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
    {
        return None;
    }
    GLOBAL_CUDA_DS41_RT
        .get_or_init(|| CudaDs41MultiGpuRuntime::try_new(None).ok())
        .as_ref()
}

/// Returns `(gpu_count, first_gpu_name)` when live multi-GPU CUDA DS41 acceleration is active.
#[must_use]
pub fn cuda_ds41_active_summary() -> Option<(usize, String)> {
    let rt = global_cuda_ds41_runtime()?;
    Some((
        rt.gpu_count(),
        rt.info()
            .gpu_names
            .first()
            .cloned()
            .unwrap_or_else(|| "NVIDIA CUDA".to_string()),
    ))
}

#[inline]
fn bf16_round_f32(x: f32) -> f32 {
    let u = x.to_bits();
    if (u & 0x7F80_0000) == 0x7F80_0000 {
        return x;
    }
    let lsb = (u >> 16) & 1;
    let rounded = u.wrapping_add(0x7FFF).wrapping_add(lsb) & 0xFFFF_0000;
    f32::from_bits(rounded)
}

enum F32BytesView<'a> {
    Borrowed(&'a [u8]),
    #[cfg(not(target_endian = "little"))]
    Owned(Vec<u8>),
}

impl AsRef<[u8]> for F32BytesView<'_> {
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::Borrowed(s) => s,
            #[cfg(not(target_endian = "little"))]
            Self::Owned(v) => v.as_slice(),
        }
    }
}

#[inline]
fn f32_as_le_bytes_view(src: &[f32]) -> F32BytesView<'_> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: Little-endian IEEE-754 `f32` slice has identical layout to packed LE bytes.
        let bytes = unsafe {
            core::slice::from_raw_parts(src.as_ptr().cast::<u8>(), src.len().saturating_mul(4))
        };
        F32BytesView::Borrowed(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out = Vec::with_capacity(src.len() * 4);
        for &v in src {
            out.extend_from_slice(&v.to_le_bytes());
        }
        F32BytesView::Owned(out)
    }
}

#[inline]
fn dtoh_f32_sync(
    driver: &DynamicCudaDriver,
    d_ptr: u64,
    elems: usize,
    stream: usize,
) -> CoreResult<Vec<f32>> {
    #[cfg(target_endian = "little")]
    {
        let mut out = vec![0.0_f32; elems];
        let byte_len = elems.saturating_mul(4);
        if byte_len > 0 {
            // SAFETY: `out` is uniquely owned and `byte_len == out.len() * 4` on LE hosts.
            let dst_bytes =
                unsafe { core::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), byte_len) };
            driver.memcpy_dtoh_async(dst_bytes, d_ptr, stream)?;
        }
        driver.synchronize_stream(stream)?;
        Ok(out)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out_bytes = vec![0_u8; elems.saturating_mul(4)];
        if !out_bytes.is_empty() {
            driver.memcpy_dtoh_async(&mut out_bytes, d_ptr, stream)?;
        }
        driver.synchronize_stream(stream)?;
        Ok(out_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

#[cfg(test)]
#[path = "cuda_ds41/tests.rs"]
mod tests;

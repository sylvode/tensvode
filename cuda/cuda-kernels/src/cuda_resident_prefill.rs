//! Batched multi-token GPU prefill (`B <= 64`) for [`CudaResidentDecodeSession`].

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::collections::HashMap;
use std::sync::Mutex;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_device::{
    CUBLASLT_FP8_ALIGNMENT, DynamicCublas, DynamicCublasLt, DynamicCudaDriver, Fp8GemmPlan,
    SmVersion, compile_cuda_source_to_ptx,
};

use crate::cuda_resident::{
    CUDA_Q4_0_BLOCK_ELEMS, CudaResidentDecodeSession, CudaResidentPrecision, DeviceWeightMatrix,
};
use crate::cuda_resident_prefill_src::{CUDA_PREFILL_MAX_CHUNK, CUDA_RESIDENT_PREFILL_SM70_SOURCE};
use crate::cuda_resident_quant::CUDA_NVFP4_BLOCK_ELEMS;

/// Workspace allocated for cuBLASLt FP8 Tensor Core GEMM heuristic algorithms (`4 MiB`).
const CUBLASLT_FP8_WORKSPACE_BYTES: usize = 4 * 1024 * 1024;

/// Selected execution backend for `TV_CUDA_QUANT=fp8` batched prefill GEMMs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp8PrefillBackend {
    /// Native SM89+ `cublasLtMatmul` (`CUDA_R_8F_E4M3 x CUDA_R_8F_E4M3`) with zero weight
    /// dequantization and fused per-row weight scale / bias / residual epilogue.
    CublasLtFp8Gemm,
    /// Legacy dequantize-to-FP16 + `cublasGemmEx` fallback (pre-SM89 GPUs or missing `libcublasLt`).
    DequantToFp16Cublas,
    /// Header-free NVRTC shared-memory tiled FP8 kernel fallback (hosts without `libcublas`).
    TiledFp8Kernel,
}

/// Deterministic, fail-closed dispatch gate for `TV_CUDA_QUANT=fp8` prefill GEMMs.
///
/// On `SM89+` (Ada, Hopper `SM90`, Blackwell `SM100+`) with `libcublasLt` loaded and 16-aligned
/// `(n, k)` dimensions, selects [`Fp8PrefillBackend::CublasLtFp8Gemm`] with zero weight
/// dequantization. When `require_fp8_tc` is `true` (e.g. `TV_CUDA_REQUIRE_FP8_TC=1`), any
/// condition that would force a dequantization fallback fails closed with `CoreError::Unsupported`.
pub fn select_fp8_prefill_backend(
    sm: SmVersion,
    cublaslt_ready: bool,
    cublas_ready: bool,
    require_fp8_tc: bool,
    n: usize,
    k: usize,
) -> CoreResult<Fp8PrefillBackend> {
    let aligned = n > 0
        && k > 0
        && n.is_multiple_of(CUBLASLT_FP8_ALIGNMENT)
        && k.is_multiple_of(CUBLASLT_FP8_ALIGNMENT);
    if sm.sm_code() >= 89 && cublaslt_ready && aligned {
        return Ok(Fp8PrefillBackend::CublasLtFp8Gemm);
    }
    if require_fp8_tc {
        if sm.sm_code() < 89 {
            return Err(CoreError::Unsupported(
                "TV_CUDA_REQUIRE_FP8_TC=1 rejected pre-SM89 GPU lacking native FP8 Tensor Cores",
            ));
        }
        if !cublaslt_ready {
            return Err(CoreError::Unsupported(
                "TV_CUDA_REQUIRE_FP8_TC=1 rejected host without libcublasLt native FP8 support",
            ));
        }
        return Err(CoreError::Unsupported(
            "TV_CUDA_REQUIRE_FP8_TC=1 rejected unaligned FP8 GEMM dimensions (n and k must be multiples of 16)",
        ));
    }
    if cublas_ready {
        Ok(Fp8PrefillBackend::DequantToFp16Cublas)
    } else {
        Ok(Fp8PrefillBackend::TiledFp8Kernel)
    }
}

fn require_fp8_tc_env() -> bool {
    matches!(
        std::env::var("TV_CUDA_REQUIRE_FP8_TC")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

pub(crate) struct CudaPrefillFuncs {
    embed_batch_f16: usize,
    rmsnorm_batch: usize,
    add_rmsnorm_batch: usize,
    gemm_f16_tiled: usize,
    gemm_q4_0_tiled: usize,
    gemm_fp8_tiled: usize,
    gemm_nvfp4_tiled: usize,
    swiglu_batch: usize,
    rope_kv_write_batch_f16: usize,
    gqa_prefill_causal_f16: usize,
    f32_to_f16_vec: usize,
    add_bias_batch: usize,
    dequant_q4_0_to_f16: usize,
    dequant_fp8_to_f16: usize,
    dequant_nvfp4_to_f16: usize,
    row_target_logprob_f32: usize,
    fp8_amax_reduce_f32: usize,
    quantize_f32_to_fp8_e4m3_padded: usize,
    fp8_epilogue_scale_bias: usize,
}

pub(crate) struct CudaPrefillState {
    module: usize,
    funcs: CudaPrefillFuncs,
    cublas: Option<(DynamicCublas, usize)>,
    cublaslt: Option<(DynamicCublasLt, usize)>,
    fp8_plans: Mutex<HashMap<(usize, usize, usize), Fp8GemmPlan>>,
    fp8_cublaslt_hits: std::sync::atomic::AtomicU64,
    fp8_cublaslt_fallbacks: std::sync::atomic::AtomicU64,
    allocations: Vec<u64>,
    d_tok_ids: u64,
    d_hidden: u64,
    d_normed: u64,
    d_qkv: u64,
    d_attn_out: u64,
    d_o_out: u64,
    d_gate: u64,
    d_up: u64,
    d_x_f16: u64,
    d_w_f16_scratch: u64,
    d_x_fp8: u64,
    d_fp8_x_scale: u64,
    d_fp8_unit_scale: u64,
    d_fp8_y_raw: u64,
    d_cublaslt_workspace: u64,
    cublaslt_workspace_bytes: usize,
}

impl CudaPrefillState {
    pub(crate) fn new(
        driver: &DynamicCudaDriver,
        stream: usize,
        sm: SmVersion,
        hidden_dim: usize,
        q_dim: usize,
        kv_dim: usize,
        ffn_dim: usize,
    ) -> CoreResult<Self> {
        let compiled = compile_cuda_source_to_ptx(
            CUDA_RESIDENT_PREFILL_SM70_SOURCE,
            "tv_cuda_resident_prefill_sm70_v4_cublaslt_fp8",
            sm,
        )?;
        let module = driver.load_module(&compiled.ptx_nul)?;
        let funcs = match resolve_prefill_funcs(driver, module) {
            Ok(f) => f,
            Err(e) => {
                driver.unload_module(module);
                return Err(e);
            }
        };

        let cublas = DynamicCublas::open_system_or_env().ok().and_then(|cb| {
            cb.create_handle(stream).ok().map(|h| {
                eprintln!(
                    "[tv-cuda-prefill] Tensor Core cuBLAS active: {} (chunk B={})",
                    cb.loaded_path(),
                    CUDA_PREFILL_MAX_CHUNK
                );
                (cb, h)
            })
        });

        let cublaslt = if sm.sm_code() >= 89 {
            DynamicCublasLt::open_system_or_env().ok().and_then(|lt| {
                lt.create_handle().ok().map(|h| {
                    eprintln!(
                        "[tv-cuda-prefill] cuBLASLt FP8 handle opened: {} ({}); native FP8 hits/fallbacks reported on execution",
                        lt.loaded_path(),
                        sm.sm_arch_tag()
                    );
                    (lt, h)
                })
            })
        } else {
            None
        };

        let chunk = CUDA_PREFILL_MAX_CHUNK;
        let qkv_dim = q_dim + 2 * kv_dim;
        let max_k = hidden_dim.max(q_dim).max(ffn_dim);
        let max_n = hidden_dim.max(qkv_dim).max(ffn_dim);
        let max_w_elems = (hidden_dim * qkv_dim)
            .max(q_dim * hidden_dim)
            .max(hidden_dim * ffn_dim);
        let w_scratch_bytes = if cublas.is_some() {
            max_w_elems.saturating_mul(2)
        } else {
            256
        };
        let has_lt = cublaslt.is_some();
        let fp8_x_bytes = if has_lt { chunk * max_k } else { 256 };
        let fp8_y_raw_bytes = if has_lt { chunk * max_n * 4 } else { 256 };
        let cublaslt_workspace_bytes = if has_lt {
            CUBLASLT_FP8_WORKSPACE_BYTES
        } else {
            0
        };
        let sizes = [
            chunk * 4,
            chunk * hidden_dim * 4,
            chunk * hidden_dim * 4,
            chunk * qkv_dim * 4,
            chunk * q_dim * 4,
            chunk * hidden_dim * 4,
            chunk * ffn_dim * 4,
            chunk * ffn_dim * 4,
            chunk * max_k * 2,
            w_scratch_bytes,
            fp8_x_bytes,
            256,
            256,
            fp8_y_raw_bytes,
            cublaslt_workspace_bytes.max(256),
        ];
        let mut ptrs = Vec::with_capacity(sizes.len());
        for &sz in &sizes {
            match driver.alloc_device_bytes(sz.max(256)) {
                Ok(p) => {
                    ptrs.push(p);
                    if let Err(e) = driver.memset_d8_async(p, 0, sz.max(256), stream) {
                        for dp in ptrs {
                            let _ = driver.free_device_bytes(dp);
                        }
                        if let Some((cb, h)) = cublas {
                            cb.destroy_handle(h);
                        }
                        if let Some((lt, h)) = cublaslt {
                            lt.destroy_handle(h);
                        }
                        driver.unload_module(module);
                        return Err(e);
                    }
                }
                Err(e) => {
                    for dp in ptrs {
                        let _ = driver.free_device_bytes(dp);
                    }
                    if let Some((cb, h)) = cublas {
                        cb.destroy_handle(h);
                    }
                    if let Some((lt, h)) = cublaslt {
                        lt.destroy_handle(h);
                    }
                    driver.unload_module(module);
                    return Err(e);
                }
            }
        }
        // Initialize constant unit scale `1.0f` for cuBLASLt FP8 weight matrix A.
        let one_f32_bytes = 1.0_f32.to_le_bytes();
        driver.memcpy_htod_async(ptrs[12], &one_f32_bytes, stream)?;
        driver.synchronize_stream(stream)?;
        Ok(Self {
            module,
            funcs,
            cublas,
            cublaslt,
            fp8_plans: Mutex::new(HashMap::new()),
            fp8_cublaslt_hits: std::sync::atomic::AtomicU64::new(0),
            fp8_cublaslt_fallbacks: std::sync::atomic::AtomicU64::new(0),
            d_tok_ids: ptrs[0],
            d_hidden: ptrs[1],
            d_normed: ptrs[2],
            d_qkv: ptrs[3],
            d_attn_out: ptrs[4],
            d_o_out: ptrs[5],
            d_gate: ptrs[6],
            d_up: ptrs[7],
            d_x_f16: ptrs[8],
            d_w_f16_scratch: ptrs[9],
            d_x_fp8: ptrs[10],
            d_fp8_x_scale: ptrs[11],
            d_fp8_unit_scale: ptrs[12],
            d_fp8_y_raw: ptrs[13],
            d_cublaslt_workspace: ptrs[14],
            cublaslt_workspace_bytes,
            allocations: ptrs,
        })
    }

    pub(crate) fn destroy(&mut self, driver: &DynamicCudaDriver) {
        if let Some((lt, handle)) = self.cublaslt.take() {
            if let Ok(mut guard) = self.fp8_plans.lock() {
                for (_, plan) in guard.drain() {
                    lt.destroy_fp8_plan(plan);
                }
            }
            lt.destroy_handle(handle);
        }
        if let Some((cb, handle)) = self.cublas.take() {
            cb.destroy_handle(handle);
        }
        for &dptr in &self.allocations {
            let _ = driver.free_device_bytes(dptr);
        }
        self.allocations.clear();
        driver.unload_module(self.module);
        self.module = 0;
    }
}

fn resolve_prefill_funcs(
    driver: &DynamicCudaDriver,
    module: usize,
) -> CoreResult<CudaPrefillFuncs> {
    Ok(CudaPrefillFuncs {
        embed_batch_f16: driver.get_function(module, b"tv_cuda_embed_batch_f16\0")?,
        rmsnorm_batch: driver.get_function(module, b"tv_cuda_rmsnorm_batch\0")?,
        add_rmsnorm_batch: driver.get_function(module, b"tv_cuda_add_rmsnorm_batch\0")?,
        gemm_f16_tiled: driver.get_function(module, b"tv_cuda_gemm_f16_tiled\0")?,
        gemm_q4_0_tiled: driver.get_function(module, b"tv_cuda_gemm_q4_0_tiled\0")?,
        gemm_fp8_tiled: driver.get_function(module, b"tv_cuda_gemm_fp8_tiled\0")?,
        gemm_nvfp4_tiled: driver.get_function(module, b"tv_cuda_gemm_nvfp4_tiled\0")?,
        swiglu_batch: driver.get_function(module, b"tv_cuda_swiglu_batch\0")?,
        rope_kv_write_batch_f16: driver
            .get_function(module, b"tv_cuda_rope_kv_write_batch_f16\0")?,
        gqa_prefill_causal_f16: driver.get_function(module, b"tv_cuda_gqa_prefill_causal_f16\0")?,
        f32_to_f16_vec: driver.get_function(module, b"tv_cuda_f32_to_f16_vec\0")?,
        add_bias_batch: driver.get_function(module, b"tv_cuda_add_bias_batch\0")?,
        dequant_q4_0_to_f16: driver.get_function(module, b"tv_cuda_dequant_q4_0_to_f16\0")?,
        dequant_fp8_to_f16: driver.get_function(module, b"tv_cuda_dequant_fp8_to_f16\0")?,
        dequant_nvfp4_to_f16: driver.get_function(module, b"tv_cuda_dequant_nvfp4_to_f16\0")?,
        row_target_logprob_f32: driver.get_function(module, b"tv_cuda_row_target_logprob_f32\0")?,
        fp8_amax_reduce_f32: driver.get_function(module, b"tv_cuda_fp8_amax_reduce_f32\0")?,
        quantize_f32_to_fp8_e4m3_padded: driver
            .get_function(module, b"tv_cuda_quantize_f32_to_fp8_e4m3_padded\0")?,
        fp8_epilogue_scale_bias: driver
            .get_function(module, b"tv_cuda_fp8_epilogue_scale_bias\0")?,
    })
}

impl CudaResidentDecodeSession {
    /// Batched multi-token GPU prefill populating the resident FP16 KV cache for `token_ids`
    /// starting at `start_pos`, using shared-memory tiled GEMMs (`B <= 64`) and skipping
    /// unnecessary LM head projections.
    pub fn prefill_tokens(&mut self, token_ids: &[u32], start_pos: usize) -> CoreResult<()> {
        if token_ids.is_empty() {
            return Ok(());
        }
        let end_pos = start_pos
            .checked_add(token_ids.len())
            .filter(|&end| end <= self.spec.max_seq_len)
            .ok_or(CoreError::InvalidLayout(
                "CudaResidentDecodeSession::prefill_tokens exceeds max_seq_len",
            ))?;
        self.ensure_kv_capacity(end_pos)?;

        let disable_batch = matches!(
            std::env::var("TV_CUDA_BATCH_PREFILL")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "0" | "false" | "off" | "no"
        );
        if disable_batch || token_ids.len() <= 2 {
            for (i, &tok) in token_ids.iter().enumerate() {
                let _ = self.step_token_argmax(tok, start_pos + i)?;
            }
            return Ok(());
        }

        self.driver.set_current_context(self.primary_ctx)?;
        if self.prefill_state.is_none() {
            let st = CudaPrefillState::new(
                &self.driver,
                self.stream,
                self.sm,
                self.spec.hidden_dim,
                self.spec.q_dim(),
                self.spec.kv_dim(),
                self.spec.ffn_dim,
            )?;
            self.prefill_state = Some(st);
        }

        let mut offset = 0_usize;
        while offset < token_ids.len() {
            let chunk_len = (token_ids.len() - offset).min(CUDA_PREFILL_MAX_CHUNK);
            let slice = &token_ids[offset..offset + chunk_len];
            self.run_prefill_chunk(slice, start_pos + offset)?;
            offset += chunk_len;
        }
        self.driver.synchronize_stream(self.stream)
    }

    fn ensure_prefill_state(&mut self) -> CoreResult<()> {
        if self.prefill_state.is_none() {
            let st = CudaPrefillState::new(
                &self.driver,
                self.stream,
                self.sm,
                self.spec.hidden_dim,
                self.spec.q_dim(),
                self.spec.kv_dim(),
                self.spec.ffn_dim,
            )?;
            self.prefill_state = Some(st);
        }
        Ok(())
    }

    /// Runs a single-pass GPU-resident forward pass over `token_ids` starting at `start_pos`
    /// with **zero LM-head GEMV**, applies `final_norm` on GPU to the final token, and copies
    /// back only `hidden_dim * 4` bytes (`~6 KB` for 1.5B).
    ///
    /// Used by `POST /v1/decisions` (Loop-1 `< 8 ms`) and `tv-train compose extract` to eliminate
    /// single-threaded host CPU fallback.
    pub fn prefill_final_norm_hidden(
        &mut self,
        token_ids: &[u32],
        start_pos: usize,
    ) -> CoreResult<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(CoreError::InvalidLayout(
                "CudaResidentDecodeSession::prefill_final_norm_hidden requires non-empty tokens",
            ));
        }
        let end_pos = start_pos
            .checked_add(token_ids.len())
            .filter(|&end| end <= self.spec.max_seq_len)
            .ok_or(CoreError::InvalidLayout(
                "CudaResidentDecodeSession::prefill_final_norm_hidden exceeds max_seq_len",
            ))?;
        self.ensure_kv_capacity(end_pos)?;
        self.driver.set_current_context(self.primary_ctx)?;
        self.ensure_prefill_state()?;

        let mut offset = 0_usize;
        let mut last_chunk_len = 0_usize;
        while offset < token_ids.len() {
            let chunk_len = (token_ids.len() - offset).min(CUDA_PREFILL_MAX_CHUNK);
            let slice = &token_ids[offset..offset + chunk_len];
            self.run_prefill_chunk(slice, start_pos + offset)?;
            last_chunk_len = chunk_len;
            offset += chunk_len;
        }

        let pf = self
            .prefill_state
            .as_ref()
            .ok_or(CoreError::InvalidLayout("prefill state not initialized"))?;
        let hidden_dim = self.spec.hidden_dim;
        let last_row_off = (last_chunk_len - 1)
            .checked_mul(hidden_dim)
            .and_then(|e| e.checked_mul(4))
            .ok_or(CoreError::InvalidLayout("hidden offset overflow"))?
            as u64;
        let mut x = pf.d_hidden.wrapping_add(last_row_off);
        let mut w = self.d_final_norm;
        let mut y = self.d_normed;
        let mut hidden_u = hidden_dim as u32;
        let mut eps = self.spec.rms_eps;
        let mut params: [*mut c_void; 5] = [
            (&raw mut x).cast(),
            (&raw mut w).cast(),
            (&raw mut y).cast(),
            (&raw mut hidden_u).cast(),
            (&raw mut eps).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.rmsnorm_1row,
                [1, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )?;
        }

        let mut host_bytes = vec![0_u8; hidden_dim * 4];
        self.driver
            .memcpy_dtoh_async(&mut host_bytes, self.d_normed, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        let out: Vec<f32> = host_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok(out)
    }

    /// Evaluates the exact summed target token log-probability for positions
    /// `response_start_pos .. (token_ids.len() - 1)` 100% on GPU:
    /// batched cuBLAS transformer prefill -> GPU `final_norm` -> cuBLAS Tensor Core LM-head
    /// matmul (tiled) -> GPU `tv_cuda_row_target_logprob_f32` -> 4-byte-per-token D2H copy.
    pub fn score_sequence_logprob(
        &mut self,
        token_ids: &[u32],
        response_start_pos: usize,
    ) -> CoreResult<f64> {
        if token_ids.len() < 2 {
            return Ok(0.0);
        }
        let seq_len = token_ids.len();
        if seq_len > self.spec.max_seq_len {
            return Err(CoreError::InvalidLayout(
                "CudaResidentDecodeSession::score_sequence_logprob exceeds max_seq_len",
            ));
        }
        let start_pos = response_start_pos;
        let eval_end = seq_len - 1;
        if start_pos >= eval_end {
            return Ok(0.0);
        }

        self.reset_kv();
        self.ensure_kv_capacity(eval_end)?;
        self.driver.set_current_context(self.primary_ctx)?;
        self.ensure_prefill_state()?;

        const TILE_ROWS: usize = 8;
        let vocab_size = self.spec.vocab_size;
        let hidden_dim = self.spec.hidden_dim;
        let logits_tile_bytes = TILE_ROWS
            .checked_mul(vocab_size)
            .and_then(|e| e.checked_mul(4))
            .ok_or(CoreError::InvalidLayout("logits tile size overflow"))?;

        let d_logits_tile = self.driver.alloc_device_bytes(logits_tile_bytes.max(256))?;
        let d_targets = match self.driver.alloc_device_bytes((TILE_ROWS * 4).max(256)) {
            Ok(p) => p,
            Err(e) => {
                let _ = self.driver.free_device_bytes(d_logits_tile);
                return Err(e);
            }
        };
        let d_out_lp = match self.driver.alloc_device_bytes((TILE_ROWS * 4).max(256)) {
            Ok(p) => p,
            Err(e) => {
                let _ = self.driver.free_device_bytes(d_targets);
                let _ = self.driver.free_device_bytes(d_logits_tile);
                return Err(e);
            }
        };

        let result = (|| -> CoreResult<f64> {
            let mut total_lp = 0.0_f64;
            let mut offset = 0_usize;
            while offset < eval_end {
                let chunk_len = (eval_end - offset).min(CUDA_PREFILL_MAX_CHUNK);
                let chunk_slice = &token_ids[offset..offset + chunk_len];
                self.run_prefill_chunk(chunk_slice, offset)?;

                let chunk_start = offset;
                let chunk_end = offset + chunk_len;
                let ov_start = chunk_start.max(start_pos);
                let ov_end = chunk_end.min(eval_end);

                if ov_start < ov_end {
                    let pf = self
                        .prefill_state
                        .as_ref()
                        .ok_or(CoreError::InvalidLayout("prefill state not initialized"))?;
                    let mut pos = ov_start;
                    while pos < ov_end {
                        let m = (ov_end - pos).min(TILE_ROWS);
                        let local_row = pos - chunk_start;
                        let hid_off = (local_row * hidden_dim * 4) as u64;
                        let d_hid_slice = pf.d_hidden.wrapping_add(hid_off);

                        // 1. Apply final RMSNorm on the m active rows into pf.d_normed.
                        let mut x = d_hid_slice;
                        let mut w = self.d_final_norm;
                        let mut y = pf.d_normed;
                        let mut hidden_u = hidden_dim as u32;
                        let mut eps = self.spec.rms_eps;
                        let mut norm_p: [*mut c_void; 5] = [
                            (&raw mut x).cast(),
                            (&raw mut w).cast(),
                            (&raw mut y).cast(),
                            (&raw mut hidden_u).cast(),
                            (&raw mut eps).cast(),
                        ];
                        unsafe {
                            self.driver.launch_kernel_raw(
                                pf.funcs.rmsnorm_batch,
                                [m as u32, 1, 1],
                                [256, 1, 1],
                                0,
                                self.stream,
                                &mut norm_p,
                            )?;
                        }

                        // 2. Compute [m, vocab_size] logits on GPU (cuBLAS FP16 GEMM when FP16,
                        //    or resident quantized GEMV per row without overflowing w_scratch).
                        if matches!(self.precision, CudaResidentPrecision::Fp16) {
                            self.enqueue_prefill_gemm(
                                pf,
                                pf.d_normed,
                                self.d_lm_head,
                                0,
                                d_logits_tile,
                                m,
                                hidden_dim,
                                vocab_size,
                                false,
                            )?;
                        } else {
                            for r in 0..m {
                                let row_x = pf.d_normed.wrapping_add((r * hidden_dim * 4) as u64);
                                let row_y = d_logits_tile.wrapping_add((r * vocab_size * 4) as u64);
                                self.enqueue_linear(
                                    row_x,
                                    self.d_lm_head,
                                    0,
                                    row_y,
                                    hidden_dim,
                                    vocab_size,
                                    false,
                                )?;
                            }
                        }

                        // 3. Upload m target token IDs and compute exact log-softmax on GPU.
                        let mut tgt_bytes = Vec::with_capacity(m * 4);
                        for r in 0..m {
                            let tgt = token_ids[pos + r + 1];
                            tgt_bytes.extend_from_slice(&tgt.to_le_bytes());
                        }
                        self.driver
                            .memcpy_htod_async(d_targets, &tgt_bytes, self.stream)?;

                        let mut lg = d_logits_tile;
                        let mut tg = d_targets;
                        let mut olp = d_out_lp;
                        let mut vu = vocab_size as u32;
                        let mut lp_p: [*mut c_void; 4] = [
                            (&raw mut lg).cast(),
                            (&raw mut tg).cast(),
                            (&raw mut olp).cast(),
                            (&raw mut vu).cast(),
                        ];
                        unsafe {
                            self.driver.launch_kernel_raw(
                                pf.funcs.row_target_logprob_f32,
                                [m as u32, 1, 1],
                                [256, 1, 1],
                                0,
                                self.stream,
                                &mut lp_p,
                            )?;
                        }

                        // 4. Copy back only m * 4 bytes (<= 32 bytes) to host.
                        let mut lp_bytes = vec![0_u8; m * 4];
                        self.driver
                            .memcpy_dtoh_async(&mut lp_bytes, d_out_lp, self.stream)?;
                        self.driver.synchronize_stream(self.stream)?;
                        for r in 0..m {
                            let tgt = token_ids[pos + r + 1] as usize;
                            if tgt < vocab_size {
                                let val = f32::from_le_bytes([
                                    lp_bytes[r * 4],
                                    lp_bytes[r * 4 + 1],
                                    lp_bytes[r * 4 + 2],
                                    lp_bytes[r * 4 + 3],
                                ]);
                                total_lp += f64::from(val);
                            }
                        }
                        pos += m;
                    }
                }
                offset += chunk_len;
            }
            Ok(total_lp)
        })();

        let _ = self.driver.synchronize_stream(self.stream);
        let _ = self.driver.free_device_bytes(d_out_lp);
        let _ = self.driver.free_device_bytes(d_targets);
        let _ = self.driver.free_device_bytes(d_logits_tile);
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_prefill_gemm(
        &self,
        pf: &CudaPrefillState,
        d_x: u64,
        w: DeviceWeightMatrix,
        d_bias: u64,
        d_y: u64,
        m_len: usize,
        k: usize,
        n: usize,
        add_res: bool,
    ) -> CoreResult<()> {
        let mut x = d_x;
        let mut w_pri = w.primary;
        let mut b = if d_bias != 0 {
            d_bias
        } else {
            self.d_zero_bias
        };
        let mut y = d_y;
        let mut mu = m_len as u32;
        let mut ku = k as u32;
        let mut nu = n as u32;
        let mut has_b = u32::from(d_bias != 0);
        let mut add_r = u32::from(add_res);

        // Native SM89+ cuBLASLt FP8 E4M3 x E4M3 Tensor Core prefill path (zero weight dequant).
        if self.precision == CudaResidentPrecision::Fp8E4M3 {
            let require_fp8_tc = require_fp8_tc_env();
            let backend = select_fp8_prefill_backend(
                self.sm,
                pf.cublaslt.is_some(),
                pf.cublas.is_some(),
                require_fp8_tc,
                n,
                k,
            )?;
            if backend == Fp8PrefillBackend::CublasLtFp8Gemm
                && let Some((ref lt, lt_handle)) = pf.cublaslt
            {
                let m_pad = m_len.next_multiple_of(CUBLASLT_FP8_ALIGNMENT);
                let plan_res: CoreResult<bool> = (|| {
                    let mut guard = pf.fp8_plans.lock().map_err(|_| {
                        CoreError::InvalidLayout("cuBLASLt FP8 plan cache mutex poisoned")
                    })?;
                    let key = (m_pad, n, k);
                    if let std::collections::hash_map::Entry::Vacant(slot) = guard.entry(key) {
                        let plan = lt.create_fp8_plan(
                            lt_handle,
                            m_pad,
                            n,
                            k,
                            pf.d_fp8_unit_scale,
                            pf.d_fp8_x_scale,
                            pf.cublaslt_workspace_bytes,
                        )?;
                        slot.insert(plan);
                    }
                    let plan = guard
                        .get(&key)
                        .ok_or(CoreError::InvalidLayout("cached cuBLASLt FP8 plan missing"))?;

                    // 1. Dynamic per-tensor activation scale on GPU (zero host sync).
                    let mut total_x = (m_len * k) as u32;
                    let mut d_x_sc = pf.d_fp8_x_scale;
                    let mut amax_p: [*mut c_void; 3] = [
                        (&raw mut x).cast(),
                        (&raw mut d_x_sc).cast(),
                        (&raw mut total_x).cast(),
                    ];
                    unsafe {
                        self.driver.launch_kernel_raw(
                            pf.funcs.fp8_amax_reduce_f32,
                            [1, 1, 1],
                            [256, 1, 1],
                            0,
                            self.stream,
                            &mut amax_p,
                        )?;
                    }

                    // 2. Quantize FP32 activations -> FP8 E4M3FN with 16-row zero padding.
                    let mut d_xfp8 = pf.d_x_fp8;
                    let mut m_pad_u = m_pad as u32;
                    let total_pad = (m_pad * k) as u32;
                    let mut q_p: [*mut c_void; 6] = [
                        (&raw mut x).cast(),
                        (&raw mut d_x_sc).cast(),
                        (&raw mut d_xfp8).cast(),
                        (&raw mut mu).cast(),
                        (&raw mut m_pad_u).cast(),
                        (&raw mut ku).cast(),
                    ];
                    unsafe {
                        self.driver.launch_kernel_raw(
                            pf.funcs.quantize_f32_to_fp8_e4m3_padded,
                            [total_pad.div_ceil(256), 1, 1],
                            [256, 1, 1],
                            0,
                            self.stream,
                            &mut q_p,
                        )?;
                    }

                    // 3. Native cuBLASLt FP8 Tensor Core GEMM (W_fp8 directly, zero dequant).
                    lt.execute_fp8_plan(
                        lt_handle,
                        plan,
                        w.primary,
                        pf.d_x_fp8,
                        pf.d_fp8_y_raw,
                        pf.d_cublaslt_workspace,
                        pf.cublaslt_workspace_bytes,
                        self.stream,
                    )?;
                    Ok(plan.output_dtype.is_f16())
                })();

                match plan_res {
                    Ok(raw_is_f16) => {
                        let hits = pf
                            .fp8_cublaslt_hits
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                            + 1;
                        if hits == 1 {
                            eprintln!(
                                "[tv-cuda-prefill] cuBLASLt FP8 Tensor Core GEMM first hit confirmed (shape m_pad={m_pad}, n={n}, k={k}, raw_f16={raw_is_f16})"
                            );
                        }
                        // 4. Fused per-row weight scale + bias + residual epilogue on rows 0..m_len.
                        let mut d_raw = pf.d_fp8_y_raw;
                        let mut w_sc = w.aux;
                        let mut raw_f16_u = u32::from(raw_is_f16);
                        let total_y = (m_len * n) as u32;
                        let mut ep_p: [*mut c_void; 9] = [
                            (&raw mut d_raw).cast(),
                            (&raw mut w_sc).cast(),
                            (&raw mut b).cast(),
                            (&raw mut y).cast(),
                            (&raw mut mu).cast(),
                            (&raw mut nu).cast(),
                            (&raw mut has_b).cast(),
                            (&raw mut add_r).cast(),
                            (&raw mut raw_f16_u).cast(),
                        ];
                        unsafe {
                            self.driver.launch_kernel_raw(
                                pf.funcs.fp8_epilogue_scale_bias,
                                [total_y.div_ceil(256), 1, 1],
                                [256, 1, 1],
                                0,
                                self.stream,
                                &mut ep_p,
                            )?;
                        }
                        return Ok(());
                    }
                    Err(e) if require_fp8_tc => return Err(e),
                    Err(e) => {
                        let fb = pf
                            .fp8_cublaslt_fallbacks
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                            + 1;
                        if fb == 1 {
                            eprintln!(
                                "[tv-cuda-prefill] cuBLASLt FP8 plan rejected ({e}); falling back (hits={}, fallbacks={fb})",
                                pf.fp8_cublaslt_hits
                                    .load(std::sync::atomic::Ordering::Relaxed)
                            );
                        }
                    }
                }
            }
        }

        // Fast Tensor Core path via runtime-loaded cuBLAS (`cublasGemmEx` FP16xFP16->FP32).
        if let Some((ref cb, cb_handle)) = pf.cublas {
            let mut total_x = (m_len * k) as u32;
            let mut xf16 = pf.d_x_f16;
            let mut cast_p: [*mut c_void; 3] = [
                (&raw mut x).cast(),
                (&raw mut xf16).cast(),
                (&raw mut total_x).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    pf.funcs.f32_to_f16_vec,
                    [total_x.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut cast_p,
                )?;
            }

            let d_w_f16 = match self.precision {
                CudaResidentPrecision::Fp16 => w.primary,
                CudaResidentPrecision::Q4_0 | CudaResidentPrecision::Q4_0Dp4a => {
                    let mut w_qs = w.aux;
                    let mut dst_w = pf.d_w_f16_scratch;
                    let mut bpr = k.div_ceil(CUDA_Q4_0_BLOCK_ELEMS) as u32;
                    let total_words = (n as u64) * (bpr as u64) * 4;
                    let mut dp: [*mut c_void; 6] = [
                        (&raw mut w_pri).cast(),
                        (&raw mut w_qs).cast(),
                        (&raw mut dst_w).cast(),
                        (&raw mut ku).cast(),
                        (&raw mut nu).cast(),
                        (&raw mut bpr).cast(),
                    ];
                    unsafe {
                        self.driver.launch_kernel_raw(
                            pf.funcs.dequant_q4_0_to_f16,
                            [(total_words.div_ceil(256)) as u32, 1, 1],
                            [256, 1, 1],
                            0,
                            self.stream,
                            &mut dp,
                        )?;
                    }
                    pf.d_w_f16_scratch
                }
                CudaResidentPrecision::Fp8E4M3 => {
                    let mut w_sc = w.aux;
                    let mut dst_w = pf.d_w_f16_scratch;
                    let total = (n as u64) * (k as u64);
                    let mut dp: [*mut c_void; 5] = [
                        (&raw mut w_pri).cast(),
                        (&raw mut w_sc).cast(),
                        (&raw mut dst_w).cast(),
                        (&raw mut ku).cast(),
                        (&raw mut nu).cast(),
                    ];
                    unsafe {
                        self.driver.launch_kernel_raw(
                            pf.funcs.dequant_fp8_to_f16,
                            [(total.div_ceil(256)) as u32, 1, 1],
                            [256, 1, 1],
                            0,
                            self.stream,
                            &mut dp,
                        )?;
                    }
                    pf.d_w_f16_scratch
                }
                CudaResidentPrecision::Nvfp4 => {
                    let mut w_qs = w.aux;
                    let mut dst_w = pf.d_w_f16_scratch;
                    let mut bpr = k.div_ceil(CUDA_NVFP4_BLOCK_ELEMS) as u32;
                    let total_blks = (n as u64) * (bpr as u64);
                    let mut dp: [*mut c_void; 6] = [
                        (&raw mut w_pri).cast(),
                        (&raw mut w_qs).cast(),
                        (&raw mut dst_w).cast(),
                        (&raw mut ku).cast(),
                        (&raw mut nu).cast(),
                        (&raw mut bpr).cast(),
                    ];
                    unsafe {
                        self.driver.launch_kernel_raw(
                            pf.funcs.dequant_nvfp4_to_f16,
                            [(total_blks.div_ceil(256)) as u32, 1, 1],
                            [256, 1, 1],
                            0,
                            self.stream,
                            &mut dp,
                        )?;
                    }
                    pf.d_w_f16_scratch
                }
            };

            cb.gemm_f16_f16_f32_rowmajor(
                cb_handle, m_len, n, k, pf.d_x_f16, d_w_f16, d_y, add_res,
            )?;

            if d_bias != 0 {
                let total_y = (m_len * n) as u32;
                let mut bp: [*mut c_void; 4] = [
                    (&raw mut y).cast(),
                    (&raw mut b).cast(),
                    (&raw mut mu).cast(),
                    (&raw mut nu).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        pf.funcs.add_bias_batch,
                        [total_y.div_ceil(256), 1, 1],
                        [256, 1, 1],
                        0,
                        self.stream,
                        &mut bp,
                    )?;
                }
            }
            return Ok(());
        }

        let grid = [(n.div_ceil(32)) as u32, (m_len.div_ceil(16)) as u32, 1];
        let block = [16, 16, 1];

        match self.precision {
            CudaResidentPrecision::Fp16 => {
                let mut params: [*mut c_void; 9] = [
                    (&raw mut x).cast(),
                    (&raw mut w_pri).cast(),
                    (&raw mut b).cast(),
                    (&raw mut y).cast(),
                    (&raw mut mu).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut has_b).cast(),
                    (&raw mut add_r).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        pf.funcs.gemm_f16_tiled,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )
                }
            }
            CudaResidentPrecision::Q4_0 | CudaResidentPrecision::Q4_0Dp4a => {
                let mut w_qs = w.aux;
                let mut bpr = k.div_ceil(CUDA_Q4_0_BLOCK_ELEMS) as u32;
                let mut params: [*mut c_void; 11] = [
                    (&raw mut x).cast(),
                    (&raw mut w_pri).cast(),
                    (&raw mut w_qs).cast(),
                    (&raw mut b).cast(),
                    (&raw mut y).cast(),
                    (&raw mut mu).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut bpr).cast(),
                    (&raw mut has_b).cast(),
                    (&raw mut add_r).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        pf.funcs.gemm_q4_0_tiled,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )
                }
            }
            CudaResidentPrecision::Fp8E4M3 => {
                let mut w_sc = w.aux;
                let mut params: [*mut c_void; 10] = [
                    (&raw mut x).cast(),
                    (&raw mut w_pri).cast(),
                    (&raw mut w_sc).cast(),
                    (&raw mut b).cast(),
                    (&raw mut y).cast(),
                    (&raw mut mu).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut has_b).cast(),
                    (&raw mut add_r).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        pf.funcs.gemm_fp8_tiled,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )
                }
            }
            CudaResidentPrecision::Nvfp4 => {
                let mut w_qs = w.aux;
                let mut bpr = k.div_ceil(CUDA_NVFP4_BLOCK_ELEMS) as u32;
                let mut params: [*mut c_void; 11] = [
                    (&raw mut x).cast(),
                    (&raw mut w_pri).cast(),
                    (&raw mut w_qs).cast(),
                    (&raw mut b).cast(),
                    (&raw mut y).cast(),
                    (&raw mut mu).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut bpr).cast(),
                    (&raw mut has_b).cast(),
                    (&raw mut add_r).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        pf.funcs.gemm_nvfp4_tiled,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )
                }
            }
        }
    }

    fn run_prefill_chunk(&self, tokens: &[u32], start_pos: usize) -> CoreResult<()> {
        let pf = self
            .prefill_state
            .as_ref()
            .ok_or(CoreError::InvalidLayout("prefill state not initialized"))?;
        let m_len = tokens.len();
        let mut tok_bytes = Vec::with_capacity(m_len * 4);
        for &t in tokens {
            tok_bytes.extend_from_slice(&t.to_le_bytes());
        }
        self.driver
            .memcpy_htod_async(pf.d_tok_ids, &tok_bytes, self.stream)?;

        let mut mu = m_len as u32;
        let mut vocab = self.spec.vocab_size as u32;
        let mut hidden_u = self.spec.hidden_dim as u32;
        let mut eps = self.spec.rms_eps;
        let q_dim = self.spec.q_dim();
        let kv_dim = self.spec.kv_dim();
        let qkv_dim = q_dim + 2 * kv_dim;
        let half_dim = self.spec.head_dim / 2;
        let num_q_u = self.spec.num_q_heads as u32;
        let num_kv_u = self.spec.num_kv_heads as u32;
        let gqa_ratio = (self.spec.num_q_heads / self.spec.num_kv_heads) as u32;
        let head_dim_u = self.spec.head_dim as u32;
        let q_dim_u = q_dim as u32;
        let kv_dim_u = kv_dim as u32;
        let qkv_dim_u = qkv_dim as u32;
        let start_pos_u = start_pos as u32;

        // 1. Batched embedding lookup.
        {
            let mut emb = self.d_embed;
            let mut dst = pf.d_hidden;
            let mut tids = pf.d_tok_ids;
            let mut params: [*mut c_void; 6] = [
                (&raw mut emb).cast(),
                (&raw mut dst).cast(),
                (&raw mut tids).cast(),
                (&raw mut mu).cast(),
                (&raw mut vocab).cast(),
                (&raw mut hidden_u).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    pf.funcs.embed_batch_f16,
                    [(self.spec.hidden_dim.div_ceil(256)) as u32, mu, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut params,
                )?;
            }
        }

        // 2. All Transformer layers (no LM head needed for prefix KV population).
        for layer in &self.layers {
            {
                let mut x = pf.d_hidden;
                let mut w = layer.attn_norm;
                let mut y = pf.d_normed;
                let mut params: [*mut c_void; 5] = [
                    (&raw mut x).cast(),
                    (&raw mut w).cast(),
                    (&raw mut y).cast(),
                    (&raw mut hidden_u).cast(),
                    (&raw mut eps).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        pf.funcs.rmsnorm_batch,
                        [mu, 1, 1],
                        [256, 1, 1],
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }

            self.enqueue_prefill_gemm(
                pf,
                pf.d_normed,
                layer.qkv_w,
                layer.qkv_bias,
                pf.d_qkv,
                m_len,
                self.spec.hidden_dim,
                qkv_dim,
                false,
            )?;

            {
                let mut qkv = pf.d_qkv;
                let mut inv = self.d_inv_freqs;
                let mut kc = layer.k_cache;
                let mut vc = layer.v_cache;
                let mut sp = start_pos_u;
                let mut hd = head_dim_u;
                let mut nq = num_q_u;
                let mut nkv = num_kv_u;
                let mut qd = q_dim_u;
                let mut kvd = kv_dim_u;
                let mut qkvd = qkv_dim_u;
                let mut params: [*mut c_void; 11] = [
                    (&raw mut qkv).cast(),
                    (&raw mut inv).cast(),
                    (&raw mut kc).cast(),
                    (&raw mut vc).cast(),
                    (&raw mut sp).cast(),
                    (&raw mut hd).cast(),
                    (&raw mut nq).cast(),
                    (&raw mut nkv).cast(),
                    (&raw mut qd).cast(),
                    (&raw mut kvd).cast(),
                    (&raw mut qkvd).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        pf.funcs.rope_kv_write_batch_f16,
                        [(half_dim.div_ceil(32)) as u32, num_q_u, mu],
                        [32, 1, 1],
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }

            {
                let mut qkv = pf.d_qkv;
                let mut kc = layer.k_cache;
                let mut vc = layer.v_cache;
                let mut out = pf.d_attn_out;
                let mut sp = start_pos_u;
                let mut nq = num_q_u;
                let mut gr = gqa_ratio;
                let mut hd = head_dim_u;
                let mut qd = q_dim_u;
                let mut kvd = kv_dim_u;
                let mut qkvd = qkv_dim_u;
                let mut params: [*mut c_void; 11] = [
                    (&raw mut qkv).cast(),
                    (&raw mut kc).cast(),
                    (&raw mut vc).cast(),
                    (&raw mut out).cast(),
                    (&raw mut sp).cast(),
                    (&raw mut nq).cast(),
                    (&raw mut gr).cast(),
                    (&raw mut hd).cast(),
                    (&raw mut qd).cast(),
                    (&raw mut kvd).cast(),
                    (&raw mut qkvd).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        pf.funcs.gqa_prefill_causal_f16,
                        [num_q_u, mu, 1],
                        [128, 1, 1],
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }

            self.enqueue_prefill_gemm(
                pf,
                pf.d_attn_out,
                layer.o_w,
                0,
                pf.d_o_out,
                m_len,
                q_dim,
                self.spec.hidden_dim,
                false,
            )?;

            {
                let mut hid = pf.d_hidden;
                let mut delta = pf.d_o_out;
                let mut w = layer.ffn_norm;
                let mut y = pf.d_normed;
                let mut params: [*mut c_void; 6] = [
                    (&raw mut hid).cast(),
                    (&raw mut delta).cast(),
                    (&raw mut w).cast(),
                    (&raw mut y).cast(),
                    (&raw mut hidden_u).cast(),
                    (&raw mut eps).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        pf.funcs.add_rmsnorm_batch,
                        [mu, 1, 1],
                        [256, 1, 1],
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }

            self.enqueue_prefill_gemm(
                pf,
                pf.d_normed,
                layer.gate_w,
                0,
                pf.d_gate,
                m_len,
                self.spec.hidden_dim,
                self.spec.ffn_dim,
                false,
            )?;
            self.enqueue_prefill_gemm(
                pf,
                pf.d_normed,
                layer.up_w,
                0,
                pf.d_up,
                m_len,
                self.spec.hidden_dim,
                self.spec.ffn_dim,
                false,
            )?;
            {
                let mut g = pf.d_gate;
                let mut u = pf.d_up;
                let mut tot = (m_len * self.spec.ffn_dim) as u32;
                let mut params: [*mut c_void; 3] = [
                    (&raw mut g).cast(),
                    (&raw mut u).cast(),
                    (&raw mut tot).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        pf.funcs.swiglu_batch,
                        [((m_len * self.spec.ffn_dim).div_ceil(256)) as u32, 1, 1],
                        [256, 1, 1],
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }
            self.enqueue_prefill_gemm(
                pf,
                pf.d_gate,
                layer.down_w,
                0,
                pf.d_hidden,
                m_len,
                self.spec.ffn_dim,
                self.spec.hidden_dim,
                true,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Fp8PrefillBackend, select_fp8_prefill_backend};
    use crate::cuda_resident_prefill_src::CUDA_RESIDENT_PREFILL_SM70_SOURCE;
    use crate::cuda_resident_quant::{
        f32_to_fp8_e4m3, fp8_e4m3_to_f32, pack_f32_transposed_to_fp8_e4m3,
    };
    use tensvode_cuda_device::SmVersion;

    #[test]
    fn sm70_batched_prefill_source_is_header_free_and_declares_all_kernels() {
        assert!(!CUDA_RESIDENT_PREFILL_SM70_SOURCE.contains("#include"));
        assert!(!CUDA_RESIDENT_PREFILL_SM70_SOURCE.contains("cp.async"));
        for sym in [
            "tv_cuda_embed_batch_f16",
            "tv_cuda_rmsnorm_batch",
            "tv_cuda_add_rmsnorm_batch",
            "tv_cuda_gemm_f16_tiled",
            "tv_cuda_gemm_q4_0_tiled",
            "tv_cuda_swiglu_batch",
            "tv_cuda_rope_kv_write_batch_f16",
            "tv_cuda_gqa_prefill_causal_f16",
            "tv_cuda_row_target_logprob_f32",
            "tv_cuda_fp8_amax_reduce_f32",
            "tv_cuda_quantize_f32_to_fp8_e4m3_padded",
            "tv_cuda_fp8_epilogue_scale_bias",
        ] {
            assert!(
                CUDA_RESIDENT_PREFILL_SM70_SOURCE.contains(sym),
                "missing prefill kernel symbol {sym}"
            );
        }
    }

    #[test]
    fn fp8_prefill_dispatch_selects_cublaslt_on_sm89_plus_and_fails_closed_when_strict() {
        // SM89 Ada, SM90 Hopper, SM100 Blackwell with cuBLASLt + 16-aligned dims -> native FP8 TC.
        for sm in [
            SmVersion::ADA_SM89,
            SmVersion::HOPPER_SM90,
            SmVersion::BLACKWELL_SM100,
        ] {
            assert_eq!(
                select_fp8_prefill_backend(sm, true, true, true, 2048, 11008),
                Ok(Fp8PrefillBackend::CublasLtFp8Gemm)
            );
        }

        // Strict TV_CUDA_REQUIRE_FP8_TC=1 MUST fail closed on pre-SM89, missing libcublasLt, or unaligned dims.
        assert!(
            select_fp8_prefill_backend(SmVersion::AMPERE_SM80, true, true, true, 2048, 2048)
                .is_err()
        );
        assert!(
            select_fp8_prefill_backend(SmVersion::HOPPER_SM90, false, true, true, 2048, 2048)
                .is_err()
        );
        assert!(
            select_fp8_prefill_backend(SmVersion::HOPPER_SM90, true, true, true, 2050, 2048)
                .is_err()
        );
        assert!(
            select_fp8_prefill_backend(SmVersion::HOPPER_SM90, true, true, true, 2048, 2050)
                .is_err()
        );

        // Non-strict fallback ladder on older GPUs or hosts without libcublasLt.
        assert_eq!(
            select_fp8_prefill_backend(SmVersion::AMPERE_SM80, false, true, false, 2048, 2048),
            Ok(Fp8PrefillBackend::DequantToFp16Cublas)
        );
        assert_eq!(
            select_fp8_prefill_backend(SmVersion::HOPPER_SM90, false, false, false, 2048, 2048),
            Ok(Fp8PrefillBackend::TiledFp8Kernel)
        );
    }

    #[test]
    fn cublaslt_fp8_prefill_math_with_per_row_weight_scale_and_16row_padding_matches_fp32() {
        // Exact host reference of the 4-stage GPU pipeline:
        // 1) dynamic per-tensor activation scale x_scale = amax(X) / 448
        // 2) padded FP8 activation quantization X[m_len, k] -> X_fp8[m_pad, k] (rows m_len..m_pad = 0)
        // 3) native FP8 GEMM RawY[m, n] = (sum_k W_fp8[n, k] * X_fp8[m, k]) * 1.0 * x_scale
        // 4) fused epilogue Y[m, n] = (add_res ? Y_prev : 0) + RawY[m, n] * W_scales[n] + Bias[n]
        let (m_len, n, k) = (7_usize, 32_usize, 64_usize);
        let m_pad = m_len.next_multiple_of(16);
        assert_eq!(m_pad, 16);

        let mut x = vec![0.0_f32; m_len * k];
        for (idx, slot) in x.iter_mut().enumerate() {
            *slot = (((idx * 37) % 101) as f32 - 50.0) * 0.03;
        }
        let mut w_in_out = vec![0.0_f32; k * n];
        for r in 0..k {
            for c in 0..n {
                // Deliberately vary per-channel magnitude by 10x to verify per-row scale preservation.
                let channel_gain = 0.2 + 0.1 * (c % 10) as f32;
                w_in_out[r * n + c] =
                    ((((r * 19 + c * 11) % 89) as f32 - 44.0) * 0.015) * channel_gain;
            }
        }
        let bias: Vec<f32> = (0..n).map(|c| (c as f32 - 16.0) * 0.01).collect();
        let residual: Vec<f32> = (0..m_len * n)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.02)
            .collect();

        // Exact FP32 reference: Y_ref[m, n] = residual[m, n] + sum_k X[m, k] * W[k, n] + bias[n].
        let mut y_ref = residual.clone();
        for m in 0..m_len {
            for col in 0..n {
                let mut acc = bias[col];
                for kk in 0..k {
                    acc += x[m * k + kk] * w_in_out[kk * n + col];
                }
                y_ref[m * n + col] += acc;
            }
        }

        // Pack FP8 weights [n, k] + per-row scales [n].
        let (w_fp8, w_scale_bytes) = pack_f32_transposed_to_fp8_e4m3(&w_in_out, k, n);
        let w_scales: Vec<f32> = w_scale_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        // Stage 1 + 2: dynamic activation quantization with 16-row padding.
        let amax_x = x.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
        let x_scale = if amax_x > 0.0 { amax_x / 448.0 } else { 1.0 };
        let inv_x_scale = 1.0 / x_scale;
        let mut x_fp8 = vec![0_u8; m_pad * k];
        for i in 0..m_len * k {
            x_fp8[i] = f32_to_fp8_e4m3(x[i] * inv_x_scale);
        }

        // Stage 3: cuBLASLt FP8 GEMM with a_scale=1.0, b_scale=x_scale.
        let mut raw_y = vec![0.0_f32; m_pad * n];
        for m in 0..m_pad {
            for col in 0..n {
                let mut acc = 0.0_f32;
                for kk in 0..k {
                    acc +=
                        fp8_e4m3_to_f32(w_fp8[col * k + kk]) * fp8_e4m3_to_f32(x_fp8[m * k + kk]);
                }
                raw_y[m * n + col] = acc * x_scale;
            }
        }
        // Padded rows m_len..m_pad must produce exact zeros.
        assert!(raw_y[m_len * n..].iter().all(|&v| v == 0.0));

        // Stage 4: fused epilogue strictly on rows 0..m_len.
        let mut y_fp8 = residual;
        for m in 0..m_len {
            for col in 0..n {
                let idx = m * n + col;
                y_fp8[idx] += raw_y[idx] * w_scales[col] + bias[col];
            }
        }

        let mut dot = 0.0_f64;
        let mut n_ref = 0.0_f64;
        let mut n_fp8 = 0.0_f64;
        for (&r, &q) in y_ref.iter().zip(y_fp8.iter()) {
            assert!(q.is_finite());
            dot += f64::from(r) * f64::from(q);
            n_ref += f64::from(r) * f64::from(r);
            n_fp8 += f64::from(q) * f64::from(q);
        }
        let cos_sim = dot / (n_ref.sqrt() * n_fp8.sqrt());
        assert!(
            cos_sim > 0.997,
            "cuBLASLt FP8 prefill cosine similarity {cos_sim:.6} below 0.997 floor"
        );
    }

    #[test]
    fn audit19_g03_row_target_logprob_separates_max_and_sum_shared_memory() {
        let src = crate::cuda_resident_prefill_src::CUDA_RESIDENT_PREFILL_SM70_SOURCE;
        let Some(idx) = src.find("tv_cuda_row_target_logprob_f32") else {
            panic!("kernel symbol present");
        };
        let body = &src[idx..];
        let end = body
            .find("tv_cuda_fp8_amax_reduce_f32")
            .unwrap_or(body.len());
        let fn_src = &body[..end];
        assert!(
            fn_src.contains("__shared__ float sm_max[8];")
                && fn_src.contains("__shared__ float sm_sum[8];")
                && !fn_src.contains("sm_buf"),
            "G03: logprob kernel must separate sm_max and sm_sum shared-memory arrays to avoid WAR sync race"
        );
    }
}

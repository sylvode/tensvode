//! Batched multi-token GPU prefill (`B <= 64`) for [`CudaResidentDecodeSession`].

#![allow(unsafe_code)]

use core::ffi::c_void;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_device::{
    DynamicCublas, DynamicCudaDriver, SmVersion, compile_cuda_source_to_ptx,
};

use crate::cuda_resident::{
    CUDA_Q4_0_BLOCK_ELEMS, CudaResidentDecodeSession, CudaResidentPrecision, DeviceWeightMatrix,
};
use crate::cuda_resident_prefill_src::{CUDA_PREFILL_MAX_CHUNK, CUDA_RESIDENT_PREFILL_SM70_SOURCE};
use crate::cuda_resident_quant::CUDA_NVFP4_BLOCK_ELEMS;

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
}

pub(crate) struct CudaPrefillState {
    module: usize,
    funcs: CudaPrefillFuncs,
    cublas: Option<(DynamicCublas, usize)>,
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
            "tv_cuda_resident_prefill_sm70_v3_cublas",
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

        let chunk = CUDA_PREFILL_MAX_CHUNK;
        let qkv_dim = q_dim + 2 * kv_dim;
        let max_k = hidden_dim.max(q_dim).max(ffn_dim);
        let max_w_elems = (hidden_dim * qkv_dim)
            .max(q_dim * hidden_dim)
            .max(hidden_dim * ffn_dim);
        let w_scratch_bytes = if cublas.is_some() {
            max_w_elems.saturating_mul(2)
        } else {
            256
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
                        driver.unload_module(module);
                        return Err(e);
                    }
                }
                Err(e) => {
                    for dp in ptrs {
                        let _ = driver.free_device_bytes(dp);
                    }
                    driver.unload_module(module);
                    return Err(e);
                }
            }
        }
        driver.synchronize_stream(stream)?;
        Ok(Self {
            module,
            funcs,
            cublas,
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
            allocations: ptrs,
        })
    }

    pub(crate) fn destroy(&mut self, driver: &DynamicCudaDriver) {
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
    use crate::cuda_resident_prefill_src::CUDA_RESIDENT_PREFILL_SM70_SOURCE;

    #[test]
    fn sm70_batched_prefill_source_is_header_free_and_declares_all_eight_kernels() {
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
        ] {
            assert!(
                CUDA_RESIDENT_PREFILL_SM70_SOURCE.contains(sym),
                "missing prefill kernel symbol {sym}"
            );
        }
    }
}

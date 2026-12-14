//! Batched multi-token GPU prefill (`B <= 256`) using runtime-loaded cuBLAS Tensor Core GEMM
//! for [`CudaGgufResidentSession`] (direct-GGUF K-Quant models such as `Qwen2.5-7B-Q4_K_M`).

#![allow(unsafe_code)]

use core::ffi::c_void;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_device::{
    DynamicCublas, DynamicCudaDriver, SmVersion, compile_cuda_source_to_ptx,
};

use crate::cuda_gguf_kquant::{CudaGgufResidentSession, DevGgmlMat, GGML_F16};
use crate::cuda_resident_prefill_src::{CUDA_PREFILL_MAX_CHUNK, CUDA_RESIDENT_PREFILL_SM70_SOURCE};

pub(crate) struct GgufPrefillFuncs {
    pub(crate) rmsnorm_batch: usize,
    pub(crate) add_rmsnorm_batch: usize,
    pub(crate) swiglu_batch: usize,
    pub(crate) rope_kv_write_batch_f16: usize,
    pub(crate) gqa_prefill_causal_f16: usize,
    pub(crate) f32_to_f16_vec: usize,
    pub(crate) add_bias_batch: usize,
    pub(crate) gemm_f16_tiled: usize,
}

pub(crate) struct GgufPrefillState {
    module: usize,
    pub(crate) funcs: GgufPrefillFuncs,
    cublas: Option<(DynamicCublas, usize)>,
    allocations: Vec<u64>,
    pub(crate) d_tok_ids: u64,
    pub(crate) d_hidden: u64,
    pub(crate) d_normed: u64,
    pub(crate) d_q: u64,
    pub(crate) d_k: u64,
    pub(crate) d_v: u64,
    pub(crate) d_qkv: u64,
    pub(crate) d_attn_out: u64,
    pub(crate) d_o_out: u64,
    pub(crate) d_gate: u64,
    pub(crate) d_up: u64,
    d_x_f16: u64,
    d_w_f16_scratch: u64,
}

impl GgufPrefillState {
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
        let funcs = match resolve_gguf_prefill_funcs(driver, module) {
            Ok(f) => f,
            Err(e) => {
                driver.unload_module(module);
                return Err(e);
            }
        };

        let cublas = DynamicCublas::open_system_or_env().ok().and_then(|cb| {
            cb.create_handle(stream).ok().map(|h| {
                eprintln!(
                    "[tv-cuda-gguf-prefill] Tensor Core cuBLAS active: {} (chunk B={})",
                    cb.loaded_path(),
                    CUDA_PREFILL_MAX_CHUNK
                );
                (cb, h)
            })
        });

        let chunk = CUDA_PREFILL_MAX_CHUNK;
        let qkv_dim = q_dim + 2 * kv_dim;
        let max_k = hidden_dim.max(q_dim).max(ffn_dim);
        let max_w_elems = (hidden_dim * q_dim)
            .max(hidden_dim * kv_dim)
            .max(q_dim * hidden_dim)
            .max(hidden_dim * ffn_dim);
        let sizes = [
            chunk * 4,
            chunk * hidden_dim * 4,
            chunk * hidden_dim * 4,
            chunk * q_dim * 4,
            chunk * kv_dim * 4,
            chunk * kv_dim * 4,
            chunk * qkv_dim * 4,
            chunk * q_dim * 4,
            chunk * hidden_dim * 4,
            chunk * ffn_dim * 4,
            chunk * ffn_dim * 4,
            chunk * max_k * 2,
            max_w_elems * 2,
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
        // Warm up cuBLAS Tensor Core kernel selection during load (not charged to first TTFT).
        if let Some((ref cb, cb_handle)) = cublas {
            let _ = cb.gemm_f16_f16_f32_rowmajor(
                cb_handle, 16, 16, 16, ptrs[11], ptrs[12], ptrs[8], false,
            );
        }
        driver.synchronize_stream(stream)?;
        Ok(Self {
            module,
            funcs,
            cublas,
            d_tok_ids: ptrs[0],
            d_hidden: ptrs[1],
            d_normed: ptrs[2],
            d_q: ptrs[3],
            d_k: ptrs[4],
            d_v: ptrs[5],
            d_qkv: ptrs[6],
            d_attn_out: ptrs[7],
            d_o_out: ptrs[8],
            d_gate: ptrs[9],
            d_up: ptrs[10],
            d_x_f16: ptrs[11],
            d_w_f16_scratch: ptrs[12],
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
        if self.module != 0 {
            driver.unload_module(self.module);
            self.module = 0;
        }
    }
}

fn resolve_gguf_prefill_funcs(
    driver: &DynamicCudaDriver,
    module: usize,
) -> CoreResult<GgufPrefillFuncs> {
    Ok(GgufPrefillFuncs {
        rmsnorm_batch: driver.get_function(module, b"tv_cuda_rmsnorm_batch\0")?,
        add_rmsnorm_batch: driver.get_function(module, b"tv_cuda_add_rmsnorm_batch\0")?,
        swiglu_batch: driver.get_function(module, b"tv_cuda_swiglu_batch\0")?,
        rope_kv_write_batch_f16: driver
            .get_function(module, b"tv_cuda_rope_kv_write_batch_f16\0")?,
        gqa_prefill_causal_f16: driver.get_function(module, b"tv_cuda_gqa_prefill_causal_f16\0")?,
        f32_to_f16_vec: driver.get_function(module, b"tv_cuda_f32_to_f16_vec\0")?,
        add_bias_batch: driver.get_function(module, b"tv_cuda_add_bias_batch\0")?,
        gemm_f16_tiled: driver.get_function(module, b"tv_cuda_gemm_f16_tiled\0")?,
    })
}

impl CudaGgufResidentSession {
    /// Batched multi-token GPU prefill (`B <= 256`) for direct-GGUF K-Quant models.
    /// Dequantizes each projection matrix on-GPU into reusable FP16 scratch and executes
    /// Tensor Core `cublasGemmEx` (with automatic NVRTC FP16 tiled GEMM fallback).
    pub fn prefill_tokens(&mut self, token_ids: &[u32], start_pos: usize) -> CoreResult<()> {
        if token_ids.is_empty() {
            return Ok(());
        }
        if start_pos
            .checked_add(token_ids.len())
            .is_none_or(|end| end > self.spec.max_seq_len)
        {
            return Err(CoreError::InvalidLayout(
                "CudaGgufResidentSession::prefill_tokens exceeds max_seq_len",
            ));
        }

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
            let q_dim = self.spec.num_q_heads * self.spec.head_dim;
            let kv_dim = self.spec.num_kv_heads * self.spec.head_dim;
            let st = GgufPrefillState::new(
                &self.driver,
                self.stream,
                self.sm,
                self.spec.hidden_dim,
                q_dim,
                kv_dim,
                self.spec.ffn_dim,
            )?;
            self.prefill_state = Some(st);
        }

        let mut offset = 0_usize;
        while offset < token_ids.len() {
            let chunk_len = (token_ids.len() - offset).min(CUDA_PREFILL_MAX_CHUNK);
            self.run_gguf_prefill_chunk(
                &token_ids[offset..offset + chunk_len],
                start_pos + offset,
            )?;
            offset += chunk_len;
        }
        self.driver.synchronize_stream(self.stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_gguf_prefill_gemm(
        &self,
        pf: &GgufPrefillState,
        d_x: u64,
        w: DevGgmlMat,
        d_bias: u64,
        d_y: u64,
        m_len: usize,
        add_res: bool,
    ) -> CoreResult<()> {
        let k = w.in_dim as usize;
        let n = w.out_dim as usize;

        // 1. Dequantize GGML matrix -> FP16 scratch (zero-copy when already F16).
        let d_w_f16 = if w.ggml_type == GGML_F16 {
            w.d_ptr
        } else {
            let mut wp = w.d_ptr;
            let mut dst = pf.d_w_f16_scratch;
            let mut gt = w.ggml_type;
            let mut in_u = w.in_dim;
            let mut out_u = w.out_dim;
            let mut rb = w.row_bytes;
            let mut dp: [*mut c_void; 6] = [
                (&raw mut wp).cast(),
                (&raw mut dst).cast(),
                (&raw mut gt).cast(),
                (&raw mut in_u).cast(),
                (&raw mut out_u).cast(),
                (&raw mut rb).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.ggml_dequant_to_f16,
                    [w.out_dim, w.in_dim.div_ceil(256), 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut dp,
                )?;
            }
            pf.d_w_f16_scratch
        };

        // 2. Execute Tensor Core cuBLAS GEMM when available, else NVRTC FP16 tiled GEMM.
        if let Some((ref cb, cb_handle)) = pf.cublas {
            let mut x_ptr = d_x;
            let mut xf16 = pf.d_x_f16;
            let mut total_x = (m_len * k) as u32;
            let mut cast_p: [*mut c_void; 3] = [
                (&raw mut x_ptr).cast(),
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
            cb.gemm_f16_f16_f32_rowmajor(
                cb_handle, m_len, n, k, pf.d_x_f16, d_w_f16, d_y, add_res,
            )?;
            if d_bias != 0 {
                let mut y_ptr = d_y;
                let mut b_ptr = d_bias;
                let mut mu = m_len as u32;
                let mut nu = n as u32;
                let total_y = (m_len * n) as u32;
                let mut bp: [*mut c_void; 4] = [
                    (&raw mut y_ptr).cast(),
                    (&raw mut b_ptr).cast(),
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

        let mut x_ptr = d_x;
        let mut wf16 = d_w_f16;
        let mut b_ptr = if d_bias != 0 {
            d_bias
        } else {
            self.d_zero_bias
        };
        let mut y_ptr = d_y;
        let mut mu = m_len as u32;
        let mut ku = k as u32;
        let mut nu = n as u32;
        let mut has_b = u32::from(d_bias != 0);
        let mut add_r = u32::from(add_res);
        let mut params: [*mut c_void; 9] = [
            (&raw mut x_ptr).cast(),
            (&raw mut wf16).cast(),
            (&raw mut b_ptr).cast(),
            (&raw mut y_ptr).cast(),
            (&raw mut mu).cast(),
            (&raw mut ku).cast(),
            (&raw mut nu).cast(),
            (&raw mut has_b).cast(),
            (&raw mut add_r).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                pf.funcs.gemm_f16_tiled,
                [(n.div_ceil(32)) as u32, (m_len.div_ceil(16)) as u32, 1],
                [16, 16, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    fn run_gguf_prefill_chunk(&self, tokens: &[u32], start_pos: usize) -> CoreResult<()> {
        let pf = self.prefill_state.as_ref().ok_or(CoreError::InvalidLayout(
            "GGUF prefill state not initialized",
        ))?;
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
        let q_dim = self.spec.num_q_heads * self.spec.head_dim;
        let kv_dim = self.spec.num_kv_heads * self.spec.head_dim;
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

        // 1. Batched GGML embedding lookup.
        {
            let mut emb = self.d_embed.d_ptr;
            let mut tids = pf.d_tok_ids;
            let mut dst = pf.d_hidden;
            let mut gt = self.d_embed.ggml_type;
            let mut rb = self.d_embed.row_bytes;
            let mut params: [*mut c_void; 8] = [
                (&raw mut emb).cast(),
                (&raw mut tids).cast(),
                (&raw mut dst).cast(),
                (&raw mut gt).cast(),
                (&raw mut mu).cast(),
                (&raw mut vocab).cast(),
                (&raw mut hidden_u).cast(),
                (&raw mut rb).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.ggml_embed_batch,
                    [(self.spec.hidden_dim.div_ceil(256)) as u32, mu, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut params,
                )?;
            }
        }

        // 2. All Transformer layers (skips LM head for prefix KV population).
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

            self.enqueue_gguf_prefill_gemm(
                pf,
                pf.d_normed,
                layer.q_w,
                layer.q_bias,
                pf.d_q,
                m_len,
                false,
            )?;
            self.enqueue_gguf_prefill_gemm(
                pf,
                pf.d_normed,
                layer.k_w,
                layer.k_bias,
                pf.d_k,
                m_len,
                false,
            )?;
            self.enqueue_gguf_prefill_gemm(
                pf,
                pf.d_normed,
                layer.v_w,
                layer.v_bias,
                pf.d_v,
                m_len,
                false,
            )?;

            {
                let mut q = pf.d_q;
                let mut k = pf.d_k;
                let mut v = pf.d_v;
                let mut qkv = pf.d_qkv;
                let mut qd = q_dim_u;
                let mut kvd = kv_dim_u;
                let mut params: [*mut c_void; 7] = [
                    (&raw mut q).cast(),
                    (&raw mut k).cast(),
                    (&raw mut v).cast(),
                    (&raw mut qkv).cast(),
                    (&raw mut mu).cast(),
                    (&raw mut qd).cast(),
                    (&raw mut kvd).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.pack_qkv_batch,
                        [(qkv_dim.div_ceil(256)) as u32, mu, 1],
                        [256, 1, 1],
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }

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

            self.enqueue_gguf_prefill_gemm(
                pf,
                pf.d_attn_out,
                layer.o_w,
                0,
                pf.d_o_out,
                m_len,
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

            self.enqueue_gguf_prefill_gemm(
                pf,
                pf.d_normed,
                layer.gate_w,
                0,
                pf.d_gate,
                m_len,
                false,
            )?;
            self.enqueue_gguf_prefill_gemm(pf, pf.d_normed, layer.up_w, 0, pf.d_up, m_len, false)?;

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

            self.enqueue_gguf_prefill_gemm(
                pf,
                pf.d_gate,
                layer.down_w,
                0,
                pf.d_hidden,
                m_len,
                true,
            )?;
        }
        Ok(())
    }
}

//! CUDA Multi-Slot Continuous Batching (`B = 1..=16`) + GPU-to-GPU Prefix Cache
//! (`cuMemcpyDtoDAsync_v2`) on [`CudaGgufResidentSession`].
//!
//! Serves `B` concurrent slots from ONE single weight read per projection using runtime-loaded
//! cuBLAS Tensor Core `cublasGemmEx` (`FP16xFP16 -> FP32`), tiled LM head argmax (zero `[B, V]`
//! logits allocation), and independent per-slot FP16 KV pools.

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::time::Instant;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_device::{DynamicCudaDriver, SmVersion, compile_cuda_source_to_ptx};

use crate::cuda_gguf_batch_src::CUDA_GGUF_BATCH_SOURCE;
use crate::cuda_gguf_kquant::{CudaGgufResidentSession, DevGgmlMat};
use crate::cuda_gguf_prefill::GgufPrefillState;
use crate::cuda_resident_prefill_src::CUDA_PREFILL_MAX_CHUNK;

/// Tile size (vocab rows) for Tensor Core batched LM head so scratch fits inside `d_w_f16_scratch`.
const LM_HEAD_TILE_ROWS: usize = 4096;

pub(crate) struct CudaBatchFuncs {
    rope_kv_write_multislot: usize,
    gqa_decode_multislot: usize,
    batch_argmax_tile_reduce: usize,
}

pub(crate) struct CudaMultiSlotPool {
    module: usize,
    funcs: CudaBatchFuncs,
    max_slots: usize,
    slot_max_seq: usize,
    allocations: Vec<u64>,
    layer_k_pools: Vec<u64>,
    layer_v_pools: Vec<u64>,
    d_slot_ids: u64,
    d_positions: u64,
    d_tile_logits: u64,
    d_best_vals: u64,
    d_best_idxs: u64,
}

impl CudaMultiSlotPool {
    pub(crate) fn new(
        driver: &DynamicCudaDriver,
        stream: usize,
        sm: SmVersion,
        num_layers: usize,
        kv_dim: usize,
        max_slots: usize,
        slot_max_seq: usize,
    ) -> CoreResult<Self> {
        let compiled = compile_cuda_source_to_ptx(
            CUDA_GGUF_BATCH_SOURCE,
            "tv_cuda_gguf_multislot_batch_v1",
            sm,
        )?;
        let module = driver.load_module(&compiled.ptx_nul)?;
        let funcs = CudaBatchFuncs {
            rope_kv_write_multislot: driver
                .get_function(module, b"tv_cuda_rope_kv_write_multislot_f16\0")?,
            gqa_decode_multislot: driver
                .get_function(module, b"tv_cuda_gqa_decode_multislot_f16\0")?,
            batch_argmax_tile_reduce: driver
                .get_function(module, b"tv_cuda_batch_argmax_tile_reduce\0")?,
        };
        let mut allocations = Vec::new();
        let alloc_zero = |allocs: &mut Vec<u64>, sz: usize| -> CoreResult<u64> {
            let n = sz.max(256);
            let p = driver.alloc_device_bytes(n)?;
            allocs.push(p);
            driver.memset_d8_async(p, 0, n, stream)?;
            Ok(p)
        };
        let pool_bytes = max_slots
            .saturating_mul(slot_max_seq)
            .saturating_mul(kv_dim)
            .saturating_mul(2);
        let mut layer_k_pools = Vec::with_capacity(num_layers);
        let mut layer_v_pools = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layer_k_pools.push(alloc_zero(&mut allocations, pool_bytes)?);
            layer_v_pools.push(alloc_zero(&mut allocations, pool_bytes)?);
        }
        let d_slot_ids = alloc_zero(&mut allocations, max_slots * 4)?;
        let d_positions = alloc_zero(&mut allocations, max_slots * 4)?;
        let d_tile_logits = alloc_zero(&mut allocations, max_slots * LM_HEAD_TILE_ROWS * 4)?;
        let d_best_vals = alloc_zero(&mut allocations, max_slots * 4)?;
        let d_best_idxs = alloc_zero(&mut allocations, max_slots * 4)?;
        driver.synchronize_stream(stream)?;
        Ok(Self {
            module,
            funcs,
            max_slots,
            slot_max_seq,
            allocations,
            layer_k_pools,
            layer_v_pools,
            d_slot_ids,
            d_positions,
            d_tile_logits,
            d_best_vals,
            d_best_idxs,
        })
    }

    pub(crate) fn destroy(&mut self, driver: &DynamicCudaDriver) {
        for &p in &self.allocations {
            let _ = driver.free_device_bytes(p);
        }
        self.allocations.clear();
        if self.module != 0 {
            driver.unload_module(self.module);
            self.module = 0;
        }
    }
}

impl CudaGgufResidentSession {
    /// Initializes the multi-slot continuous batching KV pool and cuBLAS Tensor Core scratch.
    pub fn init_multislot_pool(&mut self, max_slots: usize, slot_max_seq: usize) -> CoreResult<()> {
        if max_slots == 0 || max_slots > CUDA_PREFILL_MAX_CHUNK || slot_max_seq == 0 {
            return Err(CoreError::InvalidLayout(
                "invalid CUDA multi-slot pool dimensions",
            ));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let q_dim = self.spec.num_q_heads * self.spec.head_dim;
        let kv_dim = self.spec.num_kv_heads * self.spec.head_dim;
        if self.prefill_state.is_none() {
            self.prefill_state = Some(GgufPrefillState::new(
                &self.driver,
                self.stream,
                self.sm,
                self.spec.hidden_dim,
                q_dim,
                kv_dim,
                self.spec.ffn_dim.max(LM_HEAD_TILE_ROWS),
            )?);
        }
        if let Some(mut old) = self.batch_pool.take() {
            old.destroy(&self.driver);
        }
        self.batch_pool = Some(CudaMultiSlotPool::new(
            &self.driver,
            self.stream,
            self.sm,
            self.spec.num_layers,
            kv_dim,
            max_slots,
            slot_max_seq,
        )?);
        Ok(())
    }

    /// GPU-to-GPU Prefix Cache fork via `cuMemcpyDtoDAsync_v2`: copies `[0..prefix_len]` FP16 KV
    /// states across all Transformer layers from `src_slot` to `dst_slot` with zero recomputation.
    pub fn copy_kv_prefix(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
        prefix_len: usize,
    ) -> CoreResult<f64> {
        let pool = self
            .batch_pool
            .as_ref()
            .ok_or(CoreError::InvalidLayout("multi-slot pool not initialized"))?;
        if src_slot >= pool.max_slots
            || dst_slot >= pool.max_slots
            || prefix_len > pool.slot_max_seq
        {
            return Err(CoreError::InvalidLayout(
                "copy_kv_prefix slot or prefix_len out of bounds",
            ));
        }
        if prefix_len == 0 || src_slot == dst_slot {
            return Ok(0.0);
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let kv_dim = self.spec.num_kv_heads * self.spec.head_dim;
        let slot_stride = (pool.slot_max_seq * kv_dim * 2) as u64;
        let copy_bytes = prefix_len * kv_dim * 2;
        let t0 = Instant::now();
        for l in 0..self.spec.num_layers {
            let src_k = pool.layer_k_pools[l] + (src_slot as u64) * slot_stride;
            let dst_k = pool.layer_k_pools[l] + (dst_slot as u64) * slot_stride;
            let src_v = pool.layer_v_pools[l] + (src_slot as u64) * slot_stride;
            let dst_v = pool.layer_v_pools[l] + (dst_slot as u64) * slot_stride;
            self.driver
                .memcpy_dtod_async(dst_k, src_k, copy_bytes, self.stream)?;
            self.driver
                .memcpy_dtod_async(dst_v, src_v, copy_bytes, self.stream)?;
        }
        self.driver.synchronize_stream(self.stream)?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Executes one continuous-batching decode step across `active = &[(slot_id, token_id, pos)]`
    /// using ONE cuBLAS Tensor Core weight read per projection for all `B` slots simultaneously!
    pub fn step_batch_argmax(&mut self, active: &[(usize, u32, usize)]) -> CoreResult<Vec<u32>> {
        if active.is_empty() {
            return Ok(Vec::new());
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let pf = self.prefill_state.as_ref().ok_or(CoreError::InvalidLayout(
            "prefill/batch state not initialized",
        ))?;
        let pool = self
            .batch_pool
            .as_ref()
            .ok_or(CoreError::InvalidLayout("multi-slot pool not initialized"))?;

        let b_len = active.len();
        if b_len > pool.max_slots {
            return Err(CoreError::InvalidLayout(
                "step_batch_argmax exceeds pool max_slots",
            ));
        }

        let mut tok_bytes = Vec::with_capacity(b_len * 4);
        let mut slot_bytes = Vec::with_capacity(b_len * 4);
        let mut pos_bytes = Vec::with_capacity(b_len * 4);
        for &(slot, tok, pos) in active {
            if slot >= pool.max_slots || pos >= pool.slot_max_seq {
                return Err(CoreError::InvalidLayout(
                    "step_batch_argmax slot or pos out of bounds",
                ));
            }
            tok_bytes.extend_from_slice(&tok.to_le_bytes());
            slot_bytes.extend_from_slice(&(slot as u32).to_le_bytes());
            pos_bytes.extend_from_slice(&(pos as u32).to_le_bytes());
        }
        self.driver
            .memcpy_htod_async(pf.d_tok_ids, &tok_bytes, self.stream)?;
        self.driver
            .memcpy_htod_async(pool.d_slot_ids, &slot_bytes, self.stream)?;
        self.driver
            .memcpy_htod_async(pool.d_positions, &pos_bytes, self.stream)?;

        let mut bu = b_len as u32;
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
        let slot_max_seq_u = pool.slot_max_seq as u32;

        // 1. Batched GGML embedding lookup for all B active slots.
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
                (&raw mut bu).cast(),
                (&raw mut vocab).cast(),
                (&raw mut hidden_u).cast(),
                (&raw mut rb).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.ggml_embed_batch,
                    [(self.spec.hidden_dim.div_ceil(256)) as u32, bu, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut params,
                )?;
            }
        }

        // 2. All Transformer layers sharing ONE Tensor Core weight read across all B slots!
        for (l_idx, layer) in self.layers.iter().enumerate() {
            {
                let mut x = pf.d_hidden;
                let mut w = layer.attn_norm;
                let mut y = pf.d_normed;
                let mut p: [*mut c_void; 5] = [
                    (&raw mut x).cast(),
                    (&raw mut w).cast(),
                    (&raw mut y).cast(),
                    (&raw mut hidden_u).cast(),
                    (&raw mut eps).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        pf.funcs.rmsnorm_batch,
                        [bu, 1, 1],
                        [256, 1, 1],
                        0,
                        self.stream,
                        &mut p,
                    )?;
                }
            }

            self.enqueue_gguf_prefill_gemm(
                pf,
                pf.d_normed,
                layer.q_w,
                layer.q_bias,
                pf.d_q,
                b_len,
                false,
            )?;
            self.enqueue_gguf_prefill_gemm(
                pf,
                pf.d_normed,
                layer.k_w,
                layer.k_bias,
                pf.d_k,
                b_len,
                false,
            )?;
            self.enqueue_gguf_prefill_gemm(
                pf,
                pf.d_normed,
                layer.v_w,
                layer.v_bias,
                pf.d_v,
                b_len,
                false,
            )?;

            {
                let mut q = pf.d_q;
                let mut k = pf.d_k;
                let mut v = pf.d_v;
                let mut qkv = pf.d_qkv;
                let mut qd = q_dim_u;
                let mut kvd = kv_dim_u;
                let mut p: [*mut c_void; 7] = [
                    (&raw mut q).cast(),
                    (&raw mut k).cast(),
                    (&raw mut v).cast(),
                    (&raw mut qkv).cast(),
                    (&raw mut bu).cast(),
                    (&raw mut qd).cast(),
                    (&raw mut kvd).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.pack_qkv_batch,
                        [(qkv_dim.div_ceil(256)) as u32, bu, 1],
                        [256, 1, 1],
                        0,
                        self.stream,
                        &mut p,
                    )?;
                }
            }

            {
                let mut qkv = pf.d_qkv;
                let mut inv = self.d_inv_freqs;
                let mut kp = pool.layer_k_pools[l_idx];
                let mut vp = pool.layer_v_pools[l_idx];
                let mut sids = pool.d_slot_ids;
                let mut poss = pool.d_positions;
                let mut hd = head_dim_u;
                let mut nq = num_q_u;
                let mut nkv = num_kv_u;
                let mut qd = q_dim_u;
                let mut kvd = kv_dim_u;
                let mut qkvd = qkv_dim_u;
                let mut sm = slot_max_seq_u;
                let mut p: [*mut c_void; 13] = [
                    (&raw mut qkv).cast(),
                    (&raw mut inv).cast(),
                    (&raw mut kp).cast(),
                    (&raw mut vp).cast(),
                    (&raw mut sids).cast(),
                    (&raw mut poss).cast(),
                    (&raw mut hd).cast(),
                    (&raw mut nq).cast(),
                    (&raw mut nkv).cast(),
                    (&raw mut qd).cast(),
                    (&raw mut kvd).cast(),
                    (&raw mut qkvd).cast(),
                    (&raw mut sm).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        pool.funcs.rope_kv_write_multislot,
                        [(half_dim.div_ceil(32)) as u32, num_q_u, bu],
                        [32, 1, 1],
                        0,
                        self.stream,
                        &mut p,
                    )?;
                }
            }

            {
                let mut qkv = pf.d_qkv;
                let mut kp = pool.layer_k_pools[l_idx];
                let mut vp = pool.layer_v_pools[l_idx];
                let mut sids = pool.d_slot_ids;
                let mut poss = pool.d_positions;
                let mut out = pf.d_attn_out;
                let mut nq = num_q_u;
                let mut gr = gqa_ratio;
                let mut hd = head_dim_u;
                let mut qd = q_dim_u;
                let mut kvd = kv_dim_u;
                let mut qkvd = qkv_dim_u;
                let mut sm = slot_max_seq_u;
                let mut p: [*mut c_void; 13] = [
                    (&raw mut qkv).cast(),
                    (&raw mut kp).cast(),
                    (&raw mut vp).cast(),
                    (&raw mut sids).cast(),
                    (&raw mut poss).cast(),
                    (&raw mut out).cast(),
                    (&raw mut nq).cast(),
                    (&raw mut gr).cast(),
                    (&raw mut hd).cast(),
                    (&raw mut qd).cast(),
                    (&raw mut kvd).cast(),
                    (&raw mut qkvd).cast(),
                    (&raw mut sm).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        pool.funcs.gqa_decode_multislot,
                        [num_q_u, bu, 1],
                        [128, 1, 1],
                        0,
                        self.stream,
                        &mut p,
                    )?;
                }
            }

            self.enqueue_gguf_prefill_gemm(
                pf,
                pf.d_attn_out,
                layer.o_w,
                0,
                pf.d_o_out,
                b_len,
                false,
            )?;

            {
                let mut hid = pf.d_hidden;
                let mut delta = pf.d_o_out;
                let mut w = layer.ffn_norm;
                let mut y = pf.d_normed;
                let mut p: [*mut c_void; 6] = [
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
                        [bu, 1, 1],
                        [256, 1, 1],
                        0,
                        self.stream,
                        &mut p,
                    )?;
                }
            }

            self.enqueue_gguf_prefill_gemm(
                pf,
                pf.d_normed,
                layer.gate_w,
                0,
                pf.d_gate,
                b_len,
                false,
            )?;
            self.enqueue_gguf_prefill_gemm(pf, pf.d_normed, layer.up_w, 0, pf.d_up, b_len, false)?;

            {
                let mut g = pf.d_gate;
                let mut u = pf.d_up;
                let mut tot = (b_len * self.spec.ffn_dim) as u32;
                let mut p: [*mut c_void; 3] = [
                    (&raw mut g).cast(),
                    (&raw mut u).cast(),
                    (&raw mut tot).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        pf.funcs.swiglu_batch,
                        [((b_len * self.spec.ffn_dim).div_ceil(256)) as u32, 1, 1],
                        [256, 1, 1],
                        0,
                        self.stream,
                        &mut p,
                    )?;
                }
            }

            self.enqueue_gguf_prefill_gemm(
                pf,
                pf.d_gate,
                layer.down_w,
                0,
                pf.d_hidden,
                b_len,
                true,
            )?;
        }

        // 3. Final RMSNorm + Tiled Tensor Core LM Head + Argmax across all B slots.
        {
            let mut x = pf.d_hidden;
            let mut w = self.d_final_norm;
            let mut y = pf.d_normed;
            let mut p: [*mut c_void; 5] = [
                (&raw mut x).cast(),
                (&raw mut w).cast(),
                (&raw mut y).cast(),
                (&raw mut hidden_u).cast(),
                (&raw mut eps).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    pf.funcs.rmsnorm_batch,
                    [bu, 1, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }

        let mut v_start = 0_usize;
        while v_start < self.spec.vocab_size {
            let tile_n = (self.spec.vocab_size - v_start).min(LM_HEAD_TILE_ROWS);
            let tile_mat = DevGgmlMat {
                d_ptr: self.d_lm_head.d_ptr + (v_start as u64) * (self.d_lm_head.row_bytes as u64),
                ggml_type: self.d_lm_head.ggml_type,
                in_dim: self.d_lm_head.in_dim,
                out_dim: tile_n as u32,
                blocks_per_row: self.d_lm_head.blocks_per_row,
                row_bytes: self.d_lm_head.row_bytes,
            };
            self.enqueue_gguf_prefill_gemm(
                pf,
                pf.d_normed,
                tile_mat,
                0,
                pool.d_tile_logits,
                b_len,
                false,
            )?;

            let mut tl = pool.d_tile_logits;
            let mut bv = pool.d_best_vals;
            let mut bi = pool.d_best_idxs;
            let mut tn = tile_n as u32;
            let mut vs = v_start as u32;
            let mut rf = u32::from(v_start == 0);
            let mut p: [*mut c_void; 6] = [
                (&raw mut tl).cast(),
                (&raw mut bv).cast(),
                (&raw mut bi).cast(),
                (&raw mut tn).cast(),
                (&raw mut vs).cast(),
                (&raw mut rf).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    pool.funcs.batch_argmax_tile_reduce,
                    [bu, 1, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
            v_start += tile_n;
        }

        let mut idx_bytes = vec![0_u8; b_len * 4];
        self.driver
            .memcpy_dtoh_async(&mut idx_bytes, pool.d_best_idxs, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        Ok(idx_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Runs a live Multi-Slot Continuous Batching + GPU Prefix Cache benchmark when
    /// `TV_CUDA_BENCH_BATCH` is set (e.g. `TV_CUDA_BENCH_BATCH=1,4,8,16`).
    pub fn maybe_run_multislot_benchmark_from_env(&mut self) -> CoreResult<()> {
        let Ok(raw) = std::env::var("TV_CUDA_BENCH_BATCH") else {
            return Ok(());
        };
        let batch_sizes: Vec<usize> = raw
            .split(',')
            .filter_map(|s| s.trim().parse::<usize>().ok())
            .filter(|&b| (1..=32).contains(&b))
            .collect();
        if batch_sizes.is_empty() {
            return Ok(());
        }
        let max_b = batch_sizes.iter().copied().max().unwrap_or(16).max(2);
        let prefix_len = 128_usize;
        let decode_steps = 32_usize;
        self.init_multislot_pool(max_b, prefix_len + decode_steps + 16)?;

        // Seed slot 0 with 128 prefix tokens, then fork to slots 1..max_b via GPU Prefix Cache!
        let mut tok = 1_u32;
        for pos in 0..prefix_len {
            let out = self.step_batch_argmax(&[(0, tok, pos)])?;
            tok = out[0];
        }
        let mut copy_ms_total = 0.0_f64;
        for dst in 1..max_b {
            copy_ms_total += self.copy_kv_prefix(0, dst, prefix_len)?;
        }
        let avg_copy_ms = copy_ms_total / ((max_b - 1) as f64);
        eprintln!(
            "[tv-cuda-batch] GPU Prefix Cache (cuMemcpyDtoDAsync_v2) prefix_len={} slots={} avg_fork={:.3} ms",
            prefix_len, max_b, avg_copy_ms
        );

        for &b in &batch_sizes {
            let mut toks = vec![tok; b];
            // 2 warmup steps
            for w in 0..2 {
                let req: Vec<(usize, u32, usize)> = toks
                    .iter()
                    .enumerate()
                    .map(|(s, &t)| (s, t, prefix_len + w))
                    .collect();
                toks = self.step_batch_argmax(&req)?;
            }
            let t0 = Instant::now();
            for step in 0..decode_steps {
                let req: Vec<(usize, u32, usize)> = toks
                    .iter()
                    .enumerate()
                    .map(|(s, &t)| (s, t, prefix_len + 2 + step))
                    .collect();
                toks = self.step_batch_argmax(&req)?;
            }
            let elapsed_s = t0.elapsed().as_secs_f64();
            let agg_tok_s = ((b * decode_steps) as f64) / elapsed_s;
            let per_slot_tok_s = (decode_steps as f64) / elapsed_s;
            let step_ms = (elapsed_s * 1000.0) / (decode_steps as f64);
            eprintln!(
                "[tv-cuda-batch] B={:<2} aggregate={:>7.2} tok/s  per_slot={:>6.2} tok/s  step={:>5.2} ms  sample_tok={}",
                b, agg_tok_s, per_slot_tok_s, step_ms, toks[0]
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_gguf_batch_source_is_header_free_and_declares_all_three_kernels() {
        assert!(!CUDA_GGUF_BATCH_SOURCE.contains("#include"));
        for sym in [
            "tv_cuda_rope_kv_write_multislot_f16",
            "tv_cuda_gqa_decode_multislot_f16",
            "tv_cuda_batch_argmax_tile_reduce",
        ] {
            assert!(
                CUDA_GGUF_BATCH_SOURCE.contains(sym),
                "missing multi-slot CUDA kernel {sym}"
            );
        }
    }
}

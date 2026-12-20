//! High-throughput tiled (`B=1..128`) Metal prefill engine for `MetalResidentInkling2Session`.

use core::ffi::c_void;
use std::time::Instant;

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandQueue};

use crate::metal_gpu_exec::imp::{MtlSize, check_command_buffer_status};
use crate::metal_inkling2_prefill_msl::MAX_INK2_PREFILL_BATCH;
use crate::metal_inkling2_resident_types::MAX_INK2_RES_BLOCKS;
use crate::metal_inkling2_verify_msl::MAX_INK2_VERIFY_BATCH;

use super::imp::{GpuInk2LoopLayer, MetalResidentInkling2Session, MtlBuf, memory_barrier};
use super::verify::INK2_DSPARK_TARGET_TAPS;

#[path = "metal_inkling2_prefill_state.rs"]
mod prefill_state;

pub use prefill_state::Inkling2PrefixCheckpoint;
pub(super) use prefill_state::{INK2_INITIAL_GLOBAL_KV_CAP, Ink2PrefillState};
use prefill_state::{
    Ink2PCopyParams, Ink2PEmbdParams, Ink2PGemmParams, Ink2PLoopApplyParams, Ink2PLoopPairParams,
    Ink2PMixDepthParams, Ink2PPostConvParams, Ink2PRmsNormParams, init_prefill_state,
    resolve_prefill_tile_m_for_device, supports_tiled_prefill,
};

#[inline]
const fn mtl_sz(width: usize, height: usize) -> MtlSize {
    MtlSize {
        width,
        height,
        depth: 1,
    }
}

impl MetalResidentInkling2Session {
    /// Returns the active tiled prefill batch size (`1..=128`, or `8` for unsupported exotic configs).
    #[must_use]
    pub fn prefill_tile_size(&self) -> usize {
        if !supports_tiled_prefill(&self.cfg) {
            return MAX_INK2_VERIFY_BATCH;
        }
        if let Some(ref st) = self.p_state {
            st.tile_m
        } else {
            resolve_prefill_tile_m_for_device(&self.device)
        }
    }

    /// Eagerly compiles tiled prefill MSL pipelines and allocates prefill scratch at model open
    /// so the first inference request incurs zero shader JIT latency.
    pub fn warmup_prefill_state(&mut self) -> Result<(), String> {
        if supports_tiled_prefill(&self.cfg) && self.p_state.is_none() {
            self.p_state = Some(init_prefill_state(&self.device, &self.cfg)?);
        }
        Ok(())
    }

    /// Runs ONLY prelude + Loop-1 (`0..loop_end`, 18 layers, zero pass 2/3, zero postlude, zero
    /// 200K LM head) across `token_ids` using batched Metal prefill tiles in a single concurrent
    /// command buffer per tile, returning the final token's RMS-normalized Loop-1 hidden state
    /// (`n_embd` FP32 values) from shared unified memory.
    pub fn prefill_loop1_tokens_batch_and_hidden(
        &mut self,
        token_ids: &[u32],
    ) -> Result<Vec<f32>, String> {
        if token_ids.is_empty() {
            return Err("prefill_loop1_tokens_batch_and_hidden requires at least one token".into());
        }
        if token_ids.len() == 1 || !supports_tiled_prefill(&self.cfg) {
            let last_idx = token_ids.len() - 1;
            let mut out = Vec::new();
            for (idx, &tok) in token_ids.iter().enumerate() {
                let h = self.step_token_loop1_hidden_no_lm_head(tok)?;
                if idx == last_idx {
                    out = h;
                }
            }
            return Ok(out);
        }
        if self.p_state.is_none() {
            self.p_state = Some(init_prefill_state(&self.device, &self.cfg)?);
        }
        let tile = self.prefill_tile_size();
        let total = token_ids.len();
        if self.seq_pos + total > self.cfg.max_seq_len {
            return Err("Inkling2 session exceeded max_seq_len".to_string());
        }
        self.ensure_global_kv_capacity(self.seq_pos + total)?;

        let mut offset = 0_usize;
        let mut last_m = 0_usize;
        while offset < total {
            let end = (offset + tile).min(total);
            let chunk = &token_ids[offset..end];
            let m = chunk.len();
            let is_last = end == total;
            let p_state = self
                .p_state
                .as_ref()
                .ok_or_else(|| "Inkling2 prefill state uninitialized".to_string())?;
            // SAFETY: `p_state.scratch.token_ids` holds at least `tile` u32s.
            unsafe {
                let dst = p_state.scratch.token_ids.contents().as_ptr().cast::<u32>();
                for (i, &tok) in chunk.iter().enumerate() {
                    *dst.add(i) = tok;
                }
            }
            let cmd_buf = self
                .queue
                .commandBuffer()
                .ok_or_else(|| "commandBuffer returned nil".to_string())?;
            // SAFETY: `cmd_buf` is valid; dispatch type 1 = MTLDispatchTypeConcurrent.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoderWithDispatchType: 1_usize] };
            let encoder = encoder
                .ok_or_else(|| "computeCommandEncoderWithDispatchType returned nil".to_string())?;

            self.encode_prefill_tile_loop1_only(p_state, &encoder, m, self.seq_pos, is_last);

            // SAFETY: `encoder` is active.
            unsafe {
                let _: () = msg_send![&*encoder, endEncoding];
            }
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;
            self.seq_pos += m;
            last_m = m;
            offset = end;
        }

        let p_state = self
            .p_state
            .as_ref()
            .ok_or_else(|| "Inkling2 prefill state uninitialized".to_string())?;
        let n_embd = self.cfg.n_embd;
        let mut hidden = vec![0.0_f32; n_embd];
        // SAFETY: `p_state.scratch.ffn_normed` is StorageModeShared with >= `last_m * n_embd` f32s and GPU completed.
        unsafe {
            let src = p_state
                .scratch
                .ffn_normed
                .contents()
                .as_ptr()
                .cast::<f32>()
                .add((last_m - 1) * n_embd);
            core::ptr::copy_nonoverlapping(src, hidden.as_mut_ptr(), n_embd);
        }
        Ok(hidden)
    }

    /// Returns the shared GPU buffer holding `[m, 4, n_embd]` captured taps from the most recent
    /// `prefill_tile(..., capture_taps = true)` call.
    pub(crate) fn prefill_taps_mtl_buffer(&self) -> Option<&MtlBuf> {
        self.p_state.as_ref().map(|st| &st.scratch.taps_out)
    }

    /// Prefills `1..=prefill_tile_size()` tokens in ONE single concurrent `MTLCommandBuffer`,
    /// updating all 48 KV/short-conv states in place and advancing `seq_pos`.
    /// When `capture_taps` is true, writes `[m, 4, n_embd]` target taps into `prefill_taps_mtl_buffer()`.
    pub fn prefill_tile(&mut self, token_ids: &[u32], capture_taps: bool) -> Result<(), String> {
        if self.pass1_wb_gate != 0.0 {
            return Err(
                "UNSUPPORTED: non-zero pass1->2 writeback is not parity-enabled on Metal batch prefill; use single-step path"
                    .to_string(),
            );
        }
        let m = token_ids.len();
        if m == 0 {
            return Ok(());
        }
        if !supports_tiled_prefill(&self.cfg) {
            for chunk in token_ids.chunks(MAX_INK2_VERIFY_BATCH) {
                self.verify_tokens_batch(chunk, false, capture_taps)?;
                self.commit_verified_batch(chunk.len())?;
            }
            return Ok(());
        }
        if self.p_state.is_none() {
            self.p_state = Some(init_prefill_state(&self.device, &self.cfg)?);
        }
        let max_m = self
            .p_state
            .as_ref()
            .map(|s| s.scratch.max_m)
            .unwrap_or(MAX_INK2_PREFILL_BATCH);
        if m > max_m {
            return Err(format!(
                "prefill_tile supports at most {max_m} tokens, got {m}"
            ));
        }
        if self.seq_pos + m > self.cfg.max_seq_len {
            return Err("Inkling2 session exceeded max_seq_len".to_string());
        }
        self.ensure_global_kv_capacity(self.seq_pos + m)?;

        let t0 = if self.profile > 0 {
            Some(Instant::now())
        } else {
            None
        };

        let p_state = self
            .p_state
            .as_ref()
            .ok_or_else(|| "Inkling2 prefill state uninitialized".to_string())?;
        // SAFETY: `p_state.scratch.token_ids` holds at least `max_m` u32s.
        unsafe {
            let dst = p_state.scratch.token_ids.contents().as_ptr().cast::<u32>();
            for (i, &tok) in token_ids.iter().enumerate() {
                *dst.add(i) = tok;
            }
        }

        let cmd_buf = self
            .queue
            .commandBuffer()
            .ok_or_else(|| "commandBuffer returned nil".to_string())?;
        // SAFETY: `cmd_buf` is valid; dispatch type 1 = MTLDispatchTypeConcurrent.
        let encoder: Option<Retained<AnyObject>> =
            unsafe { msg_send![&*cmd_buf, computeCommandEncoderWithDispatchType: 1_usize] };
        let encoder = encoder
            .ok_or_else(|| "computeCommandEncoderWithDispatchType returned nil".to_string())?;

        self.encode_prefill_tile(p_state, &encoder, m, self.seq_pos, capture_taps);

        // SAFETY: `encoder` is active.
        unsafe {
            let _: () = msg_send![&*encoder, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;
        self.seq_pos += m;

        if let Some(t_start) = t0 {
            let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            // SAFETY: completed command buffer timestamps.
            let (gs, ge): (f64, f64) = unsafe {
                (
                    msg_send![&*cmd_buf, GPUStartTime],
                    msg_send![&*cmd_buf, GPUEndTime],
                )
            };
            let gpu_ms = (ge - gs) * 1000.0;
            eprintln!(
                "[ink2-prefill] B={m} pos={} total={total_ms:.2}ms gpu_hw={gpu_ms:.2}ms ({:.1} tok/s)",
                self.seq_pos,
                (m as f64) * 1000.0 / total_ms.max(1e-6)
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_p_copy(
        &self,
        encoder: &AnyObject,
        src: &MtlBuf,
        src_stride: usize,
        src_off: usize,
        dst: &MtlBuf,
        dst_stride: usize,
        dst_off: usize,
        count: usize,
        batch_m: usize,
    ) {
        if count == 0 {
            return;
        }
        let p = Ink2PCopyParams {
            src_stride: src_stride as u32,
            dst_stride: dst_stride as u32,
            src_off: src_off as u32,
            dst_off: dst_off as u32,
            count: count as u32,
            batch_m: batch_m as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let tg = mtl_sz(count.div_ceil(256), batch_m);
        let tptg = mtl_sz(256, 1);
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.copy_strided];
            let _: () = msg_send![encoder, setBuffer: &**src, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &**dst, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PCopyParams>(),
                atIndex: 2_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_p_rmsnorm(
        &self,
        encoder: &AnyObject,
        src: &MtlBuf,
        src_stride: usize,
        src_off: usize,
        gamma: Option<(&MtlBuf, usize)>,
        dst: &MtlBuf,
        dst_stride: usize,
        dst_off: usize,
        batch_m: usize,
        eps: f32,
    ) {
        let p = Ink2PRmsNormParams {
            n_embd: self.cfg.n_embd as u32,
            src_stride: src_stride as u32,
            src_off: src_off as u32,
            dst_stride: dst_stride as u32,
            dst_off: dst_off as u32,
            batch_m: batch_m as u32,
            eps,
            has_gamma: u32::from(gamma.is_some()),
        };
        let (g_buf, g_off) = gamma.unwrap_or((&self.scratch.dummy_f32, 0));
        let tg = mtl_sz(1, batch_m);
        let tptg = mtl_sz(256, 1);
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.rmsnorm];
            let _: () = msg_send![encoder, setBuffer: &**src, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &**g_buf, offset: g_off, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &**dst, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PRmsNormParams>(),
                atIndex: 3_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_p_mix_depth(
        &self,
        encoder: &AnyObject,
        blocks_norm: &MtlBuf,
        n_blocks: usize,
        cur: &MtlBuf,
        query: &MtlBuf,
        n_queries: usize,
        out: &MtlBuf,
        out_tok_stride: usize,
        batch_m: usize,
    ) {
        let p = Ink2PMixDepthParams {
            n_embd: self.cfg.n_embd as u32,
            n_blocks: n_blocks as u32,
            n_queries: n_queries as u32,
            batch_m: batch_m as u32,
            blocks_tok_stride: (MAX_INK2_RES_BLOCKS * self.cfg.n_embd) as u32,
            out_tok_stride: out_tok_stride as u32,
            gamma_stride: 0,
            eps: self.cfg.rms_norm_eps,
        };
        let tg = mtl_sz(n_queries, batch_m);
        let tptg = mtl_sz(256, 1);
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.mix_depth];
            let _: () =
                msg_send![encoder, setBuffer: &**blocks_norm, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &**cur, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &**query, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &**out, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PMixDepthParams>(),
                atIndex: 4_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_p_mix_depth_rmsnorm(
        &self,
        encoder: &AnyObject,
        blocks_norm: &MtlBuf,
        n_blocks: usize,
        cur: &MtlBuf,
        query: &MtlBuf,
        gamma: &MtlBuf,
        n_queries: usize,
        gamma_stride: usize,
        out: &MtlBuf,
        out_tok_stride: usize,
        batch_m: usize,
    ) {
        let p = Ink2PMixDepthParams {
            n_embd: self.cfg.n_embd as u32,
            n_blocks: n_blocks as u32,
            n_queries: n_queries as u32,
            batch_m: batch_m as u32,
            blocks_tok_stride: (MAX_INK2_RES_BLOCKS * self.cfg.n_embd) as u32,
            out_tok_stride: out_tok_stride as u32,
            gamma_stride: gamma_stride as u32,
            eps: self.cfg.rms_norm_eps,
        };
        let tg = mtl_sz(n_queries, batch_m);
        let tptg = mtl_sz(256, 1);
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () =
                msg_send![encoder, setComputePipelineState: &*self.v_psos.mix_depth_rmsnorm];
            let _: () =
                msg_send![encoder, setBuffer: &**blocks_norm, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &**cur, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &**query, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &**gamma, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![encoder, setBuffer: &**out, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PMixDepthParams>(),
                atIndex: 5_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_p_gemm_q8(
        &self,
        p_state: &Ink2PrefillState,
        encoder: &AnyObject,
        x: &MtlBuf,
        x_tok_stride: usize,
        x_off: usize,
        w: &MtlBuf,
        out: &MtlBuf,
        out_tok_stride: usize,
        out_off: usize,
        in_dim: usize,
        out_dim: usize,
        batch_m: usize,
    ) {
        let p = Ink2PGemmParams {
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
            blocks: in_dim.div_ceil(32) as u32,
            batch_m: batch_m as u32,
            x_tok_stride: x_tok_stride as u32,
            x_off: x_off as u32,
            out_tok_stride: out_tok_stride as u32,
            out_off: out_off as u32,
        };
        let (pso, tg, tptg) = if batch_m >= 16 {
            (
                &p_state.psos.gemm64_q8_0,
                mtl_sz(out_dim.div_ceil(64), batch_m.div_ceil(64)),
                mtl_sz(128, 1),
            )
        } else {
            (
                &p_state.psos.gemm_q8_0,
                mtl_sz(out_dim.div_ceil(4), batch_m.div_ceil(4)),
                mtl_sz(32, 4),
            )
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &**pso];
            let _: () = msg_send![encoder, setBuffer: &**x, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &**w, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &**out, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PGemmParams>(),
                atIndex: 3_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_p_gemm_q8_pair(
        &self,
        p_state: &Ink2PrefillState,
        encoder: &AnyObject,
        x: &MtlBuf,
        x_tok_stride: usize,
        x_off: usize,
        w0: &MtlBuf,
        w1: &MtlBuf,
        out0: &MtlBuf,
        out1: &MtlBuf,
        out_tok_stride: usize,
        in_dim: usize,
        out_dim: usize,
        batch_m: usize,
    ) {
        if batch_m < 16 {
            self.encode_p_gemm_q8(
                p_state,
                encoder,
                x,
                x_tok_stride,
                x_off,
                w0,
                out0,
                out_tok_stride,
                0,
                in_dim,
                out_dim,
                batch_m,
            );
            self.encode_p_gemm_q8(
                p_state,
                encoder,
                x,
                x_tok_stride,
                x_off,
                w1,
                out1,
                out_tok_stride,
                0,
                in_dim,
                out_dim,
                batch_m,
            );
            return;
        }
        let p = Ink2PGemmParams {
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
            blocks: in_dim.div_ceil(32) as u32,
            batch_m: batch_m as u32,
            x_tok_stride: x_tok_stride as u32,
            x_off: x_off as u32,
            out_tok_stride: out_tok_stride as u32,
            out_off: 0,
        };
        let tg = mtl_sz(out_dim.div_ceil(32), batch_m.div_ceil(64));
        let tptg = mtl_sz(128, 1);
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () =
                msg_send![encoder, setComputePipelineState: &*p_state.psos.gemm64_q8_0_pair];
            let _: () = msg_send![encoder, setBuffer: &**x, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &**w0, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &**w1, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &**out0, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![encoder, setBuffer: &**out1, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![encoder, setBytes: core::ptr::from_ref(&p).cast::<c_void>(), length: core::mem::size_of::<Ink2PGemmParams>(), atIndex: 5_usize];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_p_gemm_f16(
        &self,
        p_state: &Ink2PrefillState,
        encoder: &AnyObject,
        x: &MtlBuf,
        x_tok_stride: usize,
        x_off: usize,
        w_f16: &MtlBuf,
        out: &MtlBuf,
        out_tok_stride: usize,
        out_off: usize,
        in_dim: usize,
        out_dim: usize,
        batch_m: usize,
    ) {
        let p = Ink2PGemmParams {
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
            blocks: 0,
            batch_m: batch_m as u32,
            x_tok_stride: x_tok_stride as u32,
            x_off: x_off as u32,
            out_tok_stride: out_tok_stride as u32,
            out_off: out_off as u32,
        };
        let (pso, tg, tptg) = if batch_m >= 16 && out_dim >= 32 {
            (
                &p_state.psos.gemm64_f16,
                mtl_sz(out_dim.div_ceil(64), batch_m.div_ceil(64)),
                mtl_sz(128, 1),
            )
        } else {
            (
                &p_state.psos.gemm_f16,
                mtl_sz(out_dim.div_ceil(4), batch_m.div_ceil(4)),
                mtl_sz(32, 4),
            )
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &**pso];
            let _: () = msg_send![encoder, setBuffer: &**x, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &**w_f16, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &**out, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PGemmParams>(),
                atIndex: 3_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_p_loop_ctrl_batch(
        &self,
        p_state: &Ink2PrefillState,
        encoder: &AnyObject,
        cur_buf: &MtlBuf,
        cur_tok_stride: usize,
        cur_base: usize,
        msg_base: usize,
        ll: &GpuInk2LoopLayer,
        ctrl_start: usize,
        n_branches: usize,
        batch_m: usize,
    ) {
        let sc = &p_state.scratch;
        let n_embd = self.cfg.n_embd;
        let rank = self.cfg.loop_gate_rank;
        let pair_p = Ink2PLoopPairParams {
            n_embd: n_embd as u32,
            n_branches: n_branches as u32,
            cur_tok_stride: cur_tok_stride as u32,
            cur_base: cur_base as u32,
            msg_tok_stride: (4 * n_embd) as u32,
            msg_base: msg_base as u32,
            batch_m: batch_m as u32,
            _pad0: 0,
        };
        let tg_pair = mtl_sz(2, n_branches * batch_m);
        let tptg256 = mtl_sz(256, 1);
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () =
                msg_send![encoder, setComputePipelineState: &*self.v_psos.rmsnorm_pair_batch];
            let _: () =
                msg_send![encoder, setBuffer: &**cur_buf, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.loop_msgs, offset: 0_usize, atIndex: 1_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.ctrl_pair, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&pair_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PLoopPairParams>(),
                atIndex: 3_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_pair, threadsPerThreadgroup: tptg256];
        }
        memory_barrier(encoder);

        let pair_tok_stride = n_branches * 2 * n_embd;
        let h_tok_stride = n_branches * rank;
        for b in 0..n_branches {
            self.encode_p_gemm_f16(
                p_state,
                encoder,
                &sc.ctrl_pair,
                pair_tok_stride,
                b * 2 * n_embd,
                &ll.ctrl_down_f16[ctrl_start + b],
                &sc.ctrl_h,
                h_tok_stride,
                b * rank,
                2 * n_embd,
                rank,
                batch_m,
            );
        }
        memory_barrier(encoder);

        let (app_pso, tg_app, tptg_app) = if batch_m >= 16 {
            (
                &p_state.psos.loop_ctrl_apply64_f16,
                mtl_sz(n_embd.div_ceil(32), batch_m.div_ceil(64)),
                mtl_sz(128, 1),
            )
        } else {
            (
                &p_state.psos.loop_ctrl_apply_f16,
                mtl_sz(n_embd.div_ceil(4), batch_m.div_ceil(4)),
                mtl_sz(32, 4),
            )
        };
        for b in 0..n_branches {
            let app_p = Ink2PLoopApplyParams {
                n_embd: n_embd as u32,
                rank: rank as u32,
                cur_tok_stride: cur_tok_stride as u32,
                cur_off: (cur_base + b * n_embd) as u32,
                msg_tok_stride: (4 * n_embd) as u32,
                msg_off: (msg_base + b * n_embd) as u32,
                h_tok_stride: h_tok_stride as u32,
                batch_m: batch_m as u32,
            };
            let h_byte_off = b * rank * core::mem::size_of::<f32>();
            // SAFETY: active encoder; buffers remain alive past completion.
            unsafe {
                let _: () = msg_send![encoder, setComputePipelineState: &**app_pso];
                let _: () =
                    msg_send![encoder, setBuffer: &**cur_buf, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &*sc.loop_msgs, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![encoder, setBuffer: &*sc.ctrl_h, offset: h_byte_off, atIndex: 2_usize];
                let _: () = msg_send![encoder, setBuffer: &*ll.ctrl_gain_f16[ctrl_start + b], offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![encoder, setBuffer: &*ll.ctrl_forget_f16[ctrl_start + b], offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&app_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2PLoopApplyParams>(),
                    atIndex: 5_usize
                ];
                let _: () = msg_send![encoder, dispatchThreadgroups: tg_app, threadsPerThreadgroup: tptg_app];
            }
        }
        memory_barrier(encoder);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_p_commit_conv_ring(
        &self,
        p_state: &Ink2PrefillState,
        encoder: &AnyObject,
        x_raw: &MtlBuf,
        conv_ring: &MtlBuf,
        out_dim: usize,
        batch_m: usize,
        hist_stride: usize,
    ) {
        let p = Ink2PPostConvParams {
            out_dim: out_dim as u32,
            batch_m: batch_m as u32,
            n_conv: self.cfg.shortconv_l_cache as u32,
            hist_stride: hist_stride as u32,
            add_res: 0,
            top_k: 0,
            _pad0: 0,
            _pad1: 0,
        };
        let tg = mtl_sz(out_dim.div_ceil(256), 1);
        let tptg = mtl_sz(256, 1);
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () =
                msg_send![encoder, setComputePipelineState: &*p_state.psos.commit_conv_ring];
            let _: () = msg_send![encoder, setBuffer: &**x_raw, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &**conv_ring, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PPostConvParams>(),
                atIndex: 2_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
        }
    }

    fn maybe_capture_p_tap(
        &self,
        p_state: &Ink2PrefillState,
        encoder: &AnyObject,
        visit: usize,
        src: &MtlBuf,
        batch_m: usize,
        capture_taps: bool,
    ) {
        if !capture_taps {
            return;
        }
        if let Some(tap_idx) = INK2_DSPARK_TARGET_TAPS.iter().position(|&v| v == visit) {
            let n_embd = self.cfg.n_embd;
            self.encode_p_copy(
                encoder,
                src,
                n_embd,
                0,
                &p_state.scratch.taps_out,
                4 * n_embd,
                tap_idx * n_embd,
                n_embd,
                batch_m,
            );
        }
    }

    fn encode_prefill_tile(
        &self,
        p_state: &Ink2PrefillState,
        encoder: &AnyObject,
        batch_m: usize,
        start_pos: usize,
        capture_taps: bool,
    ) {
        let sc = &p_state.scratch;
        let n_embd = self.cfg.n_embd;
        let start = self.cfg.loop_start;
        let end = self.cfg.loop_end;
        let n_phys = self.cfg.block_count;
        let blocks_tok_stride = MAX_INK2_RES_BLOCKS * n_embd;

        // 1. Batched Q8_0 token embedding + RMSNorm -> sc.cur.
        let emb_p = Ink2PEmbdParams {
            n_embd: n_embd as u32,
            blocks: n_embd.div_ceil(32) as u32,
            batch_m: batch_m as u32,
            eps: self.cfg.rms_norm_eps,
        };
        let tg_m = mtl_sz(batch_m, 1);
        let tptg256 = mtl_sz(256, 1);
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.embd_q8_norm];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.token_ids, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*self.token_embd, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.token_embd_norm, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*sc.cur, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&emb_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PEmbdParams>(),
                atIndex: 4_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_m, threadsPerThreadgroup: tptg256];
        }
        memory_barrier(encoder);

        let mut visit = 0_usize;
        let mut n_blocks = 0_usize;
        for ip in 0..start {
            self.maybe_capture_p_tap(p_state, encoder, visit, &sc.cur, batch_m, capture_taps);
            visit += 1;
            self.encode_prefill_layer(
                p_state,
                encoder,
                ip,
                ip,
                start_pos,
                batch_m,
                &mut n_blocks,
                None,
                0,
            );
        }

        let prelude_blocks_len = n_blocks;
        self.encode_p_copy(
            encoder,
            &sc.cur,
            n_embd,
            0,
            &sc.prelude,
            n_embd,
            0,
            n_embd,
            batch_m,
        );
        if prelude_blocks_len > 0 {
            self.encode_p_copy(
                encoder,
                &sc.blocks_norm,
                blocks_tok_stride,
                0,
                &sc.prelude_blocks,
                blocks_tok_stride,
                0,
                prelude_blocks_len * n_embd,
                batch_m,
            );
        }
        memory_barrier(encoder);

        for pass in 0..self.cfg.loop_count {
            let mut n_bank = 0_usize;
            if pass > 0 {
                let split_at = (prelude_blocks_len + 1).min(n_blocks);
                n_bank = n_blocks.saturating_sub(split_at);
                self.encode_p_copy(
                    encoder,
                    &sc.cur,
                    n_embd,
                    0,
                    &sc.bank_out,
                    n_embd,
                    0,
                    n_embd,
                    batch_m,
                );
                if n_bank > 0 {
                    self.encode_p_copy(
                        encoder,
                        &sc.blocks_norm,
                        blocks_tok_stride,
                        split_at * n_embd,
                        &sc.bank_norm,
                        blocks_tok_stride,
                        0,
                        n_bank * n_embd,
                        batch_m,
                    );
                }
                memory_barrier(encoder);
                self.encode_p_copy(
                    encoder,
                    &sc.prelude,
                    n_embd,
                    0,
                    &sc.cur,
                    n_embd,
                    0,
                    n_embd,
                    batch_m,
                );
                if prelude_blocks_len > 0 {
                    self.encode_p_copy(
                        encoder,
                        &sc.prelude_blocks,
                        blocks_tok_stride,
                        0,
                        &sc.blocks_norm,
                        blocks_tok_stride,
                        0,
                        prelude_blocks_len * n_embd,
                        batch_m,
                    );
                }
                n_blocks = prelude_blocks_len;
                memory_barrier(encoder);
            }
            for ip in start..end {
                let slot = if pass == 0 {
                    ip
                } else {
                    n_phys + (pass - 1) * (end - start) + (ip - start)
                };
                let ll = if pass == 0 {
                    None
                } else {
                    Some(&self.loop_layers[ip - start])
                };
                self.maybe_capture_p_tap(p_state, encoder, visit, &sc.cur, batch_m, capture_taps);
                visit += 1;
                self.encode_prefill_layer(
                    p_state,
                    encoder,
                    slot,
                    ip,
                    start_pos,
                    batch_m,
                    &mut n_blocks,
                    ll,
                    n_bank,
                );
            }
        }

        for ip in end..n_phys {
            self.maybe_capture_p_tap(p_state, encoder, visit, &sc.cur, batch_m, capture_taps);
            visit += 1;
            self.encode_prefill_layer(
                p_state,
                encoder,
                ip,
                ip,
                start_pos,
                batch_m,
                &mut n_blocks,
                None,
                0,
            );
        }

        if capture_taps {
            self.encode_p_mix_depth_rmsnorm(
                encoder,
                &sc.blocks_norm,
                n_blocks,
                &sc.cur,
                &self.output_res_query,
                &self.output_norm,
                1,
                0,
                &sc.ffn_normed,
                n_embd,
                batch_m,
            );
            memory_barrier(encoder);
            self.maybe_capture_p_tap(p_state, encoder, visit, &sc.ffn_normed, batch_m, true);
        }
    }

    fn encode_prefill_tile_loop1_only(
        &self,
        p_state: &Ink2PrefillState,
        encoder: &AnyObject,
        batch_m: usize,
        start_pos: usize,
        norm_output: bool,
    ) {
        let sc = &p_state.scratch;
        let n_embd = self.cfg.n_embd;
        let start = self.cfg.loop_start;
        let end = self.cfg.loop_end;

        let emb_p = Ink2PEmbdParams {
            n_embd: n_embd as u32,
            blocks: n_embd.div_ceil(32) as u32,
            batch_m: batch_m as u32,
            eps: self.cfg.rms_norm_eps,
        };
        let tg_m = mtl_sz(batch_m, 1);
        let tptg256 = mtl_sz(256, 1);
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.embd_q8_norm];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.token_ids, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*self.token_embd, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.token_embd_norm, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*sc.cur, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&emb_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PEmbdParams>(),
                atIndex: 4_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_m, threadsPerThreadgroup: tptg256];
        }
        memory_barrier(encoder);

        let mut n_blocks = 0_usize;
        for ip in 0..start {
            self.encode_prefill_layer(
                p_state,
                encoder,
                ip,
                ip,
                start_pos,
                batch_m,
                &mut n_blocks,
                None,
                0,
            );
        }
        for ip in start..end {
            self.encode_prefill_layer(
                p_state,
                encoder,
                ip,
                ip,
                start_pos,
                batch_m,
                &mut n_blocks,
                None,
                0,
            );
        }

        if norm_output {
            self.encode_p_rmsnorm(
                encoder,
                &sc.cur,
                n_embd,
                0,
                Some((&self.output_norm, 0)),
                &sc.ffn_normed,
                n_embd,
                0,
                batch_m,
                self.cfg.rms_norm_eps,
            );
            memory_barrier(encoder);
        }
    }
}

#[path = "metal_inkling2_prefill_layer.rs"]
mod prefill_layer;

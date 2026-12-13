//! High-throughput tiled (`B=1..128`) Metal prefill engine for `MetalResidentInkling2Session`.

use core::ffi::c_void;
use std::time::Instant;

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandQueue};

use crate::metal_gpu_exec::imp::{MtlSize, check_command_buffer_status};
use crate::metal_inkling2_prefill_msl::MAX_INK2_PREFILL_BATCH;
use crate::metal_inkling2_resident_types::{Ink2MoeQuantKind, MAX_INK2_RES_BLOCKS};
use crate::metal_inkling2_verify_msl::MAX_INK2_VERIFY_BATCH;

use super::imp::{GpuInk2LoopLayer, MetalResidentInkling2Session, MtlBuf, memory_barrier};
use super::verify::INK2_DSPARK_TARGET_TAPS;

#[path = "metal_inkling2_prefill_state.rs"]
mod prefill_state;

pub use prefill_state::Inkling2PrefixCheckpoint;
pub(super) use prefill_state::{INK2_INITIAL_GLOBAL_KV_CAP, Ink2PrefillState};
use prefill_state::{
    Ink2PAttnParams, Ink2PCopyParams, Ink2PEmbdParams, Ink2PGemmParams, Ink2PLoopApplyParams,
    Ink2PLoopPairParams, Ink2PMixDepthParams, Ink2PMoeDownParams, Ink2PMoeGateUpParams,
    Ink2PPostConvParams, Ink2PQRClipParams, Ink2PRmsNormParams, Ink2PRouterGroupParams,
    Ink2PShortConvKParams, Ink2PShortConvVParams, init_prefill_state,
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

    /// Returns the shared GPU buffer holding `[m, 4, n_embd]` captured taps from the most recent
    /// `prefill_tile(..., capture_taps = true)` call.
    pub(crate) fn prefill_taps_mtl_buffer(&self) -> Option<&MtlBuf> {
        self.p_state.as_ref().map(|st| &st.scratch.taps_out)
    }

    /// Prefills `1..=prefill_tile_size()` tokens in ONE single concurrent `MTLCommandBuffer`,
    /// updating all 48 KV/short-conv states in place and advancing `seq_pos`.
    /// When `capture_taps` is true, writes `[m, 4, n_embd]` target taps into `prefill_taps_mtl_buffer()`.
    pub fn prefill_tile(&mut self, token_ids: &[u32], capture_taps: bool) -> Result<(), String> {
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

    #[allow(clippy::too_many_arguments)]
    fn encode_prefill_layer(
        &self,
        p_state: &Ink2PrefillState,
        encoder: &AnyObject,
        slot_idx: usize,
        ip: usize,
        start_pos: usize,
        batch_m: usize,
        n_blocks: &mut usize,
        loop_layer: Option<&GpuInk2LoopLayer>,
        n_bank: usize,
    ) {
        let sc = &p_state.scratch;
        let layer = &self.layers[ip];
        let slot = &self.slots[slot_idx];
        let n_embd = self.cfg.n_embd;
        let n_embd_bytes = n_embd * core::mem::size_of::<f32>();
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let hlen = self.cfg.shortconv_l_cache.saturating_sub(1);
        let hist_stride = hlen + MAX_INK2_VERIFY_BATCH;
        let blocks_tok_stride = MAX_INK2_RES_BLOCKS * n_embd;

        self.encode_p_copy(
            encoder, &sc.cur, n_embd, 0, &sc.inp_sa, n_embd, 0, n_embd, batch_m,
        );
        let (k_in_off, v_in_off) = if let Some(ll) = loop_layer {
            self.encode_p_mix_depth(
                encoder,
                &sc.bank_norm,
                n_bank,
                &sc.bank_out,
                &ll.msg_query,
                4,
                &sc.loop_msgs,
                4 * n_embd,
                batch_m,
            );
            if let Some(ref rq) = layer.attn_res_query {
                let nq = if layer.is_swa { 1 } else { 3 };
                self.encode_p_mix_depth(
                    encoder,
                    &sc.blocks_norm,
                    *n_blocks,
                    &sc.cur,
                    rq,
                    nq,
                    &sc.attn_in,
                    3 * n_embd,
                    batch_m,
                );
            } else {
                self.encode_p_copy(
                    encoder,
                    &sc.cur,
                    n_embd,
                    0,
                    &sc.attn_in,
                    3 * n_embd,
                    0,
                    n_embd,
                    batch_m,
                );
            }
            memory_barrier(encoder);

            if layer.is_swa {
                self.encode_p_copy(
                    encoder,
                    &sc.attn_in,
                    3 * n_embd,
                    0,
                    &sc.attn_in,
                    3 * n_embd,
                    n_embd,
                    n_embd,
                    batch_m,
                );
                self.encode_p_copy(
                    encoder,
                    &sc.attn_in,
                    3 * n_embd,
                    0,
                    &sc.attn_in,
                    3 * n_embd,
                    2 * n_embd,
                    n_embd,
                    batch_m,
                );
                memory_barrier(encoder);
            }

            self.encode_p_loop_ctrl_batch(
                p_state,
                encoder,
                &sc.attn_in,
                3 * n_embd,
                0,
                0,
                ll,
                0,
                3,
                batch_m,
            );

            if layer.is_swa {
                let g = layer.attn_norm_swa.as_ref().map(|b| (b, 0));
                for j in 0..3 {
                    self.encode_p_rmsnorm(
                        encoder,
                        &sc.attn_in,
                        3 * n_embd,
                        j * n_embd,
                        g,
                        &sc.attn_normed,
                        3 * n_embd,
                        j * n_embd,
                        batch_m,
                        eps,
                    );
                }
            } else {
                for j in 0..3 {
                    let g = layer
                        .attn_qkv_inp_norm
                        .as_ref()
                        .map(|b| (b, j * n_embd_bytes));
                    self.encode_p_rmsnorm(
                        encoder,
                        &sc.attn_in,
                        3 * n_embd,
                        j * n_embd,
                        g,
                        &sc.attn_normed,
                        3 * n_embd,
                        j * n_embd,
                        batch_m,
                        eps,
                    );
                }
            }
            memory_barrier(encoder);
            (n_embd, 2 * n_embd)
        } else if let Some(ref rq) = layer.attn_res_query {
            if layer.is_swa {
                if let Some(ref g) = layer.attn_norm_swa {
                    self.encode_p_mix_depth_rmsnorm(
                        encoder,
                        &sc.blocks_norm,
                        *n_blocks,
                        &sc.cur,
                        rq,
                        g,
                        1,
                        0,
                        &sc.attn_normed,
                        3 * n_embd,
                        batch_m,
                    );
                } else {
                    self.encode_p_mix_depth(
                        encoder,
                        &sc.blocks_norm,
                        *n_blocks,
                        &sc.cur,
                        rq,
                        1,
                        &sc.attn_in,
                        3 * n_embd,
                        batch_m,
                    );
                    memory_barrier(encoder);
                    self.encode_p_rmsnorm(
                        encoder,
                        &sc.attn_in,
                        3 * n_embd,
                        0,
                        None,
                        &sc.attn_normed,
                        3 * n_embd,
                        0,
                        batch_m,
                        eps,
                    );
                }
                memory_barrier(encoder);
                (0, 0)
            } else if let Some(ref g_cat) = layer.attn_qkv_inp_norm {
                self.encode_p_mix_depth_rmsnorm(
                    encoder,
                    &sc.blocks_norm,
                    *n_blocks,
                    &sc.cur,
                    rq,
                    g_cat,
                    3,
                    n_embd,
                    &sc.attn_normed,
                    3 * n_embd,
                    batch_m,
                );
                memory_barrier(encoder);
                (n_embd, 2 * n_embd)
            } else {
                self.encode_p_mix_depth(
                    encoder,
                    &sc.blocks_norm,
                    *n_blocks,
                    &sc.cur,
                    rq,
                    3,
                    &sc.attn_in,
                    3 * n_embd,
                    batch_m,
                );
                memory_barrier(encoder);
                for j in 0..3 {
                    self.encode_p_rmsnorm(
                        encoder,
                        &sc.attn_in,
                        3 * n_embd,
                        j * n_embd,
                        None,
                        &sc.attn_normed,
                        3 * n_embd,
                        j * n_embd,
                        batch_m,
                        eps,
                    );
                }
                memory_barrier(encoder);
                (n_embd, 2 * n_embd)
            }
        } else {
            let g = layer.attn_norm_swa.as_ref().map(|b| (b, 0));
            self.encode_p_rmsnorm(
                encoder,
                &sc.cur,
                n_embd,
                0,
                g,
                &sc.attn_normed,
                3 * n_embd,
                0,
                batch_m,
                eps,
            );
            memory_barrier(encoder);
            (0, 0)
        };

        // Concurrent fused Q+Gate, K+V (paired on SWA), R, Sink (+ K/V dyn conv on global layers).
        self.encode_p_gemm_q8_pair(
            p_state,
            encoder,
            &sc.attn_normed,
            3 * n_embd,
            0,
            &layer.wq,
            &layer.wqkv_gate,
            &sc.q_buf,
            &sc.gate_logits,
            q_dim,
            n_embd,
            q_dim,
            batch_m,
        );
        if k_in_off == v_in_off {
            self.encode_p_gemm_q8_pair(
                p_state,
                encoder,
                &sc.attn_normed,
                3 * n_embd,
                k_in_off,
                &layer.wk,
                &layer.wv,
                &sc.k_raw,
                &sc.v_raw,
                kv_dim,
                n_embd,
                kv_dim,
                batch_m,
            );
        } else {
            self.encode_p_gemm_q8(
                p_state,
                encoder,
                &sc.attn_normed,
                3 * n_embd,
                k_in_off,
                &layer.wk,
                &sc.k_raw,
                kv_dim,
                0,
                n_embd,
                kv_dim,
                batch_m,
            );
            self.encode_p_gemm_q8(
                p_state,
                encoder,
                &sc.attn_normed,
                3 * n_embd,
                v_in_off,
                &layer.wv,
                &sc.v_raw,
                kv_dim,
                0,
                n_embd,
                kv_dim,
                batch_m,
            );
        }
        let r_dim = self.cfg.n_head * self.cfg.d_rel;
        self.encode_p_gemm_q8(
            p_state,
            encoder,
            &sc.attn_normed,
            3 * n_embd,
            0,
            &layer.attn_rel,
            &sc.r_buf,
            r_dim,
            0,
            n_embd,
            r_dim,
            batch_m,
        );
        self.encode_p_gemm_f16(
            p_state,
            encoder,
            &sc.attn_normed,
            3 * n_embd,
            0,
            &layer.attn_sink_proj_f16,
            &sc.sinks,
            self.cfg.n_head,
            0,
            n_embd,
            self.cfg.n_head,
            batch_m,
        );
        let dyn_dim = self.cfg.shortconv_l_cache * self.cfg.n_head_kv;
        if let Some(ref kp) = layer.attn_k_conv_proj_f16 {
            self.encode_p_gemm_f16(
                p_state,
                encoder,
                &sc.attn_normed,
                3 * n_embd,
                k_in_off,
                kp,
                &sc.k_dyn,
                dyn_dim,
                0,
                n_embd,
                dyn_dim,
                batch_m,
            );
        }
        if let Some(ref vp) = layer.attn_v_conv_proj_f16 {
            self.encode_p_gemm_f16(
                p_state,
                encoder,
                &sc.attn_normed,
                3 * n_embd,
                v_in_off,
                vp,
                &sc.v_dyn,
                dyn_dim,
                0,
                n_embd,
                dyn_dim,
                batch_m,
            );
        }
        memory_barrier(encoder);

        // Concurrent: register-resident causal K/V short-conv + store + Q/R clip+tau.
        let has_dyn = u32::from(!layer.is_swa);
        let sc_k_p = Ink2PShortConvKParams {
            kv_dim: kv_dim as u32,
            head_dim: self.cfg.head_dim as u32,
            n_head_kv: self.cfg.n_head_kv as u32,
            n_conv: self.cfg.shortconv_l_cache as u32,
            hist_stride: hist_stride as u32,
            has_dyn,
            start_pos: start_pos as u32,
            capacity: slot.capacity as u32,
            is_swa: u32::from(slot.is_swa),
            batch_m: batch_m as u32,
            qk_clip: self.cfg.qk_clip,
            _pad0: 0,
        };
        let sc_v_p = Ink2PShortConvVParams {
            kv_dim: kv_dim as u32,
            head_dim: self.cfg.head_dim as u32,
            n_head_kv: self.cfg.n_head_kv as u32,
            n_conv: self.cfg.shortconv_l_cache as u32,
            hist_stride: hist_stride as u32,
            has_dyn,
            start_pos: start_pos as u32,
            capacity: slot.capacity as u32,
            is_swa: u32::from(slot.is_swa),
            batch_m: batch_m as u32,
            eps,
            _pad0: 0,
        };
        let qr_p = Ink2PQRClipParams {
            n_head: self.cfg.n_head as u32,
            head_dim: self.cfg.head_dim as u32,
            d_rel: self.cfg.d_rel as u32,
            batch_m: batch_m as u32,
            start_pos: start_pos as u32,
            is_swa: u32::from(layer.is_swa),
            qk_clip: self.cfg.qk_clip,
            rel_clip: self.cfg.rel_clip,
            log_scale_alpha: self.cfg.log_scale_alpha,
            log_scale_floor: self.cfg.log_scale_floor as f32,
            _pad0: 0,
            _pad1: 0,
        };
        let tg_kv = MtlSize {
            width: self.cfg.n_head_kv,
            height: batch_m,
            depth: 1,
        };
        let tg_qm = MtlSize {
            width: self.cfg.n_head,
            height: batch_m,
            depth: 1,
        };
        let tptg128 = MtlSize {
            width: 128,
            height: 1,
            depth: 1,
        };
        let tptg256 = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![
                encoder,
                setComputePipelineState: &*p_state.psos.shortconv_k_clip_store
            ];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.k_raw, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_k_conv, offset: 0_usize, atIndex: 1_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.k_dyn, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*slot.k_conv_hist, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.k_cache, offset: 0_usize, atIndex: 4_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.pos_cache, offset: 0_usize, atIndex: 5_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&sc_k_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PShortConvKParams>(),
                atIndex: 6_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_kv, threadsPerThreadgroup: tptg128];

            let _: () = msg_send![
                encoder,
                setComputePipelineState: &*p_state.psos.shortconv_v_norm_store
            ];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.v_raw, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_v_conv, offset: 0_usize, atIndex: 1_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.v_dyn, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*slot.v_conv_hist, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.v_cache, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&sc_v_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PShortConvVParams>(),
                atIndex: 5_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_kv, threadsPerThreadgroup: tptg128];

            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.q_r_clip_tau];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.q_buf, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_q_clip, offset: 0_usize, atIndex: 1_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.r_buf, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_rel_clip, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&qr_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PQRClipParams>(),
                atIndex: 4_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_qm, threadsPerThreadgroup: tptg128];
        }
        memory_barrier(encoder);

        // Batched causal GQA + relative bias + zero sink + sigmoid gate.
        let cache_len = (start_pos + batch_m).min(slot.capacity);
        let window_limit = if layer.is_swa {
            self.cfg.sliding_window as u32
        } else {
            u32::MAX
        };
        let attn_p = Ink2PAttnParams {
            n_head: self.cfg.n_head as u32,
            n_head_kv: self.cfg.n_head_kv as u32,
            head_dim: self.cfg.head_dim as u32,
            d_rel: self.cfg.d_rel as u32,
            rel_extent: (if layer.is_swa {
                self.cfg.sliding_window
            } else {
                self.cfg.rel_extent
            }) as u32,
            cache_len: cache_len as u32,
            start_pos: start_pos as u32,
            window_limit,
            batch_m: batch_m as u32,
            qk_scale: 1.0_f32 / (self.cfg.head_dim as f32).sqrt(),
            _pad0: 0,
            _pad1: 0,
        };
        let use_flash_gqa = batch_m >= 8 && self.cfg.head_dim <= 128 && self.cfg.d_rel <= 32;
        let (attn_pso, tg_attn, tptg_attn) = if use_flash_gqa {
            let group_size = self.cfg.n_head / self.cfg.n_head_kv;
            let total_q_per_kv = group_size * batch_m;
            (
                &p_state.psos.flash_gqa_rel_sink_gate,
                MtlSize {
                    width: self.cfg.n_head_kv,
                    height: total_q_per_kv.div_ceil(32),
                    depth: 1,
                },
                tptg128,
            )
        } else {
            (&self.v_psos.gqa_rel_sink_gate, tg_qm, tptg256)
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &**attn_pso];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.q_buf, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.r_buf, offset: 0_usize, atIndex: 1_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.sinks, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_rel_bias, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.k_cache, offset: 0_usize, atIndex: 4_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.v_cache, offset: 0_usize, atIndex: 5_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.pos_cache, offset: 0_usize, atIndex: 6_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.gate_logits, offset: 0_usize, atIndex: 7_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.attn_out, offset: 0_usize, atIndex: 8_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&attn_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PAttnParams>(),
                atIndex: 9_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_attn, threadsPerThreadgroup: tptg_attn];
        }
        // Commit K/V short-conv ring tails concurrently alongside FlashGQA (zero extra barriers).
        self.encode_p_commit_conv_ring(
            p_state,
            encoder,
            &sc.k_raw,
            &slot.k_conv_hist,
            kv_dim,
            batch_m,
            hist_stride,
        );
        self.encode_p_commit_conv_ring(
            p_state,
            encoder,
            &sc.v_raw,
            &slot.v_conv_hist,
            kv_dim,
            batch_m,
            hist_stride,
        );
        memory_barrier(encoder);

        // Concurrent: optional block_norm + tiled Wo Q8_0 GEMM -> register-resident post-attn short-conv + residual.
        let is_block_start = ip % self.cfg.attn_res_block_size == 0;
        if is_block_start {
            self.encode_p_rmsnorm(
                encoder,
                &sc.inp_sa,
                n_embd,
                0,
                None,
                &sc.blocks_norm,
                blocks_tok_stride,
                *n_blocks * n_embd,
                batch_m,
                1e-6_f32,
            );
            *n_blocks += 1;
        }
        self.encode_p_gemm_q8(
            p_state,
            encoder,
            &sc.attn_out,
            q_dim,
            0,
            &layer.wo,
            &sc.wo_out,
            n_embd,
            0,
            q_dim,
            n_embd,
            batch_m,
        );
        memory_barrier(encoder);

        let post_wo_p = Ink2PPostConvParams {
            out_dim: n_embd as u32,
            batch_m: batch_m as u32,
            n_conv: self.cfg.shortconv_l_cache as u32,
            hist_stride: hist_stride as u32,
            add_res: u32::from(!is_block_start),
            top_k: 0,
            _pad0: 0,
            _pad1: 0,
        };
        let tg_emb = MtlSize {
            width: n_embd.div_ceil(256),
            height: batch_m,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*p_state.psos.postconv_res];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.wo_out, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_post_conv, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*slot.attn_post_hist, offset: 0_usize, atIndex: 2_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.inp_sa, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.ffn_inp, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&post_wo_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PPostConvParams>(),
                atIndex: 5_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_emb, threadsPerThreadgroup: tptg256];
        }
        memory_barrier(encoder);
        // Commit post-attn conv ring tail concurrently alongside FFN depth-mix/norm (zero extra barriers).
        self.encode_p_commit_conv_ring(
            p_state,
            encoder,
            &sc.wo_out,
            &slot.attn_post_hist,
            n_embd,
            batch_m,
            hist_stride,
        );

        // MoE FFN depth mix (+ optional loop ctrl[3]) + ffn_norm.
        if let Some(ll) = loop_layer {
            self.encode_p_mix_depth(
                encoder,
                &sc.blocks_norm,
                *n_blocks,
                &sc.ffn_inp,
                &layer.ffn_res_query,
                1,
                &sc.ffn_in,
                n_embd,
                batch_m,
            );
            memory_barrier(encoder);
            self.encode_p_loop_ctrl_batch(
                p_state,
                encoder,
                &sc.ffn_in,
                n_embd,
                0,
                3 * n_embd,
                ll,
                3,
                1,
                batch_m,
            );
            self.encode_p_rmsnorm(
                encoder,
                &sc.ffn_in,
                n_embd,
                0,
                Some((&layer.ffn_norm, 0)),
                &sc.ffn_normed,
                n_embd,
                0,
                batch_m,
                eps,
            );
        } else {
            self.encode_p_mix_depth_rmsnorm(
                encoder,
                &sc.blocks_norm,
                *n_blocks,
                &sc.ffn_inp,
                &layer.ffn_res_query,
                &layer.ffn_norm,
                1,
                0,
                &sc.ffn_normed,
                n_embd,
                batch_m,
            );
        }
        memory_barrier(encoder);

        // Tiled FP16 Router GEMM -> 8-SIMD Parallel Top-K + Compact Per-Expert Grouping.
        self.encode_p_gemm_f16(
            p_state,
            encoder,
            &sc.ffn_normed,
            n_embd,
            0,
            &layer.ffn_gate_inp_f16,
            &sc.router_logits,
            self.cfg.n_expert,
            0,
            n_embd,
            self.cfg.n_expert,
            batch_m,
        );
        memory_barrier(encoder);

        let use_moe_mm = batch_m >= 16;
        let moe_tile_size = if use_moe_mm { 64_usize } else { 4_usize };
        let rt_p = Ink2PRouterGroupParams {
            n_expert: self.cfg.n_expert as u32,
            top_k: self.cfg.n_expert_used as u32,
            has_bias: u32::from(layer.exp_probs_b.is_some()),
            batch_m: batch_m as u32,
            max_batch: sc.max_m as u32,
            weight_scale: self.cfg.expert_weights_scale,
            tile_size: moe_tile_size as u32,
            _pad1: 0,
        };
        let bias_buf = layer
            .exp_probs_b
            .as_ref()
            .unwrap_or(&self.scratch.dummy_f32);
        let tg_rt = MtlSize {
            width: batch_m.div_ceil(8),
            height: 1,
            depth: 1,
        };
        let tg1 = MtlSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        let tptg32x8 = MtlSize {
            width: 32,
            height: 8,
            depth: 1,
        };
        // Stage 1: Multi-TG parallel top-K + atomic per-expert binning (64 TGs at B=512).
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () =
                msg_send![encoder, setComputePipelineState: &*p_state.psos.router_topk_assign];
            let _: () = msg_send![encoder, setBuffer: &*sc.router_logits, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &**bias_buf, offset: 0_usize, atIndex: 1_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.exp_counts, offset: 0_usize, atIndex: 2_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.exp_tok, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.exp_slot, offset: 0_usize, atIndex: 4_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.exp_weight, offset: 0_usize, atIndex: 5_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&rt_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PRouterGroupParams>(),
                atIndex: 6_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_rt, threadsPerThreadgroup: tptg32x8];
        }
        memory_barrier(encoder);
        // Stage 2: Compact work-tile packing + atomic zero-reset of `exp_counts`.
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () =
                msg_send![encoder, setComputePipelineState: &*p_state.psos.router_pack_tiles];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.exp_counts, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.tile_count, offset: 0_usize, atIndex: 1_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.tile_meta, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&rt_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PRouterGroupParams>(),
                atIndex: 3_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg1, threadsPerThreadgroup: tptg256];
        }
        memory_barrier(encoder);

        // Tight upper bound on compact work tiles: at most min(S, n_expert + S / moe_tile_size).
        let total_assign = batch_m * self.cfg.n_expert_used;
        let max_tiles = total_assign
            .min(self.cfg.n_expert + total_assign / moe_tile_size)
            .max(1);

        // Compact Work-Tile Gate+Up + SITU (simdgroup_float8x8 for batch_m >= 16, scalar fallback for tiny tails).
        let (gu_pso, gu_blocks) = match (use_moe_mm, layer.ffn_gate_up_kind) {
            (true, Ink2MoeQuantKind::Nvfp4 | Ink2MoeQuantKind::Q80) => {
                (&p_state.psos.moe_gate_up_nvfp4_mm, n_embd.div_ceil(64))
            }
            (true, Ink2MoeQuantKind::Q5K) => {
                (&p_state.psos.moe_gate_up_q5_k_mm, n_embd.div_ceil(256))
            }
            (false, Ink2MoeQuantKind::Nvfp4 | Ink2MoeQuantKind::Q80) => {
                (&p_state.psos.moe_gate_up_nvfp4, n_embd.div_ceil(64))
            }
            (false, Ink2MoeQuantKind::Q5K) => {
                (&p_state.psos.moe_gate_up_q5_k, n_embd.div_ceil(256))
            }
        };
        let gu_p = Ink2PMoeGateUpParams {
            in_dim: n_embd as u32,
            n_ff: self.cfg.n_ff_exp as u32,
            blocks: gu_blocks as u32,
            top_k: self.cfg.n_expert_used as u32,
            max_batch: sc.max_m as u32,
            situ_beta: self.cfg.situ_beta,
            situ_linear_beta: self.cfg.situ_linear_beta,
            _pad0: 0,
        };
        let (tg_gu, tptg_moe) = if use_moe_mm {
            (
                MtlSize {
                    width: self.cfg.n_ff_exp.div_ceil(32),
                    height: max_tiles,
                    depth: 1,
                },
                tptg128,
            )
        } else {
            (
                MtlSize {
                    width: self.cfg.n_ff_exp.div_ceil(4),
                    height: max_tiles,
                    depth: 1,
                },
                MtlSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                },
            )
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &**gu_pso];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.ffn_normed, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.ffn_gate_up, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.ffn_gate_up_scales, offset: 0_usize, atIndex: 2_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.tile_count, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.tile_meta, offset: 0_usize, atIndex: 4_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.exp_tok, offset: 0_usize, atIndex: 5_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.exp_slot, offset: 0_usize, atIndex: 6_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.moe_hidden, offset: 0_usize, atIndex: 7_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&gu_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PMoeGateUpParams>(),
                atIndex: 8_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_gu, threadsPerThreadgroup: tptg_moe];
        }
        memory_barrier(encoder);

        // Compact Work-Tile Down Stage-1 (zero atomics!) -> Deterministic Reduce + Post-FFN Short-Conv.
        let (dn_pso, dn_blocks) = match (use_moe_mm, layer.ffn_down_kind) {
            (true, Ink2MoeQuantKind::Nvfp4 | Ink2MoeQuantKind::Q5K) => (
                &p_state.psos.moe_down_nvfp4_mm,
                self.cfg.n_ff_exp.div_ceil(64),
            ),
            (true, Ink2MoeQuantKind::Q80) => (
                &p_state.psos.moe_down_q8_0_mm,
                self.cfg.n_ff_exp.div_ceil(32),
            ),
            (false, Ink2MoeQuantKind::Nvfp4 | Ink2MoeQuantKind::Q5K) => {
                (&p_state.psos.moe_down_nvfp4, self.cfg.n_ff_exp.div_ceil(64))
            }
            (false, Ink2MoeQuantKind::Q80) => {
                (&p_state.psos.moe_down_q8_0, self.cfg.n_ff_exp.div_ceil(32))
            }
        };
        let dn_p = Ink2PMoeDownParams {
            in_dim: self.cfg.n_ff_exp as u32,
            out_dim: n_embd as u32,
            blocks: dn_blocks as u32,
            top_k: self.cfg.n_expert_used as u32,
            max_batch: sc.max_m as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let tg_dn = MtlSize {
            width: if use_moe_mm {
                n_embd.div_ceil(64)
            } else {
                n_embd.div_ceil(4)
            },
            height: max_tiles,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &**dn_pso];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.moe_hidden, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*layer.ffn_down, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.ffn_down_scales, offset: 0_usize, atIndex: 2_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.tile_count, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.tile_meta, offset: 0_usize, atIndex: 4_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.exp_tok, offset: 0_usize, atIndex: 5_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.exp_slot, offset: 0_usize, atIndex: 6_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.exp_weight, offset: 0_usize, atIndex: 7_usize];
            let _: () = msg_send![encoder, setBuffer: &*sc.moe_down_parts, offset: 0_usize, atIndex: 8_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&dn_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PMoeDownParams>(),
                atIndex: 9_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_dn, threadsPerThreadgroup: tptg_moe];
        }
        memory_barrier(encoder);

        let red_p = Ink2PPostConvParams {
            out_dim: n_embd as u32,
            batch_m: batch_m as u32,
            n_conv: self.cfg.shortconv_l_cache as u32,
            hist_stride: hist_stride as u32,
            add_res: 1,
            top_k: self.cfg.n_expert_used as u32,
            _pad0: 0,
            _pad1: 0,
        };
        // 2D-parallel MoE Down sum -> sc.wo_out, then 2D-parallel post-FFN short-conv + residual -> sc.cur.
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*p_state.psos.moe_reduce_sum];
            let _: () = msg_send![encoder, setBuffer: &*sc.moe_down_parts, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.wo_out, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&red_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PPostConvParams>(),
                atIndex: 2_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_emb, threadsPerThreadgroup: tptg256];
        }
        memory_barrier(encoder);
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*p_state.psos.postconv_res];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.wo_out, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.ffn_post_conv, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*slot.ffn_post_hist, offset: 0_usize, atIndex: 2_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*sc.ffn_inp, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![encoder, setBuffer: &*sc.cur, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&red_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2PPostConvParams>(),
                atIndex: 5_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_emb, threadsPerThreadgroup: tptg256];
        }
        memory_barrier(encoder);
        self.encode_p_commit_conv_ring(
            p_state,
            encoder,
            &sc.wo_out,
            &slot.ffn_post_hist,
            n_embd,
            batch_m,
            hist_stride,
        );
        memory_barrier(encoder);
    }
}

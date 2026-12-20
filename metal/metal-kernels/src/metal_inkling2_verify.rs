//! Batched `M=1..8` verification, GPU expert-deduplicated MoE, lossless short-conv
//! ring rollback, target feature tap capture (`[5, 23, 41, 48]`), and fast batched prefill
//! for `MetalResidentInkling2Session`.

use core::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandQueue};

use crate::metal_gpu_exec::imp::{MtlSize, check_command_buffer_status};
use crate::metal_inkling2_resident_types::MAX_INK2_RES_BLOCKS;
use crate::metal_inkling2_verify_msl::MAX_INK2_VERIFY_BATCH;

use super::imp::{GpuInk2LoopLayer, MetalResidentInkling2Session, MtlBuf, memory_barrier};

#[path = "metal_inkling2_verify_profile.rs"]
mod verify_profile;
#[path = "metal_inkling2_verify_types.rs"]
mod verify_types;

use verify_types::*;
pub(super) use verify_types::{Ink2VerifyPipelines, Ink2VerifyScratch, init_verify_state};

/// Target layer visit indices tapped for DSpark context injection (`[5, 23, 41, 48]`).
pub(crate) const INK2_DSPARK_TARGET_TAPS: [usize; 4] = [5, 23, 41, 48];

impl MetalResidentInkling2Session {
    /// Executes a batched `M=1..8` target forward pass in a single concurrent `MTLCommandBuffer`
    /// without advancing `seq_pos` or mutating committed short-conv history `[0..hlen]`.
    /// Call `commit_verified_batch(accepted)` afterwards to commit `1..=M` accepted tokens.
    pub fn verify_tokens_batch(
        &mut self,
        token_ids: &[u32],
        compute_argmax: bool,
        capture_taps: bool,
    ) -> Result<Vec<u32>, String> {
        if self.pass1_wb_gate != 0.0 {
            return Err(
                "UNSUPPORTED: non-zero pass1->2 writeback is not parity-enabled on Metal batch verify; use single-step path"
                    .to_string(),
            );
        }
        let m = token_ids.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        if m > MAX_INK2_VERIFY_BATCH {
            return Err(format!(
                "verify_tokens_batch supports at most {MAX_INK2_VERIFY_BATCH} tokens, got {m}"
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

        // Write token_ids directly into shared GPU buffer.
        // SAFETY: `v_scratch.token_ids` holds at least `MAX_INK2_VERIFY_BATCH` u32s.
        unsafe {
            let dst = self.v_scratch.token_ids.contents().as_ptr().cast::<u32>();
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

        self.encode_verify_batch(&encoder, m, self.seq_pos, compute_argmax, capture_taps);

        // SAFETY: `encoder` is active.
        unsafe {
            let _: () = msg_send![&*encoder, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;

        // SAFETY: completed command buffer timestamps.
        let (gs, ge): (f64, f64) = unsafe {
            (
                msg_send![&*cmd_buf, GPUStartTime],
                msg_send![&*cmd_buf, GPUEndTime],
            )
        };
        let gpu_ms = (ge - gs) * 1000.0;
        if gpu_ms > 0.0 && gpu_ms.is_finite() {
            self.last_verify_gpu_ms = gpu_ms;
        }
        if let Some(t_start) = t0 {
            if compute_argmax {
                let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                eprintln!(
                    "[ink2-verify] M={m} pos={} total={total_ms:.2}ms gpu_hw={gpu_ms:.2}ms",
                    self.seq_pos
                );
            }
        }
        if m >= 4
            && compute_argmax
            && std::env::var("TV_INKLING2_STAGE_PROFILE").ok().as_deref() == Some("1")
        {
            static ONCE: AtomicBool = AtomicBool::new(false);
            if !ONCE.swap(true, Ordering::Relaxed) {
                self.print_cold_stage_profile(m);
            }
        }

        if !compute_argmax {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(m);
        // SAFETY: `out_tokens` holds at least `m` u32s written prior to completion.
        unsafe {
            let ptr = self.v_scratch.out_tokens.contents().as_ptr().cast::<u32>();
            for i in 0..m {
                out.push(*ptr.add(i));
            }
        }
        Ok(out)
    }

    /// Executes a batched `M=1..8` forward pass from precomputed float32 hidden embeddings
    /// (`[M, n_embd]`, e.g., projected vision tokens) without advancing `seq_pos`.
    /// Call `commit_verified_batch(accepted)` afterwards to commit short-conv rings and `seq_pos`.
    pub fn verify_embeddings_batch(
        &mut self,
        embeds: &[f32],
        apply_embd_norm: bool,
        compute_argmax: bool,
        capture_taps: bool,
    ) -> Result<Vec<u32>, String> {
        if self.pass1_wb_gate != 0.0 {
            return Err(
                "UNSUPPORTED: non-zero pass1->2 writeback is not parity-enabled on Metal verify_embeddings_batch; use single-step path"
                    .to_string(),
            );
        }
        let n_embd = self.cfg.n_embd;
        if n_embd == 0 || embeds.len() % n_embd != 0 {
            return Err("verify_embeddings_batch length must be a multiple of n_embd".to_string());
        }
        let m = embeds.len() / n_embd;
        if m == 0 {
            return Ok(Vec::new());
        }
        if m > MAX_INK2_VERIFY_BATCH {
            return Err(format!(
                "verify_embeddings_batch supports at most {MAX_INK2_VERIFY_BATCH} tokens, got {m}"
            ));
        }
        if self.seq_pos + m > self.cfg.max_seq_len {
            return Err("Inkling2 session exceeded max_seq_len".to_string());
        }
        self.ensure_global_kv_capacity(self.seq_pos + m)?;
        let target_buf = if apply_embd_norm {
            &self.v_scratch.ffn_inp
        } else {
            &self.v_scratch.cur
        };
        // SAFETY: `target_buf` holds at least `MAX_INK2_VERIFY_BATCH * n_embd` f32s.
        unsafe {
            let dst = target_buf.contents().as_ptr().cast::<f32>();
            core::ptr::copy_nonoverlapping(embeds.as_ptr(), dst, embeds.len());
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
        if apply_embd_norm {
            self.encode_v_rmsnorm(
                &encoder,
                &self.v_scratch.ffn_inp,
                n_embd,
                0,
                Some((&self.token_embd_norm, 0)),
                &self.v_scratch.cur,
                n_embd,
                0,
                m,
                self.cfg.rms_norm_eps,
            );
            memory_barrier(&encoder);
        }
        self.encode_verify_batch_from_cur(&encoder, m, self.seq_pos, compute_argmax, capture_taps);
        // SAFETY: `encoder` is active.
        unsafe {
            let _: () = msg_send![&*encoder, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;
        if !compute_argmax {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(m);
        // SAFETY: `out_tokens` holds at least `m` u32s written prior to completion.
        unsafe {
            let ptr = self.v_scratch.out_tokens.contents().as_ptr().cast::<u32>();
            for i in 0..m {
                out.push(*ptr.add(i));
            }
        }
        Ok(out)
    }

    /// Encodes all 48 effective slots' short-conv ring shifts into an existing concurrent encoder.
    pub(crate) fn encode_commit_verified_batch(&self, encoder: &AnyObject, accepted: usize) {
        if accepted == 0 {
            return;
        }
        let hlen = self.cfg.shortconv_l_cache.saturating_sub(1);
        let hist_stride = hlen + MAX_INK2_VERIFY_BATCH;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let n_embd = self.cfg.n_embd;
        let p_kv = Ink2VCommitConvParams {
            n_channels: kv_dim as u32,
            hlen: hlen as u32,
            hist_stride: hist_stride as u32,
            accepted: accepted as u32,
        };
        let p_emb = Ink2VCommitConvParams {
            n_channels: n_embd as u32,
            hlen: hlen as u32,
            hist_stride: hist_stride as u32,
            accepted: accepted as u32,
        };
        let tg_kv = MtlSize {
            width: kv_dim.div_ceil(256),
            height: 1,
            depth: 1,
        };
        let tg_emb = MtlSize {
            width: n_embd.div_ceil(256),
            height: 1,
            depth: 1,
        };
        let tptg = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        // SAFETY: active concurrent encoder; all 48 slots' buffers are disjoint and alive.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.commit_conv_ring];
            for slot in &self.slots {
                for buf in [&slot.k_conv_hist, &slot.v_conv_hist] {
                    let _: () =
                        msg_send![encoder, setBuffer: &**buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![
                        encoder,
                        setBytes: core::ptr::from_ref(&p_kv).cast::<c_void>(),
                        length: core::mem::size_of::<Ink2VCommitConvParams>(),
                        atIndex: 1_usize
                    ];
                    let _: () = msg_send![
                        encoder,
                        dispatchThreadgroups: tg_kv,
                        threadsPerThreadgroup: tptg
                    ];
                }
                for buf in [&slot.attn_post_hist, &slot.ffn_post_hist] {
                    let _: () =
                        msg_send![encoder, setBuffer: &**buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![
                        encoder,
                        setBytes: core::ptr::from_ref(&p_emb).cast::<c_void>(),
                        length: core::mem::size_of::<Ink2VCommitConvParams>(),
                        atIndex: 1_usize
                    ];
                    let _: () = msg_send![
                        encoder,
                        dispatchThreadgroups: tg_emb,
                        threadsPerThreadgroup: tptg
                    ];
                }
            }
        }
    }

    /// Advances `seq_pos` after `encode_commit_verified_batch` has completed on GPU.
    pub(crate) fn advance_seq_pos(&mut self, accepted: usize) {
        self.seq_pos += accepted;
    }

    /// Commits `accepted` (`0..=M`) tokens from the most recent `verify_tokens_batch` call,
    /// shifting all 48 effective slots' short-conv rings on GPU and advancing `seq_pos`.
    pub fn commit_verified_batch(&mut self, accepted: usize) -> Result<(), String> {
        if accepted == 0 {
            return Ok(());
        }
        if accepted > MAX_INK2_VERIFY_BATCH {
            return Err(format!(
                "commit_verified_batch accepted={accepted} exceeds {MAX_INK2_VERIFY_BATCH}"
            ));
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
        self.encode_commit_verified_batch(&encoder, accepted);
        // SAFETY: active encoder.
        unsafe {
            let _: () = msg_send![&*encoder, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;
        self.seq_pos += accepted;
        Ok(())
    }

    /// Returns the shared GPU buffer holding the `[M, 4, n_embd]` captured target feature taps
    /// from the most recent `verify_tokens_batch(..., capture_taps = true)` call.
    pub(crate) fn taps_mtl_buffer(&self) -> &MtlBuf {
        &self.v_scratch.taps_out
    }

    /// Reads the `[n_tokens * 4 * n_embd]` captured target feature taps as an `f32` slice.
    #[must_use]
    pub fn captured_taps_f32(&self, n_tokens: usize) -> &[f32] {
        let len = n_tokens.min(MAX_INK2_VERIFY_BATCH) * 4 * self.cfg.n_embd;
        // SAFETY: `taps_out` is a shared GPU buffer of `MAX_INK2_VERIFY_BATCH * 4 * n_embd` f32s.
        unsafe {
            core::slice::from_raw_parts(self.v_scratch.taps_out.contents().as_ptr().cast(), len)
        }
    }

    pub(crate) fn shared_token_embd_mtl(&self) -> &MtlBuf {
        &self.token_embd
    }

    pub(crate) fn shared_output_weight_mtl(&self) -> &MtlBuf {
        &self.output_weight
    }

    pub(crate) fn shared_queue_mtl(
        &self,
    ) -> &Retained<ProtocolObject<dyn objc2_metal::MTLCommandQueue>> {
        &self.queue
    }

    pub(crate) fn config(&self) -> &super::Inkling2ResidentConfig {
        &self.cfg
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_v_copy(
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
        let p = Ink2VCopyParams {
            src_stride: src_stride as u32,
            dst_stride: dst_stride as u32,
            src_off: src_off as u32,
            dst_off: dst_off as u32,
            count: count as u32,
            batch_m: batch_m as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let tg = MtlSize {
            width: count.div_ceil(256),
            height: batch_m,
            depth: 1,
        };
        let tptg = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.copy_strided];
            let _: () = msg_send![encoder, setBuffer: &**src, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &**dst, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VCopyParams>(),
                atIndex: 2_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_v_rmsnorm(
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
        let p = Ink2VRmsNormParams {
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
        let tg = MtlSize {
            width: 1,
            height: batch_m,
            depth: 1,
        };
        let tptg = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.rmsnorm];
            let _: () = msg_send![encoder, setBuffer: &**src, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &**g_buf, offset: g_off, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &**dst, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VRmsNormParams>(),
                atIndex: 3_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_v_mix_depth(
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
        let p = Ink2VMixDepthParams {
            n_embd: self.cfg.n_embd as u32,
            n_blocks: n_blocks as u32,
            n_queries: n_queries as u32,
            batch_m: batch_m as u32,
            blocks_tok_stride: (MAX_INK2_RES_BLOCKS * self.cfg.n_embd) as u32,
            out_tok_stride: out_tok_stride as u32,
            gamma_stride: 0,
            eps: self.cfg.rms_norm_eps,
        };
        let tg = MtlSize {
            width: n_queries,
            height: batch_m,
            depth: 1,
        };
        let tptg = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };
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
                length: core::mem::size_of::<Ink2VMixDepthParams>(),
                atIndex: 4_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_v_mix_depth_rmsnorm(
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
        let p = Ink2VMixDepthParams {
            n_embd: self.cfg.n_embd as u32,
            n_blocks: n_blocks as u32,
            n_queries: n_queries as u32,
            batch_m: batch_m as u32,
            blocks_tok_stride: (MAX_INK2_RES_BLOCKS * self.cfg.n_embd) as u32,
            out_tok_stride: out_tok_stride as u32,
            gamma_stride: gamma_stride as u32,
            eps: self.cfg.rms_norm_eps,
        };
        let tg = MtlSize {
            width: n_queries,
            height: batch_m,
            depth: 1,
        };
        let tptg = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };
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
                length: core::mem::size_of::<Ink2VMixDepthParams>(),
                atIndex: 5_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_v_gemm_q8(
        &self,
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
        let p = Ink2VGemmParams {
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
            blocks: in_dim.div_ceil(32) as u32,
            batch_m: batch_m as u32,
            x_tok_stride: x_tok_stride as u32,
            x_off: x_off as u32,
            out_tok_stride: out_tok_stride as u32,
            out_off: out_off as u32,
        };
        let tg = MtlSize {
            width: out_dim.div_ceil(4),
            height: 1,
            depth: 1,
        };
        let tptg = MtlSize {
            width: 32,
            height: 4,
            depth: 1,
        };
        let gemm_pso = if batch_m <= 4 {
            &self.v_psos.gemm_q8_0_m4
        } else {
            &self.v_psos.gemm_q8_0
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &**gemm_pso];
            let _: () = msg_send![encoder, setBuffer: &**x, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &**w, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &**out, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VGemmParams>(),
                atIndex: 3_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_v_gemm_f16(
        &self,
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
        let p = Ink2VGemmParams {
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
            blocks: 0,
            batch_m: batch_m as u32,
            x_tok_stride: x_tok_stride as u32,
            x_off: x_off as u32,
            out_tok_stride: out_tok_stride as u32,
            out_off: out_off as u32,
        };
        let tg = MtlSize {
            width: out_dim.div_ceil(4),
            height: 1,
            depth: 1,
        };
        let tptg = MtlSize {
            width: 32,
            height: 4,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.gemm_f16];
            let _: () = msg_send![encoder, setBuffer: &**x, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &**w_f16, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &**out, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VGemmParams>(),
                atIndex: 3_usize
            ];
            let _: () = msg_send![encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_v_loop_ctrl_batch(
        &self,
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
        let n_embd = self.cfg.n_embd;
        let rank = self.cfg.loop_gate_rank;
        let pair_p = Ink2VLoopPairParams {
            n_embd: n_embd as u32,
            n_branches: n_branches as u32,
            cur_tok_stride: cur_tok_stride as u32,
            cur_base: cur_base as u32,
            msg_tok_stride: (4 * n_embd) as u32,
            msg_base: msg_base as u32,
            batch_m: batch_m as u32,
            _pad0: 0,
        };
        let tg_pair = MtlSize {
            width: 2,
            height: n_branches * batch_m,
            depth: 1,
        };
        let tptg256 = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () =
                msg_send![encoder, setComputePipelineState: &*self.v_psos.rmsnorm_pair_batch];
            let _: () =
                msg_send![encoder, setBuffer: &**cur_buf, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.loop_msgs, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.ctrl_pair, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&pair_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VLoopPairParams>(),
                atIndex: 3_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_pair, threadsPerThreadgroup: tptg256];
        }
        memory_barrier(encoder);

        // Concurrent ctrl_down across branches; each GEMM reads W ONCE across all M tokens!
        let pair_tok_stride = n_branches * 2 * n_embd;
        let h_tok_stride = n_branches * rank;
        for b in 0..n_branches {
            self.encode_v_gemm_f16(
                encoder,
                &self.v_scratch.ctrl_pair,
                pair_tok_stride,
                b * 2 * n_embd,
                &ll.ctrl_down_f16[ctrl_start + b],
                &self.v_scratch.ctrl_h,
                h_tok_stride,
                b * rank,
                2 * n_embd,
                rank,
                batch_m,
            );
        }
        memory_barrier(encoder);

        let tg_app = MtlSize {
            width: n_embd.div_ceil(4),
            height: 1,
            depth: 1,
        };
        let tptg_app = MtlSize {
            width: 32,
            height: 4,
            depth: 1,
        };
        for b in 0..n_branches {
            let app_p = Ink2VLoopApplyParams {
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
                let _: () =
                    msg_send![encoder, setComputePipelineState: &*self.v_psos.loop_ctrl_apply_f16];
                let _: () =
                    msg_send![encoder, setBuffer: &**cur_buf, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.loop_msgs, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.ctrl_h, offset: h_byte_off, atIndex: 2_usize];
                let _: () = msg_send![encoder, setBuffer: &*ll.ctrl_gain_f16[ctrl_start + b], offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![encoder, setBuffer: &*ll.ctrl_forget_f16[ctrl_start + b], offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&app_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2VLoopApplyParams>(),
                    atIndex: 5_usize
                ];
                let _: () = msg_send![encoder, dispatchThreadgroups: tg_app, threadsPerThreadgroup: tptg_app];
            }
        }
        memory_barrier(encoder);
    }

    fn maybe_capture_tap(
        &self,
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
            self.encode_v_copy(
                encoder,
                src,
                n_embd,
                0,
                &self.v_scratch.taps_out,
                4 * n_embd,
                tap_idx * n_embd,
                n_embd,
                batch_m,
            );
        }
    }

    fn encode_verify_batch(
        &self,
        encoder: &AnyObject,
        batch_m: usize,
        start_pos: usize,
        compute_argmax: bool,
        capture_taps: bool,
    ) {
        let n_embd = self.cfg.n_embd;

        // 1. Batched Q8_0 token embedding + RMSNorm -> v_scratch.cur.
        let emb_p = Ink2VEmbdParams {
            n_embd: n_embd as u32,
            blocks: n_embd.div_ceil(32) as u32,
            batch_m: batch_m as u32,
            eps: self.cfg.rms_norm_eps,
        };
        let tg_m = MtlSize {
            width: batch_m,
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
            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.embd_q8_norm];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.token_ids, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*self.token_embd, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.token_embd_norm, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.cur, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&emb_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VEmbdParams>(),
                atIndex: 4_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_m, threadsPerThreadgroup: tptg256];
        }
        memory_barrier(encoder);
        self.encode_verify_batch_from_cur(
            encoder,
            batch_m,
            start_pos,
            compute_argmax,
            capture_taps,
        );
    }

    fn encode_verify_batch_from_cur(
        &self,
        encoder: &AnyObject,
        batch_m: usize,
        start_pos: usize,
        compute_argmax: bool,
        capture_taps: bool,
    ) {
        let n_embd = self.cfg.n_embd;
        let start = self.cfg.loop_start;
        let end = self.cfg.loop_end;
        let n_phys = self.cfg.block_count;
        let blocks_tok_stride = MAX_INK2_RES_BLOCKS * n_embd;
        let tg_m = MtlSize {
            width: batch_m,
            height: 1,
            depth: 1,
        };
        let tptg256 = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };

        let mut visit = 0_usize;
        let mut n_blocks = 0_usize;
        for ip in 0..start {
            self.maybe_capture_tap(encoder, visit, &self.v_scratch.cur, batch_m, capture_taps);
            visit += 1;
            self.encode_verify_layer(encoder, ip, ip, start_pos, batch_m, &mut n_blocks, None, 0);
        }

        // Save prelude state & blocks.
        let prelude_blocks_len = n_blocks;
        self.encode_v_copy(
            encoder,
            &self.v_scratch.cur,
            n_embd,
            0,
            &self.v_scratch.prelude,
            n_embd,
            0,
            n_embd,
            batch_m,
        );
        if prelude_blocks_len > 0 {
            self.encode_v_copy(
                encoder,
                &self.v_scratch.blocks_norm,
                blocks_tok_stride,
                0,
                &self.v_scratch.prelude_blocks,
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
                self.encode_v_copy(
                    encoder,
                    &self.v_scratch.cur,
                    n_embd,
                    0,
                    &self.v_scratch.bank_out,
                    n_embd,
                    0,
                    n_embd,
                    batch_m,
                );
                if n_bank > 0 {
                    self.encode_v_copy(
                        encoder,
                        &self.v_scratch.blocks_norm,
                        blocks_tok_stride,
                        split_at * n_embd,
                        &self.v_scratch.bank_norm,
                        blocks_tok_stride,
                        0,
                        n_bank * n_embd,
                        batch_m,
                    );
                }
                memory_barrier(encoder);
                self.encode_v_copy(
                    encoder,
                    &self.v_scratch.prelude,
                    n_embd,
                    0,
                    &self.v_scratch.cur,
                    n_embd,
                    0,
                    n_embd,
                    batch_m,
                );
                if prelude_blocks_len > 0 {
                    self.encode_v_copy(
                        encoder,
                        &self.v_scratch.prelude_blocks,
                        blocks_tok_stride,
                        0,
                        &self.v_scratch.blocks_norm,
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
                self.maybe_capture_tap(encoder, visit, &self.v_scratch.cur, batch_m, capture_taps);
                visit += 1;
                self.encode_verify_layer(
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
            self.maybe_capture_tap(encoder, visit, &self.v_scratch.cur, batch_m, capture_taps);
            visit += 1;
            self.encode_verify_layer(encoder, ip, ip, start_pos, batch_m, &mut n_blocks, None, 0);
        }

        if !compute_argmax && !capture_taps {
            return;
        }

        // Final output_res_query depth mix + output_norm -> v_scratch.ffn_normed.
        self.encode_v_mix_depth_rmsnorm(
            encoder,
            &self.v_scratch.blocks_norm,
            n_blocks,
            &self.v_scratch.cur,
            &self.output_res_query,
            &self.output_norm,
            1,
            0,
            &self.v_scratch.ffn_normed,
            n_embd,
            batch_m,
        );
        memory_barrier(encoder);

        // Tap 3 (`visit == 48`): final `result_norm`!
        self.maybe_capture_tap(
            encoder,
            visit,
            &self.v_scratch.ffn_normed,
            batch_m,
            capture_taps,
        );
        if !compute_argmax {
            return;
        }

        // Batched Q8_0 LM head (reads output.weight ONCE across all M tokens!) + Stage-2 Argmax.
        let lm_p = Ink2VLmHeadParams {
            in_dim: n_embd as u32,
            vocab_size: self.cfg.vocab_size_unpadded as u32,
            blocks: n_embd.div_ceil(32) as u32,
            batch_m: batch_m as u32,
            n_groups: self.v_scratch.lm_v_groups as u32,
            softcap: self.cfg.final_logit_softcapping,
            _pad0: 0,
            _pad1: 0,
        };
        let tg_lm = MtlSize {
            width: self.v_scratch.lm_v_groups,
            height: 1,
            depth: 1,
        };
        let tptg32x4 = MtlSize {
            width: 32,
            height: 4,
            depth: 1,
        };
        let lm_pso = if batch_m <= 4 {
            &self.v_psos.lmhead_q8_argmax1_m4
        } else {
            &self.v_psos.lmhead_q8_argmax1
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &**lm_pso];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.ffn_normed, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.output_weight, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.partial_vals, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.partial_idx, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&lm_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VLmHeadParams>(),
                atIndex: 4_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_lm, threadsPerThreadgroup: tptg32x4];
        }
        memory_barrier(encoder);

        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.argmax_stage2];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.partial_vals, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.partial_idx, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.out_tokens, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&lm_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VLmHeadParams>(),
                atIndex: 3_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_m, threadsPerThreadgroup: tptg256];
        }
    }
}

#[path = "metal_inkling2_verify_layer.rs"]
mod verify_layer;

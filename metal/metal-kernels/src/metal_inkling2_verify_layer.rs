//! Per-layer batched Metal verification encoding for `MetalResidentInkling2Session`.

use core::ffi::c_void;
use objc2::msg_send;
use objc2::runtime::AnyObject;
use crate::metal_gpu_exec::imp::MtlSize;
use crate::metal_inkling2_resident_types::{Ink2MoeQuantKind, MAX_INK2_RES_BLOCKS};
use crate::metal_inkling2_verify_msl::MAX_INK2_VERIFY_BATCH;
use super::super::imp::{GpuInk2LoopLayer, MetalResidentInkling2Session, memory_barrier};
use super::verify_types::*;

impl MetalResidentInkling2Session {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_verify_layer(
        &self,
        encoder: &AnyObject,
        slot_idx: usize,
        ip: usize,
        start_pos: usize,
        batch_m: usize,
        n_blocks: &mut usize,
        loop_layer: Option<&GpuInk2LoopLayer>,
        n_bank: usize,
    ) {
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

        // Save inp_sa = cur concurrently with attention input mix/norm (and loop_msgs in pass > 0).
        self.encode_v_copy(
            encoder,
            &self.v_scratch.cur,
            n_embd,
            0,
            &self.v_scratch.inp_sa,
            n_embd,
            0,
            n_embd,
            batch_m,
        );
        let (k_in_off, v_in_off) = if let Some(ll) = loop_layer {
            self.encode_v_mix_depth(
                encoder,
                &self.v_scratch.bank_norm,
                n_bank,
                &self.v_scratch.bank_out,
                &ll.msg_query,
                4,
                &self.v_scratch.loop_msgs,
                4 * n_embd,
                batch_m,
            );
            if let Some(ref rq) = layer.attn_res_query {
                let nq = if layer.is_swa { 1 } else { 3 };
                self.encode_v_mix_depth(
                    encoder,
                    &self.v_scratch.blocks_norm,
                    *n_blocks,
                    &self.v_scratch.cur,
                    rq,
                    nq,
                    &self.v_scratch.attn_in,
                    3 * n_embd,
                    batch_m,
                );
            } else {
                self.encode_v_copy(
                    encoder,
                    &self.v_scratch.cur,
                    n_embd,
                    0,
                    &self.v_scratch.attn_in,
                    3 * n_embd,
                    0,
                    n_embd,
                    batch_m,
                );
            }
            memory_barrier(encoder);

            if layer.is_swa {
                self.encode_v_copy(
                    encoder,
                    &self.v_scratch.attn_in,
                    3 * n_embd,
                    0,
                    &self.v_scratch.attn_in,
                    3 * n_embd,
                    n_embd,
                    n_embd,
                    batch_m,
                );
                self.encode_v_copy(
                    encoder,
                    &self.v_scratch.attn_in,
                    3 * n_embd,
                    0,
                    &self.v_scratch.attn_in,
                    3 * n_embd,
                    2 * n_embd,
                    n_embd,
                    batch_m,
                );
                memory_barrier(encoder);
            }

            self.encode_v_loop_ctrl_batch(
                encoder,
                &self.v_scratch.attn_in,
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
                    self.encode_v_rmsnorm(
                        encoder,
                        &self.v_scratch.attn_in,
                        3 * n_embd,
                        j * n_embd,
                        g,
                        &self.v_scratch.attn_normed,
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
                    self.encode_v_rmsnorm(
                        encoder,
                        &self.v_scratch.attn_in,
                        3 * n_embd,
                        j * n_embd,
                        g,
                        &self.v_scratch.attn_normed,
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
                    self.encode_v_mix_depth_rmsnorm(
                        encoder,
                        &self.v_scratch.blocks_norm,
                        *n_blocks,
                        &self.v_scratch.cur,
                        rq,
                        g,
                        1,
                        0,
                        &self.v_scratch.attn_normed,
                        3 * n_embd,
                        batch_m,
                    );
                } else {
                    self.encode_v_mix_depth(
                        encoder,
                        &self.v_scratch.blocks_norm,
                        *n_blocks,
                        &self.v_scratch.cur,
                        rq,
                        1,
                        &self.v_scratch.attn_in,
                        3 * n_embd,
                        batch_m,
                    );
                    memory_barrier(encoder);
                    self.encode_v_rmsnorm(
                        encoder,
                        &self.v_scratch.attn_in,
                        3 * n_embd,
                        0,
                        None,
                        &self.v_scratch.attn_normed,
                        3 * n_embd,
                        0,
                        batch_m,
                        eps,
                    );
                }
                memory_barrier(encoder);
                (0, 0)
            } else if let Some(ref g_cat) = layer.attn_qkv_inp_norm {
                self.encode_v_mix_depth_rmsnorm(
                    encoder,
                    &self.v_scratch.blocks_norm,
                    *n_blocks,
                    &self.v_scratch.cur,
                    rq,
                    g_cat,
                    3,
                    n_embd,
                    &self.v_scratch.attn_normed,
                    3 * n_embd,
                    batch_m,
                );
                memory_barrier(encoder);
                (n_embd, 2 * n_embd)
            } else {
                self.encode_v_mix_depth(
                    encoder,
                    &self.v_scratch.blocks_norm,
                    *n_blocks,
                    &self.v_scratch.cur,
                    rq,
                    3,
                    &self.v_scratch.attn_in,
                    3 * n_embd,
                    batch_m,
                );
                memory_barrier(encoder);
                for j in 0..3 {
                    self.encode_v_rmsnorm(
                        encoder,
                        &self.v_scratch.attn_in,
                        3 * n_embd,
                        j * n_embd,
                        None,
                        &self.v_scratch.attn_normed,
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
            self.encode_v_rmsnorm(
                encoder,
                &self.v_scratch.cur,
                n_embd,
                0,
                g,
                &self.v_scratch.attn_normed,
                3 * n_embd,
                0,
                batch_m,
                eps,
            );
            memory_barrier(encoder);
            (0, 0)
        };

        // Concurrent Q, K, V, R, Gate, Sink (+ K/V dynamic conv proj on global layers).
        // Each GEMM reads weights ONCE for all M tokens!
        self.encode_v_gemm_q8(
            encoder,
            &self.v_scratch.attn_normed,
            3 * n_embd,
            0,
            &layer.wq,
            &self.v_scratch.q_buf,
            q_dim,
            0,
            n_embd,
            q_dim,
            batch_m,
        );
        self.encode_v_gemm_q8(
            encoder,
            &self.v_scratch.attn_normed,
            3 * n_embd,
            k_in_off,
            &layer.wk,
            &self.v_scratch.k_raw,
            kv_dim,
            0,
            n_embd,
            kv_dim,
            batch_m,
        );
        self.encode_v_gemm_q8(
            encoder,
            &self.v_scratch.attn_normed,
            3 * n_embd,
            v_in_off,
            &layer.wv,
            &self.v_scratch.v_raw,
            kv_dim,
            0,
            n_embd,
            kv_dim,
            batch_m,
        );
        let r_dim = self.cfg.n_head * self.cfg.d_rel;
        self.encode_v_gemm_q8(
            encoder,
            &self.v_scratch.attn_normed,
            3 * n_embd,
            0,
            &layer.attn_rel,
            &self.v_scratch.r_buf,
            r_dim,
            0,
            n_embd,
            r_dim,
            batch_m,
        );
        self.encode_v_gemm_q8(
            encoder,
            &self.v_scratch.attn_normed,
            3 * n_embd,
            0,
            &layer.wqkv_gate,
            &self.v_scratch.gate_logits,
            q_dim,
            0,
            n_embd,
            q_dim,
            batch_m,
        );
        self.encode_v_gemm_f16(
            encoder,
            &self.v_scratch.attn_normed,
            3 * n_embd,
            0,
            &layer.attn_sink_proj_f16,
            &self.v_scratch.sinks,
            self.cfg.n_head,
            0,
            n_embd,
            self.cfg.n_head,
            batch_m,
        );
        let dyn_dim = self.cfg.shortconv_l_cache * self.cfg.n_head_kv;
        if let Some(ref kp) = layer.attn_k_conv_proj_f16 {
            self.encode_v_gemm_f16(
                encoder,
                &self.v_scratch.attn_normed,
                3 * n_embd,
                k_in_off,
                kp,
                &self.v_scratch.k_dyn,
                dyn_dim,
                0,
                n_embd,
                dyn_dim,
                batch_m,
            );
        }
        if let Some(ref vp) = layer.attn_v_conv_proj_f16 {
            self.encode_v_gemm_f16(
                encoder,
                &self.v_scratch.attn_normed,
                3 * n_embd,
                v_in_off,
                vp,
                &self.v_scratch.v_dyn,
                dyn_dim,
                0,
                n_embd,
                dyn_dim,
                batch_m,
            );
        }
        memory_barrier(encoder);

        // Concurrent: causal K shortconv+clip+store, V shortconv+norm+store, batched Q/R clip+tau.
        let has_dyn = u32::from(!layer.is_swa);
        let sc_k_p = Ink2VShortConvKParams {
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
        let sc_v_p = Ink2VShortConvVParams {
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
        let qr_p = Ink2VQRClipParams {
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
            height: 1,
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
            let _: () =
                msg_send![encoder, setComputePipelineState: &*self.v_psos.shortconv_k_clip_store];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.k_raw, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_k_conv, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.k_dyn, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*slot.k_conv_hist, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.k_cache, offset: 0_usize, atIndex: 4_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.pos_cache, offset: 0_usize, atIndex: 5_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&sc_k_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VShortConvKParams>(),
                atIndex: 6_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_kv, threadsPerThreadgroup: tptg128];

            let _: () =
                msg_send![encoder, setComputePipelineState: &*self.v_psos.shortconv_v_norm_store];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.v_raw, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_v_conv, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.v_dyn, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*slot.v_conv_hist, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.v_cache, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&sc_v_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VShortConvVParams>(),
                atIndex: 5_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_kv, threadsPerThreadgroup: tptg128];

            let _: () = msg_send![encoder, setComputePipelineState: &*self.v_psos.q_r_clip_tau];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.q_buf, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_q_clip, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.r_buf, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_rel_clip, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&qr_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VQRClipParams>(),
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
        if self.should_use_splitkv(layer, cache_len) {
            self.encode_gqa_splitkv(
                encoder,
                layer,
                slot,
                &self.v_scratch.q_buf,
                &self.v_scratch.r_buf,
                &self.v_scratch.sinks,
                &self.v_scratch.gate_logits,
                &self.v_scratch.attn_out,
                cache_len,
                start_pos,
                window_limit,
                batch_m,
            );
        } else {
            let attn_p = Ink2VAttnParams {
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
            // SAFETY: active encoder; buffers remain alive past completion.
            unsafe {
                let _: () =
                    msg_send![encoder, setComputePipelineState: &*self.v_psos.gqa_rel_sink_gate];
                let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.q_buf, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.r_buf, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.sinks, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![encoder, setBuffer: &*layer.attn_rel_bias, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![encoder, setBuffer: &*slot.k_cache, offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![encoder, setBuffer: &*slot.v_cache, offset: 0_usize, atIndex: 5_usize];
                let _: () = msg_send![encoder, setBuffer: &*slot.pos_cache, offset: 0_usize, atIndex: 6_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.gate_logits, offset: 0_usize, atIndex: 7_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.attn_out, offset: 0_usize, atIndex: 8_usize];
                let _: () = msg_send![encoder, setBytes: core::ptr::from_ref(&attn_p).cast::<c_void>(), length: core::mem::size_of::<Ink2VAttnParams>(), atIndex: 9_usize];
                let _: () =
                    msg_send![encoder, dispatchThreadgroups: tg_qm, threadsPerThreadgroup: tptg256];
            }
        }
        memory_barrier(encoder);

        // Fused W_o Q8_0 GEMM + causal post-attn short-conv + conditional inp_sa residual (concurrent with block_norm!).
        let is_block_start = ip % self.cfg.attn_res_block_size == 0;
        if is_block_start {
            self.encode_v_rmsnorm(
                encoder,
                &self.v_scratch.inp_sa,
                n_embd,
                0,
                None,
                &self.v_scratch.blocks_norm,
                blocks_tok_stride,
                *n_blocks * n_embd,
                batch_m,
                1e-6_f32,
            );
            *n_blocks += 1;
        }
        let wo_p = Ink2VWoPostParams {
            in_dim: q_dim as u32,
            out_dim: n_embd as u32,
            blocks: q_dim.div_ceil(32) as u32,
            batch_m: batch_m as u32,
            n_conv: self.cfg.shortconv_l_cache as u32,
            hist_stride: hist_stride as u32,
            add_res: u32::from(!is_block_start),
            _pad0: 0,
        };
        let tg_wo = MtlSize {
            width: n_embd.div_ceil(4),
            height: 1,
            depth: 1,
        };
        let tptg32x4 = MtlSize {
            width: 32,
            height: 4,
            depth: 1,
        };
        let wo_pso = if batch_m <= 4 {
            &self.v_psos.wo_q8_postconv_res_m4
        } else {
            &self.v_psos.wo_q8_postconv_res
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &**wo_pso];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.attn_out, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*layer.wo, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_post_conv, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*slot.attn_post_hist, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.inp_sa, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.ffn_inp, offset: 0_usize, atIndex: 5_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&wo_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VWoPostParams>(),
                atIndex: 6_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_wo, threadsPerThreadgroup: tptg32x4];
        }
        memory_barrier(encoder);

        // MoE FFN depth mix (+ optional loop ctrl[3]) + ffn_norm.
        if let Some(ll) = loop_layer {
            self.encode_v_mix_depth(
                encoder,
                &self.v_scratch.blocks_norm,
                *n_blocks,
                &self.v_scratch.ffn_inp,
                &layer.ffn_res_query,
                1,
                &self.v_scratch.ffn_in,
                n_embd,
                batch_m,
            );
            memory_barrier(encoder);
            self.encode_v_loop_ctrl_batch(
                encoder,
                &self.v_scratch.ffn_in,
                n_embd,
                0,
                3 * n_embd,
                ll,
                3,
                1,
                batch_m,
            );
            self.encode_v_rmsnorm(
                encoder,
                &self.v_scratch.ffn_in,
                n_embd,
                0,
                Some((&layer.ffn_norm, 0)),
                &self.v_scratch.ffn_normed,
                n_embd,
                0,
                batch_m,
                eps,
            );
        } else {
            self.encode_v_mix_depth_rmsnorm(
                encoder,
                &self.v_scratch.blocks_norm,
                *n_blocks,
                &self.v_scratch.ffn_inp,
                &layer.ffn_res_query,
                &layer.ffn_norm,
                1,
                0,
                &self.v_scratch.ffn_normed,
                n_embd,
                batch_m,
            );
        }
        memory_barrier(encoder);

        // Batched FP16 Router GEMM -> Top-K selection -> GPU Expert Deduplication Planner.
        self.encode_v_gemm_f16(
            encoder,
            &self.v_scratch.ffn_normed,
            n_embd,
            0,
            &layer.ffn_gate_inp_f16,
            &self.v_scratch.router_logits,
            self.cfg.n_expert,
            0,
            n_embd,
            self.cfg.n_expert,
            batch_m,
        );
        memory_barrier(encoder);

        let rt_p = Ink2VRouterSelectParams {
            n_expert: self.cfg.n_expert as u32,
            top_k: self.cfg.n_expert_used as u32,
            has_bias: u32::from(layer.exp_probs_b.is_some()),
            batch_m: batch_m as u32,
            weight_scale: self.cfg.expert_weights_scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let bias_buf = layer
            .exp_probs_b
            .as_ref()
            .unwrap_or(&self.scratch.dummy_f32);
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
        // Fused Router Top-K + GPU Expert Deduplication Planner (eliminates 48 barriers!).
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () =
                msg_send![encoder, setComputePipelineState: &*self.v_psos.router_topk_dedup_plan];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.router_logits, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &**bias_buf, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_count, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_exp_id, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_mask, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_slot, offset: 0_usize, atIndex: 5_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_weight, offset: 0_usize, atIndex: 6_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&rt_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VRouterSelectParams>(),
                atIndex: 7_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg1, threadsPerThreadgroup: tptg32x8];
        }
        memory_barrier(encoder);

        // Expert-deduplicated Gate+Up + SITU (reads each unique expert slab ONCE!).
        let (gu_pso, gu_blocks) = match layer.ffn_gate_up_kind {
            Ink2MoeQuantKind::Nvfp4 | Ink2MoeQuantKind::Q80 => (
                if batch_m <= 4 {
                    &self.v_psos.moe_gate_up_dedup_nvfp4_m4
                } else {
                    &self.v_psos.moe_gate_up_dedup_nvfp4
                },
                n_embd.div_ceil(64),
            ),
            Ink2MoeQuantKind::Q5K => (&self.v_psos.moe_gate_up_dedup_q5_k, n_embd.div_ceil(256)),
        };
        let gu_p = Ink2VMoeGateUpParams {
            in_dim: n_embd as u32,
            n_ff: self.cfg.n_ff_exp as u32,
            blocks: gu_blocks as u32,
            top_k: self.cfg.n_expert_used as u32,
            batch_m: batch_m as u32,
            situ_beta: self.cfg.situ_beta,
            situ_linear_beta: self.cfg.situ_linear_beta,
            _pad0: 0,
        };
        let max_unique = (batch_m * self.cfg.n_expert_used).min(self.cfg.n_expert);
        let tg_gu = MtlSize {
            width: self.cfg.n_ff_exp.div_ceil(4),
            height: max_unique,
            depth: 1,
        };
        let tptg32x4_moe = MtlSize {
            width: 32,
            height: 4,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &**gu_pso];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.ffn_normed, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.ffn_gate_up, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.ffn_gate_up_scales, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_count, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_exp_id, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_mask, offset: 0_usize, atIndex: 5_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_slot, offset: 0_usize, atIndex: 6_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.moe_hidden, offset: 0_usize, atIndex: 7_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&gu_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VMoeGateUpParams>(),
                atIndex: 8_usize
            ];
            let _: () = msg_send![
                encoder,
                dispatchThreadgroups: tg_gu,
                threadsPerThreadgroup: tptg32x4_moe
            ];
        }
        memory_barrier(encoder);

        // 2-Stage Parallel Expert-deduplicated MoE Down + causal post-FFN short-conv + residual add -> v_scratch.cur.
        let (dn_pso, dn_blocks, dn_rows_per_tg) = match layer.ffn_down_kind {
            Ink2MoeQuantKind::Nvfp4 | Ink2MoeQuantKind::Q5K => (
                if batch_m <= 4 {
                    &self.v_psos.moe_down_stage1_nvfp4_m4
                } else {
                    &self.v_psos.moe_down_stage1_nvfp4
                },
                self.cfg.n_ff_exp.div_ceil(64),
                8_usize,
            ),
            Ink2MoeQuantKind::Q80 => (
                &self.v_psos.moe_down_stage1_q8_0,
                self.cfg.n_ff_exp.div_ceil(32),
                4_usize,
            ),
        };
        let dn_p = Ink2VMoeDownParams {
            in_dim: self.cfg.n_ff_exp as u32,
            out_dim: n_embd as u32,
            blocks: dn_blocks as u32,
            top_k: self.cfg.n_expert_used as u32,
            batch_m: batch_m as u32,
            n_conv: self.cfg.shortconv_l_cache as u32,
            hist_stride: hist_stride as u32,
            _pad0: 0,
        };
        let tg_dn1 = MtlSize {
            width: n_embd.div_ceil(dn_rows_per_tg),
            height: max_unique,
            depth: 1,
        };
        let tg_dn2 = MtlSize {
            width: n_embd.div_ceil(64),
            height: 1,
            depth: 1,
        };
        let tptg64 = MtlSize {
            width: 64,
            height: 1,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &**dn_pso];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.moe_hidden, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*layer.ffn_down, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.ffn_down_scales, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_count, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_exp_id, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_mask, offset: 0_usize, atIndex: 5_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_slot, offset: 0_usize, atIndex: 6_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.unique_weight, offset: 0_usize, atIndex: 7_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.moe_down_parts, offset: 0_usize, atIndex: 8_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&dn_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VMoeDownParams>(),
                atIndex: 9_usize
            ];
            let _: () = msg_send![
                encoder,
                dispatchThreadgroups: tg_dn1,
                threadsPerThreadgroup: tptg32x4_moe
            ];
        }
        memory_barrier(encoder);
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![
                encoder,
                setComputePipelineState: &*self.v_psos.moe_down_reduce_postconv_res
            ];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.moe_down_parts, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.ffn_post_conv, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*slot.ffn_post_hist, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.ffn_inp, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.v_scratch.cur, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&dn_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2VMoeDownParams>(),
                atIndex: 5_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_dn2, threadsPerThreadgroup: tptg64];
        }
        memory_barrier(encoder);
    }
}

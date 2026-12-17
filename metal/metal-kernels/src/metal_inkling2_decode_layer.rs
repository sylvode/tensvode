//! Per-layer single-token Metal decode encoding for `MetalResidentInkling2Session`.

use super::imp::{GpuInk2LoopLayer, MetalResidentInkling2Session, memory_barrier};
use crate::metal_gpu_exec::imp::MtlSize;
use crate::metal_inkling2_resident_types::{
    Ink2AttnParams, Ink2MoeDownPostParams, Ink2MoeGateUpParams, Ink2MoeQuantKind, Ink2QRClipParams,
    Ink2RouterSelectParams, Ink2ShortConvKParams, Ink2ShortConvVParams, Ink2WoPostConvParams,
};
use core::ffi::c_void;
use objc2::msg_send;
use objc2::runtime::AnyObject;

impl MetalResidentInkling2Session {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_layer(
        &self,
        encoder: &AnyObject,
        slot_idx: usize,
        ip: usize,
        pos: usize,
        tau: f32,
        n_blocks: &mut usize,
        loop_layer: Option<&GpuInk2LoopLayer>,
        n_bank: usize,
        record_router_trace: bool,
    ) {
        let layer = &self.layers[ip];
        let slot = &self.slots[slot_idx];
        let n_embd = self.cfg.n_embd;
        let n_embd_bytes = n_embd * core::mem::size_of::<f32>();
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;

        // Save inp_sa = cur concurrently with attention input mix/norm (and loop_msgs in pass > 0).
        self.encode_copy(
            encoder,
            &self.scratch.cur,
            0,
            &self.scratch.inp_sa,
            0,
            n_embd,
        );
        let (k_in_off, v_in_off) = if let Some(ll) = loop_layer {
            // Run loop_msgs depth mix concurrently with attn_res_query mix!
            self.encode_mix_depth(
                encoder,
                &self.scratch.bank_norm,
                n_bank,
                &self.scratch.bank_out,
                &ll.msg_query,
                4,
                &self.scratch.loop_msgs,
            );
            if let Some(ref rq) = layer.attn_res_query {
                let nq = if layer.is_swa { 1 } else { 3 };
                self.encode_mix_depth(
                    encoder,
                    &self.scratch.blocks_norm,
                    *n_blocks,
                    &self.scratch.cur,
                    rq,
                    nq,
                    &self.scratch.attn_in,
                );
            } else {
                self.encode_copy(
                    encoder,
                    &self.scratch.cur,
                    0,
                    &self.scratch.attn_in,
                    0,
                    n_embd,
                );
            }
            memory_barrier(encoder);

            if layer.is_swa {
                self.encode_copy(
                    encoder,
                    &self.scratch.attn_in,
                    0,
                    &self.scratch.attn_in,
                    n_embd,
                    n_embd,
                );
                self.encode_copy(
                    encoder,
                    &self.scratch.attn_in,
                    0,
                    &self.scratch.attn_in,
                    2 * n_embd,
                    n_embd,
                );
                memory_barrier(encoder);
            }

            // Concurrent 3-branch FP16 loop control (Q, K, V).
            self.encode_loop_control_batch(encoder, &self.scratch.attn_in, 0, 0, ll, 0, 3);

            // Concurrent Q/K/V RMSNorms.
            if layer.is_swa {
                let g = layer.attn_norm_swa.as_ref().map(|b| (b, 0));
                for j in 0..3 {
                    self.encode_rmsnorm(
                        encoder,
                        &self.scratch.attn_in,
                        j * n_embd_bytes,
                        g,
                        &self.scratch.attn_normed,
                        j * n_embd,
                        eps,
                    );
                }
            } else {
                for j in 0..3 {
                    let g = layer
                        .attn_qkv_inp_norm
                        .as_ref()
                        .map(|b| (b, j * n_embd_bytes));
                    self.encode_rmsnorm(
                        encoder,
                        &self.scratch.attn_in,
                        j * n_embd_bytes,
                        g,
                        &self.scratch.attn_normed,
                        j * n_embd,
                        eps,
                    );
                }
            }
            memory_barrier(encoder);
            (n_embd_bytes, 2 * n_embd_bytes)
        } else {
            // Non-loop visit: fuse attn_res_query mix_depth + rmsnorm directly into attn_normed!
            if let Some(ref rq) = layer.attn_res_query {
                if layer.is_swa {
                    if let Some(ref g) = layer.attn_norm_swa {
                        self.encode_mix_depth_rmsnorm(
                            encoder,
                            &self.scratch.blocks_norm,
                            *n_blocks,
                            &self.scratch.cur,
                            rq,
                            g,
                            1,
                            0,
                            eps,
                            &self.scratch.attn_normed,
                        );
                    } else {
                        self.encode_mix_depth(
                            encoder,
                            &self.scratch.blocks_norm,
                            *n_blocks,
                            &self.scratch.cur,
                            rq,
                            1,
                            &self.scratch.attn_in,
                        );
                        memory_barrier(encoder);
                        self.encode_rmsnorm(
                            encoder,
                            &self.scratch.attn_in,
                            0,
                            None,
                            &self.scratch.attn_normed,
                            0,
                            eps,
                        );
                    }
                    memory_barrier(encoder);
                    (0, 0)
                } else if let Some(ref g_cat) = layer.attn_qkv_inp_norm {
                    self.encode_mix_depth_rmsnorm(
                        encoder,
                        &self.scratch.blocks_norm,
                        *n_blocks,
                        &self.scratch.cur,
                        rq,
                        g_cat,
                        3,
                        n_embd,
                        eps,
                        &self.scratch.attn_normed,
                    );
                    memory_barrier(encoder);
                    (n_embd_bytes, 2 * n_embd_bytes)
                } else {
                    self.encode_mix_depth(
                        encoder,
                        &self.scratch.blocks_norm,
                        *n_blocks,
                        &self.scratch.cur,
                        rq,
                        3,
                        &self.scratch.attn_in,
                    );
                    memory_barrier(encoder);
                    for j in 0..3 {
                        self.encode_rmsnorm(
                            encoder,
                            &self.scratch.attn_in,
                            j * n_embd_bytes,
                            None,
                            &self.scratch.attn_normed,
                            j * n_embd,
                            eps,
                        );
                    }
                    memory_barrier(encoder);
                    (n_embd_bytes, 2 * n_embd_bytes)
                }
            } else {
                // blk.0: no attn_res_query, normalize cur directly into attn_normed!
                let g = layer.attn_norm_swa.as_ref().map(|b| (b, 0));
                self.encode_rmsnorm(
                    encoder,
                    &self.scratch.cur,
                    0,
                    g,
                    &self.scratch.attn_normed,
                    0,
                    eps,
                );
                memory_barrier(encoder);
                (0, 0)
            }
        };

        // Concurrent Q, K, V, R, Gate, Sink (+ K/V dynamic conv proj on global layers).
        self.encode_gemv_q8(
            encoder,
            &self.scratch.attn_normed,
            0,
            &layer.wq,
            &self.scratch.q_buf,
            n_embd,
            q_dim,
        );
        self.encode_gemv_q8(
            encoder,
            &self.scratch.attn_normed,
            k_in_off,
            &layer.wk,
            &self.scratch.k_raw,
            n_embd,
            kv_dim,
        );
        self.encode_gemv_q8(
            encoder,
            &self.scratch.attn_normed,
            v_in_off,
            &layer.wv,
            &self.scratch.v_raw,
            n_embd,
            kv_dim,
        );
        self.encode_gemv_q8(
            encoder,
            &self.scratch.attn_normed,
            0,
            &layer.attn_rel,
            &self.scratch.r_buf,
            n_embd,
            self.cfg.n_head * self.cfg.d_rel,
        );
        self.encode_gemv_q8(
            encoder,
            &self.scratch.attn_normed,
            0,
            &layer.wqkv_gate,
            &self.scratch.gate_logits,
            n_embd,
            q_dim,
        );
        self.encode_gemv_f16(
            encoder,
            &self.scratch.attn_normed,
            0,
            &layer.attn_sink_proj_f16,
            &self.scratch.sinks,
            0,
            n_embd,
            self.cfg.n_head,
        );
        let dyn_dim = self.cfg.shortconv_l_cache * self.cfg.n_head_kv;
        if let Some(ref kp) = layer.attn_k_conv_proj_f16 {
            self.encode_gemv_f16(
                encoder,
                &self.scratch.attn_normed,
                k_in_off,
                kp,
                &self.scratch.k_dyn,
                0,
                n_embd,
                dyn_dim,
            );
        }
        if let Some(ref vp) = layer.attn_v_conv_proj_f16 {
            self.encode_gemv_f16(
                encoder,
                &self.scratch.attn_normed,
                v_in_off,
                vp,
                &self.scratch.v_dyn,
                0,
                n_embd,
                dyn_dim,
            );
        }
        memory_barrier(encoder);

        // Concurrent: K shortconv+clip+store, V shortconv+norm+store, Q/R clip+tau.
        let kv_slot = if slot.is_swa {
            pos % slot.capacity
        } else {
            pos
        };
        let cache_len = (pos + 1).min(slot.capacity);
        let has_dyn = u32::from(!layer.is_swa);
        let sc_k_p = Ink2ShortConvKParams {
            kv_dim: kv_dim as u32,
            head_dim: self.cfg.head_dim as u32,
            n_head_kv: self.cfg.n_head_kv as u32,
            n_conv: self.cfg.shortconv_l_cache as u32,
            has_dyn,
            kv_slot: kv_slot as u32,
            pos: pos as u32,
            qk_clip: self.cfg.qk_clip,
        };
        let sc_v_p = Ink2ShortConvVParams {
            kv_dim: kv_dim as u32,
            head_dim: self.cfg.head_dim as u32,
            n_head_kv: self.cfg.n_head_kv as u32,
            n_conv: self.cfg.shortconv_l_cache as u32,
            has_dyn,
            kv_slot: kv_slot as u32,
            eps,
            _pad0: 0,
        };
        let qr_p = Ink2QRClipParams {
            n_head: self.cfg.n_head as u32,
            head_dim: self.cfg.head_dim as u32,
            d_rel: self.cfg.d_rel as u32,
            qk_clip: self.cfg.qk_clip,
            rel_clip: self.cfg.rel_clip,
            tau: if layer.is_swa { 1.0_f32 } else { tau },
            _pad0: 0,
            _pad1: 0,
        };
        let tg_kv = MtlSize {
            width: self.cfg.n_head_kv,
            height: 1,
            depth: 1,
        };
        let tg_q = MtlSize {
            width: self.cfg.n_head,
            height: 1,
            depth: 1,
        };
        let tptg128 = MtlSize {
            width: 128,
            height: 1,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () =
                msg_send![encoder, setComputePipelineState: &*self.psos.shortconv_k_clip_store];
            let _: () = msg_send![encoder, setBuffer: &*self.scratch.k_raw, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_k_conv, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.scratch.k_dyn, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*slot.k_conv_hist, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.k_cache, offset: 0_usize, atIndex: 4_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.pos_cache, offset: 0_usize, atIndex: 5_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&sc_k_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2ShortConvKParams>(),
                atIndex: 6_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_kv, threadsPerThreadgroup: tptg128];

            let _: () =
                msg_send![encoder, setComputePipelineState: &*self.psos.shortconv_v_norm_store];
            let _: () = msg_send![encoder, setBuffer: &*self.scratch.v_raw, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_v_conv, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.scratch.v_dyn, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*slot.v_conv_hist, offset: 0_usize, atIndex: 3_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*slot.v_cache, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&sc_v_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2ShortConvVParams>(),
                atIndex: 5_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_kv, threadsPerThreadgroup: tptg128];

            let _: () = msg_send![encoder, setComputePipelineState: &*self.psos.q_r_clip_tau];
            let _: () = msg_send![encoder, setBuffer: &*self.scratch.q_buf, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_q_clip, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.scratch.r_buf, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_rel_clip, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&qr_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2QRClipParams>(),
                atIndex: 4_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_q, threadsPerThreadgroup: tptg128];
        }
        memory_barrier(encoder);

        // Fused GQA + relative bias + zero sink + sigmoid output gate.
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
                &self.scratch.q_buf,
                &self.scratch.r_buf,
                &self.scratch.sinks,
                &self.scratch.gate_logits,
                &self.scratch.attn_out,
                cache_len,
                pos,
                window_limit,
                1,
            );
        } else {
            let attn_p = Ink2AttnParams {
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
                pos: pos as u32,
                window_limit,
                qk_scale: 1.0_f32 / (self.cfg.head_dim as f32).sqrt(),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let tptg256 = MtlSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            // SAFETY: active encoder; buffers remain alive past completion.
            unsafe {
                let _: () =
                    msg_send![encoder, setComputePipelineState: &*self.psos.gqa_rel_sink_gate];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.q_buf, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.r_buf, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.sinks, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![encoder, setBuffer: &*layer.attn_rel_bias, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![encoder, setBuffer: &*slot.k_cache, offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![encoder, setBuffer: &*slot.v_cache, offset: 0_usize, atIndex: 5_usize];
                let _: () = msg_send![encoder, setBuffer: &*slot.pos_cache, offset: 0_usize, atIndex: 6_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.gate_logits, offset: 0_usize, atIndex: 7_usize];
                let _: () = msg_send![encoder, setBuffer: &*self.scratch.attn_out, offset: 0_usize, atIndex: 8_usize];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&attn_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2AttnParams>(),
                    atIndex: 9_usize
                ];
                let _: () =
                    msg_send![encoder, dispatchThreadgroups: tg_q, threadsPerThreadgroup: tptg256];
            }
        }
        memory_barrier(encoder);

        // Fused W_o + post-attention short-conv + conditional inp_sa residual (concurrent with block_norm!).
        let is_block_start = ip % self.cfg.attn_res_block_size == 0;
        if is_block_start {
            self.encode_rmsnorm(
                encoder,
                &self.scratch.inp_sa,
                0,
                None,
                &self.scratch.blocks_norm,
                *n_blocks * n_embd,
                1e-6_f32,
            );
            *n_blocks += 1;
        }
        let wo_p = Ink2WoPostConvParams {
            in_dim: q_dim as u32,
            out_dim: n_embd as u32,
            blocks: q_dim.div_ceil(32) as u32,
            n_conv: self.cfg.shortconv_l_cache as u32,
            add_res: u32::from(!is_block_start),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let tg_wo = MtlSize {
            width: n_embd.div_ceil(8),
            height: 1,
            depth: 1,
        };
        let tptg32x4 = MtlSize {
            width: 32,
            height: 4,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*self.psos.wo_q8_postconv_res];
            let _: () = msg_send![encoder, setBuffer: &*self.scratch.attn_out, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*layer.wo, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.attn_post_conv, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*slot.attn_post_hist, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.scratch.inp_sa, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.scratch.ffn_inp, offset: 0_usize, atIndex: 5_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&wo_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2WoPostConvParams>(),
                atIndex: 6_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_wo, threadsPerThreadgroup: tptg32x4];
        }
        memory_barrier(encoder);

        // MoE FFN depth mix (+ optional loop ctrl[3]) + ffn_norm.
        if let Some(ll) = loop_layer {
            self.encode_mix_depth(
                encoder,
                &self.scratch.blocks_norm,
                *n_blocks,
                &self.scratch.ffn_inp,
                &layer.ffn_res_query,
                1,
                &self.scratch.ffn_in,
            );
            memory_barrier(encoder);
            self.encode_loop_control_batch(encoder, &self.scratch.ffn_in, 0, 3 * n_embd, ll, 3, 1);
            self.encode_rmsnorm(
                encoder,
                &self.scratch.ffn_in,
                0,
                Some((&layer.ffn_norm, 0)),
                &self.scratch.ffn_normed,
                0,
                eps,
            );
        } else {
            self.encode_mix_depth_rmsnorm(
                encoder,
                &self.scratch.blocks_norm,
                *n_blocks,
                &self.scratch.ffn_inp,
                &layer.ffn_res_query,
                &layer.ffn_norm,
                1,
                0,
                eps,
                &self.scratch.ffn_normed,
            );
        }
        memory_barrier(encoder);

        // Multi-TG FP16 Router GEMV (32 TGs) -> fast 1-TG Top-K selection.
        self.encode_gemv_f16(
            encoder,
            &self.scratch.ffn_normed,
            0,
            &layer.ffn_gate_inp_f16,
            &self.scratch.router_logits,
            0,
            n_embd,
            self.cfg.n_expert,
        );
        memory_barrier(encoder);

        let rt_p = Ink2RouterSelectParams {
            n_expert: self.cfg.n_expert as u32,
            top_k: self.cfg.n_expert_used as u32,
            has_bias: u32::from(layer.exp_probs_b.is_some()),
            weight_scale: self.cfg.expert_weights_scale,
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
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &*self.psos.router_select_topk];
            let _: () = msg_send![encoder, setBuffer: &*self.scratch.router_logits, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &**bias_buf, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.scratch.exp_ids, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.scratch.exp_weights, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&rt_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2RouterSelectParams>(),
                atIndex: 4_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg1, threadsPerThreadgroup: tptg128];
        }
        memory_barrier(encoder);
        if record_router_trace {
            let trace_off = slot_idx * self.cfg.n_expert_used;
            self.encode_copy(
                encoder,
                &self.scratch.exp_ids,
                0,
                &self.scratch.router_trace_ids,
                trace_off,
                self.cfg.n_expert_used,
            );
            self.encode_copy(
                encoder,
                &self.scratch.exp_weights,
                0,
                &self.scratch.router_trace_weights,
                trace_off,
                self.cfg.n_expert_used,
            );
        }

        // Fused Gate+Up + SITU (2 rows/TG = 64 threads for high occupancy).
        let (gu_pso, gu_blocks) = match layer.ffn_gate_up_kind {
            Ink2MoeQuantKind::Nvfp4 => (&self.psos.moe_gate_up_nvfp4, n_embd.div_ceil(64)),
            Ink2MoeQuantKind::Q5K => (&self.psos.moe_gate_up_q5_k, n_embd.div_ceil(256)),
            Ink2MoeQuantKind::Q80 => (&self.psos.moe_gate_up_nvfp4, n_embd.div_ceil(64)),
        };
        let gu_p = Ink2MoeGateUpParams {
            in_dim: n_embd as u32,
            n_ff: self.cfg.n_ff_exp as u32,
            blocks: gu_blocks as u32,
            top_k: self.cfg.n_expert_used as u32,
            situ_beta: self.cfg.situ_beta,
            situ_linear_beta: self.cfg.situ_linear_beta,
            _pad0: 0,
            _pad1: 0,
        };
        let tg_gu = MtlSize {
            width: self.cfg.n_ff_exp.div_ceil(2),
            height: self.cfg.n_expert_used,
            depth: 1,
        };
        let tptg32x2 = MtlSize {
            width: 32,
            height: 2,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &**gu_pso];
            let _: () = msg_send![encoder, setBuffer: &*self.scratch.ffn_normed, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.ffn_gate_up, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.ffn_gate_up_scales, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.scratch.exp_ids, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.scratch.moe_hidden, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&gu_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2MoeGateUpParams>(),
                atIndex: 5_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_gu, threadsPerThreadgroup: tptg32x2];
        }
        memory_barrier(encoder);

        // Fused MoE Down weighted sum + post-FFN short-conv + ffn_inp residual -> scratch.cur.
        let (dn_pso, dn_blocks) = match layer.ffn_down_kind {
            Ink2MoeQuantKind::Nvfp4 => (
                &self.psos.moe_down_post_nvfp4,
                self.cfg.n_ff_exp.div_ceil(64),
            ),
            Ink2MoeQuantKind::Q80 => (
                &self.psos.moe_down_post_q8_0,
                self.cfg.n_ff_exp.div_ceil(32),
            ),
            Ink2MoeQuantKind::Q5K => (
                &self.psos.moe_down_post_nvfp4,
                self.cfg.n_ff_exp.div_ceil(64),
            ),
        };
        let dn_p = Ink2MoeDownPostParams {
            in_dim: self.cfg.n_ff_exp as u32,
            out_dim: n_embd as u32,
            blocks: dn_blocks as u32,
            top_k: self.cfg.n_expert_used as u32,
            n_conv: self.cfg.shortconv_l_cache as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let tg_dn = MtlSize {
            width: n_embd.div_ceil(2),
            height: 1,
            depth: 1,
        };
        // SAFETY: active encoder; buffers remain alive past completion.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: &**dn_pso];
            let _: () = msg_send![encoder, setBuffer: &*self.scratch.moe_hidden, offset: 0_usize, atIndex: 0_usize];
            let _: () =
                msg_send![encoder, setBuffer: &*layer.ffn_down, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.ffn_down_scales, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.scratch.exp_ids, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.scratch.exp_weights, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![encoder, setBuffer: &*layer.ffn_post_conv, offset: 0_usize, atIndex: 5_usize];
            let _: () = msg_send![encoder, setBuffer: &*slot.ffn_post_hist, offset: 0_usize, atIndex: 6_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.scratch.ffn_inp, offset: 0_usize, atIndex: 7_usize];
            let _: () = msg_send![encoder, setBuffer: &*self.scratch.cur, offset: 0_usize, atIndex: 8_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(&dn_p).cast::<c_void>(),
                length: core::mem::size_of::<Ink2MoeDownPostParams>(),
                atIndex: 9_usize
            ];
            let _: () =
                msg_send![encoder, dispatchThreadgroups: tg_dn, threadsPerThreadgroup: tptg32x2];
        }
        memory_barrier(encoder);
    }
}

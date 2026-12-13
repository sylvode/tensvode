//! Opt-in (`TV_INKLING2_STAGE_PROFILE=1`) cold-DRAM per-stage hardware GPU profiler
//! for `MetalResidentInkling2Session` batched verification.

use core::ffi::c_void;

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandQueue};

use crate::metal_gpu_exec::imp::MtlSize;
use crate::metal_inkling2_resident_types::Ink2MoeQuantKind;
use crate::metal_inkling2_verify_msl::MAX_INK2_VERIFY_BATCH;

use super::super::imp::{MetalResidentInkling2Session, memory_barrier};
use super::verify_types::{
    Ink2VLmHeadParams, Ink2VMoeDownParams, Ink2VMoeGateUpParams, Ink2VWoPostParams,
};

impl MetalResidentInkling2Session {
    pub(super) fn print_cold_stage_profile(&self, batch_m: usize) {
        let time_cb = |f: &dyn Fn(&AnyObject)| -> f64 {
            let Some(cb) = self.queue.commandBuffer() else {
                return 0.0;
            };
            // SAFETY: active command buffer; dispatch type 1 = concurrent.
            let enc: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cb, computeCommandEncoderWithDispatchType: 1_usize] };
            let Some(enc) = enc else {
                return 0.0;
            };
            f(&enc);
            // SAFETY: active encoder.
            unsafe {
                let _: () = msg_send![&*enc, endEncoding];
            }
            cb.commit();
            cb.waitUntilCompleted();
            // SAFETY: completed command buffer timestamps.
            let (gs, ge): (f64, f64) =
                unsafe { (msg_send![&*cb, GPUStartTime], msg_send![&*cb, GPUEndTime]) };
            (ge - gs) * 1000.0
        };
        let n_embd = self.cfg.n_embd;
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let n_layers = self.layers.len().max(1);
        let qkv_ms = time_cb(&|enc| {
            for layer in &self.layers {
                self.encode_v_gemm_q8(
                    enc,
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
                    enc,
                    &self.v_scratch.attn_normed,
                    3 * n_embd,
                    n_embd,
                    &layer.wk,
                    &self.v_scratch.k_raw,
                    kv_dim,
                    0,
                    n_embd,
                    kv_dim,
                    batch_m,
                );
                self.encode_v_gemm_q8(
                    enc,
                    &self.v_scratch.attn_normed,
                    3 * n_embd,
                    2 * n_embd,
                    &layer.wv,
                    &self.v_scratch.v_raw,
                    kv_dim,
                    0,
                    n_embd,
                    kv_dim,
                    batch_m,
                );
                self.encode_v_gemm_q8(
                    enc,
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
                memory_barrier(enc);
            }
        }) * (48.0 / n_layers as f64);

        let hlen = self.cfg.shortconv_l_cache.saturating_sub(1);
        let hs = hlen + MAX_INK2_VERIFY_BATCH;
        let tptg = MtlSize {
            width: 32,
            height: 4,
            depth: 1,
        };
        let wo_ms = time_cb(&|enc| {
            let p = Ink2VWoPostParams {
                in_dim: q_dim as u32,
                out_dim: n_embd as u32,
                blocks: q_dim.div_ceil(32) as u32,
                batch_m: batch_m as u32,
                n_conv: self.cfg.shortconv_l_cache as u32,
                hist_stride: hs as u32,
                add_res: 0,
                _pad0: 0,
            };
            let tg = MtlSize {
                width: n_embd.div_ceil(4),
                height: 1,
                depth: 1,
            };
            for (i, layer) in self.layers.iter().enumerate() {
                // SAFETY: active encoder; buffers remain live past completion.
                unsafe {
                    let wo_pso = if batch_m <= 4 {
                        &self.v_psos.wo_q8_postconv_res_m4
                    } else {
                        &self.v_psos.wo_q8_postconv_res
                    };
                    let _: () = msg_send![enc, setComputePipelineState: &**wo_pso];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.attn_out, offset: 0_usize, atIndex: 0_usize];
                    let _: () =
                        msg_send![enc, setBuffer: &*layer.wo, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBuffer: &*layer.attn_post_conv, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.slots[i].attn_post_hist, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.inp_sa, offset: 0_usize, atIndex: 4_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.cur, offset: 0_usize, atIndex: 5_usize];
                    let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&p).cast::<c_void>(), length: core::mem::size_of::<Ink2VWoPostParams>(), atIndex: 6_usize];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                }
                memory_barrier(enc);
            }
        }) * (48.0 / n_layers as f64);

        let fp4_n = self
            .layers
            .iter()
            .filter(|l| matches!(l.ffn_gate_up_kind, Ink2MoeQuantKind::Nvfp4))
            .count()
            .max(1);
        let max_u = (batch_m * self.cfg.n_expert_used).min(self.cfg.n_expert);
        let gu_fp4_ms = time_cb(&|enc| {
            let p = Ink2VMoeGateUpParams {
                in_dim: n_embd as u32,
                n_ff: self.cfg.n_ff_exp as u32,
                blocks: n_embd.div_ceil(64) as u32,
                top_k: self.cfg.n_expert_used as u32,
                batch_m: batch_m as u32,
                situ_beta: self.cfg.situ_beta,
                situ_linear_beta: self.cfg.situ_linear_beta,
                _pad0: 0,
            };
            let tg = MtlSize {
                width: self.cfg.n_ff_exp.div_ceil(4),
                height: max_u,
                depth: 1,
            };
            for layer in self
                .layers
                .iter()
                .filter(|l| matches!(l.ffn_gate_up_kind, Ink2MoeQuantKind::Nvfp4))
            {
                // SAFETY: active encoder; buffers remain live past completion.
                unsafe {
                    let gu_pso = if batch_m <= 4 {
                        &self.v_psos.moe_gate_up_dedup_nvfp4_m4
                    } else {
                        &self.v_psos.moe_gate_up_dedup_nvfp4
                    };
                    let _: () = msg_send![enc, setComputePipelineState: &**gu_pso];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.ffn_normed, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*layer.ffn_gate_up, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBuffer: &*layer.ffn_gate_up_scales, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.unique_count, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.unique_exp_id, offset: 0_usize, atIndex: 4_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.unique_mask, offset: 0_usize, atIndex: 5_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.unique_slot, offset: 0_usize, atIndex: 6_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.moe_hidden, offset: 0_usize, atIndex: 7_usize];
                    let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&p).cast::<c_void>(), length: core::mem::size_of::<Ink2VMoeGateUpParams>(), atIndex: 8_usize];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                }
                memory_barrier(enc);
            }
        }) * (44.0 / fp4_n as f64);

        let dn_fp4_ms = time_cb(&|enc| {
            let p = Ink2VMoeDownParams {
                in_dim: self.cfg.n_ff_exp as u32,
                out_dim: n_embd as u32,
                blocks: self.cfg.n_ff_exp.div_ceil(64) as u32,
                top_k: self.cfg.n_expert_used as u32,
                batch_m: batch_m as u32,
                n_conv: self.cfg.shortconv_l_cache as u32,
                hist_stride: hs as u32,
                _pad0: 0,
            };
            let tg = MtlSize {
                width: n_embd.div_ceil(8),
                height: max_u,
                depth: 1,
            };
            for layer in self
                .layers
                .iter()
                .filter(|l| matches!(l.ffn_down_kind, Ink2MoeQuantKind::Nvfp4))
            {
                // SAFETY: active encoder; buffers remain live past completion.
                unsafe {
                    let dn_pso = if batch_m <= 4 {
                        &self.v_psos.moe_down_stage1_nvfp4_m4
                    } else {
                        &self.v_psos.moe_down_stage1_nvfp4
                    };
                    let _: () = msg_send![enc, setComputePipelineState: &**dn_pso];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.moe_hidden, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*layer.ffn_down, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBuffer: &*layer.ffn_down_scales, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.unique_count, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.unique_exp_id, offset: 0_usize, atIndex: 4_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.unique_mask, offset: 0_usize, atIndex: 5_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.unique_slot, offset: 0_usize, atIndex: 6_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.unique_weight, offset: 0_usize, atIndex: 7_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.moe_down_parts, offset: 0_usize, atIndex: 8_usize];
                    let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&p).cast::<c_void>(), length: core::mem::size_of::<Ink2VMoeDownParams>(), atIndex: 9_usize];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                }
                memory_barrier(enc);
            }
        }) * (44.0 / fp4_n as f64);

        let q5q8_ms = time_cb(&|enc| {
            let p_gu = Ink2VMoeGateUpParams {
                in_dim: n_embd as u32,
                n_ff: self.cfg.n_ff_exp as u32,
                blocks: n_embd.div_ceil(256) as u32,
                top_k: self.cfg.n_expert_used as u32,
                batch_m: batch_m as u32,
                situ_beta: self.cfg.situ_beta,
                situ_linear_beta: self.cfg.situ_linear_beta,
                _pad0: 0,
            };
            let p_dn = Ink2VMoeDownParams {
                in_dim: self.cfg.n_ff_exp as u32,
                out_dim: n_embd as u32,
                blocks: self.cfg.n_ff_exp.div_ceil(32) as u32,
                top_k: self.cfg.n_expert_used as u32,
                batch_m: batch_m as u32,
                n_conv: self.cfg.shortconv_l_cache as u32,
                hist_stride: hs as u32,
                _pad0: 0,
            };
            let tg_gu = MtlSize {
                width: self.cfg.n_ff_exp.div_ceil(4),
                height: max_u,
                depth: 1,
            };
            let tg_dn = MtlSize {
                width: n_embd.div_ceil(4),
                height: max_u,
                depth: 1,
            };
            for layer in self
                .layers
                .iter()
                .filter(|l| matches!(l.ffn_gate_up_kind, Ink2MoeQuantKind::Q5K))
            {
                // SAFETY: active encoder; buffers remain live past completion.
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: &*self.v_psos.moe_gate_up_dedup_q5_k];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.ffn_normed, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*layer.ffn_gate_up, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBuffer: &*layer.ffn_gate_up_scales, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.unique_count, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.unique_exp_id, offset: 0_usize, atIndex: 4_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.unique_mask, offset: 0_usize, atIndex: 5_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.unique_slot, offset: 0_usize, atIndex: 6_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.moe_hidden, offset: 0_usize, atIndex: 7_usize];
                    let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&p_gu).cast::<c_void>(), length: core::mem::size_of::<Ink2VMoeGateUpParams>(), atIndex: 8_usize];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: tg_gu, threadsPerThreadgroup: tptg];
                    memory_barrier(enc);
                    let _: () =
                        msg_send![enc, setComputePipelineState: &*self.v_psos.moe_down_stage1_q8_0];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.moe_hidden, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*layer.ffn_down, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBuffer: &*layer.ffn_down_scales, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.unique_count, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.unique_exp_id, offset: 0_usize, atIndex: 4_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.unique_mask, offset: 0_usize, atIndex: 5_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.unique_slot, offset: 0_usize, atIndex: 6_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.unique_weight, offset: 0_usize, atIndex: 7_usize];
                    let _: () = msg_send![enc, setBuffer: &*self.v_scratch.moe_down_parts, offset: 0_usize, atIndex: 8_usize];
                    let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&p_dn).cast::<c_void>(), length: core::mem::size_of::<Ink2VMoeDownParams>(), atIndex: 9_usize];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: tg_dn, threadsPerThreadgroup: tptg];
                }
                memory_barrier(enc);
            }
        });

        let lm_ms = time_cb(&|enc| {
            let p = Ink2VLmHeadParams {
                in_dim: n_embd as u32,
                vocab_size: self.cfg.vocab_size_unpadded as u32,
                blocks: n_embd.div_ceil(32) as u32,
                batch_m: batch_m as u32,
                n_groups: self.v_scratch.lm_v_groups as u32,
                softcap: self.cfg.final_logit_softcapping,
                _pad0: 0,
                _pad1: 0,
            };
            let tg = MtlSize {
                width: self.v_scratch.lm_v_groups,
                height: 1,
                depth: 1,
            };
            // SAFETY: active encoder; buffers remain live past completion.
            unsafe {
                let lm_pso = if batch_m <= 4 {
                    &self.v_psos.lmhead_q8_argmax1_m4
                } else {
                    &self.v_psos.lmhead_q8_argmax1
                };
                let _: () = msg_send![enc, setComputePipelineState: &**lm_pso];
                let _: () = msg_send![enc, setBuffer: &*self.v_scratch.ffn_normed, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![enc, setBuffer: &*self.output_weight, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![enc, setBuffer: &*self.v_scratch.partial_vals, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![enc, setBuffer: &*self.v_scratch.partial_idx, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&p).cast::<c_void>(), length: core::mem::size_of::<Ink2VLmHeadParams>(), atIndex: 4_usize];
                let _: () = msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
            }
        });
        // SAFETY: unique_count holds at least 1 u32.
        let last_u = unsafe {
            *self
                .v_scratch
                .unique_count
                .contents()
                .as_ptr()
                .cast::<u32>()
        };
        eprintln!(
            "[ink2v-stage M={batch_m} u={last_u}] QKV(48)={qkv_ms:.2}ms Wo(48)={wo_ms:.2}ms GU_FP4(44)={gu_fp4_ms:.2}ms DN_FP4(44)={dn_fp4_ms:.2}ms Q5Q8(4)={q5q8_ms:.2}ms LM(1)={lm_ms:.2}ms core_sum={:.2}ms",
            qkv_ms + wo_ms + gu_fp4_ms + dn_fp4_ms + q5q8_ms + lm_ms
        );
    }
}

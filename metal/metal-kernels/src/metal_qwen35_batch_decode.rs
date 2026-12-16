//! True multi-slot Continuous Batched Decode (`step_batch_decode_qwen35`, `M = 2..=8`, 1x shared
//! DRAM weight read, FP32 bit-exact vs `M = 1`) and Coalesced Multi-Slot Batched Prefill
//! (`prefill_batch_qwen35_dense`, 1x shared weight read Metal 4 NAX GEMM + per-slot DeltaNet &
//! GQA KV state updates) for dense Qwen3.5 Metal resident sessions.

use core::ffi::c_void;
use std::sync::Arc;

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandQueue};

use super::imp::{
    GpuQwen35AttnWeights, GpuQwen35DeltaNetWeights, GpuQwen35DenseFfn, GpuQwen35FullAttnWeights,
    Q35_PREFILL_CHUNK, Q35ConvMParams, Q35DeltaNetMParams, Q35GqaMParams, Q35VecParams,
    Qwen35DenseRuntime, Qwen35LayerState, encode_dispatch_off,
};
use crate::metal_batch_decode_msl::MAX_BATCH_DECODE_TOKENS;
use crate::metal_gpu_exec::imp::{MtlSize, alloc_shared_buffer, check_command_buffer_status};
use crate::metal_qwen4_mtp::metal_imp::Q4mGqaMTokParams;
use crate::metal_qwen4_resident::imp::{
    GpuQuantMatrix, MetalResidentQwen4Session, encode_dispatch, mtl_sz,
};
use crate::metal_qwen4_resident_types::gpu_params::{Q4aGqaParams, Q4aVecParams};
use crate::metal_qwen4_resident_types::{Qwen4QuantKind, Qwen35BatchDecodeOutput};

impl Qwen35DenseRuntime {
    fn ensure_batch_logits_cap(&mut self, slots_needed: usize) -> Result<(), String> {
        if slots_needed <= self.scratch.batch_logits_slots {
            return Ok(());
        }
        let bytes = slots_needed
            .checked_mul(self.shared.config.vocab_size)
            .and_then(|v| v.checked_mul(core::mem::size_of::<f32>()))
            .ok_or_else(|| "Qwen35 batch_logits byte overflow".to_string())?;
        self.scratch.batch_logits = alloc_shared_buffer(&self.shared.device, bytes.max(16))
            .map_err(|e| format!("alloc Qwen35 batch_logits: {e}"))?;
        self.scratch.batch_logits_slots = slots_needed;
        Ok(())
    }

    fn encode_bd_mat(
        &self,
        encoder: &AnyObject,
        x: &ProtocolObject<dyn MTLBuffer>,
        w: &GpuQuantMatrix,
        out: &ProtocolObject<dyn MTLBuffer>,
        m: usize,
    ) {
        let blocks = w.cols / w.kind.block_elems();
        let p: [u32; 4] = [w.cols as u32, w.rows as u32, blocks as u32, m as u32];
        let bd = &self.shared.psos.kq.bd;
        let pso_opt = match w.kind {
            Qwen4QuantKind::Q4K if w.cols % 256 == 0 => Some((bd.gemv_q4_k.pick(m), 4_usize)),
            Qwen4QuantKind::Q5K if w.cols % 256 == 0 => Some((bd.gemv_q5_k.pick(m), 4_usize)),
            Qwen4QuantKind::Q6K if w.cols % 256 == 0 => Some((bd.gemv_q6_k.pick(m), 4_usize)),
            Qwen4QuantKind::Q8_0 if w.cols % 32 == 0 => Some((bd.gemv_q8_0.pick(m), 2_usize)),
            Qwen4QuantKind::Q4_0 if w.cols % 32 == 0 => Some((bd.gemv_q4_0.pick(m), 2_usize)),
            Qwen4QuantKind::F32 => Some((bd.gemv_f32.pick(m), 2_usize)),
            _ => None,
        };
        if let Some((pso, tg_y)) = pso_opt {
            encode_dispatch(
                encoder,
                pso,
                &[x, &*w.buf, out],
                Some((core::ptr::from_ref(&p).cast::<c_void>(), 16, 3)),
                mtl_sz(w.rows.div_ceil(4), 1),
                mtl_sz(32, tg_y),
            );
        } else {
            self.encode_quant_mat(encoder, x, w, out, m);
        }
    }

    fn encode_bd_dense_ffn(&self, encoder: &AnyObject, ffn: &GpuQwen35DenseFfn, m: usize) {
        let swiglu_bit = 0x8000_0000_u32;
        if ffn.gate.kind == Qwen4QuantKind::Q4K
            && ffn.up.kind == Qwen4QuantKind::Q4K
            && ffn.gate.cols % 256 == 0
        {
            let p: [u32; 4] = [
                ffn.gate.cols as u32,
                ffn.gate.rows as u32,
                (ffn.gate.cols / 256) as u32,
                (m as u32) | swiglu_bit,
            ];
            encode_dispatch(
                encoder,
                self.shared.psos.kq.bd.ffn_geglu_q4_k.pick(m),
                &[
                    &self.scratch.cur,
                    &ffn.gate.buf,
                    &ffn.up.buf,
                    &self.scratch.ffn_hidden,
                ],
                Some((core::ptr::from_ref(&p).cast::<c_void>(), 16, 4)),
                mtl_sz(ffn.gate.rows.div_ceil(4), 1),
                mtl_sz(32, 4),
            );
        } else {
            self.encode_bd_mat(
                encoder,
                &self.scratch.cur,
                &ffn.gate,
                &self.scratch.ffn_gate_out,
                m,
            );
            self.encode_bd_mat(
                encoder,
                &self.scratch.cur,
                &ffn.up,
                &self.scratch.ffn_up_out,
                m,
            );
            let total = m * self.shared.config.ffn_dim;
            let vp = Q35VecParams {
                count: total as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            encode_dispatch(
                encoder,
                &self.shared.psos.swiglu_mul_m,
                &[
                    &self.scratch.ffn_gate_out,
                    &self.scratch.ffn_up_out,
                    &self.scratch.ffn_hidden,
                ],
                Some((
                    core::ptr::from_ref(&vp).cast::<c_void>(),
                    core::mem::size_of::<Q35VecParams>(),
                    3,
                )),
                mtl_sz(total.div_ceil(256), 1),
                mtl_sz(256, 1),
            );
        }
        self.encode_bd_mat(
            encoder,
            &self.scratch.ffn_hidden,
            &ffn.down,
            &self.scratch.block_out,
            m,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_slot_deltanet_update(
        &self,
        encoder: &AnyObject,
        dn: &GpuQwen35DeltaNetWeights,
        slot: &Qwen35DenseRuntime,
        layer_idx: usize,
        tok_off: usize,
        slot_m: usize,
    ) {
        let Qwen35LayerState::DeltaNet(st) = &slot.layer_states[layer_idx] else {
            return;
        };
        let c = &self.shared.config;
        let k_total = c.deltanet_num_k_heads * c.deltanet_k_dim;
        let v_total = c.deltanet_num_v_heads * c.deltanet_v_dim;
        let conv_ch = 2 * k_total + v_total;
        let hist_steps = c.deltanet_conv_kernel.saturating_sub(1);

        let conv_params = Q35ConvMParams {
            channels: conv_ch as u32,
            in_stride: dn.qkv.rows as u32,
            kernel_size: c.deltanet_conv_kernel as u32,
            hist_steps: hist_steps as u32,
            step_idx: slot.conv_step as u32,
            m_tokens: slot_m as u32,
            _pad0: 0,
            _pad1: 0,
        };
        encode_dispatch_off(
            encoder,
            &self.shared.psos.conv1d_silu_m,
            &[
                (&*self.scratch.dn_qkv, tok_off * dn.qkv.rows * 4),
                (&*dn.conv1d, 0),
                (&*st.conv_hist, 0),
                (&*self.scratch.dn_qkv_conv, tok_off * conv_ch * 4),
            ],
            Some((
                core::ptr::from_ref(&conv_params).cast::<c_void>(),
                core::mem::size_of::<Q35ConvMParams>(),
                4,
            )),
            mtl_sz(conv_ch.div_ceil(256), 1),
            mtl_sz(256, 1),
        );

        let (z_buf, z_stride, z_offset) = if dn.gate.is_some() {
            (&*self.scratch.dn_z, v_total, 0_u32)
        } else {
            (&*self.scratch.dn_qkv, dn.qkv.rows, conv_ch as u32)
        };
        let flags = u32::from(c.deltanet_silu_gate) | (u32::from(c.deltanet_grouped_k_heads) << 1);
        let dn_params = Q35DeltaNetMParams {
            num_k_heads: c.deltanet_num_k_heads as u32,
            num_v_heads: c.deltanet_num_v_heads as u32,
            k_dim: c.deltanet_k_dim as u32,
            v_dim: c.deltanet_v_dim as u32,
            z_stride: z_stride as u32,
            z_offset,
            flags,
            m_tokens: slot_m as u32,
            eps: c.rms_eps,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let tg_width = if (c.deltanet_k_dim == 128 && c.deltanet_v_dim == 128)
            || c.deltanet_v_dim > 128
            || c.deltanet_k_dim > 128
        {
            256
        } else {
            128
        };
        encode_dispatch_off(
            encoder,
            &self.shared.psos.deltanet_fused_m,
            &[
                (&*self.scratch.dn_qkv_conv, tok_off * conv_ch * 4),
                (z_buf, tok_off * z_stride * 4),
                (
                    &*self.scratch.dn_ba,
                    tok_off * 2 * c.deltanet_num_v_heads * 4,
                ),
                (&*dn.ssm_a, 0),
                (&*dn.dt_bias, 0),
                (&*dn.ssm_norm, 0),
                (&*st.state, 0),
                (&*self.scratch.dn_out, tok_off * v_total * 4),
            ],
            Some((
                core::ptr::from_ref(&dn_params).cast::<c_void>(),
                core::mem::size_of::<Q35DeltaNetMParams>(),
                8,
            )),
            mtl_sz(c.deltanet_num_v_heads, 1),
            mtl_sz(tg_width, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_slot_full_attn_update(
        &self,
        encoder: &AnyObject,
        fa: &GpuQwen35FullAttnWeights,
        slot: &Qwen35DenseRuntime,
        layer_idx: usize,
        tok_off: usize,
        pos0: usize,
        slot_m: usize,
    ) {
        let Qwen35LayerState::FullAttn(st) = &slot.layer_states[layer_idx] else {
            return;
        };
        let c = &self.shared.config;
        let psos = &self.shared.psos;
        let q_total = c.full_attn_heads * c.full_attn_head_dim;
        let kv_total = c.full_attn_kv_heads * c.full_attn_head_dim;
        let q_full_bytes = tok_off * fa.wq.rows * 4;
        let kv_bytes = tok_off * kv_total * 4;
        let q_bytes = tok_off * q_total * 4;

        let q35_gqa_p = Q35GqaMParams {
            num_q_heads: c.full_attn_heads as u32,
            num_kv_heads: c.full_attn_kv_heads as u32,
            head_dim: c.full_attn_head_dim as u32,
            rotary_dim: c.partial_rotary_dim as u32,
            pos0: pos0 as u32,
            max_seq_len: slot.kv_cap as u32,
            fused_q_gate: u32::from(fa.fused_q_gate),
            rope_neox: u32::from(c.rope_neox),
            m_tokens: slot_m as u32,
            eps: c.rms_eps,
            rope_theta: c.rope_theta,
            _pad: 0,
        };
        let qk_tg = c.full_attn_head_dim.next_power_of_two().clamp(32, 256);
        encode_dispatch_off(
            encoder,
            &psos.gqa_qknorm_rope_kv_m,
            &[
                (&*self.scratch.gqa_q_full, q_full_bytes),
                (&*self.scratch.gqa_k_cur, kv_bytes),
                (&*self.scratch.gqa_v_cur, kv_bytes),
                (&*fa.q_norm, 0),
                (&*fa.k_norm, 0),
                (&*self.scratch.gqa_q_rot, q_bytes),
                (&*self.scratch.gqa_q_gate, q_bytes),
                (&*st.k_cache, 0),
                (&*st.v_cache, 0),
            ],
            Some((
                core::ptr::from_ref(&q35_gqa_p).cast::<c_void>(),
                core::mem::size_of::<Q35GqaMParams>(),
                9,
            )),
            mtl_sz(c.full_attn_heads + c.full_attn_kv_heads, slot_m),
            mtl_sz(qk_tg, 1),
        );

        if slot_m == 1 && pos0 >= 256 {
            let sp_p = Q4mGqaMTokParams {
                num_q_heads: c.full_attn_heads as u32,
                num_kv_heads: c.full_attn_kv_heads as u32,
                head_dim: c.full_attn_head_dim as u32,
                rotary_dim: c.partial_rotary_dim as u32,
                pos0: pos0 as u32,
                max_seq_len: slot.kv_cap as u32,
                fused_q_gate: u32::from(fa.fused_q_gate),
                eps: c.rms_eps,
                rope_theta: c.rope_theta,
                q_full_stride_elems: fa.wq.rows as u32,
                kv_stride_elems: kv_total as u32,
                q_stride_elems: q_total as u32,
                m_tokens: 1,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let sp_ptr = core::ptr::from_ref(&sp_p).cast::<c_void>();
            let sp_sz = core::mem::size_of::<Q4mGqaMTokParams>();
            let use_grouped = c.full_attn_kv_heads > 0
                && c.full_attn_heads > c.full_attn_kv_heads
                && c.full_attn_heads % c.full_attn_kv_heads == 0
                && (c.full_attn_head_dim & 3) == 0
                && c.full_attn_head_dim <= 256;
            let (s1_pso, s1_w, s1_tg) = if use_grouped {
                let g = c.full_attn_heads / c.full_attn_kv_heads;
                (
                    &psos.gqa_splitkv_grouped_stage1,
                    c.full_attn_kv_heads * g.div_ceil(8),
                    256,
                )
            } else {
                (&psos.gqa_splitkv_stage1, c.full_attn_heads, 128)
            };
            encode_dispatch_off(
                encoder,
                s1_pso,
                &[
                    (&*self.scratch.gqa_q_rot, q_bytes),
                    (&*st.k_cache, 0),
                    (&*st.v_cache, 0),
                    (&*self.scratch.gqa_split_m, 0),
                    (&*self.scratch.gqa_split_l, 0),
                    (&*self.scratch.gqa_split_o, 0),
                ],
                Some((sp_ptr, sp_sz, 6)),
                MtlSize {
                    width: s1_w,
                    height: 16,
                    depth: 1,
                },
                mtl_sz(s1_tg, 1),
            );
            encode_dispatch_off(
                encoder,
                &psos.gqa_splitkv_reduce,
                &[
                    (&*self.scratch.gqa_split_m, 0),
                    (&*self.scratch.gqa_split_l, 0),
                    (&*self.scratch.gqa_split_o, 0),
                    (&*self.scratch.gqa_q_gate, q_bytes),
                    (&*self.scratch.gqa_ctx, q_bytes),
                ],
                Some((sp_ptr, sp_sz, 5)),
                mtl_sz(c.full_attn_heads, 1),
                mtl_sz(128, 1),
            );
        } else if slot_m == 1 {
            let gqa_p = Q4aGqaParams {
                num_q_heads: c.full_attn_heads as u32,
                num_kv_heads: c.full_attn_kv_heads as u32,
                head_dim: c.full_attn_head_dim as u32,
                rotary_dim: c.partial_rotary_dim as u32,
                pos: pos0 as u32,
                max_seq_len: slot.kv_cap as u32,
                fused_q_gate: u32::from(fa.fused_q_gate),
                eps: c.rms_eps,
                rope_theta: c.rope_theta,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            encode_dispatch_off(
                encoder,
                &psos.gqa_decode_attn,
                &[
                    (&*self.scratch.gqa_q_rot, q_bytes),
                    (&*self.scratch.gqa_q_gate, q_bytes),
                    (&*st.k_cache, 0),
                    (&*st.v_cache, 0),
                    (&*self.scratch.gqa_ctx, q_bytes),
                ],
                Some((
                    core::ptr::from_ref(&gqa_p).cast::<c_void>(),
                    core::mem::size_of::<Q4aGqaParams>(),
                    5,
                )),
                mtl_sz(c.full_attn_heads, 1),
                mtl_sz(128, 1),
            );
        } else {
            encode_dispatch_off(
                encoder,
                &psos.gqa_prefill_attn_m,
                &[
                    (&*self.scratch.gqa_q_rot, q_bytes),
                    (&*self.scratch.gqa_q_gate, q_bytes),
                    (&*st.k_cache, 0),
                    (&*st.v_cache, 0),
                    (&*self.scratch.gqa_ctx, q_bytes),
                ],
                Some((
                    core::ptr::from_ref(&q35_gqa_p).cast::<c_void>(),
                    core::mem::size_of::<Q35GqaMParams>(),
                    5,
                )),
                mtl_sz(c.full_attn_heads, slot_m),
                mtl_sz(128, 1),
            );
        }
    }
}

impl MetalResidentQwen4Session {
    /// Executes one lock-step batched decode step across `1..=8` dense Qwen3.5 slots in ONE
    /// single `MTLCommandBuffer`, reading every weight matrix from unified DRAM **EXACTLY ONCE**
    /// while updating each slot's independent DeltaNet recurrent state and FullAttn KV cache.
    pub fn step_batch_decode_qwen35(
        slots: &mut [&mut Self],
        token_embds: &[&[f32]],
        positions: &[usize],
        want_logits: &[bool],
    ) -> Result<Vec<Qwen35BatchDecodeOutput>, String> {
        let b = slots.len();
        if b == 0 || b != token_embds.len() || b != positions.len() || b != want_logits.len() {
            return Err("step_batch_decode_qwen35: empty or mismatched slice lengths".to_string());
        }
        if b == 1 {
            return if want_logits[0] {
                Ok(vec![Qwen35BatchDecodeOutput::Logits(
                    slots[0].step_token_logits(token_embds[0], None, positions[0])?,
                )])
            } else {
                Ok(vec![Qwen35BatchDecodeOutput::Argmax(
                    slots[0].step_token_argmax(token_embds[0], None, positions[0])?,
                )])
            };
        }
        if b > MAX_BATCH_DECODE_TOKENS {
            return Err(format!(
                "step_batch_decode_qwen35: batch {b} > {MAX_BATCH_DECODE_TOKENS}"
            ));
        }

        let mut rts: Vec<&mut Qwen35DenseRuntime> = Vec::with_capacity(b);
        for slot in slots.iter_mut() {
            let rt = slot
                .qwen35_dense
                .as_mut()
                .ok_or_else(|| "step_batch_decode_qwen35: slot is not qwen35 dense".to_string())?;
            rts.push(rt);
        }

        let shared_ref = Arc::clone(&rts[0].shared);
        let c = &shared_ref.config;
        let hidden = c.hidden_size;
        let vocab_size = c.vocab_size;

        for (i, rt) in rts.iter_mut().enumerate() {
            if !Arc::ptr_eq(&rt.shared, &shared_ref) {
                return Err("step_batch_decode_qwen35: slots do not share weights".to_string());
            }
            if token_embds[i].len() != hidden {
                return Err(format!(
                    "token_embd[{i}] len {} != hidden_size {hidden}",
                    token_embds[i].len()
                ));
            }
            if positions[i] >= c.max_seq_len {
                return Err(format!(
                    "pos {} exceeds max_seq_len {}",
                    positions[i], c.max_seq_len
                ));
            }
            rt.ensure_kv_capacity(positions[i] + 1)?;
        }
        rts[0].ensure_batch_logits_cap(b)?;

        // Pack all B token embeddings into leader scratch.hidden[0..b * hidden].
        // SAFETY: `hidden` is StorageModeShared with >= Q35_PREFILL_CHUNK * hidden floats.
        unsafe {
            let dst = rts[0].scratch.hidden.contents().as_ptr().cast::<f32>();
            for (i, emb) in token_embds.iter().enumerate() {
                core::ptr::copy_nonoverlapping(emb.as_ptr(), dst.add(i * hidden), hidden);
            }
        }

        let cmd_buf = rts[0]
            .queue
            .commandBuffer()
            .ok_or_else(|| "MTLCommandQueue::commandBuffer returned nil".to_string())?;
        // SAFETY: Serial compute encoder eliminates per-dispatch barriers across all B slots.
        let encoder: Option<Retained<AnyObject>> =
            unsafe { msg_send![&*cmd_buf, computeCommandEncoder] };
        let encoder = encoder
            .ok_or_else(|| "MTLCommandBuffer::computeCommandEncoder returned nil".to_string())?;

        let leader: &Qwen35DenseRuntime = &*rts[0];
        let layers = &shared_ref.layers;
        let n_layers = layers.len();
        if n_layers > 0 {
            leader.encode_rmsnorm(
                &encoder,
                &leader.scratch.hidden,
                &layers[0].attn_norm,
                &leader.scratch.cur,
                b,
            );
            for (l, layer) in layers.iter().enumerate() {
                match &layer.attn {
                    GpuQwen35AttnWeights::DeltaNet(dn) => {
                        leader.encode_bd_mat(
                            &encoder,
                            &leader.scratch.cur,
                            &dn.qkv,
                            &leader.scratch.dn_qkv,
                            b,
                        );
                        if let Some(gate) = &dn.gate {
                            leader.encode_bd_mat(
                                &encoder,
                                &leader.scratch.cur,
                                gate,
                                &leader.scratch.dn_z,
                                b,
                            );
                        }
                        leader.encode_bd_mat(
                            &encoder,
                            &leader.scratch.cur,
                            &dn.beta_alpha,
                            &leader.scratch.dn_ba,
                            b,
                        );
                        for (si, rt) in rts.iter().enumerate() {
                            leader.encode_slot_deltanet_update(&encoder, dn, rt, l, si, 1);
                        }
                        leader.encode_bd_mat(
                            &encoder,
                            &leader.scratch.dn_out,
                            &dn.ssm_out,
                            &leader.scratch.block_out,
                            b,
                        );
                    }
                    GpuQwen35AttnWeights::FullAttn(fa) => {
                        leader.encode_bd_mat(
                            &encoder,
                            &leader.scratch.cur,
                            &fa.wq,
                            &leader.scratch.gqa_q_full,
                            b,
                        );
                        leader.encode_bd_mat(
                            &encoder,
                            &leader.scratch.cur,
                            &fa.wk,
                            &leader.scratch.gqa_k_cur,
                            b,
                        );
                        leader.encode_bd_mat(
                            &encoder,
                            &leader.scratch.cur,
                            &fa.wv,
                            &leader.scratch.gqa_v_cur,
                            b,
                        );
                        for (si, rt) in rts.iter().enumerate() {
                            leader.encode_slot_full_attn_update(
                                &encoder,
                                fa,
                                rt,
                                l,
                                si,
                                positions[si],
                                1,
                            );
                        }
                        leader.encode_bd_mat(
                            &encoder,
                            &leader.scratch.gqa_ctx,
                            &fa.wo,
                            &leader.scratch.block_out,
                            b,
                        );
                    }
                }
                leader.encode_res_add_next_norm(&encoder, &layer.ffn_norm, b);
                leader.encode_bd_dense_ffn(&encoder, &layer.ffn, b);
                if l + 1 < n_layers {
                    leader.encode_res_add_next_norm(&encoder, &layers[l + 1].attn_norm, b);
                } else {
                    leader.encode_res_add_next_norm(&encoder, &shared_ref.output_norm, b);
                }
            }
        }

        // 1x Weight-Read Batched LM Head + per-slot argmax.
        leader.encode_bd_mat(
            &encoder,
            &leader.scratch.cur,
            &shared_ref.output_weight,
            &leader.scratch.batch_logits,
            b,
        );
        let vocab_p = Q4aVecParams {
            count: vocab_size as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        for (si, &want_l) in want_logits.iter().enumerate() {
            if !want_l {
                encode_dispatch_off(
                    &encoder,
                    &shared_ref.psos.argmax_stage1,
                    &[
                        (&*leader.scratch.batch_logits, si * vocab_size * 4),
                        (&*leader.scratch.argmax_s1_vals, 0),
                        (&*leader.scratch.argmax_s1_idxs, 0),
                    ],
                    Some((
                        core::ptr::from_ref(&vocab_p).cast::<c_void>(),
                        core::mem::size_of::<Q4aVecParams>(),
                        3,
                    )),
                    mtl_sz(256, 1),
                    mtl_sz(256, 1),
                );
                encode_dispatch_off(
                    &encoder,
                    &shared_ref.psos.argmax_stage2,
                    &[
                        (&*leader.scratch.argmax_s1_vals, 0),
                        (&*leader.scratch.argmax_s1_idxs, 0),
                        (&*leader.scratch.argmax_out, si * 4),
                    ],
                    None,
                    mtl_sz(1, 1),
                    mtl_sz(256, 1),
                );
            }
        }

        // SAFETY: Ends the single serial compute encoder before committing.
        unsafe {
            let _: () = msg_send![&*encoder, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf)
            .map_err(|e| format!("Metal Qwen35 batch decode failed: {e}"))?;

        let mut results = Vec::with_capacity(b);
        for (si, &want_l) in want_logits.iter().enumerate() {
            if want_l {
                // SAFETY: `batch_logits` is StorageModeShared with >= b * vocab_size floats.
                let slice = unsafe {
                    core::slice::from_raw_parts(
                        rts[0]
                            .scratch
                            .batch_logits
                            .contents()
                            .as_ptr()
                            .cast::<f32>()
                            .add(si * vocab_size),
                        vocab_size,
                    )
                };
                results.push(Qwen35BatchDecodeOutput::Logits(slice.to_vec()));
            } else {
                // SAFETY: `argmax_out` holds MAX_BATCH_DECODE_TOKENS u32 scalars.
                let id = unsafe {
                    *rts[0]
                        .scratch
                        .argmax_out
                        .contents()
                        .as_ptr()
                        .cast::<u32>()
                        .add(si)
                };
                results.push(Qwen35BatchDecodeOutput::Argmax(id));
            }
        }
        for (si, rt) in rts.iter_mut().enumerate() {
            rt.conv_step = rt.conv_step.saturating_add(1);
            if positions[si] + 1 > rt.kv_high_water_pos {
                rt.kv_high_water_pos = positions[si] + 1;
            }
        }
        Ok(results)
    }

    /// Coalesced multi-slot batched prefill for dense Qwen3.5 sessions (`Q35_PREFILL_CHUNK = 64`
    /// tokens per Metal CB): executes all weight projections ONCE via Metal 4 NAX GEMMs across
    /// all active slots and updates each slot's independent DeltaNet & FullAttn KV states.
    pub fn prefill_batch_qwen35_dense(
        slots: &mut [&mut Self],
        token_embds: &[&[&[f32]]],
        start_positions: &[usize],
    ) -> Result<(), String> {
        let b = slots.len();
        if b == 0 || b != token_embds.len() || b != start_positions.len() {
            return Err("prefill_batch_qwen35_dense: empty or mismatched slices".to_string());
        }
        if b == 1 {
            return slots[0].prefill_tokens_qwen35_dense(token_embds[0], start_positions[0]);
        }

        let mut rts: Vec<&mut Qwen35DenseRuntime> = Vec::with_capacity(b);
        for slot in slots.iter_mut() {
            let rt = slot.qwen35_dense.as_mut().ok_or_else(|| {
                "prefill_batch_qwen35_dense: slot is not qwen35 dense".to_string()
            })?;
            rts.push(rt);
        }
        let shared_ref = Arc::clone(&rts[0].shared);
        let hidden = shared_ref.config.hidden_size;
        let max_seq = shared_ref.config.max_seq_len;

        for (i, rt) in rts.iter_mut().enumerate() {
            if !Arc::ptr_eq(&rt.shared, &shared_ref) {
                return Err("prefill_batch_qwen35_dense: slots do not share weights".to_string());
            }
            let needed = start_positions[i].saturating_add(token_embds[i].len());
            if needed > max_seq {
                return Err(format!("pos {needed} exceeds max_seq_len {max_seq}"));
            }
            for emb in token_embds[i] {
                if emb.len() != hidden {
                    return Err(format!("emb len {} != hidden_size {hidden}", emb.len()));
                }
            }
            rt.ensure_kv_capacity(needed)?;
        }

        let mut cursors = vec![0_usize; b];
        let mut cur_positions = start_positions.to_vec();

        loop {
            let rem_total: usize = (0..b).map(|i| token_embds[i].len() - cursors[i]).sum();
            if rem_total == 0 {
                break;
            }
            let mut slice_lens = vec![0_usize; b];
            let mut m_total = 0_usize;
            if rem_total <= Q35_PREFILL_CHUNK {
                for i in 0..b {
                    let r = token_embds[i].len() - cursors[i];
                    slice_lens[i] = r;
                    m_total += r;
                }
            } else {
                let active_cnt = (0..b)
                    .filter(|&i| cursors[i] < token_embds[i].len())
                    .count()
                    .max(1);
                let fair = (Q35_PREFILL_CHUNK / active_cnt).max(1);
                for i in 0..b {
                    let r = token_embds[i].len() - cursors[i];
                    let take = r.min(fair).min(Q35_PREFILL_CHUNK - m_total);
                    slice_lens[i] = take;
                    m_total += take;
                }
                for i in 0..b {
                    if m_total >= Q35_PREFILL_CHUNK {
                        break;
                    }
                    let extra = (token_embds[i].len() - cursors[i] - slice_lens[i])
                        .min(Q35_PREFILL_CHUNK - m_total);
                    slice_lens[i] += extra;
                    m_total += extra;
                }
            }

            let mut offsets = vec![0_usize; b];
            let mut dst_tok = 0_usize;
            // SAFETY: `hidden` holds Q35_PREFILL_CHUNK * hidden floats and GPU is idle.
            unsafe {
                let dst = rts[0].scratch.hidden.contents().as_ptr().cast::<f32>();
                for i in 0..b {
                    offsets[i] = dst_tok;
                    let cur = cursors[i];
                    for emb in &token_embds[i][cur..cur + slice_lens[i]] {
                        core::ptr::copy_nonoverlapping(
                            emb.as_ptr(),
                            dst.add(dst_tok * hidden),
                            hidden,
                        );
                        dst_tok += 1;
                    }
                }
            }

            let cmd_buf = rts[0]
                .queue
                .commandBuffer()
                .ok_or_else(|| "MTLCommandQueue::commandBuffer returned nil".to_string())?;
            // SAFETY: Single serial compute encoder for the chunk.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoder] };
            let encoder = encoder.ok_or_else(|| {
                "MTLCommandBuffer::computeCommandEncoder returned nil".to_string()
            })?;

            let leader: &Qwen35DenseRuntime = &*rts[0];
            let layers = &shared_ref.layers;
            let n_layers = layers.len();
            if n_layers > 0 {
                leader.encode_rmsnorm(
                    &encoder,
                    &leader.scratch.hidden,
                    &layers[0].attn_norm,
                    &leader.scratch.cur,
                    m_total,
                );
                for (l, layer) in layers.iter().enumerate() {
                    match &layer.attn {
                        GpuQwen35AttnWeights::DeltaNet(dn) => {
                            leader.encode_quant_mat(
                                &encoder,
                                &leader.scratch.cur,
                                &dn.qkv,
                                &leader.scratch.dn_qkv,
                                m_total,
                            );
                            if let Some(gate) = &dn.gate {
                                leader.encode_quant_mat(
                                    &encoder,
                                    &leader.scratch.cur,
                                    gate,
                                    &leader.scratch.dn_z,
                                    m_total,
                                );
                            }
                            leader.encode_quant_mat(
                                &encoder,
                                &leader.scratch.cur,
                                &dn.beta_alpha,
                                &leader.scratch.dn_ba,
                                m_total,
                            );
                            for (si, rt) in rts.iter().enumerate() {
                                if slice_lens[si] > 0 {
                                    leader.encode_slot_deltanet_update(
                                        &encoder,
                                        dn,
                                        rt,
                                        l,
                                        offsets[si],
                                        slice_lens[si],
                                    );
                                }
                            }
                            leader.encode_quant_mat(
                                &encoder,
                                &leader.scratch.dn_out,
                                &dn.ssm_out,
                                &leader.scratch.block_out,
                                m_total,
                            );
                        }
                        GpuQwen35AttnWeights::FullAttn(fa) => {
                            leader.encode_quant_mat(
                                &encoder,
                                &leader.scratch.cur,
                                &fa.wq,
                                &leader.scratch.gqa_q_full,
                                m_total,
                            );
                            leader.encode_quant_mat(
                                &encoder,
                                &leader.scratch.cur,
                                &fa.wk,
                                &leader.scratch.gqa_k_cur,
                                m_total,
                            );
                            leader.encode_quant_mat(
                                &encoder,
                                &leader.scratch.cur,
                                &fa.wv,
                                &leader.scratch.gqa_v_cur,
                                m_total,
                            );
                            for (si, rt) in rts.iter().enumerate() {
                                if slice_lens[si] > 0 {
                                    leader.encode_slot_full_attn_update(
                                        &encoder,
                                        fa,
                                        rt,
                                        l,
                                        offsets[si],
                                        cur_positions[si],
                                        slice_lens[si],
                                    );
                                }
                            }
                            leader.encode_quant_mat(
                                &encoder,
                                &leader.scratch.gqa_ctx,
                                &fa.wo,
                                &leader.scratch.block_out,
                                m_total,
                            );
                        }
                    }
                    leader.encode_res_add_next_norm(&encoder, &layer.ffn_norm, m_total);
                    leader.encode_dense_ffn(&encoder, &layer.ffn, m_total);
                    if l + 1 < n_layers {
                        leader.encode_res_add_next_norm(
                            &encoder,
                            &layers[l + 1].attn_norm,
                            m_total,
                        );
                    } else {
                        leader.encode_residual_add(&encoder, m_total);
                    }
                }
            }

            // SAFETY: Ends the serial compute encoder for this chunk.
            unsafe {
                let _: () = msg_send![&*encoder, endEncoding];
            }
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf)
                .map_err(|e| format!("Metal Qwen35 batch prefill failed: {e}"))?;

            for i in 0..b {
                let take = slice_lens[i];
                if take > 0 {
                    cursors[i] += take;
                    cur_positions[i] += take;
                    rts[i].conv_step = rts[i].conv_step.saturating_add(take);
                    if cur_positions[i] > rts[i].kv_high_water_pos {
                        rts[i].kv_high_water_pos = cur_positions[i];
                    }
                }
            }
        }
        Ok(())
    }
}

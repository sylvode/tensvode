//! True multi-slot Continuous Batched Decode (`step_batch_decode`, `M = 2..=8`, 1x shared DRAM
//! weight read, FP32 bit-exact vs `M = 1`) and Coalesced Multi-Slot Batched Prefill
//! (`prefill_batch_segments`, 1x shared weight read Metal 4 NAX GEMM + per-slot FA2/KV store) for
//! `MetalResidentGemma4Session` (`Gemma 4`, `Gemma 3`, `Qwen 3`, `HunYuanDense` / `HY-MT1.5`).

use std::sync::Arc;

use objc2::runtime::AnyObject;
use objc2_metal::MTLBuffer;

use super::imp::{MetalResidentGemma4Session, SPLITKV_THRESHOLD};
use super::{
    GEMMA4_MAX_PREFILL_BATCH, Gemma4BatchDecodeInput, Gemma4BatchDecodeOutput,
    Gemma4BatchPrefillItem, Gemma4QuantKind,
};
use crate::metal_batch_decode_msl::MAX_BATCH_DECODE_TOKENS;
use crate::metal_gemma4_state::{
    Buf, GpuMat, SPLITKV_MAX_SPLITS, alloc_unzeroed, dispatch, dispatch_off, k1, sz, write_slice,
};

impl MetalResidentGemma4Session {
    fn ensure_batch_logits_cap(&mut self, slots_needed: usize) -> Result<(), String> {
        if slots_needed <= self.scratch.batch_logits_slots {
            return Ok(());
        }
        let bytes = slots_needed
            .checked_mul(self.shared.config.vocab_size)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| "batch_logits byte overflow".to_string())?;
        self.scratch.batch_logits = alloc_unzeroed(&self.shared.device, bytes)?;
        self.scratch.batch_logits_slots = slots_needed;
        Ok(())
    }

    /// Dispatches our FP32-exact shared-weight multi-vector batched decode GEMV (`2 <= m <= 8`),
    /// reading each weight matrix from unified DRAM **EXACTLY ONCE** across all `m` sequences.
    fn enc_bd_gemv(
        &self,
        enc: &AnyObject,
        x: Buf<'_>,
        mat: &GpuMat,
        out: Buf<'_>,
        od: Option<usize>,
        m: usize,
    ) {
        let od = od.unwrap_or(mat.out_dim);
        let blocks = mat.kind.blocks_per_row(mat.in_dim);
        let p = [mat.in_dim as u32, od as u32, blocks as u32, m as u32];
        let bd = &self.shared.psos.kq.bd;
        let (pso, tg_y) = match mat.kind {
            Gemma4QuantKind::Q4_0 if mat.in_dim % 32 == 0 => (bd.gemv_q4_0.pick(m), 2_usize),
            Gemma4QuantKind::Q4K if mat.in_dim % 256 == 0 => (bd.gemv_q4_k.pick(m), 4_usize),
            Gemma4QuantKind::Q5K if mat.in_dim % 256 == 0 => (bd.gemv_q5_k.pick(m), 4_usize),
            Gemma4QuantKind::Q6K if mat.in_dim % 256 == 0 => (bd.gemv_q6_k.pick(m), 4_usize),
            Gemma4QuantKind::Q8_0 if mat.in_dim % 32 == 0 => (bd.gemv_q8_0.pick(m), 2_usize),
            Gemma4QuantKind::F16 => (bd.gemv_f16.pick(m), 2_usize),
            Gemma4QuantKind::F32 => (bd.gemv_f32.pick(m), 2_usize),
            _ => {
                // Fallback to generic register-tiled gemm_m (exact FP32, m <= 8).
                let fallback = &self.shared.psos.gemm_m[mat.kind as usize];
                dispatch(
                    enc,
                    fallback,
                    &[x, &*mat.buf, out],
                    Some(&p),
                    sz(od.div_ceil(2), 1),
                    sz(32, 2),
                );
                return;
            }
        };
        dispatch(
            enc,
            pso,
            &[x, &*mat.buf, out],
            Some(&p),
            sz(od.div_ceil(4), 1),
            sz(32, tg_y),
        );
    }

    fn enc_bd_ffn_geglu(
        &self,
        enc: &AnyObject,
        x: Buf<'_>,
        gate: &GpuMat,
        up: &GpuMat,
        out: Buf<'_>,
        m: usize,
    ) {
        let swiglu = self.shared.config.arch_params.use_swiglu;
        let swiglu_bit = if swiglu { 0x8000_0000_u32 } else { 0_u32 };
        let blocks = gate.kind.blocks_per_row(gate.in_dim);
        let p = [
            gate.in_dim as u32,
            gate.out_dim as u32,
            blocks as u32,
            (m as u32) | swiglu_bit,
        ];
        let bd = &self.shared.psos.kq.bd;
        if gate.kind == Gemma4QuantKind::Q4_0
            && up.kind == Gemma4QuantKind::Q4_0
            && gate.in_dim % 32 == 0
        {
            dispatch(
                enc,
                bd.ffn_geglu_q4_0.pick(m),
                &[x, &*gate.buf, &*up.buf, out],
                Some(&p),
                sz(gate.out_dim.div_ceil(2), 1),
                sz(32, 2),
            );
            return;
        }
        if gate.kind == Gemma4QuantKind::Q4K
            && up.kind == Gemma4QuantKind::Q4K
            && gate.in_dim % 256 == 0
        {
            dispatch(
                enc,
                bd.ffn_geglu_q4_k.pick(m),
                &[x, &*gate.buf, &*up.buf, out],
                Some(&p),
                sz(gate.out_dim.div_ceil(4), 1),
                sz(32, 4),
            );
            return;
        }
        self.enc_bd_gemv(enc, x, gate, out, None, m);
        self.enc_bd_gemv(enc, x, up, &self.scratch.ffn_up_tmp, None, m);
        let total = m * gate.out_dim;
        let vp = [total as u32, u32::from(swiglu), 0, 0];
        let bufs: [Buf<'_>; 2] = [out, &*self.scratch.ffn_up_tmp];
        k1(
            enc,
            &self.shared.psos.geglu_mul,
            &bufs,
            &vp,
            (total.div_ceil(256), 1),
            256,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn enc_slot_qkv_and_attn(
        &self,
        enc: &AnyObject,
        slot: &MetalResidentGemma4Session,
        layer_idx: usize,
        tok_offset: usize,
        slot_m: usize,
        last_prefill_kv_only: bool,
    ) {
        let sh = &*self.shared;
        let (c, s, p) = (&sh.config, &self.scratch, &sh.psos);
        let ly = &sh.layers[layer_idx];
        let owns_kv = layer_idx < c.n_layer_kv;
        let kv = &slot.kv_caches[if owns_kv { layer_idx } else { ly.kv_source }];
        let kv_cap = if ly.is_swa {
            slot.swa_kv_cap
        } else {
            slot.global_kv_cap
        };
        let inv_f: Buf<'_> = if ly.is_swa {
            &*sh.inv_freqs_swa
        } else {
            &*sh.inv_freqs_global
        };
        let start_pos = slot.seq_pos;
        let q_bytes = tok_offset * c.num_q_heads * ly.head_dim * 4;
        let kv_bytes = tok_offset * c.num_kv_heads * ly.head_dim * 4;
        let v_in: Buf<'_> = if ly.wv.is_some() {
            &*s.v_cur
        } else {
            &*s.k_cur
        };
        let kn: Buf<'_> = ly.attn_k_norm.as_deref().unwrap_or(&*ly.attn_q_norm);
        let win = c.sliding_window.max(1) as u32;
        let qkv_p = [
            c.num_q_heads as u32,
            c.num_kv_heads as u32,
            ly.head_dim as u32,
            start_pos as u32,
            kv_cap as u32,
            u32::from(ly.is_swa),
            win,
            u32::from(owns_kv),
            slot_m as u32,
            c.rms_eps.to_bits(),
            c.arch_params.qkv_rope_flags(),
            0,
        ];
        let tg_h = c.num_q_heads + if owns_kv { c.num_kv_heads } else { 0 };
        dispatch_off(
            enc,
            &p.qkv_norm_rope_kv_store_fast,
            &[
                (&*s.q_cur, q_bytes),
                (&*s.k_cur, kv_bytes),
                (v_in, kv_bytes),
                (&*ly.attn_q_norm, 0),
                (kn, 0),
                (inv_f, 0),
                (&*s.q_rot, q_bytes),
                (&*kv.k, 0),
                (&*kv.v, 0),
            ],
            Some(&qkv_p),
            sz(tg_h, slot_m),
            sz(256, 1),
        );
        if last_prefill_kv_only {
            return;
        }

        let gqa = c.num_q_heads / c.num_kv_heads;
        let seq_count = if ly.is_swa && start_pos + 1 > c.sliding_window {
            c.sliding_window
        } else {
            start_pos + 1
        };
        let grouped_splitkv = slot_m == 1
            && seq_count >= SPLITKV_THRESHOLD
            && (ly.head_dim & 3) == 0
            && ly.head_dim <= 512
            && gqa <= 8;
        let legacy_splitkv = !grouped_splitkv
            && slot_m == 1
            && !ly.is_swa
            && start_pos >= 1024
            && (ly.head_dim & 3) == 0
            && ly.head_dim <= 512;
        let n_sp = if grouped_splitkv {
            let target_tgs = if seq_count <= 1024 {
                40_usize
            } else {
                64_usize
            };
            let desired = target_tgs.div_ceil(c.num_kv_heads);
            desired
                .min((seq_count / 16).max(2))
                .clamp(2, SPLITKV_MAX_SPLITS)
        } else if legacy_splitkv {
            ((start_pos + 1) / 256).clamp(4, 32)
        } else {
            1
        };
        let mut ap = qkv_p;
        ap[7] = slot_m as u32;
        ap[8] = n_sp as u32;
        ap[9] = c.arch_params.attn_scale.to_bits();
        ap[10] = 0;

        if grouped_splitkv {
            dispatch_off(
                enc,
                &p.attn_grouped_splitkv_s1,
                &[
                    (&*s.q_rot, q_bytes),
                    (&*kv.k, 0),
                    (&*kv.v, 0),
                    (&*s.split_m, 0),
                    (&*s.split_l, 0),
                    (&*s.split_o, 0),
                ],
                Some(&ap),
                sz(c.num_kv_heads, n_sp),
                sz(32 * gqa, 1),
            );
            dispatch_off(
                enc,
                &p.attn_splitkv_reduce_fast,
                &[
                    (&*s.split_m, 0),
                    (&*s.split_l, 0),
                    (&*s.split_o, 0),
                    (&*s.attn_ctx, q_bytes),
                ],
                Some(&ap),
                sz(c.num_q_heads, 1),
                sz(128, 1),
            );
        } else if legacy_splitkv {
            dispatch_off(
                enc,
                &p.attn_splitkv_stage1,
                &[
                    (&*s.q_rot, q_bytes),
                    (&*kv.k, 0),
                    (&*kv.v, 0),
                    (&*s.split_m, 0),
                    (&*s.split_l, 0),
                    (&*s.split_o, 0),
                ],
                Some(&ap),
                sz(c.num_q_heads, n_sp),
                sz(128, 1),
            );
            dispatch_off(
                enc,
                &p.attn_splitkv_reduce,
                &[
                    (&*s.split_m, 0),
                    (&*s.split_l, 0),
                    (&*s.split_o, 0),
                    (&*s.attn_ctx, q_bytes),
                ],
                Some(&ap),
                sz(c.num_q_heads, 1),
                sz(256, 1),
            );
        } else if slot_m > 1 && (ly.head_dim & 3) == 0 && ly.head_dim <= 512 && gqa <= 8 {
            if ly.head_dim <= 256 {
                dispatch_off(
                    enc,
                    &p.attn_flash_prefill_hd256,
                    &[
                        (&*s.q_rot, q_bytes),
                        (&*kv.k, 0),
                        (&*kv.v, 0),
                        (&*s.attn_ctx, q_bytes),
                    ],
                    Some(&ap),
                    sz(c.num_kv_heads, slot_m.div_ceil(4)),
                    sz(32 * gqa, 1),
                );
            } else {
                dispatch_off(
                    enc,
                    &p.attn_flash_prefill_hd512,
                    &[
                        (&*s.q_rot, q_bytes),
                        (&*kv.k, 0),
                        (&*kv.v, 0),
                        (&*s.attn_ctx, q_bytes),
                    ],
                    Some(&ap),
                    sz(c.num_kv_heads, slot_m.div_ceil(2)),
                    sz(32 * gqa, 1),
                );
            }
        } else {
            dispatch_off(
                enc,
                &p.attn_decode,
                &[
                    (&*s.q_rot, q_bytes),
                    (&*kv.k, 0),
                    (&*kv.v, 0),
                    (&*s.attn_ctx, q_bytes),
                ],
                Some(&ap),
                sz(c.num_q_heads, slot_m),
                sz(128, 1),
            );
        }
    }

    /// Executes one lock-step decode step across `1..=8` active slots in ONE single
    /// `MTLCommandBuffer`, reading every weight matrix from unified DRAM **EXACTLY ONCE**
    /// across all slots while preserving bit-exact FP32 logits vs `batch=1`.
    pub fn step_batch_decode(
        slots: &mut [&mut Self],
        inputs: &[Gemma4BatchDecodeInput<'_>],
    ) -> Result<Vec<Gemma4BatchDecodeOutput>, String> {
        let b = slots.len();
        if b == 0 || b != inputs.len() {
            return Err("step_batch_decode: empty or mismatched slots/inputs".to_string());
        }
        if b == 1 {
            let inp = &inputs[0];
            return if inp.want_logits {
                Ok(vec![Gemma4BatchDecodeOutput::Logits(
                    slots[0].step_token_logits(inp.token_id, inp.ple_tok_row)?,
                )])
            } else {
                Ok(vec![Gemma4BatchDecodeOutput::Argmax(
                    slots[0].step_token_argmax(inp.token_id, inp.ple_tok_row)?,
                )])
            };
        }
        if b > MAX_BATCH_DECODE_TOKENS {
            return Err(format!(
                "step_batch_decode: batch size {b} exceeds max {MAX_BATCH_DECODE_TOKENS}"
            ));
        }

        let shared_ref = Arc::clone(&slots[0].shared);
        let c = &shared_ref.config;
        let vocab = c.vocab_size as u32;
        let ple_elems = c.num_layers * c.ple_dim;
        for (i, slot) in slots.iter_mut().enumerate() {
            if !Arc::ptr_eq(&slot.shared, &shared_ref) {
                return Err("step_batch_decode: slots do not share weights".to_string());
            }
            if inputs[i].token_id >= vocab {
                return Err(format!(
                    "token_id {} >= vocab {}",
                    inputs[i].token_id, vocab
                ));
            }
            let needed = slot.seq_pos + 1;
            if needed > c.max_seq_len {
                return Err(format!(
                    "seq_pos {needed} exceeds max_seq_len {}",
                    c.max_seq_len
                ));
            }
            slot.ensure_global_kv_capacity(needed)?;
            if c.ple_dim > 0 {
                let row = inputs[i]
                    .ple_tok_row
                    .ok_or_else(|| "step_batch_decode requires ple_tok_row".to_string())?;
                if row.len() != ple_elems {
                    return Err(format!("ple_tok_row len {} != {ple_elems}", row.len()));
                }
            }
        }
        slots[0].ensure_batch_logits_cap(b)?;

        let tok_ids: Vec<u32> = inputs.iter().map(|i| i.token_id).collect();
        write_slice(&slots[0].scratch.token_ids, 0, &tok_ids);
        if c.ple_dim > 0 {
            for (i, inp) in inputs.iter().enumerate() {
                if let Some(row) = inp.ple_tok_row {
                    write_slice(&slots[0].scratch.ple_tok, i * ple_elems, row);
                }
            }
        }

        let leader_ref: &Self = &*slots[0];
        leader_ref.run_enc("step batch decode", false, false, |enc| {
            let sh = &*leader_ref.shared;
            let (c, s, p) = (&sh.config, &leader_ref.scratch, &sh.psos);
            let bd = &p.kq.bd;

            // 1. Batched token embedding + layer-0 RMSNorm + PLE projection.
            let emb_p = [
                c.hidden_dim as u32,
                sh.token_embd.kind.blocks_per_row(c.hidden_dim) as u32,
                b as u32,
                c.arch_params.effective_embed_scale(c.hidden_dim).to_bits(),
            ];
            dispatch(
                enc,
                &p.embed[sh.token_embd.kind as usize],
                &[&*sh.token_embd.buf, &*s.token_ids, &*s.h],
                Some(&emb_p),
                sz(c.hidden_dim.div_ceil(256), b),
                sz(256, 1),
            );
            leader_ref.enc_norm(enc, &s.h, &sh.layers[0].attn_norm, &s.x_norm, b);
            if c.ple_dim > 0 {
                if let Some(ref proj) = sh.per_layer_model_proj {
                    leader_ref.enc_bd_gemv(enc, &s.h, proj, &s.ple_proj, Some(ple_elems), b);
                }
                if let Some(ref pn) = sh.per_layer_proj_norm {
                    let is2 = core::f32::consts::FRAC_1_SQRT_2;
                    let ple_p = [
                        c.num_layers as u32,
                        c.ple_dim as u32,
                        b as u32,
                        (c.rms_eps * c.hidden_dim as f32).to_bits(),
                        is2.to_bits(),
                        ((c.ple_dim as f32).sqrt() * is2).to_bits(),
                        0,
                        0,
                    ];
                    dispatch(
                        enc,
                        &p.ple_norm_add_fast,
                        &[&*s.ple_proj, &*s.ple_tok, &**pn, &*s.inp_ple],
                        Some(&ple_p),
                        sz(c.num_layers, b),
                        sz(256, 1),
                    );
                }
            }

            let use_post = c.arch_params.use_post_norms;
            for l in 0..c.num_layers {
                let ly = &sh.layers[l];
                let owns_kv = l < c.n_layer_kv;

                // 2. 1x Weight-Read Batched QKV across all B slots.
                if owns_kv
                    && ly.wq.kind == Gemma4QuantKind::Q4_0
                    && ly.wq.in_dim % 32 == 0
                    && ly
                        .wk
                        .as_ref()
                        .is_some_and(|k| k.kind == Gemma4QuantKind::Q4_0)
                    && ly
                        .wv
                        .as_ref()
                        .is_some_and(|v| v.kind == Gemma4QuantKind::Q4_0)
                {
                    if let (Some(wk), Some(wv)) = (&ly.wk, &ly.wv) {
                        let qp = [
                            ly.wq.in_dim as u32,
                            ly.wq.out_dim as u32,
                            wk.out_dim as u32,
                            (ly.wq.in_dim / 32) as u32,
                            b as u32,
                            0_u32,
                            0_u32,
                            0_u32,
                        ];
                        let total_rows = ly.wq.out_dim + 2 * wk.out_dim;
                        dispatch(
                            enc,
                            bd.qkv_q4_0.pick(b),
                            &[
                                &*s.x_norm,
                                &*ly.wq.buf,
                                &*wk.buf,
                                &*wv.buf,
                                &*s.q_cur,
                                &*s.k_cur,
                                &*s.v_cur,
                            ],
                            Some(&qp),
                            sz(total_rows.div_ceil(4), 1),
                            sz(32, 2),
                        );
                    }
                } else if owns_kv
                    && ly.wq.kind == Gemma4QuantKind::Q4K
                    && ly.wq.in_dim % 256 == 0
                    && ly
                        .wk
                        .as_ref()
                        .is_some_and(|k| k.kind == Gemma4QuantKind::Q4K)
                    && ly.wv.as_ref().is_some_and(|v| {
                        matches!(v.kind, Gemma4QuantKind::Q4K | Gemma4QuantKind::Q6K)
                    })
                {
                    if let (Some(wk), Some(wv)) = (&ly.wk, &ly.wv) {
                        let qp = [
                            ly.wq.in_dim as u32,
                            ly.wq.out_dim as u32,
                            wk.out_dim as u32,
                            (ly.wq.in_dim / 256) as u32,
                            b as u32,
                            u32::from(wv.kind == Gemma4QuantKind::Q6K),
                            0_u32,
                            0_u32,
                        ];
                        let total_rows = ly.wq.out_dim + 2 * wk.out_dim;
                        dispatch(
                            enc,
                            bd.qkv_q4k_mixed.pick(b),
                            &[
                                &*s.x_norm,
                                &*ly.wq.buf,
                                &*wk.buf,
                                &*wv.buf,
                                &*s.q_cur,
                                &*s.k_cur,
                                &*s.v_cur,
                            ],
                            Some(&qp),
                            sz(total_rows.div_ceil(4), 1),
                            sz(32, 4),
                        );
                    }
                } else {
                    leader_ref.enc_bd_gemv(enc, &s.x_norm, &ly.wq, &s.q_cur, None, b);
                    if owns_kv {
                        if let Some(ref wk) = ly.wk {
                            leader_ref.enc_bd_gemv(enc, &s.x_norm, wk, &s.k_cur, None, b);
                        }
                        if let Some(ref wv) = ly.wv {
                            leader_ref.enc_bd_gemv(enc, &s.x_norm, wv, &s.v_cur, None, b);
                        }
                    }
                }

                // 3. Per-slot RoPE + KV Store + Grouped Split-KV Attention into each slot's private KV!
                for (si, slot) in slots.iter().enumerate() {
                    leader_ref.enc_slot_qkv_and_attn(enc, slot, l, si, 1, false);
                }

                // 4. 1x Weight-Read Batched O-proj + Fused ResAdd+NextNorm + FFN + PLE.
                leader_ref.enc_bd_gemv(enc, &s.attn_ctx, &ly.wo, &s.branch, None, b);
                leader_ref.enc_res_add_next_norm(
                    enc,
                    &ly.post_attention_norm,
                    &ly.ffn_norm,
                    b,
                    1.0,
                    use_post,
                );
                leader_ref.enc_bd_ffn_geglu(
                    enc,
                    &s.x_norm,
                    &ly.ffn_gate,
                    &ly.ffn_up,
                    &s.ffn_mid,
                    b,
                );
                leader_ref.enc_bd_gemv(enc, &s.ffn_mid, &ly.ffn_down, &s.branch, None, b);

                let has_ple = c.ple_dim > 0
                    && ly.inp_gate.is_some()
                    && ly.proj.is_some()
                    && ly.post_norm.is_some();
                let next_norm_w: Buf<'_> = if l + 1 < c.num_layers {
                    &*sh.layers[l + 1].attn_norm
                } else {
                    &*sh.output_norm
                };

                if has_ple {
                    leader_ref.enc_res_add(enc, &ly.post_ffw_norm, b, 1.0, use_post);
                    if let (Some(ig), Some(pr), Some(pn)) = (&ly.inp_gate, &ly.proj, &ly.post_norm)
                    {
                        if ig.kind == Gemma4QuantKind::Q4_0 && ig.in_dim % 32 == 0 {
                            let pg_p = [
                                ig.in_dim as u32,
                                c.ple_dim as u32,
                                (ig.in_dim / 32) as u32,
                                (l * c.ple_dim) as u32,
                                ple_elems as u32,
                                b as u32,
                                0_u32,
                                0_u32,
                            ];
                            dispatch(
                                enc,
                                bd.ple_gate_mul_q4_0.pick(b),
                                &[&*s.h, &*ig.buf, &*s.inp_ple, &*s.ple_gate],
                                Some(&pg_p),
                                sz(c.ple_dim.div_ceil(4), 1),
                                sz(32, 2),
                            );
                        } else {
                            leader_ref.enc_bd_gemv(enc, &s.h, ig, &s.ple_gate, None, b);
                            let pg_p = [c.ple_dim as u32, c.num_layers as u32, l as u32, b as u32];
                            let bp: [Buf<'_>; 2] = [&*s.ple_gate, &*s.inp_ple];
                            k1(
                                enc,
                                &p.geglu_mul_ple,
                                &bp,
                                &pg_p,
                                (c.ple_dim.div_ceil(256), b),
                                256,
                            );
                        }
                        leader_ref.enc_bd_gemv(enc, &s.ple_gate, pr, &s.branch, None, b);
                        leader_ref.enc_res_add_next_norm(
                            enc,
                            pn,
                            next_norm_w,
                            b,
                            ly.layer_output_scale,
                            true,
                        );
                    }
                } else {
                    leader_ref.enc_res_add_next_norm(
                        enc,
                        &ly.post_ffw_norm,
                        next_norm_w,
                        b,
                        ly.layer_output_scale,
                        use_post,
                    );
                }
            }

            // 5. 1x Weight-Read Batched LM Head + per-slot softcap/argmax.
            let head = sh.output_head.as_ref().unwrap_or(&sh.token_embd);
            leader_ref.enc_bd_gemv(enc, &s.x_norm, head, &s.batch_logits, None, b);
            for (si, inp) in inputs.iter().enumerate() {
                let log_off = si * c.vocab_size * 4;
                if inp.want_logits && c.final_logit_softcapping > 0.0 {
                    let sp = [vocab, c.final_logit_softcapping.to_bits(), 0, 0];
                    dispatch_off(
                        enc,
                        &p.softcap,
                        &[(&*s.batch_logits, log_off)],
                        Some(&sp),
                        sz(c.vocab_size.div_ceil(256), 1),
                        sz(256, 1),
                    );
                }
                if !inp.want_logits {
                    let vp = [vocab, 0, 0, 0];
                    dispatch_off(
                        enc,
                        &p.argmax_stage1,
                        &[
                            (&*s.batch_logits, log_off),
                            (&*s.argmax_s1_vals, 0),
                            (&*s.argmax_s1_idxs, 0),
                        ],
                        Some(&vp),
                        sz(256, 1),
                        sz(256, 1),
                    );
                    dispatch_off::<[u32; 4]>(
                        enc,
                        &p.argmax_stage2,
                        &[
                            (&*s.argmax_s1_vals, 0),
                            (&*s.argmax_s1_idxs, 0),
                            (&*s.argmax_out, si * 4),
                        ],
                        None,
                        sz(1, 1),
                        sz(256, 1),
                    );
                }
            }
        })?;

        let mut results = Vec::with_capacity(b);
        let vocab_sz = c.vocab_size;
        for (si, inp) in inputs.iter().enumerate() {
            if inp.want_logits {
                // SAFETY: `batch_logits` is StorageModeShared with >= b * vocab_sz floats and GPU idle.
                let slice = unsafe {
                    core::slice::from_raw_parts(
                        slots[0]
                            .scratch
                            .batch_logits
                            .contents()
                            .as_ptr()
                            .cast::<f32>()
                            .add(si * vocab_sz),
                        vocab_sz,
                    )
                };
                results.push(Gemma4BatchDecodeOutput::Logits(slice.to_vec()));
            } else {
                // SAFETY: `argmax_out` is StorageModeShared with >= MAX_BATCH_DECODE_TOKENS u32s.
                let id = unsafe {
                    *slots[0]
                        .scratch
                        .argmax_out
                        .contents()
                        .as_ptr()
                        .cast::<u32>()
                        .add(si)
                };
                results.push(Gemma4BatchDecodeOutput::Argmax(id));
            }
        }
        for slot in slots.iter_mut() {
            slot.seq_pos += 1;
        }
        Ok(results)
    }

    /// Coalesced multi-slot batched prefill: concatenates `1..=N` slots' prompt segments
    /// (auto-chunked to `<= GEMMA4_MAX_PREFILL_BATCH` tokens per Metal CB), executing all linear
    /// projections ONCE via Metal 4 NAX / `simdgroup_half8x8` GEMM and writing each slot's
    /// attention & KV into its own private `kv_caches`.
    pub fn prefill_batch_segments(
        slots: &mut [&mut Self],
        items: &[Gemma4BatchPrefillItem<'_>],
    ) -> Result<(), String> {
        let b = slots.len();
        if b == 0 || b != items.len() {
            return Err("prefill_batch_segments: empty or mismatched slots/items".to_string());
        }
        if b == 1 {
            return slots[0].prefill_tokens_segment(items[0].token_ids, items[0].ple_tok_rows);
        }
        let shared_ref = Arc::clone(&slots[0].shared);
        let c = &shared_ref.config;
        let vocab = c.vocab_size as u32;
        let active_layers = c.n_layer_kv;
        let active_ple_elems = active_layers * c.ple_dim;
        let full_ple_elems = c.num_layers * c.ple_dim;
        let mut per_slot_ple_stride = vec![0_usize; b];

        for (i, slot) in slots.iter_mut().enumerate() {
            if !Arc::ptr_eq(&slot.shared, &shared_ref) {
                return Err("prefill_batch_segments: slots do not share weights".to_string());
            }
            let toks = items[i].token_ids;
            if let Some(&bad) = toks.iter().find(|&&t| t >= vocab) {
                return Err(format!("token_id {bad} >= vocab {vocab}"));
            }
            let needed = slot.seq_pos + toks.len();
            if needed > c.max_seq_len {
                return Err(format!(
                    "seq_pos {needed} exceeds max_seq_len {}",
                    c.max_seq_len
                ));
            }
            slot.ensure_global_kv_capacity(needed)?;
            if c.ple_dim > 0 {
                let got = items[i].ple_tok_rows.map_or(0, <[f32]>::len);
                if got == toks.len() * active_ple_elems {
                    per_slot_ple_stride[i] = active_ple_elems;
                } else if got == toks.len() * full_ple_elems {
                    per_slot_ple_stride[i] = full_ple_elems;
                } else {
                    return Err(format!(
                        "ple_tok_rows len {got} != {} or {}",
                        toks.len() * active_ple_elems,
                        toks.len() * full_ple_elems
                    ));
                }
            }
        }

        // Advance all slots in synchronized micro-chunks whose total token count <= 256.
        let mut cursors = vec![0_usize; b];

        loop {
            let mut rem_total = 0_usize;
            for i in 0..b {
                rem_total += items[i].token_ids.len() - cursors[i];
            }
            if rem_total == 0 {
                break;
            }
            // Pick slices for this micro-chunk summing to <= GEMMA4_MAX_PREFILL_BATCH (256).
            let mut slice_lens = vec![0_usize; b];
            let mut m_total = 0_usize;
            if rem_total <= GEMMA4_MAX_PREFILL_BATCH {
                for i in 0..b {
                    let r = items[i].token_ids.len() - cursors[i];
                    slice_lens[i] = r;
                    m_total += r;
                }
            } else {
                let active_cnt = (0..b)
                    .filter(|&i| cursors[i] < items[i].token_ids.len())
                    .count()
                    .max(1);
                let fair = (GEMMA4_MAX_PREFILL_BATCH / active_cnt).max(1);
                for i in 0..b {
                    let r = items[i].token_ids.len() - cursors[i];
                    let take = r.min(fair).min(GEMMA4_MAX_PREFILL_BATCH - m_total);
                    slice_lens[i] = take;
                    m_total += take;
                }
                for i in 0..b {
                    if m_total >= GEMMA4_MAX_PREFILL_BATCH {
                        break;
                    }
                    let extra = (items[i].token_ids.len() - cursors[i] - slice_lens[i])
                        .min(GEMMA4_MAX_PREFILL_BATCH - m_total);
                    slice_lens[i] += extra;
                    m_total += extra;
                }
            }

            let mut flat_toks = Vec::with_capacity(m_total);
            let mut offsets = vec![0_usize; b];
            for i in 0..b {
                offsets[i] = flat_toks.len();
                let cur = cursors[i];
                flat_toks.extend_from_slice(&items[i].token_ids[cur..cur + slice_lens[i]]);
            }
            write_slice(&slots[0].scratch.token_ids, 0, &flat_toks);

            if c.ple_dim > 0 {
                let mut dst_tok = 0_usize;
                for i in 0..b {
                    if slice_lens[i] == 0 {
                        continue;
                    }
                    if let Some(ple_all) = items[i].ple_tok_rows {
                        let cur = cursors[i];
                        let stride = per_slot_ple_stride[i];
                        for t in 0..slice_lens[i] {
                            let src_off = (cur + t) * stride;
                            write_slice(
                                &slots[0].scratch.ple_tok,
                                dst_tok * active_ple_elems,
                                &ple_all[src_off..src_off + active_ple_elems],
                            );
                            dst_tok += 1;
                        }
                    }
                }
            }

            let leader_ref: &Self = &*slots[0];
            leader_ref.run_enc("prefill batch segments", false, false, |enc| {
                let sh = &*leader_ref.shared;
                let (c, s, p) = (&sh.config, &leader_ref.scratch, &sh.psos);
                let emb_p = [
                    c.hidden_dim as u32,
                    sh.token_embd.kind.blocks_per_row(c.hidden_dim) as u32,
                    m_total as u32,
                    c.arch_params.effective_embed_scale(c.hidden_dim).to_bits(),
                ];
                dispatch(
                    enc,
                    &p.embed[sh.token_embd.kind as usize],
                    &[&*sh.token_embd.buf, &*s.token_ids, &*s.h],
                    Some(&emb_p),
                    sz(c.hidden_dim.div_ceil(256), m_total),
                    sz(256, 1),
                );
                leader_ref.enc_norm(enc, &s.h, &sh.layers[0].attn_norm, &s.x_norm, m_total);
                let need_ple = c.ple_dim > 0 && active_layers > 1;
                if need_ple {
                    if let Some(ref proj) = sh.per_layer_model_proj {
                        leader_ref.enc_gemv(
                            enc,
                            &s.h,
                            proj,
                            &s.ple_proj,
                            Some(active_ple_elems),
                            m_total,
                        );
                    }
                    if let Some(ref pn) = sh.per_layer_proj_norm {
                        let is2 = core::f32::consts::FRAC_1_SQRT_2;
                        let ple_p = [
                            active_layers as u32,
                            c.ple_dim as u32,
                            m_total as u32,
                            (c.rms_eps * c.hidden_dim as f32).to_bits(),
                            is2.to_bits(),
                            ((c.ple_dim as f32).sqrt() * is2).to_bits(),
                            0,
                            0,
                        ];
                        dispatch(
                            enc,
                            &p.ple_norm_add_fast,
                            &[&*s.ple_proj, &*s.ple_tok, &**pn, &*s.inp_ple],
                            Some(&ple_p),
                            sz(active_layers, m_total),
                            sz(256, 1),
                        );
                    }
                }

                let use_post = c.arch_params.use_post_norms;
                for l in 0..active_layers {
                    let ly = &sh.layers[l];
                    let owns_kv = l < c.n_layer_kv;
                    let last_kv_only = l + 1 == active_layers;
                    if last_kv_only {
                        if owns_kv {
                            if let Some(ref wk) = ly.wk {
                                leader_ref.enc_gemv(enc, &s.x_norm, wk, &s.k_cur, None, m_total);
                            }
                            if let Some(ref wv) = ly.wv {
                                leader_ref.enc_gemv(enc, &s.x_norm, wv, &s.v_cur, None, m_total);
                            }
                        }
                    } else {
                        leader_ref.enc_gemv(enc, &s.x_norm, &ly.wq, &s.q_cur, None, m_total);
                        if owns_kv {
                            if let Some(ref wk) = ly.wk {
                                leader_ref.enc_gemv(enc, &s.x_norm, wk, &s.k_cur, None, m_total);
                            }
                            if let Some(ref wv) = ly.wv {
                                leader_ref.enc_gemv(enc, &s.x_norm, wv, &s.v_cur, None, m_total);
                            }
                        }
                    }

                    for (si, slot) in slots.iter().enumerate() {
                        if slice_lens[si] > 0 {
                            leader_ref.enc_slot_qkv_and_attn(
                                enc,
                                slot,
                                l,
                                offsets[si],
                                slice_lens[si],
                                last_kv_only,
                            );
                        }
                    }
                    if last_kv_only {
                        break;
                    }

                    leader_ref.enc_gemv(enc, &s.attn_ctx, &ly.wo, &s.branch, None, m_total);
                    leader_ref.enc_res_add_next_norm(
                        enc,
                        &ly.post_attention_norm,
                        &ly.ffn_norm,
                        m_total,
                        1.0,
                        use_post,
                    );
                    leader_ref.enc_ffn_geglu(
                        enc,
                        &s.x_norm,
                        &ly.ffn_gate,
                        &ly.ffn_up,
                        &s.ffn_mid,
                        m_total,
                        false,
                    );
                    leader_ref.enc_gemv(enc, &s.ffn_mid, &ly.ffn_down, &s.branch, None, m_total);

                    let has_ple = c.ple_dim > 0
                        && ly.inp_gate.is_some()
                        && ly.proj.is_some()
                        && ly.post_norm.is_some();
                    let next_norm_w: Buf<'_> = &*sh.layers[l + 1].attn_norm;
                    if has_ple {
                        leader_ref.enc_res_add(enc, &ly.post_ffw_norm, m_total, 1.0, use_post);
                        if let (Some(ig), Some(pr), Some(pn)) =
                            (&ly.inp_gate, &ly.proj, &ly.post_norm)
                        {
                            leader_ref.enc_gemv(enc, &s.h, ig, &s.ple_gate, None, m_total);
                            let pg_p = [
                                c.ple_dim as u32,
                                active_layers as u32,
                                l as u32,
                                m_total as u32,
                            ];
                            let bp: [Buf<'_>; 2] = [&*s.ple_gate, &*s.inp_ple];
                            k1(
                                enc,
                                &p.geglu_mul_ple,
                                &bp,
                                &pg_p,
                                (c.ple_dim.div_ceil(256), m_total),
                                256,
                            );
                            leader_ref.enc_gemv(enc, &s.ple_gate, pr, &s.branch, None, m_total);
                            leader_ref.enc_res_add_next_norm(
                                enc,
                                pn,
                                next_norm_w,
                                m_total,
                                ly.layer_output_scale,
                                true,
                            );
                        }
                    } else {
                        leader_ref.enc_res_add_next_norm(
                            enc,
                            &ly.post_ffw_norm,
                            next_norm_w,
                            m_total,
                            ly.layer_output_scale,
                            use_post,
                        );
                    }
                }
            })?;

            for i in 0..b {
                cursors[i] += slice_lens[i];
                slots[i].seq_pos += slice_lens[i];
            }
        }
        Ok(())
    }
}

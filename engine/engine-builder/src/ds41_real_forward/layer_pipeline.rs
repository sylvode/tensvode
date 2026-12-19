//! DeepSeek-V4.1 40-layer Metal 4 NAX / CUDA / host execution loop.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_quant_ops::{DS41_INIT_PRE_MIX, ds_hc_compute_coeffs_validated, hc_post_comb, hc_pre};

use super::Ds41RealEngine;
use super::math_kernels::*;
use super::session_kv::*;
use crate::ds41_engram_io::EngramDoubleBufferPrefetcher;
use crate::ds41_real_metal::{DS41_VERIFY_MAX_BATCH, Ds41DecodePipe, Ds41VerifyPipe};
use crate::ds41_real_weights::{Ds41ExpertWeights, Ds41LayerFixedWeights};

impl Ds41RealEngine {
    #[allow(clippy::type_complexity, clippy::too_many_lines)]
    pub(crate) fn forward_layers_impl(
        &self,
        input_ids: &[u32],
        start_pos: usize,
        layer_range: std::ops::Range<usize>,
        session: &mut Ds41SessionState,
        finish_lm_head: bool,
        capture_target_layers: bool,
    ) -> CoreResult<(
        Vec<Vec<f32>>,
        Vec<[f32; 4]>,
        Option<Vec<Vec<f32>>>,
        Vec<Vec<f32>>,
    )> {
        let seqlen = input_ids.len();
        let dim = self.cfg.hidden_size;
        let hc = self.cfg.hc_mult;
        let engram_hashes = self.compute_engram_hashes(
            input_ids,
            &mut session.engram_state,
            session.step_engram_recorder.as_mut(),
        );

        let mut h_streams: Vec<Vec<f32>> = Vec::with_capacity(seqlen);
        for &tid in input_ids {
            let emb = self.weights.read_embed_row(tid)?;
            let mut expanded = Vec::with_capacity(hc * dim);
            for _ in 0..hc {
                expanded.extend_from_slice(&emb);
            }
            h_streams.push(expanded);
        }
        let mut pre_mixes: Vec<[f32; 4]> = vec![DS41_INIT_PRE_MIX; seqlen];
        let mut shared = SharedAttnFrame::default();
        let has_image = input_ids.contains(&self.cfg.image_token_id);

        // Uninterrupted 40-layer pipelined Metal `Ds41VerifyPipe` for BOTH `M=1` (+24% faster by
        // staying resident across all 8 `kv_source`/`index_source` layers with concurrent MoE),
        // batched speculative `M=2..8`, AND chunked GPU prefill (`start_pos >= 0`, `seqlen <= win`)
        // keeping RoPE, 4-stream HC, Sparse Attention, and Dedup MoE strictly on GPU!
        let m1_legacy_pipe = std::env::var_os("TV_DS41_M1_LEGACY_PIPE").is_some();
        let use_gpu_pipe = seqlen == 1
            && start_pos > 0
            && self.is_gpu_pipe_enabled()
            && (has_image || m1_legacy_pipe);
        let use_verify_pipe = (1..=DS41_VERIFY_MAX_BATCH).contains(&seqlen)
            && seqlen <= self.cfg.sliding_window
            && self.is_gpu_pipe_enabled()
            && !has_image
            && !(seqlen == 1 && m1_legacy_pipe);
        let half_rd = self.swa_inv_freqs.len();
        let swa_sincos: Vec<(f32, f32)> = if use_gpu_pipe || use_verify_pipe {
            let mut flat = Vec::with_capacity(seqlen * half_rd);
            for m in 0..seqlen {
                for (s, c) in precompute_rope_sincos(start_pos + m, &self.swa_inv_freqs) {
                    flat.push((s as f32, c as f32));
                }
            }
            flat
        } else {
            Vec::new()
        };
        let comp_sincos: Vec<(f32, f32)> = if use_gpu_pipe || use_verify_pipe {
            let mut flat = Vec::with_capacity(seqlen * half_rd);
            for m in 0..seqlen {
                for (s, c) in precompute_rope_sincos(start_pos + m, &self.compress_inv_freqs) {
                    flat.push((s as f32, c as f32));
                }
            }
            flat
        } else {
            Vec::new()
        };
        let max_q_out = self.cfg.num_attention_heads * self.cfg.head_dim;
        let max_mid = self
            .cfg
            .q_lora_rank
            .max(self.cfg.o_groups * self.cfg.o_lora_rank)
            .max(dim);
        let max_inter = self
            .cfg
            .moe_intermediate_size
            .saturating_mul(self.cfg.n_shared_experts.max(1))
            .max(self.cfg.moe_intermediate_size);
        let max_routed_plus_shared = self.cfg.num_experts_per_tok + 1;
        let max_experts = self.cfg.n_routed_experts.max(16);
        let max_comp_idxs = self.cfg.index_topk.max(16);
        let max_vocab = if finish_lm_head {
            self.cfg.vocab_size
        } else {
            0
        };
        let scoring_mode: u32 = match self.cfg.scoring_func.as_str() {
            "sigmoid" => 1,
            "softmax" => 2,
            _ => 0,
        };
        let gate_inv_temp = 1.0_f32 / self.cfg.gate_temp.max(1e-6);

        // Pre-identify active Engram layers in `layer_range` and prefetch their SSD rows at `t = 0`
        // concurrently while the GPU runs earlier layers (0.00 ms Engram I/O stall!).
        let mut prefetch_targets: Vec<(usize, usize)> = Vec::new();
        for lid in layer_range.clone() {
            if let Some(eng_idx) = self.cfg.engram_layer_index(lid)
                && self.weights.has_engram_layer(lid)
                && input_ids.iter().any(|&tid| tid != self.cfg.image_token_id)
            {
                prefetch_targets.push((lid, eng_idx));
            }
        }

        let mut pipe: Option<Ds41DecodePipe> = None;
        let mut vpipe: Option<Ds41VerifyPipe> = None;
        let mut prev_experts: Vec<Arc<Ds41ExpertWeights>> = Vec::new();
        let mut prev_lw: Option<Arc<Ds41LayerFixedWeights>> = None;
        let mut main_hiddens: Vec<Vec<f32>> =
            if capture_target_layers && !self.cfg.dspark_target_layer_ids.is_empty() {
                vec![Vec::with_capacity(self.cfg.dspark_target_layer_ids.len() * dim); seqlen]
            } else {
                Vec::new()
            };

        std::thread::scope(|scope| -> CoreResult<()> {
            // Double-buffered ping-pong Phase A prefetcher (`Slot 0` = L1, `Slot 1` = L14):
            // issues 16 KiB Direct-I/O coalesced SSD reads + lock-free BLAKE3 Merkle verification
            // concurrently at `t = 0` while the GPU runs Layer 0 and Layers 2..13!
            let mut engram_prefetch = EngramDoubleBufferPrefetcher::empty();
            for (slot_idx, &(lid, eng_idx)) in prefetch_targets.iter().enumerate().take(2) {
                let hashes_ref = &engram_hashes;
                let img_tok = self.cfg.image_token_id;
                let head_dim = self.cfg.engram_head_dim;
                engram_prefetch.spawn_slot(slot_idx, lid, scope, move || {
                    // Coalesce all `M × 24` rows across the batch into ONE QD16 Direct-I/O gather!
                    let mut flat_ids = Vec::new();
                    let mut spans: Vec<Option<(usize, usize)>> = Vec::with_capacity(seqlen);
                    for (t, &tid) in input_ids.iter().enumerate() {
                        if tid != img_tok {
                            let start = flat_ids.len();
                            flat_ids.extend_from_slice(&hashes_ref[t][eng_idx]);
                            spans.push(Some((start, flat_ids.len())));
                        } else {
                            spans.push(None);
                        }
                    }
                    let gathered = if flat_ids.is_empty() {
                        Vec::new()
                    } else {
                        self.weights.gather_engram_rows(lid, &flat_ids)?
                    };
                    let mut rows_per_tok = Vec::with_capacity(seqlen);
                    for span in spans {
                        if let Some((s, e)) = span {
                            rows_per_tok.push(Some(gathered[s * head_dim..e * head_dim].to_vec()));
                        } else {
                            rows_per_tok.push(None);
                        }
                    }
                    Ok(rows_per_tok)
                });
            }

            for layer_id in layer_range {
                let lw = self.weights.load_layer_fixed(layer_id)?;
                let prof_layer = (std::env::var_os("TV_DS41_PROFILE_ALL_LAYERS").is_some()
                    || (std::env::var_os("TV_DS41_PROFILE_LAYER").is_some() && layer_id == 0))
                    && start_pos > 0;

                // Optional Engram SSD lookup (already prefetched at `t = 0`) + 4-stream gated injection.
                if let Some(eng_idx) = self.cfg.engram_layer_index(layer_id)
                    && let Some(ref eng_w) = lw.engram
                {
                    if let Some(mut p) = pipe.take() {
                        let (h4, pm) = p.sync_read_state()?;
                        h_streams[0] = h4;
                        pre_mixes[0] = pm;
                        prev_experts.clear();
                        prev_lw = None;
                    }
                    if let Some(mut vp) = vpipe.take() {
                        let (hs, pms) = vp.sync_read_state()?;
                        h_streams = hs;
                        pre_mixes = pms;
                        prev_experts.clear();
                        prev_lw = None;
                    }
                    let prefetched = engram_prefetch.take_ready(layer_id)?;
                    if let Some(ref batch_rows) = prefetched {
                        self.apply_engram_batch_with_rows(batch_rows, eng_w, &mut h_streams)?;
                    } else {
                        for t in 0..seqlen {
                            if input_ids[t] != self.cfg.image_token_id {
                                self.apply_engram_token(
                                    layer_id,
                                    &engram_hashes[t][eng_idx],
                                    eng_w,
                                    &mut h_streams[t],
                                )?;
                            }
                        }
                    }
                }

                // Capture DSpark target-layer attention inputs (`h.mean(dim=2)` AFTER Engram, BEFORE attention).
                if capture_target_layers && self.cfg.dspark_target_layer_ids.contains(&layer_id) {
                    if let Some(ref mut p) = pipe {
                        let (h4, pm) = p.sync_read_state()?;
                        h_streams[0] = h4;
                        pre_mixes[0] = pm;
                        prev_experts.clear();
                        prev_lw = None;
                    }
                    if let Some(ref mut vp) = vpipe {
                        let (hs, pms) = vp.sync_read_state()?;
                        h_streams = hs;
                        pre_mixes = pms;
                        prev_experts.clear();
                        prev_lw = None;
                    }
                    let inv_hc = 1.0_f32 / (hc as f32);
                    for t in 0..seqlen {
                        for d in 0..dim {
                            let mut s = 0.0_f32;
                            for c in 0..hc {
                                s += h_streams[t][c * dim + d];
                            }
                            main_hiddens[t].push(bf16_round(s * inv_hc));
                        }
                    }
                }

                // Fast path A: `M = 1` 1-sync-per-layer pipelined GPU decode.
                let pipe_eligible = use_gpu_pipe
                    && !self.cfg.is_kv_source(layer_id)
                    && !self.cfg.is_index_source(layer_id);
                if pipe_eligible {
                    if pipe.is_none() {
                        pipe = Ds41DecodePipe::try_begin(
                            &h_streams[0],
                            &pre_mixes[0],
                            dim,
                            max_q_out,
                            max_q_out,
                            max_mid,
                            max_inter,
                            max_routed_plus_shared,
                            max_experts,
                            max_comp_idxs,
                            max_vocab,
                        )
                        .transpose()?;
                    }
                    if let Some(ref mut p) = pipe {
                        let t_p0 = Instant::now();
                        let win = self.cfg.sliding_window;
                        let win_bytes = win * self.cfg.head_dim * 4;
                        let _ = session.ensure_window_kv(layer_id, win_bytes)?;
                        let Some(window_kv_buf) = session.window_kv.get(&layer_id) else {
                            return Err(CoreError::InvalidLayout("window_kv"));
                        };
                        let ratio = self.cfg.compress_ratio_for(layer_id);
                        let sincos = if ratio > 0 { &comp_sincos } else { &swa_sincos };
                        let (comp_packed, comp_scales, comp_len, comp_idxs, comp_offset) =
                            if ratio > 0 {
                                let kv_src = shared.active_kv_source.unwrap_or(layer_id);
                                let cc = session.compress_kv.get(&kv_src);
                                (
                                    cc.map(|c| &c.packed),
                                    cc.map(|c| &c.scales),
                                    cc.map_or(0, PackedCompressKvCache::len),
                                    shared.topk_idxs.first().map_or(&[][..], Vec::as_slice),
                                    self.cfg.sliding_window as i32,
                                )
                            } else {
                                (None, None, 0, &[][..], 0)
                            };
                        let window_slot = start_pos % win;
                        let win_valid = (start_pos + 1).min(win);
                        let is_img = input_ids[0] == self.cfg.image_token_id;
                        if let Some(route_res) = p.try_run_layer_attn_through_gate(
                            &lw,
                            window_kv_buf,
                            window_slot,
                            win_valid,
                            comp_packed,
                            comp_scales,
                            comp_idxs,
                            comp_offset,
                            comp_len,
                            sincos,
                            self.cfg.num_attention_heads,
                            self.cfg.head_dim,
                            self.cfg.o_groups,
                            self.cfg.o_lora_rank,
                            is_img,
                            self.cfg.n_routed_experts,
                            self.cfg.num_experts_per_tok,
                            gate_inv_temp,
                            self.cfg.routed_scaling_factor,
                            scoring_mode,
                            self.cfg.norm_topk_prob,
                            self.cfg.rms_norm_eps,
                        ) {
                            let (expert_ids, route_weights) = route_res?;
                            let attn_gate_us = t_p0.elapsed().as_secs_f64() * 1e6;
                            prev_experts.clear();
                            prev_lw = None;

                            let t_e0 = Instant::now();
                            let experts = self
                                .weights
                                .load_routed_experts_batch(layer_id, &expert_ids)?;
                            let routed_refs: Vec<(&Ds41ExpertWeights, f32)> = experts
                                .iter()
                                .zip(route_weights.iter())
                                .map(|(arc, &rw)| (arc.as_ref(), rw))
                                .collect();
                            if let Some(enc_res) = p.try_encode_layer_moe_and_hc_post(
                                &routed_refs,
                                &lw.shared_w1,
                                &lw.shared_w2,
                                &lw.shared_w3,
                                self.cfg.swiglu_limit,
                            ) {
                                enc_res?;
                                prev_experts = experts;
                                prev_lw = Some(lw);
                                if prof_layer {
                                    let moe_q_us = t_e0.elapsed().as_secs_f64() * 1e6;
                                    eprintln!(
                                        "PROFILE_L{layer_id}_PIPE pos={start_pos}: attn_to_gate={attn_gate_us:.0}us load_and_queue_moe={moe_q_us:.0}us"
                                    );
                                }
                                continue;
                            }

                            let normed_x = p.read_normed_x()?;
                            let (h4_post_attn, _) = p.sync_read_state()?;
                            pipe = None;
                            let ffn_coeffs =
                                ds_hc_compute_coeffs_validated(&h4_post_attn, &lw.hc_ffn)?;
                            let mut moe_out = vec![0.0_f32; dim];
                            for (exp, &rw) in experts.iter().zip(route_weights.iter()) {
                                let out = self.run_expert_swiglu(
                                    &normed_x,
                                    &exp.w1,
                                    &exp.w2,
                                    &exp.w3,
                                    Some(rw),
                                )?;
                                for d in 0..dim {
                                    moe_out[d] += out[d];
                                }
                            }
                            let shared_out = self.run_expert_swiglu(
                                &normed_x,
                                &lw.shared_w1,
                                &lw.shared_w2,
                                &lw.shared_w3,
                                None,
                            )?;
                            for d in 0..dim {
                                moe_out[d] = bf16_round(moe_out[d] + shared_out[d]);
                            }
                            let updated = hc_post_comb(
                                &h4_post_attn,
                                &moe_out,
                                &ffn_coeffs.post,
                                &ffn_coeffs.comb,
                                dim,
                            )?;
                            h_streams[0] = updated.into_iter().map(bf16_round).collect();
                            pre_mixes[0] = ffn_coeffs.pre;
                            continue;
                        }
                    }
                }

                // Fast path B: Batched `M = 2..=8` Metal 4 NAX + Multi-Token Expert-Deduplicated Verify Pipe!
                // Phase 2E keeps `vpipe` ALIVE across ALL 40 layers including the 8 `kv_source`/`index_source`
                // layers (`L2, L8, L14, L20, L24, L28, L32, L36`), overlapping MoE across every boundary!
                if use_verify_pipe {
                    if vpipe.is_none() {
                        let mut h4_flat = Vec::with_capacity(seqlen * hc * dim);
                        for hs in &h_streams {
                            h4_flat.extend_from_slice(hs);
                        }
                        vpipe = Ds41VerifyPipe::try_begin(
                            &h4_flat,
                            &pre_mixes,
                            seqlen,
                            dim,
                            max_q_out,
                            max_mid,
                            max_inter,
                            max_experts,
                            max_comp_idxs,
                            max_vocab,
                        )
                        .transpose()?;
                    }
                    if let Some(ref mut vp) = vpipe {
                        let t_v0 = Instant::now();
                        let win = self.cfg.sliding_window;
                        let hd = self.cfg.head_dim;
                        let win_bytes = win * hd * 4;
                        let _ = session.ensure_window_kv(layer_id, win_bytes)?;
                        let ratio = self.cfg.compress_ratio_for(layer_id);
                        let sincos_flat = if ratio > 0 { &comp_sincos } else { &swa_sincos };
                        let is_src_layer =
                            self.cfg.is_kv_source(layer_id) || self.cfg.is_index_source(layer_id);

                        let dedup_opt = if is_src_layer {
                            let need_comp = ratio > 0
                                && self.cfg.is_kv_source(layer_id)
                                && lw.compressor.is_some();
                            let need_idx = ratio > 0
                                && self.cfg.is_index_source(layer_id)
                                && lw.indexer.is_some()
                                && (start_pos + seqlen) / ratio > 0;
                            let Some(window_kv_buf) = session.window_kv.get(&layer_id) else {
                                return Err(CoreError::InvalidLayout("window_kv"));
                            };
                            if let Some(pre_res) = vp.try_run_layer_source_qkv_and_precomp(
                                &lw,
                                window_kv_buf,
                                win,
                                start_pos,
                                sincos_flat,
                                half_rd,
                                self.cfg.num_attention_heads,
                                hd,
                                self.cfg.o_groups,
                                self.cfg.o_lora_rank,
                                self.cfg.n_routed_experts,
                                self.cfg.num_experts_per_tok,
                                gate_inv_temp,
                                self.cfg.routed_scaling_factor,
                                scoring_mode,
                                self.cfg.norm_topk_prob,
                                self.cfg.rms_norm_eps,
                                need_comp,
                                ratio,
                                need_idx,
                            ) {
                                let pre_out = pre_res?;
                                prev_experts.clear();
                                prev_lw = None;

                                let precomp = PrecomputedHostAttn {
                                    comp_kvs: pre_out.comp_kvs,
                                    comp_scores: pre_out.comp_gates.map(|raw| {
                                        raw.into_iter()
                                            .map(|s_raw| {
                                                if s_raw.len() == 1 {
                                                    vec![s_raw[0]; hd]
                                                } else {
                                                    s_raw
                                                }
                                            })
                                            .collect()
                                    }),
                                    idx_q: pre_out.idx_q,
                                    idx_w_proj: pre_out.idx_w_proj,
                                };
                                let (comp_kv_src, comp_idxs_all): (Option<usize>, Vec<Vec<i32>>) =
                                    if ratio > 0 {
                                        let (kv_src, idxs) = self.forward_compress_kv(
                                            layer_id,
                                            &pre_out.xs,
                                            &pre_out.qrs,
                                            start_pos,
                                            win as i32,
                                            ratio,
                                            &self.compress_inv_freqs,
                                            &lw,
                                            session,
                                            &mut shared,
                                            precomp,
                                        )?;
                                        (Some(kv_src), idxs)
                                    } else {
                                        (None, Vec::new())
                                    };

                                let Some(window_kv_buf) = session.window_kv.get(&layer_id) else {
                                    return Err(CoreError::InvalidLayout("window_kv"));
                                };
                                let (
                                    comp_packed,
                                    comp_scales,
                                    comp_len,
                                    comp_stride,
                                    n_comp,
                                    comp_offset,
                                    comp_idxs_flat,
                                ) = if ratio > 0 {
                                    let cc = comp_kv_src.and_then(|s| session.compress_kv.get(&s));
                                    let max_row =
                                        comp_idxs_all.iter().map(Vec::len).max().unwrap_or(0);
                                    let stride = max_row.max(1);
                                    let mut flat = vec![-1_i32; seqlen * stride];
                                    for (m, row) in comp_idxs_all.iter().enumerate().take(seqlen) {
                                        flat[m * stride..m * stride + row.len()]
                                            .copy_from_slice(row);
                                    }
                                    (
                                        cc.map(|c| &c.packed),
                                        cc.map(|c| &c.scales),
                                        cc.map_or(0, PackedCompressKvCache::len),
                                        stride,
                                        max_row,
                                        win as i32,
                                        flat,
                                    )
                                } else {
                                    (None, None, 0, 1, 0, 0, Vec::new())
                                };
                                vp.try_run_layer_post_qkv_through_gate_dedup(
                                    &lw,
                                    window_kv_buf,
                                    win,
                                    start_pos,
                                    comp_packed,
                                    comp_scales,
                                    &comp_idxs_flat,
                                    comp_stride,
                                    n_comp,
                                    comp_offset,
                                    comp_len,
                                    sincos_flat,
                                    half_rd,
                                    self.cfg.num_attention_heads,
                                    hd,
                                    self.cfg.o_groups,
                                    self.cfg.o_lora_rank,
                                    self.cfg.n_routed_experts,
                                    self.cfg.num_experts_per_tok,
                                    gate_inv_temp,
                                    self.cfg.routed_scaling_factor,
                                    scoring_mode,
                                    self.cfg.norm_topk_prob,
                                    self.cfg.rms_norm_eps,
                                )
                            } else {
                                None
                            }
                        } else {
                            let Some(window_kv_buf) = session.window_kv.get(&layer_id) else {
                                return Err(CoreError::InvalidLayout("window_kv"));
                            };
                            let (
                                comp_packed,
                                comp_scales,
                                comp_len,
                                comp_stride,
                                n_comp,
                                comp_offset,
                                comp_idxs_flat,
                            ) = if ratio > 0 {
                                let kv_src = shared.active_kv_source.unwrap_or(layer_id);
                                let cc = session.compress_kv.get(&kv_src);
                                let max_row =
                                    shared.topk_idxs.iter().map(Vec::len).max().unwrap_or(0);
                                let stride = max_row.max(1);
                                let mut flat = vec![-1_i32; seqlen * stride];
                                for (m, row) in shared.topk_idxs.iter().enumerate().take(seqlen) {
                                    flat[m * stride..m * stride + row.len()].copy_from_slice(row);
                                }
                                (
                                    cc.map(|c| &c.packed),
                                    cc.map(|c| &c.scales),
                                    cc.map_or(0, PackedCompressKvCache::len),
                                    stride,
                                    max_row,
                                    win as i32,
                                    flat,
                                )
                            } else {
                                (None, None, 0, 1, 0, 0, Vec::new())
                            };
                            vp.try_run_layer_attn_through_gate_dedup(
                                &lw,
                                window_kv_buf,
                                win,
                                start_pos,
                                comp_packed,
                                comp_scales,
                                &comp_idxs_flat,
                                comp_stride,
                                n_comp,
                                comp_offset,
                                comp_len,
                                sincos_flat,
                                half_rd,
                                self.cfg.num_attention_heads,
                                hd,
                                self.cfg.o_groups,
                                self.cfg.o_lora_rank,
                                self.cfg.n_routed_experts,
                                self.cfg.num_experts_per_tok,
                                gate_inv_temp,
                                self.cfg.routed_scaling_factor,
                                scoring_mode,
                                self.cfg.norm_topk_prob,
                                self.cfg.rms_norm_eps,
                            )
                        };

                        if let Some(dedup_res) = dedup_opt {
                            let dedup = dedup_res?;
                            let attn_gate_us = t_v0.elapsed().as_secs_f64() * 1e6;
                            prev_experts.clear();
                            prev_lw = None;

                            let n_unique = dedup.unique_expert_ids.len();
                            self.dedup_total_slots.fetch_add(
                                seqlen * self.cfg.num_experts_per_tok,
                                Ordering::Relaxed,
                            );
                            self.dedup_unique_experts
                                .fetch_add(n_unique, Ordering::Relaxed);
                            self.dedup_layers_measured.fetch_add(1, Ordering::Relaxed);

                            let t_e0 = Instant::now();
                            let experts = self
                                .weights
                                .load_routed_experts_batch(layer_id, &dedup.unique_expert_ids)?;
                            let routed_refs: Vec<(
                                &Ds41ExpertWeights,
                                u32,
                                [f32; DS41_VERIFY_MAX_BATCH],
                            )> = experts
                                .iter()
                                .zip(dedup.unique_masks.iter())
                                .zip(dedup.unique_weights.iter())
                                .map(|((arc, &mask), &w8)| (arc.as_ref(), mask, w8))
                                .collect();
                            if let Some(enc_res) = vp.try_encode_layer_moe_dedup_and_hc_post(
                                &routed_refs,
                                &lw.shared_w1,
                                &lw.shared_w2,
                                &lw.shared_w3,
                                self.cfg.swiglu_limit,
                            ) {
                                enc_res?;
                                prev_experts = experts;
                                prev_lw = Some(lw);
                                if prof_layer {
                                    let moe_q_us = t_e0.elapsed().as_secs_f64() * 1e6;
                                    let tag = if is_src_layer { "VPIPE_SRC" } else { "VPIPE" };
                                    eprintln!(
                                        "PROFILE_L{layer_id}_{tag} M={seqlen} pos={start_pos} unique={n_unique}/{}: attn_to_gate={attn_gate_us:.0}us load_and_queue_moe={moe_q_us:.0}us",
                                        seqlen * self.cfg.num_experts_per_tok
                                    );
                                }
                                continue;
                            }

                            // Non-GPU expert fallback: flush `vpipe` cleanly and run host MoE.
                            let (h_after_attn, pms_after_attn) = vp.sync_read_state()?;
                            h_streams = h_after_attn;
                            pre_mixes = pms_after_attn;
                            vpipe = None;
                            for t in 0..seqlen {
                                let ffn_coeffs =
                                    ds_hc_compute_coeffs_validated(&h_streams[t], &lw.hc_ffn)?;
                                let collapsed = hc_pre(&h_streams[t], &pre_mixes[t], dim)?;
                                let normed =
                                    rms_norm_bf16(&collapsed, &lw.ffn_norm, self.cfg.rms_norm_eps);
                                let moe_out =
                                    self.forward_moe_token(layer_id, &normed, false, &lw)?;
                                let updated = hc_post_comb(
                                    &h_streams[t],
                                    &moe_out,
                                    &ffn_coeffs.post,
                                    &ffn_coeffs.comb,
                                    dim,
                                )?;
                                h_streams[t] = updated.into_iter().map(bf16_round).collect();
                                pre_mixes[t] = ffn_coeffs.pre;
                            }
                            continue;
                        }
                    }
                }

                // Flush & drop pipe before any host/Stage-1 Metal layer (compressor/indexer source,
                // prefill, or CPU fallback) so `rt.scratch` mutex is completely unlocked.
                if let Some(mut p) = pipe.take() {
                    let (h4, pm) = p.sync_read_state()?;
                    h_streams[0] = h4;
                    pre_mixes[0] = pm;
                    prev_experts.clear();
                    prev_lw = None;
                }
                if let Some(mut vp) = vpipe.take() {
                    let (hs, pms) = vp.sync_read_state()?;
                    h_streams = hs;
                    pre_mixes = pms;
                    prev_experts.clear();
                    prev_lw = None;
                }

                // 1. Attention sublayer inside 4-stream Hyper-Connections (parallel across tokens!).
                let t_hc0 = Instant::now();
                let (attn_coeffs, attn_inputs): (Vec<_>, Vec<_>) = if seqlen > 1 && dim >= 256 {
                    let pairs: Vec<CoreResult<_>> = std::thread::scope(|s| {
                        let hs = &h_streams;
                        let pms = &pre_mixes;
                        let hc_w = &lw.hc_attn;
                        let anorm = &lw.attn_norm;
                        let eps = self.cfg.rms_norm_eps;
                        let handles: Vec<_> = (0..seqlen)
                            .map(|t| {
                                s.spawn(move || {
                                    let coeffs = ds_hc_compute_coeffs_validated(&hs[t], hc_w)?;
                                    let collapsed = hc_pre(&hs[t], &pms[t], dim)?;
                                    let normed = rms_norm_bf16(&collapsed, anorm, eps);
                                    Ok((coeffs, normed))
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| {
                                h.join().unwrap_or_else(|_| {
                                    Err(CoreError::IoError("hc_attn worker panicked".to_string()))
                                })
                            })
                            .collect()
                    });
                    let mut cs = Vec::with_capacity(seqlen);
                    let mut ins = Vec::with_capacity(seqlen);
                    for p in pairs {
                        let (c, x) = p?;
                        cs.push(c);
                        ins.push(x);
                    }
                    (cs, ins)
                } else {
                    let mut cs = Vec::with_capacity(seqlen);
                    let mut ins = Vec::with_capacity(seqlen);
                    for t in 0..seqlen {
                        let coeffs = ds_hc_compute_coeffs_validated(&h_streams[t], &lw.hc_attn)?;
                        let collapsed = hc_pre(&h_streams[t], &pre_mixes[t], dim)?;
                        let normed =
                            rms_norm_bf16(&collapsed, &lw.attn_norm, self.cfg.rms_norm_eps);
                        cs.push(coeffs);
                        ins.push(normed);
                    }
                    (cs, ins)
                };
                let hc_attn_us = t_hc0.elapsed().as_secs_f64() * 1e6;

                let t_attn = Instant::now();
                let attn_outs = self.forward_attention(
                    layer_id,
                    &attn_inputs,
                    start_pos,
                    &lw,
                    session,
                    &mut shared,
                )?;
                let attn_us = t_attn.elapsed().as_secs_f64() * 1e6;

                let t_hc1 = Instant::now();
                for t in 0..seqlen {
                    let updated = hc_post_comb(
                        &h_streams[t],
                        &attn_outs[t],
                        &attn_coeffs[t].post,
                        &attn_coeffs[t].comb,
                        dim,
                    )?;
                    h_streams[t] = updated.into_iter().map(bf16_round).collect();
                }

                // 2. MoE FFN sublayer inside 4-stream Hyper-Connections (parallel HC + dedup MoE!).
                let (ffn_coeffs_all, ffn_normed_all): (Vec<_>, Vec<_>) = if seqlen > 1 && dim >= 256
                {
                    let pairs: Vec<CoreResult<_>> = std::thread::scope(|s| {
                        let hs = &h_streams;
                        let acs = &attn_coeffs;
                        let hc_w = &lw.hc_ffn;
                        let fnorm = &lw.ffn_norm;
                        let eps = self.cfg.rms_norm_eps;
                        let handles: Vec<_> = (0..seqlen)
                            .map(|t| {
                                s.spawn(move || {
                                    let ffn_coeffs = ds_hc_compute_coeffs_validated(&hs[t], hc_w)?;
                                    let collapsed = hc_pre(&hs[t], &acs[t].pre, dim)?;
                                    let normed = rms_norm_bf16(&collapsed, fnorm, eps);
                                    Ok((ffn_coeffs, normed))
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| {
                                h.join().unwrap_or_else(|_| {
                                    Err(CoreError::IoError("hc_ffn worker panicked".to_string()))
                                })
                            })
                            .collect()
                    });
                    let mut cs = Vec::with_capacity(seqlen);
                    let mut ins = Vec::with_capacity(seqlen);
                    for p in pairs {
                        let (c, x) = p?;
                        cs.push(c);
                        ins.push(x);
                    }
                    (cs, ins)
                } else {
                    let mut cs = Vec::with_capacity(seqlen);
                    let mut ins = Vec::with_capacity(seqlen);
                    for t in 0..seqlen {
                        let ffn_coeffs = ds_hc_compute_coeffs_validated(&h_streams[t], &lw.hc_ffn)?;
                        let collapsed = hc_pre(&h_streams[t], &attn_coeffs[t].pre, dim)?;
                        let normed = rms_norm_bf16(&collapsed, &lw.ffn_norm, self.cfg.rms_norm_eps);
                        cs.push(ffn_coeffs);
                        ins.push(normed);
                    }
                    (cs, ins)
                };
                let t_m = Instant::now();
                let moe_outs = if (2..=DS41_VERIFY_MAX_BATCH).contains(&seqlen) && !has_image {
                    self.forward_moe_batch(layer_id, &ffn_normed_all, &lw)?
                } else {
                    let mut outs = Vec::with_capacity(seqlen);
                    for t in 0..seqlen {
                        let is_img = input_ids[t] == self.cfg.image_token_id;
                        outs.push(self.forward_moe_token(
                            layer_id,
                            &ffn_normed_all[t],
                            is_img,
                            &lw,
                        )?);
                    }
                    outs
                };
                let moe_us = t_m.elapsed().as_secs_f64() * 1e6;
                for t in 0..seqlen {
                    let updated = hc_post_comb(
                        &h_streams[t],
                        &moe_outs[t],
                        &ffn_coeffs_all[t].post,
                        &ffn_coeffs_all[t].comb,
                        dim,
                    )?;
                    h_streams[t] = updated.into_iter().map(bf16_round).collect();
                    pre_mixes[t] = ffn_coeffs_all[t].pre;
                }
                if prof_layer {
                    let hc_rest_us = t_hc1.elapsed().as_secs_f64() * 1e6 - moe_us;
                    eprintln!(
                        "PROFILE_L{layer_id}_HOST M={seqlen} pos={start_pos}: hc_attn={:.0}us attn={:.0}us hc_ffn={:.0}us moe={:.0}us total={:.0}us",
                        hc_attn_us,
                        attn_us,
                        hc_rest_us,
                        moe_us,
                        hc_attn_us + attn_us + hc_rest_us + moe_us
                    );
                }
            }
            Ok(())
        })?;

        // Finish pipe: either fuse final RMSNorm + `lm_head` directly onto the last layer's open
        // command buffer (0 extra GPU sync!), or flush `(h4, pre_mix)` back to host.
        if finish_lm_head && let Some(p) = pipe.take() {
            let final_norm_buf = self.weights.load_final_norm_buf()?;
            let lm_head = self.weights.load_lm_head()?;
            match p.try_finish_with_lm_head(&final_norm_buf, self.cfg.rms_norm_eps, &lm_head) {
                Ok(res) => {
                    let logits = res?;
                    drop(prev_experts);
                    drop(prev_lw);
                    return Ok((h_streams, pre_mixes, Some(vec![logits]), main_hiddens));
                }
                Err(mut p_back) => {
                    let (h4, pm) = p_back.sync_read_state()?;
                    h_streams[0] = h4;
                    pre_mixes[0] = pm;
                }
            }
        } else if finish_lm_head && let Some(vp) = vpipe.take() {
            let final_norm_buf = self.weights.load_final_norm_buf()?;
            let lm_head = self.weights.load_lm_head()?;
            match vp.try_finish_with_lm_head(&final_norm_buf, self.cfg.rms_norm_eps, &lm_head) {
                Ok(res) => {
                    let logits_all = res?;
                    drop(prev_experts);
                    drop(prev_lw);
                    return Ok((h_streams, pre_mixes, Some(logits_all), main_hiddens));
                }
                Err(mut vp_back) => {
                    let (hs, pms) = vp_back.sync_read_state()?;
                    h_streams = hs;
                    pre_mixes = pms;
                }
            }
        } else if let Some(mut p) = pipe.take() {
            let (h4, pm) = p.sync_read_state()?;
            h_streams[0] = h4;
            pre_mixes[0] = pm;
        } else if let Some(mut vp) = vpipe.take() {
            let (hs, pms) = vp.sync_read_state()?;
            h_streams = hs;
            pre_mixes = pms;
        }
        drop(prev_experts);
        drop(prev_lw);
        Ok((h_streams, pre_mixes, None, main_hiddens))
    }
}

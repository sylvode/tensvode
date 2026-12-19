//! DeepSeek-V4.1 heterogeneous attention, KV compression, and 2-level sparse indexer.

use tensvode_core_error::{CoreError, CoreResult};

use super::Ds41RealEngine;
use super::math_kernels::*;
use super::session_kv::*;
use crate::ds41_real_cuda::try_cuda_batch_wo_ab;
use crate::ds41_real_metal::{
    DS41_VERIFY_MAX_BATCH, Ds41WeightBuf, try_metal_batch_sparse_attn_wo_ab,
    try_metal_indexer_score_fp4, try_metal_resident_gemv_pair, try_metal_resident_qkv_fused,
    try_metal_resident_sparse_attn_wo_ab, try_metal_resident_wo_ab,
};
use crate::ds41_real_weights::{
    Ds41CompressorWeights, Ds41IndexerWeights, Ds41LayerFixedWeights, Ds41LinearWeight,
};

impl Ds41RealEngine {
    pub(super) fn forward_attention(
        &self,
        layer_id: usize,
        xs: &[Vec<f32>],
        start_pos: usize,
        lw: &Ds41LayerFixedWeights,
        session: &mut Ds41SessionState,
        shared: &mut SharedAttnFrame,
    ) -> CoreResult<Vec<Vec<f32>>> {
        let seqlen = xs.len();
        let n_heads = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim;
        let win = self.cfg.sliding_window;
        let ratio = self.cfg.compress_ratio_for(layer_id);
        let inv_freqs = if ratio > 0 {
            &self.compress_inv_freqs
        } else {
            &self.swa_inv_freqs
        };

        // 1. Batched Zero-Spill (`M = 2..=8`) or fused `M = 1` QKV + compressor/indexer projections + RoPE.
        let mut qrs = Vec::with_capacity(seqlen);
        let mut qs = Vec::with_capacity(seqlen);
        let mut win_kvs_new = Vec::with_capacity(seqlen);
        let mut rope_sincos = Vec::with_capacity(seqlen);
        let mut precomp = PrecomputedHostAttn::default();
        if (2..=DS41_VERIFY_MAX_BATCH).contains(&seqlen) && self.is_gpu_pipe_enabled() {
            let need_comp = ratio > 0 && self.cfg.is_kv_source(layer_id) && lw.compressor.is_some();
            let need_idx = ratio > 0
                && self.cfg.is_index_source(layer_id)
                && lw.indexer.is_some()
                && (start_pos + seqlen) / ratio > 0;

            // Group 1: ALL projections sharing `xs` in ONE concurrent Metal command buffer!
            let mut x_ws: Vec<(&Ds41LinearWeight, bool)> = Vec::with_capacity(5);
            x_ws.push((&lw.wq_a, true));
            x_ws.push((&lw.wkv, true));
            let comp_kv_slot = if need_comp {
                let cw = lw
                    .compressor
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("compressor"))?;
                let slot = x_ws.len();
                x_ws.push((&cw.wkv, ratio == 1));
                Some(slot)
            } else {
                None
            };
            let comp_gate_slot = if need_comp && ratio > 1 {
                let cw = lw
                    .compressor
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("compressor"))?;
                cw.wgate.as_ref().map(|wg| {
                    let slot = x_ws.len();
                    x_ws.push((wg, false));
                    slot
                })
            } else {
                None
            };
            let idx_w_slot = if need_idx {
                let iw = lw
                    .indexer
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("indexer"))?;
                let slot = x_ws.len();
                x_ws.push((&iw.weights_proj, true));
                Some(slot)
            } else {
                None
            };
            let mut x_outs = linear_batch_group_vecs(xs, &x_ws)?;
            let qr_raw_all = std::mem::take(&mut x_outs[0]);
            let kv_raw_all = std::mem::take(&mut x_outs[1]);
            if let Some(s) = comp_kv_slot {
                precomp.comp_kvs = Some(std::mem::take(&mut x_outs[s]));
            }
            if let Some(s) = comp_gate_slot {
                let raw = std::mem::take(&mut x_outs[s]);
                precomp.comp_scores = Some(
                    raw.into_iter()
                        .map(|s_raw| {
                            if s_raw.len() == 1 {
                                vec![s_raw[0]; hd]
                            } else {
                                s_raw
                            }
                        })
                        .collect(),
                );
            }
            if let Some(s) = idx_w_slot {
                precomp.idx_w_proj = Some(std::mem::take(&mut x_outs[s]));
            }

            for qr_raw in &qr_raw_all {
                qrs.push(rms_norm_bf16(qr_raw, &lw.q_norm, self.cfg.rms_norm_eps));
            }

            // Group 2: ALL projections sharing `qrs` (`wq_b` + optional `indexer.wq_b`) in ONE concurrent CB!
            let mut q_ws: Vec<(&Ds41LinearWeight, bool)> = Vec::with_capacity(2);
            q_ws.push((&lw.wq_b, true));
            let idx_q_slot = if need_idx {
                let iw = lw
                    .indexer
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("indexer"))?;
                let slot = q_ws.len();
                q_ws.push((&iw.wq_b, true));
                Some(slot)
            } else {
                None
            };
            let mut q_outs = linear_batch_group_vecs(&qrs, &q_ws)?;
            let mut q_all = std::mem::take(&mut q_outs[0]);
            if let Some(s) = idx_q_slot {
                precomp.idx_q = Some(std::mem::take(&mut q_outs[s]));
            }

            // Parallelize per-token RoPE (64 heads) + `kv_norm` + FP8 `act_quant` across CPU cores!
            type KvStepOut = (Vec<f32>, Vec<(f64, f64)>);
            let mut kv_results: Vec<KvStepOut> = vec![(Vec::new(), Vec::new()); seqlen];
            let rms_eps = self.cfg.rms_norm_eps;
            let kv_norm = &lw.kv_norm;
            std::thread::scope(|s| {
                for (t, (q_flat, kv_slot)) in
                    q_all.iter_mut().zip(kv_results.iter_mut()).enumerate()
                {
                    let kv_raw = &kv_raw_all[t];
                    s.spawn(move || {
                        let pos = start_pos + t;
                        let sc = precompute_rope_sincos(pos, inv_freqs);
                        for h in 0..n_heads {
                            apply_rotary_emb_tail_sincos(
                                &mut q_flat[h * hd..(h + 1) * hd],
                                &sc,
                                false,
                            );
                        }
                        let mut kv = rms_norm_bf16(kv_raw, kv_norm, rms_eps);
                        apply_rotary_emb_tail_sincos(&mut kv, &sc, false);
                        act_quant_fp8_ue8m0_inplace(&mut kv);
                        *kv_slot = (kv, sc);
                    });
                }
            });
            for (kv, sc) in kv_results {
                win_kvs_new.push(kv);
                rope_sincos.push(sc);
            }
            qs = q_all;
        } else {
            for (t, x) in xs.iter().enumerate() {
                let pos = start_pos + t;
                let sc = precompute_rope_sincos(pos, inv_freqs);
                let (qr, mut q_flat, kv_raw) = if let Some(res) = try_metal_resident_qkv_fused(
                    &lw.wq_a,
                    &lw.q_norm,
                    self.cfg.rms_norm_eps,
                    &lw.wq_b,
                    &lw.wkv,
                    x,
                ) {
                    res?
                } else {
                    let (qr_raw, kv_raw) = if let Some(res) =
                        try_metal_resident_gemv_pair(&lw.wq_a, &lw.wkv, x, true)
                    {
                        res?
                    } else {
                        (
                            linear_vec(x, &lw.wq_a, true)?,
                            linear_vec(x, &lw.wkv, true)?,
                        )
                    };
                    let qr = rms_norm_bf16(&qr_raw, &lw.q_norm, self.cfg.rms_norm_eps);
                    let q_flat = linear_vec(&qr, &lw.wq_b, true)?;
                    (qr, q_flat, kv_raw)
                };
                for h in 0..n_heads {
                    apply_rotary_emb_tail_sincos(&mut q_flat[h * hd..(h + 1) * hd], &sc, false);
                }
                let mut kv = rms_norm_bf16(&kv_raw, &lw.kv_norm, self.cfg.rms_norm_eps);
                apply_rotary_emb_tail_sincos(&mut kv, &sc, false);
                act_quant_fp8_ue8m0_inplace(&mut kv);
                qrs.push(qr);
                qs.push(q_flat);
                win_kvs_new.push(kv);
                rope_sincos.push(sc);
            }
        }

        // Prepare sliding-window ring buffer. For `start_pos > 0 && seqlen > 1`, defer committing
        // `win_kvs_new` until AFTER causal attention so ring wraparound never clobbers old slots
        // still needed by earlier tokens in the batch!
        let win_bytes = win * hd * 4;
        let _ = session.ensure_window_kv(layer_id, win_bytes)?;
        let (window_pool_len, prefill_window_idxs): (usize, Vec<Vec<i32>>) = if start_pos == 0 {
            let wkv_mut = session
                .ensure_window_kv(layer_id, win_bytes)?
                .as_f32_slice_mut();
            if seqlen <= win {
                for (i, kv) in win_kvs_new.iter().enumerate() {
                    wkv_mut[i * hd..(i + 1) * hd].copy_from_slice(kv);
                }
            } else {
                let cutoff = seqlen % win;
                let tail = &win_kvs_new[seqlen - win..];
                for (i, kv) in tail.iter().enumerate().take(win - cutoff) {
                    let s = cutoff + i;
                    wkv_mut[s * hd..(s + 1) * hd].copy_from_slice(kv);
                }
                for (i, kv) in tail[win - cutoff..].iter().enumerate().take(cutoff) {
                    wkv_mut[i * hd..(i + 1) * hd].copy_from_slice(kv);
                }
            }
            let mut idxs = Vec::with_capacity(seqlen);
            let k_w = seqlen.min(win);
            for t in 0..seqlen {
                let lo = (t + 1).saturating_sub(win);
                let mut row = Vec::with_capacity(k_w);
                for j in 0..k_w {
                    let cand = lo + j;
                    row.push(if cand <= t { cand as i32 } else { -1 });
                }
                idxs.push(row);
            }
            (win_kvs_new.len(), idxs)
        } else {
            if seqlen == 1 {
                let wkv_mut = session
                    .ensure_window_kv(layer_id, win_bytes)?
                    .as_f32_slice_mut();
                let s = start_pos % win;
                wkv_mut[s * hd..(s + 1) * hd].copy_from_slice(&win_kvs_new[0]);
            }
            (win, Vec::new())
        };

        // 2. Optional compressed KV + sparse Indexer path (`compress_ratio > 0`), ZERO full-cache clone!
        let offset = window_pool_len as i32;
        let (comp_kv_src, comp_idxs_all): (Option<usize>, Vec<Vec<i32>>) = if ratio > 0 {
            let (kv_src, comp_idxs) = self.forward_compress_kv(
                layer_id, xs, &qrs, start_pos, offset, ratio, inv_freqs, lw, session, shared,
                precomp,
            )?;
            (Some(kv_src), comp_idxs)
        } else {
            (None, Vec::new())
        };

        // 3. Zero-copy GPU sparse multi-head attention + fused `wo_a -> wo_b` in 1 Metal command
        //    buffer for BOTH `M = 1` decode AND `M = 2..=8` speculative verification (`L2, L8, ...`)!
        let comp_cache = comp_kv_src.and_then(|src| session.compress_kv.get(&src));
        let o_groups = self.cfg.o_groups;
        let o_rank = self.cfg.o_lora_rank;
        let group_in = lw.wo_a_group_in;
        if seqlen == 1 && start_pos > 0 && self.is_gpu_pipe_enabled() {
            let win_valid = (start_pos + 1).min(win);
            let comp_row: &[i32] = comp_idxs_all.first().map_or(&[], Vec::as_slice);
            let sc_f32: Vec<(f32, f32)> = rope_sincos[0]
                .iter()
                .map(|&(s, c)| (s as f32, c as f32))
                .collect();
            if let Some(window_kv_buf) = session.window_kv.get(&layer_id)
                && let Some(res) = try_metal_resident_sparse_attn_wo_ab(
                    &qs[0],
                    window_kv_buf,
                    win_valid,
                    comp_cache.map(|c| &c.packed),
                    comp_cache.map(|c| &c.scales),
                    comp_row,
                    offset,
                    comp_cache.map_or(0, PackedCompressKvCache::len),
                    &lw.attn_sink_buf,
                    &sc_f32,
                    n_heads,
                    hd,
                    &lw.wo_a,
                    o_groups,
                    o_rank,
                    group_in,
                    &lw.wo_b,
                )
            {
                return Ok(vec![res?]);
            }
        } else if (2..=DS41_VERIFY_MAX_BATCH).contains(&seqlen)
            && start_pos > 0
            && self.is_gpu_pipe_enabled()
        {
            let half_rd = inv_freqs.len();
            let mut q_flat_all = Vec::with_capacity(seqlen * n_heads * hd);
            let mut new_kv_flat = Vec::with_capacity(seqlen * hd);
            let mut sc_flat = Vec::with_capacity(seqlen * half_rd);
            for t in 0..seqlen {
                q_flat_all.extend_from_slice(&qs[t]);
                new_kv_flat.extend_from_slice(&win_kvs_new[t]);
                for &(s, c) in &rope_sincos[t] {
                    sc_flat.push((s as f32, c as f32));
                }
            }
            let max_row = comp_idxs_all.iter().map(Vec::len).max().unwrap_or(0);
            let comp_stride = max_row.max(1);
            let mut comp_flat = vec![-1_i32; seqlen * comp_stride];
            for (t, row) in comp_idxs_all.iter().enumerate() {
                comp_flat[t * comp_stride..t * comp_stride + row.len()].copy_from_slice(row);
            }
            if let Some(window_kv_buf) = session.window_kv.get(&layer_id)
                && let Some(res) = try_metal_batch_sparse_attn_wo_ab(
                    &q_flat_all,
                    &new_kv_flat,
                    window_kv_buf,
                    win,
                    start_pos,
                    seqlen,
                    true,
                    comp_cache.map(|c| &c.packed),
                    comp_cache.map(|c| &c.scales),
                    &comp_flat,
                    comp_stride,
                    max_row,
                    offset,
                    comp_cache.map_or(0, PackedCompressKvCache::len),
                    &lw.attn_sink_buf,
                    &sc_flat,
                    half_rd,
                    n_heads,
                    hd,
                    &lw.wo_a,
                    o_groups,
                    o_rank,
                    group_in,
                    &lw.wo_b,
                )
            {
                let y_flat = res?;
                let dim = self.cfg.hidden_size;
                let mut outs = Vec::with_capacity(seqlen);
                for t in 0..seqlen {
                    outs.push(y_flat[t * dim..(t + 1) * dim].to_vec());
                }
                return Ok(outs);
            }
        }

        // CPU fallback / prefill path: O(topk) dequant, parallel across 64 heads + fused `wo_ab`.
        let wkv_flat = session
            .window_kv
            .get(&layer_id)
            .map_or(&[][..], Ds41WeightBuf::as_f32_slice);
        let scale = (hd as f64).sqrt().recip();
        let o_flat_len = n_heads * hd;
        let mut o_flats_all = vec![0.0_f32; seqlen * o_flat_len];

        for t in 0..seqlen {
            // Gather ONLY the `<= topk` selected compressed KV vectors for token `t` (O(1) at 1M!).
            let comp_row: &[i32] = comp_idxs_all.get(t).map_or(&[], Vec::as_slice);
            let mut comp_gathered = vec![0.0_f32; comp_row.len() * hd];
            if let Some(cc) = comp_cache {
                for (ci, &idx) in comp_row.iter().enumerate() {
                    if idx >= offset {
                        let slot = (idx - offset) as usize;
                        if slot < cc.len() {
                            cc.dequant_slot_into(slot, &mut comp_gathered[ci * hd..(ci + 1) * hd]);
                        }
                    }
                }
            }

            // Build exact causal active key list (`[window_keys | comp_keys]`).
            let mut active_keys: Vec<&[f32]> = Vec::with_capacity(win + comp_row.len());
            if start_pos == 0 {
                for &idx in &prefill_window_idxs[t] {
                    if idx >= 0
                        && let Some(kv) = win_kvs_new.get(idx as usize)
                    {
                        active_keys.push(kv.as_slice());
                    }
                }
            } else if seqlen == 1 {
                let win_valid = (start_pos + 1).min(win);
                for slot in 0..win_valid {
                    if (slot + 1) * hd <= wkv_flat.len() {
                        active_keys.push(&wkv_flat[slot * hd..(slot + 1) * hd]);
                    }
                }
            } else {
                // Exact causal ring-wraparound attention for `start_pos > 0 && seqlen > 1`:
                // committed `[lo_pos .. start_pos)` from uncommitted `wkv_flat` + causal `[0 ..= t]` from `win_kvs_new`.
                let pos_t = start_pos + t;
                let lo_pos = (pos_t + 1).saturating_sub(win);
                for pos in lo_pos..start_pos {
                    let slot = pos % win;
                    if (slot + 1) * hd <= wkv_flat.len() {
                        active_keys.push(&wkv_flat[slot * hd..(slot + 1) * hd]);
                    }
                }
                for kv in win_kvs_new.iter().take(t + 1) {
                    active_keys.push(kv.as_slice());
                }
            }
            for (ci, &idx) in comp_row.iter().enumerate() {
                if idx >= offset
                    && comp_cache.is_some_and(|cc| ((idx - offset) as usize) < cc.len())
                {
                    active_keys.push(&comp_gathered[ci * hd..(ci + 1) * hd]);
                }
            }

            let o_flat = &mut o_flats_all[t * o_flat_len..(t + 1) * o_flat_len];
            let q_t = qs[t].as_slice();
            let sink = lw.attn_sink.as_slice();
            let sc_t = rope_sincos[t].as_slice();
            let run_head_range = |h_start: usize, out_slice: &mut [f32]| {
                let mut scores = vec![f64::NEG_INFINITY; active_keys.len()];
                let mut acc = vec![0.0_f64; hd];
                let n_local = out_slice.len() / hd;
                for local_h in 0..n_local {
                    let h = h_start + local_h;
                    let q_h = &q_t[h * hd..(h + 1) * hd];
                    let mut max_s = -1e30_f64;
                    for (k_i, &kv_v) in active_keys.iter().enumerate() {
                        let mut dot = 0.0_f64;
                        for d in 0..hd {
                            dot += f64::from(q_h[d]) * f64::from(kv_v[d]);
                        }
                        let s = dot * scale;
                        if s > max_s {
                            max_s = s;
                        }
                        scores[k_i] = s;
                    }
                    let mut sum_exp = 0.0_f64;
                    acc.fill(0.0);
                    for (&kv_v, &s) in active_keys.iter().zip(scores.iter()) {
                        if !s.is_finite() {
                            continue;
                        }
                        let w = (s - max_s).exp();
                        sum_exp += w;
                        for d in 0..hd {
                            acc[d] += w * f64::from(kv_v[d]);
                        }
                    }
                    sum_exp += (f64::from(sink[h]) - max_s).exp();
                    let inv_sum = if sum_exp > 0.0 { sum_exp.recip() } else { 0.0 };
                    let o_h = &mut out_slice[local_h * hd..(local_h + 1) * hd];
                    for d in 0..hd {
                        o_h[d] = bf16_round((acc[d] * inv_sum) as f32);
                    }
                    // Remove query's RoPE so shared compressed KV stays in one rotated form (`model.py` L782).
                    apply_rotary_emb_tail_sincos(o_h, sc_t, true);
                }
            };

            if n_heads >= 16 && active_keys.len() >= 128 {
                let n_threads = std::thread::available_parallelism()
                    .map(std::num::NonZeroUsize::get)
                    .unwrap_or(1)
                    .min(8);
                let heads_per_chunk = n_heads.div_ceil(n_threads);
                std::thread::scope(|s| {
                    for (c_idx, out_chunk) in o_flat.chunks_mut(heads_per_chunk * hd).enumerate() {
                        let h_start = c_idx * heads_per_chunk;
                        s.spawn(move || run_head_range(h_start, out_chunk));
                    }
                });
            } else {
                run_head_range(0, o_flat);
            }
        }

        // Fused `act_quant(o, 32, ue8m0) -> grouped wo_a -> wo_b`:
        // - NVIDIA CUDA: batched `M <= 8` chunks in 1 GPU stream submission (moves 1.34B/step off CPU!)
        // - Apple Metal fallback (`seqlen > 8` prefill): 1 fused Metal command buffer per token
        // - Pure CPU fallback: `act_quant + cpu_wo_a_grouped + linear_vec`
        let dim = self.cfg.hidden_size;
        let mut outputs = Vec::with_capacity(seqlen);
        let mut t0 = 0_usize;
        while t0 < seqlen {
            let chunk_m = (seqlen - t0).min(DS41_VERIFY_MAX_BATCH);
            let o_chunk = &o_flats_all[t0 * o_flat_len..(t0 + chunk_m) * o_flat_len];
            if let Some(res) = try_cuda_batch_wo_ab(
                &lw.wo_a, o_groups, o_rank, group_in, &lw.wo_b, o_chunk, chunk_m,
            ) {
                let y_flat = res?;
                for i in 0..chunk_m {
                    outputs.push(y_flat[i * dim..(i + 1) * dim].to_vec());
                }
            } else {
                for i in 0..chunk_m {
                    let o_slice =
                        &mut o_flats_all[(t0 + i) * o_flat_len..(t0 + i + 1) * o_flat_len];
                    let attn_out = if let Some(res) = try_metal_resident_wo_ab(
                        &lw.wo_a, o_groups, o_rank, group_in, &lw.wo_b, o_slice,
                    ) {
                        res?
                    } else {
                        act_quant_fp8_ue8m0_inplace(o_slice);
                        let proj_o =
                            cpu_wo_a_grouped(&lw.wo_a, o_groups, o_rank, group_in, o_slice)?;
                        linear_vec(&proj_o, &lw.wo_b, true)?
                    };
                    outputs.push(attn_out);
                }
            }
            t0 += chunk_m;
        }

        // Commit `win_kvs_new` into `window_kv` AFTER CPU causal attention for `start_pos > 0 && seqlen > 1`.
        if start_pos > 0 && seqlen > 1 {
            let wkv_mut = session
                .ensure_window_kv(layer_id, win_bytes)?
                .as_f32_slice_mut();
            for (t, kv) in win_kvs_new.iter().enumerate() {
                let s = (start_pos + t) % win;
                wkv_mut[s * hd..(s + 1) * hd].copy_from_slice(kv);
            }
        }
        Ok(outputs)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(super) fn forward_compress_kv(
        &self,
        layer_id: usize,
        xs: &[Vec<f32>],
        qrs: &[Vec<f32>],
        start_pos: usize,
        offset: i32,
        ratio: usize,
        inv_freqs: &[f64],
        lw: &Ds41LayerFixedWeights,
        session: &mut Ds41SessionState,
        shared: &mut SharedAttnFrame,
        mut precomp: PrecomputedHostAttn,
    ) -> CoreResult<(usize, Vec<Vec<i32>>)> {
        let seqlen = xs.len();
        let end_pos = start_pos + seqlen;
        let compress_len = end_pos / ratio;
        let is_kv_source = self.cfg.is_kv_source(layer_id);
        let mut new_latents: Vec<(usize, Vec<f32>)> = Vec::new();

        if is_kv_source {
            if let Some(ref comp_w) = lw.compressor {
                new_latents = self.run_compressor(
                    layer_id,
                    xs,
                    start_pos,
                    ratio,
                    comp_w,
                    session,
                    precomp.comp_kvs.take(),
                    precomp.comp_scores.take(),
                )?;
            }
            shared.active_kv_source = Some(layer_id);
        }
        let kv_src = shared.active_kv_source.unwrap_or(layer_id);

        // Run indexer BEFORE rotating & FP4-quantizing `new_latents` (`model.py` L750).
        let idxs = if self.cfg.is_index_source(layer_id) {
            let computed = if compress_len == 0 {
                vec![Vec::new(); seqlen]
            } else if let Some(ref idx_w) = lw.indexer {
                self.run_indexer(
                    layer_id,
                    kv_src,
                    xs,
                    qrs,
                    &new_latents,
                    start_pos,
                    offset,
                    ratio,
                    inv_freqs,
                    idx_w,
                    session,
                    shared,
                    precomp.idx_q.take(),
                    precomp.idx_w_proj.take(),
                )?
            } else {
                vec![Vec::new(); seqlen]
            };
            shared.topk_idxs = computed.clone();
            computed
        } else {
            shared.topk_idxs.clone()
        };

        // Now rotate and pack native FP4+E4M3(G=16) newly produced latents (`288 B/slot`).
        if is_kv_source && !new_latents.is_empty() {
            if let std::collections::btree_map::Entry::Vacant(e) =
                session.compress_kv.entry(layer_id)
            {
                e.insert(PackedCompressKvCache::new(self.cfg.head_dim)?);
            }
            if let Some(cache) = session.compress_kv.get_mut(&layer_id) {
                for (g_idx, mut lat) in new_latents {
                    let rope_pos = g_idx * ratio;
                    apply_rotary_emb_tail(&mut lat, rope_pos, inv_freqs, false);
                    cache.set_from_f32(g_idx, &lat)?;
                }
            }
        }

        Ok((kv_src, idxs))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_compressor(
        &self,
        layer_id: usize,
        xs: &[Vec<f32>],
        start_pos: usize,
        ratio: usize,
        cw: &Ds41CompressorWeights,
        session: &mut Ds41SessionState,
        pre_kvs: Option<Vec<Vec<f32>>>,
        pre_scores: Option<Vec<Vec<f32>>>,
    ) -> CoreResult<Vec<(usize, Vec<f32>)>> {
        let hd = self.cfg.head_dim;
        let seqlen = xs.len();
        if ratio == 1 {
            let kvs = match pre_kvs {
                Some(v) => v,
                None => linear_batch_vecs(xs, &cw.wkv, true)?,
            };
            let mut out = Vec::with_capacity(seqlen);
            for (t, kv) in kvs.into_iter().enumerate() {
                let g_idx = start_pos + t;
                out.push((g_idx, rms_norm_bf16(&kv, &cw.norm, self.cfg.rms_norm_eps)));
            }
            return Ok(out);
        }

        let (kvs_all, scores_all): (Vec<Vec<f32>>, Vec<Vec<f32>>) = if let Some(kvs) = pre_kvs {
            let scores = match pre_scores {
                Some(s) => s,
                None => vec![vec![0.0_f32; hd]; seqlen],
            };
            (kvs, scores)
        } else if (2..=DS41_VERIFY_MAX_BATCH).contains(&seqlen) && self.is_gpu_pipe_enabled() {
            let kvs = linear_batch_vecs(xs, &cw.wkv, false)?;
            let scores = if let Some(ref wg) = cw.wgate {
                linear_batch_vecs(xs, wg, false)?
                    .into_iter()
                    .map(|s_raw| {
                        if s_raw.len() == 1 {
                            vec![s_raw[0]; hd]
                        } else {
                            s_raw
                        }
                    })
                    .collect()
            } else {
                vec![vec![0.0_f32; hd]; seqlen]
            };
            (kvs, scores)
        } else {
            let mut kvs = Vec::with_capacity(seqlen);
            let mut scores = Vec::with_capacity(seqlen);
            for x in xs {
                let (kv, score) = if let Some(ref wg) = cw.wgate {
                    if let Some(res) = try_metal_resident_gemv_pair(&cw.wkv, wg, x, false) {
                        let (kv_v, s_raw) = res?;
                        let sc = if s_raw.len() == 1 {
                            vec![s_raw[0]; hd]
                        } else {
                            s_raw
                        };
                        (kv_v, sc)
                    } else {
                        let kv_v = linear_vec(x, &cw.wkv, false)?;
                        let s_raw = linear_vec(x, wg, false)?;
                        let sc = if s_raw.len() == 1 {
                            vec![s_raw[0]; hd]
                        } else {
                            s_raw
                        };
                        (kv_v, sc)
                    }
                } else {
                    (linear_vec(x, &cw.wkv, false)?, vec![0.0_f32; hd])
                };
                kvs.push(kv);
                scores.push(score);
            }
            (kvs, scores)
        };

        let mut rec_steps = if session.step_comp_recorder.is_some() {
            Some(Vec::with_capacity(seqlen))
        } else {
            None
        };
        let state = session
            .comp_states
            .entry(layer_id)
            .or_insert_with(|| CompressorState::new(ratio, hd));
        let mut out = Vec::new();
        for t in 0..seqlen {
            let pos = start_pos + t;
            let slot = pos % ratio;
            state.kv_state[slot * hd..(slot + 1) * hd].copy_from_slice(&kvs_all[t]);
            state.score_state[slot * hd..(slot + 1) * hd].copy_from_slice(&scores_all[t]);
            if let Some(ref mut hist) = rec_steps {
                hist.push(state.clone());
            }

            if (pos + 1).is_multiple_of(ratio) {
                let mut pooled = vec![0.0_f32; hd];
                for d in 0..hd {
                    let mut m = f64::NEG_INFINITY;
                    for r in 0..ratio {
                        m = m.max(f64::from(state.score_state[r * hd + d]));
                    }
                    let mut sum_e = 0.0_f64;
                    let mut acc = 0.0_f64;
                    for r in 0..ratio {
                        let e = (f64::from(state.score_state[r * hd + d]) - m).exp();
                        sum_e += e;
                        acc += e * f64::from(state.kv_state[r * hd + d]);
                    }
                    pooled[d] = bf16_round((acc / sum_e) as f32);
                }
                out.push((
                    pos / ratio,
                    rms_norm_bf16(&pooled, &cw.norm, self.cfg.rms_norm_eps),
                ));
            }
        }
        if let (Some(rec_map), Some(steps)) = (session.step_comp_recorder.as_mut(), rec_steps) {
            rec_map.insert(layer_id, steps);
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_indexer(
        &self,
        layer_id: usize,
        kv_src: usize,
        xs: &[Vec<f32>],
        qrs: &[Vec<f32>],
        new_latents: &[(usize, Vec<f32>)],
        start_pos: usize,
        offset: i32,
        ratio: usize,
        inv_freqs: &[f64],
        iw: &Ds41IndexerWeights,
        session: &mut Ds41SessionState,
        shared: &mut SharedAttnFrame,
        pre_q: Option<Vec<Vec<f32>>>,
        pre_w_proj: Option<Vec<Vec<f32>>>,
    ) -> CoreResult<Vec<Vec<i32>>> {
        let seqlen = xs.len();
        let end_pos = start_pos + seqlen;
        let compress_len = end_pos / ratio;
        let n_ih = self.cfg.index_n_heads;
        let ihd = self.cfg.index_head_dim;

        // If this layer owns K (is a kv_source_layer), append new native packed FP4+UE8M0 index keys.
        if self.cfg.is_kv_source(layer_id)
            && !new_latents.is_empty()
            && let (Some(wk), Some(k_norm)) = (&iw.wk, &iw.k_norm)
        {
            if let std::collections::btree_map::Entry::Vacant(e) = session.index_k.entry(layer_id) {
                e.insert(PackedIndexKCache::new(ihd)?);
            }
            if let Some(k_cache) = session.index_k.get_mut(&layer_id) {
                // Use direct CPU matvec for tiny `[128, 512]` `wk` whenever `pre_q` came from an
                // active `Ds41VerifyPipe` (avoids re-locking `DS41_VERIFY_RT.scratch` & GPU dispatch overhead).
                let k_raw_all: Vec<Vec<f32>> =
                    if pre_q.is_some() || wk.rows().saturating_mul(wk.cols()) <= 131_072 {
                        let mut out = Vec::with_capacity(new_latents.len());
                        for (_, v) in new_latents {
                            out.push(linear_vec_cpu(v, wk, true)?);
                        }
                        out
                    } else {
                        let lat_vecs: Vec<Vec<f32>> =
                            new_latents.iter().map(|(_, v)| v.clone()).collect();
                        linear_batch_vecs(&lat_vecs, wk, true)?
                    };
                for ((g_idx, _), k_raw) in new_latents.iter().zip(k_raw_all) {
                    let rope_pos = g_idx * ratio;
                    let mut k = rms_norm_bf16(&k_raw, k_norm, self.cfg.rms_norm_eps);
                    apply_rotary_emb_tail(&mut k, rope_pos, inv_freqs, false);
                    k_cache.set_from_f32(*g_idx, &k)?;
                }
            }
        }

        let Some(k_cache) = session.index_k.get(&kv_src) else {
            return Ok(vec![Vec::new(); seqlen]);
        };
        let avail_k = compress_len.min(k_cache.len());
        if avail_k == 0 {
            return Ok(vec![Vec::new(); seqlen]);
        }

        let w_scale = (ihd as f32).sqrt().recip() * (n_ih as f32).sqrt().recip();
        let is_cand_src = self.cfg.candidate_source_layer == Some(layer_id);
        let uses_cands = self
            .cfg
            .candidate_source_layer
            .is_some_and(|src| src < layer_id);
        let topk = self.cfg.index_topk.min(avail_k);

        let mut all_idxs = Vec::with_capacity(seqlen);
        let mut new_cands = if is_cand_src {
            Vec::with_capacity(seqlen)
        } else {
            Vec::new()
        };

        let mut q_all = match pre_q {
            Some(v) => v,
            None => linear_batch_vecs(qrs, &iw.wq_b, true)?,
        };
        let mut w_proj_all = match pre_w_proj {
            Some(v) => v,
            None => linear_batch_vecs(xs, &iw.weights_proj, true)?,
        };

        if seqlen > 1 && avail_k < 1024 {
            // Parallelize all `M` tokens' RoPE + FP4 act_quant + `score_cpu` + top-k across CPU cores!
            let mut par_idxs: Vec<Vec<i32>> = vec![Vec::new(); seqlen];
            let mut par_cands: Vec<Vec<bool>> = vec![Vec::new(); seqlen];
            let cand_topk_blocks = self.cfg.candidate_topk_blocks;
            let cand_block_size = self.cfg.candidate_block_size;
            let shared_cands = &shared.candidates;
            std::thread::scope(|s| {
                for (t, (((q_slice, w_slice), idx_dst), cand_slot)) in q_all
                    .iter_mut()
                    .zip(w_proj_all.iter_mut())
                    .zip(par_idxs.iter_mut())
                    .zip(par_cands.iter_mut())
                    .enumerate()
                {
                    let mask_opt = if uses_cands {
                        shared_cands.get(t).map(Vec::as_slice)
                    } else {
                        None
                    };
                    s.spawn(move || {
                        let pos = start_pos + t;
                        for h in 0..n_ih {
                            apply_rotary_emb_tail(
                                &mut q_slice[h * ihd..(h + 1) * ihd],
                                pos,
                                inv_freqs,
                                false,
                            );
                        }
                        fp4_act_quant_ue8m0_inplace(q_slice);
                        for w in w_slice.iter_mut() {
                            *w *= w_scale;
                        }
                        let q_comp_len = (pos + 1) / ratio;
                        let mut scores =
                            k_cache.score_cpu(q_slice, w_slice, avail_k, q_comp_len, n_ih);
                        if is_cand_src {
                            *cand_slot = select_candidate_blocks(
                                &scores,
                                q_comp_len,
                                cand_topk_blocks,
                                cand_block_size,
                            );
                        } else if let Some(mask) = mask_opt {
                            for (j, sc) in scores.iter_mut().enumerate() {
                                if !mask.get(j).copied().unwrap_or(false) {
                                    *sc = f32::NEG_INFINITY;
                                }
                            }
                        }
                        let mut order: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
                        if topk > 0 && topk < order.len() {
                            order.select_nth_unstable_by(topk - 1, |a, b| {
                                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                            });
                        }
                        let mut picked: Vec<usize> =
                            order.iter().take(topk).map(|&(idx, _)| idx).collect();
                        picked.sort_unstable();
                        *idx_dst = picked
                            .into_iter()
                            .map(|idx| {
                                if idx < q_comp_len {
                                    (idx as i32) + offset
                                } else {
                                    -1
                                }
                            })
                            .collect();
                    });
                }
            });
            all_idxs = par_idxs;
            if is_cand_src {
                new_cands = par_cands;
            }
        } else {
            for t in 0..seqlen {
                let pos = start_pos + t;
                let q = &mut q_all[t];
                for h in 0..n_ih {
                    apply_rotary_emb_tail(&mut q[h * ihd..(h + 1) * ihd], pos, inv_freqs, false);
                }
                fp4_act_quant_ue8m0_inplace(q);
                let w_proj = &mut w_proj_all[t];
                for w in w_proj.iter_mut() {
                    *w *= w_scale;
                }

                let q_comp_len = (pos + 1) / ratio;
                let mut scores = if let Some(res) = try_metal_indexer_score_fp4(
                    &k_cache.packed,
                    &k_cache.scales,
                    q,
                    w_proj,
                    avail_k,
                    q_comp_len,
                    n_ih,
                    ihd,
                ) {
                    res?
                } else {
                    k_cache.score_cpu(q, w_proj, avail_k, q_comp_len, n_ih)
                };

                if is_cand_src {
                    let mask = select_candidate_blocks(
                        &scores,
                        q_comp_len,
                        self.cfg.candidate_topk_blocks,
                        self.cfg.candidate_block_size,
                    );
                    new_cands.push(mask);
                } else if uses_cands && let Some(mask) = shared.candidates.get(t) {
                    for (j, s) in scores.iter_mut().enumerate() {
                        if !mask.get(j).copied().unwrap_or(false) {
                            *s = f32::NEG_INFINITY;
                        }
                    }
                }

                // O(N) deterministic top-k selection (critical for 1M context where `avail_k = 1M`).
                let mut order: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
                if topk > 0 && topk < order.len() {
                    order.select_nth_unstable_by(topk - 1, |a, b| {
                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                    });
                }
                let mut picked: Vec<usize> = order.iter().take(topk).map(|&(idx, _)| idx).collect();
                picked.sort_unstable();
                let mapped: Vec<i32> = picked
                    .into_iter()
                    .map(|idx| {
                        if idx < q_comp_len {
                            (idx as i32) + offset
                        } else {
                            -1
                        }
                    })
                    .collect();
                all_idxs.push(mapped);
            }
        }

        if is_cand_src {
            shared.candidates = new_cands;
        }
        Ok(all_idxs)
    }
}

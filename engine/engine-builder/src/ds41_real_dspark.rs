//! Official DeepSeek-V4.1-Flash-1214 DSpark (`mtp.0..2`) 5-Token Speculative Drafter &
//! Atomic Verify/Rollback Generation Loop matching `inference/model.py` lines 1022–1286.
//!
//! Architecture summary:
//! - Captures backbone attention inputs (`h.mean(dim=2)` AFTER Engram, BEFORE attention) at
//!   `cfg.dspark_target_layer_ids` (`[37, 38, 39]`), concatenated `[3 * dim]`.
//! - `mtp.0` projects `main_hidden -> main_x` via `main_proj + main_norm`.
//! - On prefill (`start_pos == 0`), `mtp.0..2` only seed their per-stage sliding-window KV caches.
//! - On decode (`main_pos > 0`), embeds `[cur_tok, noise_id, noise_id, noise_id, noise_id]`
//!   (`block_size = 5`, `noise_id = 128799`), runs 3 `DSparkBlock` stages with bidirectional block
//!   attention over `window_kv[0..min(win, main_pos + 1)] + draft_kv[5]` and 128-expert `top-3`
//!   expert-deduplicated Metal GPU MoE, projects backbone `lm_head` once for all 5 slots, refines
//!   sequentially with `markov_head.{embed, head}`, and computes `confidence_head`.
//! - Outputs `block_ids` of length `block_size + 1 = 6` verified in ONE `M = 6` Metal 4 NAX
//!   `Ds41VerifyPipe` backbone pass with O(1) atomic rollback (`< 650 KB` even at 1M context).

use std::collections::BTreeMap;
use std::time::Instant;

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_engine_core::realtime::CancellationToken;
use tensvode_quant_ops::{DS41_INIT_PRE_MIX, ds_hc_compute_coeffs_validated, hc_post_comb, hc_pre};

use crate::ds41_real_cuda::{try_cuda_batch_moe_dedup_ep, try_cuda_batch_wo_ab};
use crate::ds41_real_forward::{
    Ds41GenerateOutput, Ds41RealEngine, act_quant_fp8_ue8m0_inplace, apply_rotary_emb_tail_sincos,
    bf16_round, cpu_wo_a_grouped, linear_batch_group_vecs, linear_batch_vecs, linear_vec,
    precompute_rope_sincos, rms_norm_bf16, sample_logits_deterministic,
};
use crate::ds41_real_metal::{
    DS41_VERIFY_MAX_BATCH, Ds41WeightBuf, try_metal_batch_bidir_attn_wo_ab,
    try_metal_batch_moe_dedup, try_metal_resident_wo_ab,
};
use crate::ds41_real_weights::{Ds41ExpertWeights, Ds41LayerFixedWeights};

/// O(1) rollback snapshot for DSpark `mtp.0..num_mtp_layers` sliding-window KV slots.
pub struct Ds41DsparkRollback {
    start_pos: usize,
    win_size: usize,
    head_dim: usize,
    saved_slots: Vec<Vec<(usize, Vec<f32>)>>,
    /// Full pre-window backup populated whenever `max_tokens > win_size` so wrap-around rollback
    /// can never silently corrupt overwritten ring slots (`U07`).
    full_window_backup: Option<Vec<Vec<u8>>>,
}

/// Repeatable, non-consuming deep snapshot of all DSpark MTP sliding-window KV stages (`U07`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ds41DsparkFullSnapshot {
    pub win_size: usize,
    pub head_dim: usize,
    pub stage_window_bytes: Vec<Vec<u8>>,
}

/// Per-stage chronological pre-write undo journal (`(slot, old_vals)`) for `U07` exact unwind.
type StageUndoJournal = Vec<Vec<(usize, Vec<f32>)>>;

/// Mutable per-stage sliding-window KV cache state for DSpark (`mtp.0..num_mtp_layers`) stored
/// directly in zero-copy UMA [`Ds41WeightBuf`] (`MTLBuffer`) for single-sync GPU bidirectional
/// draft attention + `wo_a`/`wo_b`.
pub struct Ds41DsparkSession {
    window_kv: Vec<Ds41WeightBuf>,
    win_size: usize,
    head_dim: usize,
    /// Optional per-stage chronological pre-write undo journal (`(slot, old_vals)`) for exact
    /// reverse-order unwind across arbitrary wrap-around (`U07`, §5.2).
    undo_journal: Option<StageUndoJournal>,
}

impl Ds41DsparkSession {
    #[must_use]
    pub fn new(num_mtp_layers: usize, win_size: usize, head_dim: usize) -> Self {
        let win = win_size.max(1);
        let bytes = win * head_dim * 4;
        let mut window_kv = Vec::with_capacity(num_mtp_layers);
        for _ in 0..num_mtp_layers {
            if let Ok(buf) = Ds41WeightBuf::alloc_zeroed(bytes) {
                window_kv.push(buf);
            }
        }
        Self {
            window_kv,
            win_size: win,
            head_dim,
            undo_journal: None,
        }
    }

    #[must_use]
    pub const fn win_size(&self) -> usize {
        self.win_size
    }

    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    #[must_use]
    pub fn num_stages(&self) -> usize {
        self.window_kv.len()
    }

    /// Reads one stage's slot slice for parity verification (`U06`/`U07`).
    #[must_use]
    pub fn read_stage_slot(&self, stage_id: usize, slot: usize) -> Option<Vec<f32>> {
        let buf = self.window_kv.get(stage_id)?;
        let off = (slot % self.win_size) * self.head_dim;
        let sl = buf.as_f32_slice();
        sl.get(off..off + self.head_dim).map(ToOwned::to_owned)
    }

    /// Arms a chronological per-write reverse-undo journal (`U07`, §5.2).
    pub fn begin_undo_journal(&mut self) {
        self.undo_journal = Some(vec![Vec::new(); self.window_kv.len()]);
    }

    /// Writes `kv` into `(stage_id, slot)`, recording the overwritten value if an undo journal is armed.
    pub fn write_stage_slot(&mut self, stage_id: usize, slot: usize, kv: &[f32]) -> CoreResult<()> {
        let hd = self.head_dim;
        let s = slot % self.win_size;
        let off = s * hd;
        let buf = self.window_kv.get_mut(stage_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41DsparkSession::write_stage_slot",
                "stage_id out of bounds",
            )
        })?;
        let sl = buf.as_f32_slice_mut();
        if off + hd > sl.len() || kv.len() != hd {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41DsparkSession::write_stage_slot",
                "slot offset or kv head_dim mismatch",
            ));
        }
        if let Some(ref mut j) = self.undo_journal
            && let Some(stage_log) = j.get_mut(stage_id)
        {
            stage_log.push((s, sl[off..off + hd].to_vec()));
        }
        sl[off..off + hd].copy_from_slice(kv);
        Ok(())
    }

    /// Unwinds all journaled writes after `keep_writes_per_stage` strictly in reverse order (`U07`).
    /// Fails closed if no undo journal was armed (never silently corrupting wrapped slots).
    pub fn rollback_via_undo_journal(&mut self, keep_writes_per_stage: usize) -> CoreResult<()> {
        let Some(journal) = self.undo_journal.take() else {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "Ds41DsparkSession::rollback_via_undo_journal",
                "cannot rollback without an armed undo journal (refusing silent restore)",
            ));
        };
        let hd = self.head_dim;
        for (buf, entries) in self.window_kv.iter_mut().zip(journal) {
            let dst = buf.as_f32_slice_mut();
            let written = entries.len();
            let keep = keep_writes_per_stage.min(written);
            for (slot, old_vals) in entries.into_iter().skip(keep).rev() {
                let off = slot * hd;
                if off + hd <= dst.len() && old_vals.len() == hd {
                    dst[off..off + hd].copy_from_slice(&old_vals);
                }
            }
        }
        Ok(())
    }

    /// Captures a repeatable, non-consuming deep snapshot of all DSpark MTP stage KVs (`U07`).
    #[must_use]
    pub fn capture_repeatable_snapshot(&self) -> Ds41DsparkFullSnapshot {
        Ds41DsparkFullSnapshot {
            win_size: self.win_size,
            head_dim: self.head_dim,
            stage_window_bytes: self
                .window_kv
                .iter()
                .map(|b| b.as_bytes().to_vec())
                .collect(),
        }
    }

    /// Restores all DSpark MTP stage KVs from `snap` without consuming `snap` (`U07`).
    pub fn restore_from_snapshot(&mut self, snap: &Ds41DsparkFullSnapshot) -> CoreResult<()> {
        if snap.win_size != self.win_size
            || snap.head_dim != self.head_dim
            || snap.stage_window_bytes.len() != self.window_kv.len()
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41DsparkSession::restore_from_snapshot",
                "DSpark snapshot geometry mismatch",
            ));
        }
        for (buf, bytes) in self.window_kv.iter_mut().zip(&snap.stage_window_bytes) {
            if buf.len() != bytes.len() {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "Ds41DsparkSession::restore_from_snapshot",
                    "DSpark stage byte length mismatch",
                ));
            }
            buf.as_bytes_mut().copy_from_slice(bytes);
        }
        self.undo_journal = None;
        Ok(())
    }

    /// Captures O(1) rollback snapshot for up to `max_tokens` sliding-window slots from `start_pos`.
    /// When `max_tokens > win_size`, captures a full-window safety backup so wrap-around rollback
    /// cannot silently retain overwritten slots (`U07`).
    #[must_use]
    pub fn snapshot_window(&self, start_pos: usize, max_tokens: usize) -> Ds41DsparkRollback {
        let win = self.win_size;
        let hd = self.head_dim;
        let mut saved_slots = Vec::with_capacity(self.window_kv.len());
        let cap = max_tokens.min(win);
        for buf in &self.window_kv {
            let sl = buf.as_f32_slice();
            let mut entries = Vec::with_capacity(cap);
            for t in 0..cap {
                let slot = (start_pos + t) % win;
                let off = slot * hd;
                if off + hd <= sl.len() {
                    entries.push((slot, sl[off..off + hd].to_vec()));
                }
            }
            saved_slots.push(entries);
        }
        let full_window_backup = if max_tokens > win {
            Some(
                self.window_kv
                    .iter()
                    .map(|b| b.as_bytes().to_vec())
                    .collect(),
            )
        } else {
            None
        };
        Ds41DsparkRollback {
            start_pos,
            win_size: win,
            head_dim: hd,
            saved_slots,
            full_window_backup,
        }
    }

    /// Restores rejected sliding-window slots `[start_pos + keep .. start_pos + max_tokens)`.
    pub fn rollback_to(&mut self, snap: Ds41DsparkRollback, keep: usize) {
        let hd = snap.head_dim;
        let _ = (snap.start_pos, snap.win_size);
        if let Some(backup) = snap.full_window_backup
            && keep == 0
        {
            for (buf, bytes) in self.window_kv.iter_mut().zip(backup) {
                if buf.len() == bytes.len() {
                    buf.as_bytes_mut().copy_from_slice(&bytes);
                }
            }
            return;
        }
        for (buf, entries) in self.window_kv.iter_mut().zip(snap.saved_slots) {
            let dst = buf.as_f32_slice_mut();
            for (slot, old_vals) in entries.into_iter().skip(keep).rev() {
                let off = slot * hd;
                if off + hd <= dst.len() && old_vals.len() == hd {
                    dst[off..off + hd].copy_from_slice(&old_vals);
                }
            }
        }
    }
}

/// Output of one DSpark drafting pass (`block_ids` has length `block_size + 1`, typically `6`).
#[derive(Clone, Debug)]
pub struct Ds41DsparkDraft {
    /// `[cur_tok, d1, d2, ..., d_block_size]` ready for `Ds41RealEngine::verify_draft_block`.
    pub block_ids: Vec<u32>,
    /// Per-draft-slot FP32 confidence logits from `mtp.{last}.confidence_head`.
    pub confidence: Vec<f32>,
}

/// Result of speculative DSpark + Metal 4 NAX verified generation.
#[derive(Clone, Debug)]
pub struct Ds41SpecGenerateOutput {
    pub base: Ds41GenerateOutput,
    pub used_dspark: bool,
    pub verify_cycles: usize,
    pub total_accepted_drafts: usize,
    pub mean_tokens_per_cycle: f64,
    pub total_draft_ms: f64,
    pub total_verify_ms: f64,
}

impl Ds41RealEngine {
    /// Creates a fresh DSpark (`mtp.0..num_mtp_layers`) sliding-window KV session.
    #[must_use]
    pub fn new_dspark_session(&self) -> Ds41DsparkSession {
        Ds41DsparkSession::new(
            self.config().num_mtp_layers,
            self.config().sliding_window,
            self.config().head_dim,
        )
    }

    /// Seeds `mtp.0..num_mtp_layers` sliding-window KV caches from backbone target-layer hidden
    /// states `main_hiddens` (`[seqlen][n_targets * dim]`) at positions `[start_pos .. start_pos + seqlen)`.
    /// Matches `DSparkAttention.forward(..., start_pos=0)` and multi-token post-accept KV seeding.
    pub fn dspark_seed_main_hiddens(
        &self,
        main_hiddens: &[Vec<f32>],
        start_pos: usize,
        dspark: &mut Ds41DsparkSession,
    ) -> CoreResult<()> {
        let cfg = self.config();
        let n_stages = cfg.num_mtp_layers;
        if main_hiddens.is_empty() || n_stages == 0 {
            return Ok(());
        }
        let stage0 = self.weights().load_mtp_stage(0)?;
        let (Some(main_proj), Some(main_norm)) =
            (stage0.main_proj.as_ref(), stage0.main_norm.as_ref())
        else {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "Ds41RealEngine::dspark_seed_main_hiddens",
                "mtp.0 missing main_proj / main_norm",
            ));
        };
        let proj_all = linear_batch_vecs(main_hiddens, main_proj, true)?;
        let main_xs: Vec<Vec<f32>> = proj_all
            .iter()
            .map(|v| rms_norm_bf16(v, main_norm, cfg.rms_norm_eps))
            .collect();
        let inv_freqs = self.swa_inv_freqs();
        let win = dspark.win_size;

        for stage_id in 0..n_stages {
            let st = self.weights().load_mtp_stage(stage_id)?;
            let kv_raws = linear_batch_vecs(&main_xs, &st.block.wkv, true)?;
            for (t, kv_raw) in kv_raws.iter().enumerate() {
                let pos = start_pos + t;
                let sc = precompute_rope_sincos(pos, inv_freqs);
                let mut kv = rms_norm_bf16(kv_raw, &st.block.kv_norm, cfg.rms_norm_eps);
                apply_rotary_emb_tail_sincos(&mut kv, &sc, false);
                act_quant_fp8_ue8m0_inplace(&mut kv);
                let slot = pos % win;
                dspark.write_stage_slot(stage_id, slot, &kv)?;
            }
        }
        Ok(())
    }

    /// Runs one official DSpark (`mtp.0..2`) 5-token drafting step matching `Transformer.forward_spec`:
    /// - `cur_tok`: most recent verified token (sits at position `main_pos + 1`).
    /// - `last_main_hidden`: backbone target-layer hidden state from `main_pos` (`[n_targets * dim]`).
    /// - `main_pos`: committed position of `last_main_hidden` (must be `> 0` after prefill).
    pub fn dspark_draft_block(
        &self,
        cur_tok: u32,
        last_main_hidden: &[f32],
        main_pos: usize,
        temperature: f32,
        dspark: &mut Ds41DsparkSession,
    ) -> CoreResult<Ds41DsparkDraft> {
        let cfg = self.config();
        let n_stages = cfg.num_mtp_layers;
        let block_size = cfg.dspark_block_size;
        if n_stages == 0 || block_size == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "Ds41RealEngine::dspark_draft_block",
                "model config has no DSpark MTP stages",
            ));
        }
        if block_size + 1 > DS41_VERIFY_MAX_BATCH {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41RealEngine::dspark_draft_block",
                format!("dspark_block_size {block_size} exceeds max verify batch"),
            ));
        }

        let dim = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let hd = cfg.head_dim;
        let n_heads = cfg.num_attention_heads;
        let win = dspark.win_size;
        let inv_freqs = self.swa_inv_freqs();

        // 1. `mtp.0.forward_embed(main_hidden, cur_tok)` (`inference/model.py` L1131-1138).
        let stage0 = self.weights().load_mtp_stage(0)?;
        let (Some(main_proj), Some(main_norm)) =
            (stage0.main_proj.as_ref(), stage0.main_norm.as_ref())
        else {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "Ds41RealEngine::dspark_draft_block",
                "mtp.0 missing main_proj / main_norm",
            ));
        };
        let main_x = rms_norm_bf16(
            &linear_vec(last_main_hidden, main_proj, true)?,
            main_norm,
            cfg.rms_norm_eps,
        );

        let mut draft_input_ids = vec![cfg.dspark_noise_token_id; block_size];
        draft_input_ids[0] = cur_tok;
        let mut h_streams: Vec<Vec<f32>> = Vec::with_capacity(block_size);
        for &tid in &draft_input_ids {
            let emb = self.weights().read_embed_row(tid)?;
            let mut expanded = Vec::with_capacity(hc * dim);
            for _ in 0..hc {
                expanded.extend_from_slice(&emb);
            }
            h_streams.push(expanded);
        }
        let mut pre_mixes: Vec<[f32; 4]> = vec![DS41_INIT_PRE_MIX; block_size];
        let main_sc = precompute_rope_sincos(main_pos, inv_freqs);
        let draft_sincos: Vec<Vec<(f64, f64)>> = (0..block_size)
            .map(|t| precompute_rope_sincos(main_pos + 1 + t, inv_freqs))
            .collect();
        let win_valid = (main_pos + 1).min(win);
        let scale = (hd as f64).sqrt().recip();

        // 2. Run all `DSparkBlock` stages (`mtp.0..num_mtp_layers`).
        for (stage_id, wkv_flat) in dspark.window_kv.iter_mut().enumerate().take(n_stages) {
            let st = self.weights().load_mtp_stage(stage_id)?;
            let lw = &st.block;

            // 2a. Update `mtp.{stage}.window_kv[main_pos % win] = main_kv`.
            let mut main_kv = rms_norm_bf16(
                &linear_vec(&main_x, &lw.wkv, true)?,
                &lw.kv_norm,
                cfg.rms_norm_eps,
            );
            apply_rotary_emb_tail_sincos(&mut main_kv, &main_sc, false);
            act_quant_fp8_ue8m0_inplace(&mut main_kv);
            let mslot = main_pos % win;
            wkv_flat.as_f32_slice_mut()[mslot * hd..(mslot + 1) * hd].copy_from_slice(&main_kv);

            // 2b. Attention HC collapse + RMSNorm.
            let mut attn_inputs = Vec::with_capacity(block_size);
            let mut attn_coeffs = Vec::with_capacity(block_size);
            for t in 0..block_size {
                let coeffs = ds_hc_compute_coeffs_validated(&h_streams[t], &lw.hc_attn)?;
                let collapsed = hc_pre(&h_streams[t], &pre_mixes[t], dim)?;
                let normed = rms_norm_bf16(&collapsed, &lw.attn_norm, cfg.rms_norm_eps);
                attn_coeffs.push(coeffs);
                attn_inputs.push(normed);
            }

            // 2c. Fused batched QKV projections (`wq_a + wkv` in ONE Metal command buffer + `wq_b`).
            let mut qkv_pair =
                linear_batch_group_vecs(&attn_inputs, &[(&lw.wq_a, true), (&lw.wkv, true)])?;
            let kv_raw_all = qkv_pair.pop().unwrap_or_default();
            let qr_raw_all = qkv_pair.pop().unwrap_or_default();
            let qrs: Vec<Vec<f32>> = qr_raw_all
                .iter()
                .map(|qr| rms_norm_bf16(qr, &lw.q_norm, cfg.rms_norm_eps))
                .collect();
            let mut qs = linear_batch_vecs(&qrs, &lw.wq_b, true)?;
            let mut draft_kvs = Vec::with_capacity(block_size);
            for t in 0..block_size {
                let sc = &draft_sincos[t];
                for h in 0..n_heads {
                    apply_rotary_emb_tail_sincos(&mut qs[t][h * hd..(h + 1) * hd], sc, false);
                }
                let mut kv = rms_norm_bf16(&kv_raw_all[t], &lw.kv_norm, cfg.rms_norm_eps);
                apply_rotary_emb_tail_sincos(&mut kv, sc, false);
                act_quant_fp8_ue8m0_inplace(&mut kv);
                draft_kvs.push(kv);
            }

            // 2d. Fused GPU batched `M = block_size` bidirectional block attention + grouped
            //     `wo_a` + `wo_b` in ONE Metal 4 command buffer (replacing CPU 64-head attn +
            //     5 separate `wo_ab` GPU syncs per MTP stage!).
            let o_groups = cfg.o_groups;
            let o_rank = cfg.o_lora_rank;
            let group_in = lw.wo_a_group_in;
            let half_rd = inv_freqs.len();
            let mut q_flat_gpu = Vec::with_capacity(block_size * n_heads * hd);
            let mut kv_flat_gpu = Vec::with_capacity(block_size * hd);
            let mut sincos_gpu = Vec::with_capacity(block_size * half_rd);
            for t in 0..block_size {
                q_flat_gpu.extend_from_slice(&qs[t]);
                kv_flat_gpu.extend_from_slice(&draft_kvs[t]);
                for &(s, c) in &draft_sincos[t] {
                    sincos_gpu.push((s as f32, c as f32));
                }
            }

            let attn_outs = if let Some(res) = try_metal_batch_bidir_attn_wo_ab(
                &q_flat_gpu,
                &kv_flat_gpu,
                wkv_flat,
                win,
                main_pos + 1,
                block_size,
                &lw.attn_sink_buf,
                &sincos_gpu,
                half_rd,
                n_heads,
                hd,
                &lw.wo_a,
                o_groups,
                o_rank,
                group_in,
                &lw.wo_b,
            ) {
                let y_flat = res?;
                let mut outs = Vec::with_capacity(block_size);
                for t in 0..block_size {
                    outs.push(y_flat[t * dim..(t + 1) * dim].to_vec());
                }
                outs
            } else {
                // CPU fallback for non-Metal builds or non-resident test matrices.
                let wkv_slice = wkv_flat.as_f32_slice();
                let mut active_keys: Vec<&[f32]> = Vec::with_capacity(win_valid + block_size);
                for slot in 0..win_valid {
                    active_keys.push(&wkv_slice[slot * hd..(slot + 1) * hd]);
                }
                for kv in &draft_kvs {
                    active_keys.push(kv.as_slice());
                }
                let sink = lw.attn_sink.as_slice();
                let o_flat_len = n_heads * hd;
                let mut o_flats_all = vec![0.0_f32; block_size * o_flat_len];
                for t in 0..block_size {
                    let o_flat = &mut o_flats_all[t * o_flat_len..(t + 1) * o_flat_len];
                    let q_t = qs[t].as_slice();
                    let sc_t = draft_sincos[t].as_slice();
                    let run_heads = |h_start: usize, out_slice: &mut [f32]| {
                        let mut scores = vec![0.0_f64; active_keys.len()];
                        let mut acc = vec![0.0_f64; hd];
                        let n_local = out_slice.len() / hd;
                        for lh in 0..n_local {
                            let h = h_start + lh;
                            let q_h = &q_t[h * hd..(h + 1) * hd];
                            let mut max_s = -1e30_f64;
                            for (ki, &kv_v) in active_keys.iter().enumerate() {
                                let mut dot = 0.0_f64;
                                for d in 0..hd {
                                    dot += f64::from(q_h[d]) * f64::from(kv_v[d]);
                                }
                                let s = dot * scale;
                                if s > max_s {
                                    max_s = s;
                                }
                                scores[ki] = s;
                            }
                            let mut sum_exp = 0.0_f64;
                            acc.fill(0.0);
                            for (&kv_v, &s) in active_keys.iter().zip(scores.iter()) {
                                let w = (s - max_s).exp();
                                sum_exp += w;
                                for d in 0..hd {
                                    acc[d] += w * f64::from(kv_v[d]);
                                }
                            }
                            sum_exp += (f64::from(sink[h]) - max_s).exp();
                            let inv_sum = if sum_exp > 0.0 { sum_exp.recip() } else { 0.0 };
                            let o_h = &mut out_slice[lh * hd..(lh + 1) * hd];
                            for d in 0..hd {
                                o_h[d] = bf16_round((acc[d] * inv_sum) as f32);
                            }
                            apply_rotary_emb_tail_sincos(o_h, sc_t, true);
                        }
                    };
                    if n_heads >= 16 {
                        let nt = std::thread::available_parallelism()
                            .map(std::num::NonZeroUsize::get)
                            .unwrap_or(1)
                            .min(8);
                        let hpc = n_heads.div_ceil(nt);
                        std::thread::scope(|s| {
                            for (ci, chunk) in o_flat.chunks_mut(hpc * hd).enumerate() {
                                let hs = ci * hpc;
                                s.spawn(move || run_heads(hs, chunk));
                            }
                        });
                    } else {
                        run_heads(0, o_flat);
                    }
                }

                // Fused batched `wo_a -> wo_b` across all `block_size` draft tokens on CUDA GPU,
                // or per-token Metal / CPU fallback.
                let mut outs = Vec::with_capacity(block_size);
                if let Some(res) = try_cuda_batch_wo_ab(
                    &lw.wo_a,
                    o_groups,
                    o_rank,
                    group_in,
                    &lw.wo_b,
                    &o_flats_all,
                    block_size,
                ) {
                    let y_flat = res?;
                    for t in 0..block_size {
                        outs.push(y_flat[t * dim..(t + 1) * dim].to_vec());
                    }
                } else {
                    for t in 0..block_size {
                        let o_slice = &mut o_flats_all[t * o_flat_len..(t + 1) * o_flat_len];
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
                        outs.push(attn_out);
                    }
                }
                outs
            };

            // 2e. Attention HC post combine.
            for t in 0..block_size {
                let updated = hc_post_comb(
                    &h_streams[t],
                    &attn_outs[t],
                    &attn_coeffs[t].post,
                    &attn_coeffs[t].comb,
                    dim,
                )?;
                h_streams[t] = updated.into_iter().map(bf16_round).collect();
            }

            // 2f. FFN HC + deduplicated 128-expert `top-3` MoE across all `block_size` draft tokens!
            let mut ffn_coeffs_all = Vec::with_capacity(block_size);
            let mut ffn_normed_all = Vec::with_capacity(block_size);
            for t in 0..block_size {
                let ffn_coeffs = ds_hc_compute_coeffs_validated(&h_streams[t], &lw.hc_ffn)?;
                let collapsed = hc_pre(&h_streams[t], &attn_coeffs[t].pre, dim)?;
                let normed = rms_norm_bf16(&collapsed, &lw.ffn_norm, cfg.rms_norm_eps);
                ffn_coeffs_all.push(ffn_coeffs);
                ffn_normed_all.push(normed);
            }
            let moe_outs = self.dspark_moe_batch(
                cfg.num_hidden_layers + stage_id,
                &ffn_normed_all,
                lw,
                cfg.dspark_num_experts_per_tok,
            )?;
            for t in 0..block_size {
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
        }

        // 3. Final stage `forward_head` (`inference/model.py` L1140-1159):
        //    backbone `lm_head` (1 batched read!) + 5 serial Markov steps + confidence head!
        let last_st = self.weights().load_mtp_stage(n_stages - 1)?;
        let Some(head) = last_st.head.as_ref() else {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "Ds41RealEngine::dspark_draft_block",
                "final mtp stage missing norm / markov_head / confidence_head",
            ));
        };
        let mut x_collapsed = Vec::with_capacity(block_size);
        let mut x_normed = Vec::with_capacity(block_size);
        for t in 0..block_size {
            let xc = hc_pre(&h_streams[t], &pre_mixes[t], dim)?;
            x_normed.push(rms_norm_bf16(&xc, &head.norm, cfg.rms_norm_eps));
            x_collapsed.push(xc);
        }
        let lm_head = self.weights().load_lm_head()?;
        let mut logits_all = linear_batch_vecs(&x_normed, &lm_head, false)?;

        let mut output_ids = vec![0_u32; block_size + 1];
        output_ids[0] = cur_tok;
        let mut confidence = Vec::with_capacity(block_size);
        let conf_w = &head.confidence_proj;

        for i in 0..block_size {
            let m_emb = head.markov_embed.read_row_f32(output_ids[i] as usize)?;
            let logits_bias = linear_vec(&m_emb, &head.markov_head, false)?;
            for (l, &b) in logits_all[i].iter_mut().zip(logits_bias.iter()) {
                *l += b;
            }
            output_ids[i + 1] =
                sample_logits_deterministic(&logits_all[i], temperature, (main_pos + 2 + i) as u64);
            let mut c_acc = 0.0_f64;
            for (d, &xv) in x_collapsed[i].iter().enumerate() {
                if let Some(&w) = conf_w.get(d) {
                    c_acc += f64::from(xv) * f64::from(w);
                }
            }
            for (r, &mv) in m_emb.iter().enumerate() {
                if let Some(&w) = conf_w.get(dim + r) {
                    c_acc += f64::from(mv) * f64::from(w);
                }
            }
            confidence.push(c_acc as f32);
        }

        Ok(Ds41DsparkDraft {
            block_ids: output_ids,
            confidence,
        })
    }

    /// Deduplicated `M = block_size` (`5`-token) MoE for DSpark `mtp.0..2` (`top-3` of 128 experts).
    fn dspark_moe_batch(
        &self,
        virtual_layer_id: usize,
        xs: &[Vec<f32>],
        lw: &Ds41LayerFixedWeights,
        top_k: usize,
    ) -> CoreResult<Vec<Vec<f32>>> {
        let cfg = self.config();
        let m = xs.len();
        let dim = cfg.hidden_size;
        let raw_scores_all = linear_batch_vecs(xs, &lw.gate_weight, false)?;
        let inv_temp = 1.0 / cfg.gate_temp.max(1e-6);

        let mut unique_ids: Vec<usize> = Vec::new();
        let mut unique_masks: Vec<u32> = Vec::new();
        let mut unique_weights: Vec<[f32; DS41_VERIFY_MAX_BATCH]> = Vec::new();
        let mut eid_to_slot: BTreeMap<usize, usize> = BTreeMap::new();

        for (t, raw_scores) in raw_scores_all.iter().enumerate() {
            let mut scores = Vec::with_capacity(raw_scores.len());
            for &r in raw_scores {
                let v = f64::from(r * inv_temp);
                let s = match cfg.scoring_func.as_str() {
                    "sigmoid" => 1.0 / (1.0 + (-v).exp()),
                    _ => {
                        let sp = if v > 20.0 {
                            v
                        } else if v < -20.0 {
                            v.exp()
                        } else {
                            (1.0 + v.exp()).ln()
                        };
                        sp.sqrt()
                    }
                };
                scores.push(s as f32);
            }
            if cfg.scoring_func == "softmax" {
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0_f64;
                for s in &mut scores {
                    let e = (f64::from(*s - mx)).exp();
                    sum += e;
                    *s = e as f32;
                }
                for s in &mut scores {
                    *s = (f64::from(*s) / sum) as f32;
                }
            }
            let mut biased: Vec<(usize, f32)> = scores
                .iter()
                .enumerate()
                .map(|(i, &s)| (i, s + lw.gate_bias.get(i).copied().unwrap_or(0.0)))
                .collect();
            biased.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let k = top_k.min(biased.len());
            let mut w_sum = 0.0_f64;
            for &(eid, _) in biased.iter().take(k) {
                w_sum += f64::from(scores[eid]);
            }
            let denom = if cfg.norm_topk_prob && k > 1 {
                w_sum + 1e-20
            } else {
                1.0
            };
            for &(eid, _) in biased.iter().take(k) {
                let rw = ((f64::from(scores[eid]) / denom) as f32) * cfg.routed_scaling_factor;
                if let Some(&slot) = eid_to_slot.get(&eid) {
                    unique_masks[slot] |= 1_u32 << t;
                    unique_weights[slot][t] = rw;
                } else {
                    let slot = unique_ids.len();
                    eid_to_slot.insert(eid, slot);
                    unique_ids.push(eid);
                    unique_masks.push(1_u32 << t);
                    let mut w8 = [0.0_f32; DS41_VERIFY_MAX_BATCH];
                    w8[t] = rw;
                    unique_weights.push(w8);
                }
            }
        }

        let experts = self
            .weights()
            .load_routed_experts_batch(virtual_layer_id, &unique_ids)?;
        let mut x_flat = Vec::with_capacity(m * dim);
        for x in xs {
            x_flat.extend_from_slice(x);
        }
        let routed_refs: Vec<(&Ds41ExpertWeights, u32, [f32; DS41_VERIFY_MAX_BATCH])> = experts
            .iter()
            .zip(unique_masks.iter())
            .zip(unique_weights.iter())
            .map(|((arc, &mask), &w8)| (arc.as_ref(), mask, w8))
            .collect();
        if let Some(res) = try_metal_batch_moe_dedup(
            &x_flat,
            m,
            &routed_refs,
            &lw.shared_w1,
            &lw.shared_w2,
            &lw.shared_w3,
            cfg.swiglu_limit,
        ) {
            let y_flat = res?;
            let mut outs = Vec::with_capacity(m);
            for t in 0..m {
                outs.push(y_flat[t * dim..(t + 1) * dim].to_vec());
            }
            return Ok(outs);
        }

        let cuda_routed_refs: Vec<(usize, &Ds41ExpertWeights, u32, [f32; DS41_VERIFY_MAX_BATCH])> =
            unique_ids
                .iter()
                .zip(experts.iter())
                .zip(unique_masks.iter())
                .zip(unique_weights.iter())
                .map(|(((&eid, arc), &mask), &w8)| (eid, arc.as_ref(), mask, w8))
                .collect();
        if let Some(res) = try_cuda_batch_moe_dedup_ep(
            &x_flat,
            m,
            &cuda_routed_refs,
            &lw.shared_w1,
            &lw.shared_w2,
            &lw.shared_w3,
            cfg.swiglu_limit,
        ) {
            let y_flat = res?;
            let mut outs = Vec::with_capacity(m);
            for t in 0..m {
                outs.push(y_flat[t * dim..(t + 1) * dim].to_vec());
            }
            return Ok(outs);
        }

        let limit = cfg.swiglu_limit;
        let run_swiglu = |x: &[f32],
                          w1: &crate::ds41_real_weights::Ds41LinearWeight,
                          w2: &crate::ds41_real_weights::Ds41LinearWeight,
                          w3: &crate::ds41_real_weights::Ds41LinearWeight,
                          rw: f32|
         -> CoreResult<Vec<f32>> {
            let mut g = linear_vec(x, w1, true)?;
            let mut u = linear_vec(x, w3, true)?;
            let mut act = Vec::with_capacity(g.len());
            for (gv, uv) in g.iter_mut().zip(u.iter_mut()) {
                if limit > 0.0 {
                    *uv = uv.clamp(-limit, limit);
                    *gv = gv.min(limit);
                }
                let gf = f64::from(*gv);
                let silu = gf / (1.0 + (-gf).exp());
                act.push(bf16_round((silu * f64::from(*uv) * f64::from(rw)) as f32));
            }
            linear_vec(&act, w2, true)
        };
        let mut outs = vec![vec![0.0_f32; dim]; m];
        for ((exp, &mask), &w8) in experts
            .iter()
            .zip(unique_masks.iter())
            .zip(unique_weights.iter())
        {
            for t in 0..m {
                if (mask & (1_u32 << t)) != 0 {
                    let y = run_swiglu(&xs[t], &exp.w1, &exp.w2, &exp.w3, w8[t])?;
                    for d in 0..dim {
                        outs[t][d] += y[d];
                    }
                }
            }
        }
        for t in 0..m {
            let sh = run_swiglu(&xs[t], &lw.shared_w1, &lw.shared_w2, &lw.shared_w3, 1.0)?;
            for d in 0..dim {
                outs[t][d] = bf16_round(outs[t][d] + sh[d]);
            }
        }
        Ok(outs)
    }

    /// Runs prompt prefill followed by DSpark (`mtp.0..2`) 5-token speculative drafting +
    /// Metal 4 NAX `M = 6` batched verification with atomic O(1) rollback.
    /// Automatically falls back to standard `generate_tokens` if `mtp.*` weights are absent.
    pub fn generate_tokens_speculative(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        temperature: f32,
    ) -> CoreResult<Ds41SpecGenerateOutput> {
        self.generate_tokens_speculative_streaming(prompt, max_new_tokens, temperature, None, None)
    }

    /// Streaming, barge-in cancellable DSpark + Metal 4 NAX `M = 6` speculative generation.
    /// Invokes `on_delta(text_piece)` for EVERY verified token immediately upon commit and polls
    /// `cancel` before every draft/verify cycle for sub-frame SSE/WebSocket/QUIC abort.
    #[allow(clippy::type_complexity)]
    pub fn generate_tokens_speculative_streaming(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        temperature: f32,
        cancel: Option<&CancellationToken>,
        mut on_delta: Option<&mut dyn FnMut(&str) -> CoreResult<()>>,
    ) -> CoreResult<Ds41SpecGenerateOutput> {
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(CoreError::Config(
                "temperature must be a finite value >= 0.0",
            ));
        }
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(CoreError::Cancelled(
                "DS41 generation cancelled before start",
            ));
        }
        if !self.weights().has_mtp_weights() || std::env::var_os("TV_DS41_DISABLE_DSPARK").is_some()
        {
            // Streaming M=1 fallback when MTP weights are absent or DSpark explicitly disabled.
            let max_new = max_new_tokens.max(1);
            let t_start = Instant::now();
            let prompt_tokens = self.tokenizer().encode_user_prompt(prompt)?;
            let mut session = self.new_session();
            let mut logits = self.forward_logits(&prompt_tokens, 0, &mut session)?;
            let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            let mut generated = Vec::with_capacity(max_new);
            let mut emitted_text_len = 0_usize;
            let mut cur_pos = prompt_tokens.len();
            let mut finish_reason = "length";
            let mut next_tok = sample_logits_deterministic(&logits, temperature, cur_pos as u64);
            generated.push(next_tok);
            if let Some(cb) = on_delta.as_deref_mut()
                && next_tok != self.config().eos_token_id
            {
                let full = self.tokenizer().decode_tokens(&generated);
                if full.len() > emitted_text_len {
                    let piece = &full[emitted_text_len..];
                    emitted_text_len = full.len();
                    cb(piece)?;
                }
            }
            if next_tok == self.config().eos_token_id {
                finish_reason = "stop";
            } else {
                for step in 1..max_new {
                    if cancel.is_some_and(CancellationToken::is_cancelled) {
                        finish_reason = "cancelled";
                        break;
                    }
                    logits = self.forward_logits(&[next_tok], cur_pos, &mut session)?;
                    cur_pos += 1;
                    next_tok =
                        sample_logits_deterministic(&logits, temperature, (cur_pos + step) as u64);
                    generated.push(next_tok);
                    if next_tok == self.config().eos_token_id {
                        finish_reason = "stop";
                        break;
                    }
                    if let Some(cb) = on_delta.as_deref_mut() {
                        let full = self.tokenizer().decode_tokens(&generated);
                        if full.len() > emitted_text_len {
                            let piece = &full[emitted_text_len..];
                            emitted_text_len = full.len();
                            cb(piece)?;
                        }
                    }
                }
            }
            let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            let decode_ms = (total_ms - ttft_ms).max(0.001);
            let itl_ms = if generated.len() > 1 {
                decode_ms / ((generated.len() - 1) as f64)
            } else {
                0.0
            };
            let decode_tok_s = (generated.len() as f64) / (total_ms / 1000.0).max(1e-6);
            let (wb, er) = self.weights().stats();
            let text = self.tokenizer().decode_tokens(&generated);
            return Ok(Ds41SpecGenerateOutput {
                base: Ds41GenerateOutput {
                    prompt_tokens,
                    generated_tokens: generated,
                    last_logits: logits,
                    text,
                    finish_reason,
                    ttft_ms,
                    itl_ms,
                    decode_tok_s,
                    total_ms,
                    verified_weight_bytes_read: wb,
                    verified_engram_rows_read: er,
                    backend_label: self.backend_label(),
                },
                used_dspark: false,
                verify_cycles: 0,
                total_accepted_drafts: 0,
                mean_tokens_per_cycle: 1.0,
                total_draft_ms: 0.0,
                total_verify_ms: 0.0,
            });
        }

        let cfg = self.config();
        let max_new = max_new_tokens.max(1);
        let t_start = Instant::now();
        let prompt_tokens = self.tokenizer().encode_user_prompt(prompt)?;
        let mut session = self.new_session();
        let mut dspark = self.new_dspark_session();

        // 1. Streaming chunked prompt prefill (`U06`): seeds DSpark MTP KV per chunk and drops
        //    non-final chunk hiddens/logits immediately, keeping peak live rows O(chunk_cap) even at 1M!
        let prefill_out =
            self.prefill_for_generation(&prompt_tokens, 0, &mut session, Some(&mut dspark))?;
        let mut last_logits = prefill_out.last_logits;
        let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;

        let mut generated = Vec::with_capacity(max_new);
        let mut emitted_text_len = 0_usize;
        let mut cur_pos = prompt_tokens.len();
        let mut finish_reason = "length";
        let mut cur_tok = sample_logits_deterministic(&last_logits, temperature, cur_pos as u64);
        generated.push(cur_tok);
        if let Some(cb) = on_delta.as_deref_mut()
            && cur_tok != cfg.eos_token_id
        {
            let full = self.tokenizer().decode_tokens(&generated);
            if full.len() > emitted_text_len {
                let piece = &full[emitted_text_len..];
                emitted_text_len = full.len();
                cb(piece)?;
            }
        }

        let mut verify_cycles = 0_usize;
        let mut total_accepted_drafts = 0_usize;
        let mut total_draft_ms = 0.0_f64;
        let mut total_verify_ms = 0.0_f64;

        if cur_tok == cfg.eos_token_id {
            finish_reason = "stop";
        } else if generated.len() < max_new && !cancel.is_some_and(CancellationToken::is_cancelled)
        {
            // Prime DSpark with first decode token `cur_tok` at `cur_pos` so `last_main_pos > 0`.
            let (step1_logits, step1_hiddens) =
                self.forward_batch_logits_with_hiddens(&[cur_tok], cur_pos, &mut session, true)?;
            last_logits = step1_logits.into_iter().next().unwrap_or_default();
            let mut last_main_hidden = step1_hiddens.into_iter().next().unwrap_or_default();
            let mut last_main_pos = cur_pos;
            cur_pos += 1;
            cur_tok = sample_logits_deterministic(&last_logits, temperature, cur_pos as u64);
            generated.push(cur_tok);
            if let Some(cb) = on_delta.as_deref_mut()
                && cur_tok != cfg.eos_token_id
            {
                let full = self.tokenizer().decode_tokens(&generated);
                if full.len() > emitted_text_len {
                    let piece = &full[emitted_text_len..];
                    emitted_text_len = full.len();
                    cb(piece)?;
                }
            }

            if cur_tok == cfg.eos_token_id {
                finish_reason = "stop";
            } else {
                while generated.len() < max_new {
                    if cancel.is_some_and(CancellationToken::is_cancelled) {
                        finish_reason = "cancelled";
                        break;
                    }
                    let rem = max_new - generated.len();
                    if rem == 1 {
                        let (sl, _) = self.forward_batch_logits_with_hiddens(
                            &[cur_tok],
                            cur_pos,
                            &mut session,
                            false,
                        )?;
                        last_logits = sl.into_iter().next().unwrap_or_default();
                        cur_pos += 1;
                        cur_tok =
                            sample_logits_deterministic(&last_logits, temperature, cur_pos as u64);
                        generated.push(cur_tok);
                        if cur_tok == cfg.eos_token_id {
                            finish_reason = "stop";
                        } else if let Some(cb) = on_delta.as_deref_mut() {
                            let full = self.tokenizer().decode_tokens(&generated);
                            if full.len() > emitted_text_len {
                                let piece = &full[emitted_text_len..];
                                cb(piece)?;
                            }
                        }
                        break;
                    }

                    let td0 = Instant::now();
                    let mut draft = self.dspark_draft_block(
                        cur_tok,
                        &last_main_hidden,
                        last_main_pos,
                        temperature,
                        &mut dspark,
                    )?;
                    total_draft_ms += td0.elapsed().as_secs_f64() * 1000.0;

                    if draft.block_ids.len() > rem {
                        draft.block_ids.truncate(rem.max(2));
                    }

                    let tv0 = Instant::now();
                    let step = self.verify_draft_block(
                        &draft.block_ids,
                        cur_pos,
                        &mut session,
                        temperature,
                        true,
                    )?;
                    total_verify_ms += tv0.elapsed().as_secs_f64() * 1000.0;
                    verify_cycles += 1;
                    total_accepted_drafts += step.accepted_draft_count;
                    last_logits = step.last_logits;

                    let mut hit_eos = false;
                    for &tok in &step.emitted_tokens {
                        generated.push(tok);
                        if tok == cfg.eos_token_id {
                            finish_reason = "stop";
                            hit_eos = true;
                            break;
                        }
                        if let Some(cb) = on_delta.as_deref_mut() {
                            let full = self.tokenizer().decode_tokens(&generated);
                            if full.len() > emitted_text_len {
                                let piece = &full[emitted_text_len..];
                                emitted_text_len = full.len();
                                cb(piece)?;
                            }
                        }
                        if generated.len() >= max_new {
                            break;
                        }
                    }
                    if hit_eos || generated.len() >= max_new {
                        break;
                    }

                    // Seed DSpark window KV with intermediate accepted positions `[0 .. keep - 1]`.
                    let keep = step.accepted_main_hiddens.len();
                    if keep > 1 {
                        self.dspark_seed_main_hiddens(
                            &step.accepted_main_hiddens[..keep - 1],
                            cur_pos,
                            &mut dspark,
                        )?;
                    }
                    if let Some(last_h) = step.accepted_main_hiddens.last() {
                        last_main_hidden = last_h.clone();
                        last_main_pos = step.new_pos - 1;
                    }
                    cur_pos = step.new_pos;
                    cur_tok = step.next_token;
                }
            }
        }

        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let decode_ms = (total_ms - ttft_ms).max(0.001);
        let itl_ms = if generated.len() > 1 {
            decode_ms / ((generated.len() - 1) as f64)
        } else {
            0.0
        };
        let decode_tok_s = (generated.len() as f64) / (total_ms / 1000.0).max(1e-6);
        let mean_tokens_per_cycle = if verify_cycles > 0 {
            ((total_accepted_drafts + verify_cycles) as f64) / (verify_cycles as f64)
        } else {
            1.0
        };
        let (wb, er) = self.weights().stats();
        let text = self.tokenizer().decode_tokens(&generated);

        Ok(Ds41SpecGenerateOutput {
            base: Ds41GenerateOutput {
                prompt_tokens,
                generated_tokens: generated,
                last_logits,
                text,
                finish_reason,
                ttft_ms,
                itl_ms,
                decode_tok_s,
                total_ms,
                verified_weight_bytes_read: wb,
                verified_engram_rows_read: er,
                backend_label: self.backend_label(),
            },
            used_dspark: true,
            verify_cycles,
            total_accepted_drafts,
            mean_tokens_per_cycle,
            total_draft_ms,
            total_verify_ms,
        })
    }
}

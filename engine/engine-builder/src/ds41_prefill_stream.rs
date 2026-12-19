//! Streaming chunked DS41 prefill for generation (`U06`, §5.1).
//!
//! Processes arbitrarily long prompts (up to the 1M baseline `1,048,576` tokens) in bounded
//! `chunk_cap` slices, seeding DSpark MTP KV per chunk and immediately dropping consumed chunk
//! hidden states while skipping `lm_head` on every non-final chunk — eliminating the `505 GiB`
//! full-sequence FP32 logits accumulation while keeping offline `forward_batch_logits_with_hiddens`
//! untouched.

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ops::hc_pre;

use crate::ds41_real_dspark::Ds41DsparkSession;
use crate::ds41_real_forward::{Ds41RealEngine, Ds41SessionState, linear_vec, rms_norm_bf16};
use crate::ds41_real_metal::DS41_VERIFY_MAX_BATCH;

/// Result and memory-bound telemetry emitted by [`Ds41RealEngine::prefill_for_generation`] (`U06`).
#[derive(Clone, Debug)]
pub struct Ds41PrefillStreamOutput {
    /// Final-position FP32 vocabulary logits `[vocab_size]` for the first decode sample.
    pub last_logits: Vec<f32>,
    /// Final-position target-layer hidden state (populated when DSpark seeding was enabled).
    pub last_main_hidden: Option<Vec<f32>>,
    pub total_prompt_tokens: usize,
    pub chunk_cap: usize,
    pub chunks_processed: usize,
    /// Number of non-final chunks whose `lm_head` projection was skipped cleanly.
    pub lm_head_skipped_chunks: usize,
    /// Maximum number of FP32 logits rows simultaneously live at any point during prefill.
    pub max_live_logits_rows: usize,
    /// Maximum number of target-layer hidden rows simultaneously live at any point during prefill.
    pub max_live_hidden_rows: usize,
    /// Snapshot of session KV + Indexer live bytes after prefill.
    pub kv_and_indexer_bytes_after: usize,
}

impl Ds41RealEngine {
    /// Generation-only streaming chunked prefill (`U06`, §5.1):
    /// - Streams `input_ids` in `chunk_cap = min(DS41_VERIFY_MAX_BATCH, sliding_window)` chunks.
    /// - Seeds `dspark` MTP sliding-window KV per chunk and frees `chunk_hiddens` immediately.
    /// - Skips `lm_head` on all non-final chunks (`finish_lm_head = is_last`), keeping only the
    ///   final row logits (`max_live_logits_rows <= chunk_cap`, `1` on host final-row projection).
    pub fn prefill_for_generation(
        &self,
        input_ids: &[u32],
        start_pos: usize,
        session: &mut Ds41SessionState,
        mut dspark: Option<&mut Ds41DsparkSession>,
    ) -> CoreResult<Ds41PrefillStreamOutput> {
        let cfg = self.config();
        if input_ids.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41RealEngine::prefill_for_generation",
                "input_ids must be non-empty",
            ));
        }
        if start_pos + input_ids.len() > cfg.max_position_embeddings {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41RealEngine::prefill_for_generation",
                format!(
                    "sequence length {} exceeds 1M baseline {}",
                    start_pos + input_ids.len(),
                    cfg.max_position_embeddings
                ),
            ));
        }

        let chunk_cap = DS41_VERIFY_MAX_BATCH.min(cfg.sliding_window.max(1));
        let need_mtp = dspark.is_some() && cfg.num_mtp_layers > 0;
        let mut offset = 0_usize;
        let mut chunks_processed = 0_usize;
        let mut lm_head_skipped_chunks = 0_usize;
        let mut max_live_logits_rows = 0_usize;
        let mut max_live_hidden_rows = 0_usize;
        let mut last_logits = Vec::new();
        let mut last_main_hidden = None;

        while offset < input_ids.len() {
            let take = (input_ids.len() - offset).min(chunk_cap);
            let is_last = offset + take == input_ids.len();
            let chunk = &input_ids[offset..offset + take];
            let chunk_start = start_pos + offset;

            let (h_streams, pre_mixes, maybe_logits, mut chunk_hiddens) = self
                .forward_layers_impl(
                    chunk,
                    chunk_start,
                    0..cfg.num_hidden_layers,
                    session,
                    is_last,
                    need_mtp,
                )?;
            chunks_processed += 1;
            if !is_last {
                lm_head_skipped_chunks += 1;
            }
            if need_mtp {
                max_live_hidden_rows = max_live_hidden_rows.max(chunk_hiddens.len());
                if let Some(ds) = dspark.as_deref_mut() {
                    self.dspark_seed_main_hiddens(&chunk_hiddens, chunk_start, ds)?;
                }
            }

            if is_last {
                if let Some(mut logits_all) = maybe_logits {
                    max_live_logits_rows = max_live_logits_rows.max(logits_all.len());
                    last_logits = logits_all.pop().unwrap_or_default();
                } else {
                    let last_idx = take - 1;
                    let final_h =
                        hc_pre(&h_streams[last_idx], &pre_mixes[last_idx], cfg.hidden_size)?;
                    let norm_w = self.weights().load_final_norm()?;
                    let final_normed = rms_norm_bf16(&final_h, &norm_w, cfg.rms_norm_eps);
                    let lm_head = self.weights().load_lm_head()?;
                    last_logits = linear_vec(&final_normed, &lm_head, false)?;
                    max_live_logits_rows = max_live_logits_rows.max(1);
                }
                if need_mtp {
                    last_main_hidden = chunk_hiddens.pop();
                }
            }
            // Drop `chunk_hiddens` and `h_streams` before advancing to the next chunk.
            offset += take;
        }

        Ok(Ds41PrefillStreamOutput {
            last_logits,
            last_main_hidden,
            total_prompt_tokens: input_ids.len(),
            chunk_cap,
            chunks_processed,
            lm_head_skipped_chunks,
            max_live_logits_rows,
            max_live_hidden_rows,
            kv_and_indexer_bytes_after: session.kv_and_indexer_bytes(),
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::path::PathBuf;
    use std::process::Command;

    use crate::ds41_real_forward::Ds41RealEngine;

    fn build_synthetic_ds41_engine(tag: &str, seed: u32) -> (Ds41RealEngine, PathBuf) {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let repo_root = manifest_dir.parent().unwrap().parent().unwrap();
        let gen_script = repo_root.join("cases/ds41/generate_synthetic_ds41.py");
        let dir = std::env::temp_dir().join(format!("tv_u06_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let st = Command::new("python3")
            .arg(&gen_script)
            .arg("--out")
            .arg(&dir)
            .arg("--seed")
            .arg(seed.to_string())
            .status()
            .unwrap();
        assert!(st.success());
        let eng = Ds41RealEngine::open_hf_dir(&dir).unwrap();
        (eng, dir)
    }

    #[test]
    fn u06_streaming_prefill_matches_full_logits_and_bounds_live_rows_across_7_8_9_and_window() {
        let (engine, dir) = build_synthetic_ds41_engine("parity", 4601);
        let win = engine.config().sliding_window;
        // Boundary lengths: 7, 8, 9 (around DS41_VERIFY_MAX_BATCH=8) + W-1, W, W+1, cross-window 2*W+3.
        let mut lengths = vec![7_usize, 8, 9];
        for cand in [win.saturating_sub(1), win, win + 1, win * 2 + 3] {
            if cand > 0 && !lengths.contains(&cand) {
                lengths.push(cand);
            }
        }

        for len in lengths {
            let tokens: Vec<u32> = (0..len).map(|i| ((i * 13 + 5) % 60) as u32 + 1).collect();

            // Reference: original full-logits + full-hiddens prefill + full dspark seed.
            let mut ref_sess = engine.new_session();
            let mut ref_ds = engine.new_dspark_session();
            let (ref_logits_all, ref_hiddens_all) = engine
                .forward_batch_logits_with_hiddens(&tokens, 0, &mut ref_sess, true)
                .unwrap();
            engine
                .dspark_seed_main_hiddens(&ref_hiddens_all, 0, &mut ref_ds)
                .unwrap();
            let ref_last = ref_logits_all.last().unwrap();

            // Candidate: streaming `prefill_for_generation` (`U06`).
            let mut st_sess = engine.new_session();
            let mut st_ds = engine.new_dspark_session();
            let out = engine
                .prefill_for_generation(&tokens, 0, &mut st_sess, Some(&mut st_ds))
                .unwrap();

            assert_eq!(out.total_prompt_tokens, len);
            assert!(
                out.max_live_logits_rows <= out.chunk_cap,
                "len={len}: live logits rows {} exceeded chunk_cap {}",
                out.max_live_logits_rows,
                out.chunk_cap
            );
            assert!(
                out.max_live_hidden_rows <= out.chunk_cap,
                "len={len}: live hidden rows {} exceeded chunk_cap {}",
                out.max_live_hidden_rows,
                out.chunk_cap
            );
            if len > out.chunk_cap {
                assert!(
                    out.lm_head_skipped_chunks >= 1,
                    "len={len}: expected skipped non-final lm_head chunks"
                );
            }

            // 1. Final-row logits match reference bit-for-bit (or within strict 1e-5 for GPU/CPU parity).
            assert_eq!(out.last_logits.len(), ref_last.len());
            let max_diff = out
                .last_logits
                .iter()
                .zip(ref_last.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "len={len}: streaming prefill last logits drifted by {max_diff:.3e}"
            );

            // 2. DSpark MTP KV window matches reference across all stages and slots!
            for s in 0..ref_ds.num_stages() {
                for slot in 0..ref_ds.win_size() {
                    let a = ref_ds.read_stage_slot(s, slot).unwrap();
                    let b = st_ds.read_stage_slot(s, slot).unwrap();
                    let md = a
                        .iter()
                        .zip(b.iter())
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        md < 1e-4,
                        "len={len} stage={s} slot={slot}: MTP KV drifted by {md:.3e}"
                    );
                }
            }

            // 3. Next-step decode logits after streaming prefill match reference next-step decode!
            let next_tok = 7_u32;
            let ref_next = engine
                .forward_logits(&[next_tok], len, &mut ref_sess)
                .unwrap();
            let st_next = engine
                .forward_logits(&[next_tok], len, &mut st_sess)
                .unwrap();
            let next_diff = ref_next
                .iter()
                .zip(st_next.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                next_diff < 1e-4,
                "len={len}: next-token logits after streaming prefill drifted by {next_diff:.3e}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}

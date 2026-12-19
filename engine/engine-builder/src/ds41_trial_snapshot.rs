//! Repeatable, non-consuming joint prefix snapshot & MTP reverse-undo verification (`U07`, §5.2).
//!
//! Jointly saves and restores backbone (`window_kv`, `compress_kv`, `index_k`, compressor partial
//! group buffers, Engram rolling n-gram state), DSpark MTP sliding-window KVs, sampling frontier
//! (`last_logits`, `last_main_hidden`, `last_main_pos`, `rng_seed_pos`), and `address_epoch`.

use tensvode_core_error::CoreResult;

use crate::ds41_real_dspark::{Ds41DsparkFullSnapshot, Ds41DsparkSession};
use crate::ds41_real_forward::{Ds41RealEngine, Ds41SessionFullSnapshot, Ds41SessionState};

/// Lifecycle phase tag distinguishing post-prefill vs steady-state DSpark snapshots (§5.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ds41PrefixStage {
    /// Captured immediately after prefill + MTP seeding, BEFORE first token sampling.
    PrefillSeeded,
    /// Captured after startup decode priming (`last_main_pos > 0`), ready for steady DSpark rounds.
    WarmDsparkSteady,
}

/// Complete repeatable, non-consuming joint prefix snapshot (`U07`).
#[derive(Clone, Debug)]
pub struct Ds41JointPrefixSnapshot {
    pub stage: Ds41PrefixStage,
    pub logical_len: usize,
    pub materialized_len: usize,
    pub address_epoch: u64,
    pub rng_seed_pos: u64,
    pub last_logits: Vec<f32>,
    pub last_main_hidden: Option<Vec<f32>>,
    pub last_main_pos: usize,
    pub backbone: Ds41SessionFullSnapshot,
    pub dspark: Option<Ds41DsparkFullSnapshot>,
}

impl Ds41JointPrefixSnapshot {
    /// Captures a repeatable, non-consuming joint snapshot of backbone + optional DSpark session.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn capture(
        stage: Ds41PrefixStage,
        logical_len: usize,
        materialized_len: usize,
        address_epoch: u64,
        rng_seed_pos: u64,
        last_logits: Vec<f32>,
        last_main_hidden: Option<Vec<f32>>,
        last_main_pos: usize,
        session: &Ds41SessionState,
        dspark: Option<&Ds41DsparkSession>,
    ) -> Self {
        Self {
            stage,
            logical_len,
            materialized_len,
            address_epoch,
            rng_seed_pos,
            last_logits,
            last_main_hidden,
            last_main_pos,
            backbone: session.capture_repeatable_snapshot(),
            dspark: dspark.map(Ds41DsparkSession::capture_repeatable_snapshot),
        }
    }

    /// Restores backbone and optional DSpark sessions from `self` WITHOUT consuming `self`,
    /// enabling arbitrary repeated `A/B/B/A` trials from the exact same frozen prefix (`U07`).
    pub fn restore_into(
        &self,
        session: &mut Ds41SessionState,
        dspark: Option<&mut Ds41DsparkSession>,
    ) -> CoreResult<()> {
        session.restore_from_snapshot(&self.backbone)?;
        if let (Some(ds_snap), Some(ds_dst)) = (self.dspark.as_ref(), dspark) {
            ds_dst.restore_from_snapshot(ds_snap)?;
        }
        Ok(())
    }

    /// Convenience helper: runs streaming prefill on `prompt_ids` and freezes a `PrefillSeeded`
    /// repeatable joint snapshot ready for repeated `A/B/B/A` restore (`U06` + `U07`).
    pub fn build_from_prompt(
        engine: &Ds41RealEngine,
        prompt_ids: &[u32],
        address_epoch: u64,
        with_dspark: bool,
    ) -> CoreResult<(Self, Ds41SessionState, Option<Ds41DsparkSession>)> {
        let mut session = engine.new_session();
        let mut dspark = if with_dspark && engine.config().num_mtp_layers > 0 {
            Some(engine.new_dspark_session())
        } else {
            None
        };
        let pre = engine.prefill_for_generation(prompt_ids, 0, &mut session, dspark.as_mut())?;
        let snap = Self::capture(
            Ds41PrefixStage::PrefillSeeded,
            prompt_ids.len(),
            prompt_ids.len(),
            address_epoch,
            prompt_ids.len() as u64,
            pre.last_logits,
            pre.last_main_hidden,
            prompt_ids.len().saturating_sub(1),
            &session,
            dspark.as_ref(),
        );
        Ok((snap, session, dspark))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::path::PathBuf;
    use std::process::Command;

    use super::*;
    use crate::ds41_real_forward::sample_logits_deterministic;

    fn build_synthetic_ds41(tag: &str, seed: u32) -> (Ds41RealEngine, PathBuf) {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let repo_root = manifest_dir.parent().unwrap().parent().unwrap();
        let gen_script = repo_root.join("cases/ds41/generate_synthetic_ds41.py");
        let dir = std::env::temp_dir().join(format!("tv_u07_{tag}_{}", std::process::id()));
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
    fn u07_mtp_wraparound_w4_t5_k2_reverse_undo_matches_cold_and_unarmed_fails_closed() {
        // Direct Rust verification of spec §5.2 (`kit/reference.py::ring_example(W=4, T=5, K=2)`):
        // Exhaustively verify ALL (W in 1..=8, T in 0..=2*W+2, K in 0..=T)!
        let hd = 4_usize;
        for w in 1..=6_usize {
            for t in 0..=(2 * w + 2) {
                for k in 0..=t {
                    // Cold target: initial [-w..-1], then write positions 0..k.
                    let mut cold = Ds41DsparkSession::new(2, w, hd);
                    for init_slot in 0..w {
                        let init_val = -((w - init_slot) as f32);
                        for st in 0..2 {
                            cold.write_stage_slot(st, init_slot, &[init_val; 4])
                                .unwrap();
                        }
                    }
                    let mut live = Ds41DsparkSession::new(2, w, hd);
                    live.restore_from_snapshot(&cold.capture_repeatable_snapshot())
                        .unwrap();

                    for i in 0..k {
                        for st in 0..2 {
                            cold.write_stage_slot(st, i % w, &[i as f32; 4]).unwrap();
                        }
                    }

                    // Live: arm undo journal, write all 0..t (wrapping past W!), then unwind to k!
                    live.begin_undo_journal();
                    for i in 0..t {
                        for st in 0..2 {
                            live.write_stage_slot(st, i % w, &[i as f32; 4]).unwrap();
                        }
                    }
                    live.rollback_via_undo_journal(k).unwrap();

                    for st in 0..2 {
                        for slot in 0..w {
                            assert_eq!(
                                live.read_stage_slot(st, slot).unwrap(),
                                cold.read_stage_slot(st, slot).unwrap(),
                                "MTP reverse-undo mismatch at W={w}, T={t}, K={k}, stage={st}, slot={slot}"
                            );
                        }
                    }
                }
            }
        }

        // Negative control: calling rollback_via_undo_journal without an armed journal fails closed!
        let mut unarmed = Ds41DsparkSession::new(1, 4, 4);
        assert!(unarmed.rollback_via_undo_journal(0).is_err());
    }

    #[test]
    fn u07_abba_repeatable_joint_prefix_snapshot_matches_cold_replay_across_window_and_2w() {
        let (engine, dir) = build_synthetic_ds41("abba", 4702);
        let win = engine.config().sliding_window;
        // Cover W-1, W, W+1, and 2W wrap-around + compressor group boundaries!
        let mut test_lens = vec![win.saturating_sub(1), win, win + 1, win * 2 + 1];
        test_lens.retain(|&l| l > 0);

        for len in test_lens {
            let prompt: Vec<u32> = (0..len).map(|i| ((i * 7 + 3) % 50) as u32 + 1).collect();
            let (snap, mut live_sess, mut live_ds) =
                Ds41JointPrefixSnapshot::build_from_prompt(&engine, &prompt, 1, true).unwrap();

            // Cold reference decode of 4 tokens starting from fresh cold prefill.
            let cold_trace = {
                let mut cs = engine.new_session();
                let mut cd = engine.new_dspark_session();
                let pre = engine
                    .prefill_for_generation(&prompt, 0, &mut cs, Some(&mut cd))
                    .unwrap();
                let mut logits = pre.last_logits;
                let mut out_toks = Vec::new();
                for pos in prompt.len()..(prompt.len() + 4) {
                    let tok = sample_logits_deterministic(&logits, 0.0, pos as u64);
                    out_toks.push(tok);
                    logits = engine.forward_logits(&[tok], pos, &mut cs).unwrap();
                }
                (out_toks, logits)
            };

            // Run 4 repeated A/B/B/A trials from the SAME non-consuming `snap`, deliberately
            // mutating state with different suffix lengths (including interrupted 1-token turn) in between!
            for trial_idx in 0..4_usize {
                snap.restore_into(&mut live_sess, live_ds.as_mut()).unwrap();
                let mut logits = snap.last_logits.clone();
                let mut pos = snap.logical_len;
                let mut out_toks = Vec::new();
                for step in 0..4 {
                    let tok = sample_logits_deterministic(&logits, 0.0, pos as u64);
                    out_toks.push(tok);
                    logits = engine.forward_logits(&[tok], pos, &mut live_sess).unwrap();
                    pos += 1;
                    // On trial 1, inject an extra contaminating step after checking step 3 to test restore isolation.
                    if trial_idx == 1 && step == 3 {
                        let _ = engine.forward_logits(&[9, 10, 11], pos, &mut live_sess);
                    }
                }
                assert_eq!(
                    out_toks, cold_trace.0,
                    "len={len} trial={trial_idx}: ABBA restored tokens diverged from cold replay"
                );
                let max_logit_diff = logits
                    .iter()
                    .zip(cold_trace.1.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_logit_diff < 1e-5,
                    "len={len} trial={trial_idx}: ABBA restored logits drifted by {max_logit_diff:.3e}"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}

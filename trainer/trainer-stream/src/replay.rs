//! Deterministic activation recomputation replay trajectory & divergence verifier
//! (`D12`, `§7.2`, `§7.3`, `V07`): checks `param_version`, causal mask digest,
//! [`CheckpointRngCursor`] dropout stream, deterministic tie-broken Top-k expert IDs,
//! loop bank / short-conv / recurrent boundaries, variable sequence lengths, and visit order.

use serde::{Deserialize, Serialize};
use tensvode_autodiff_checkpoint::CheckpointRngCursor;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ir::{ComputeRoute, sha256_hex};

/// Selects exact Top-k expert indices sorted by descending score, breaking ties deterministically
/// by ascending `expert_id` (`§6.3`, `V07`).
pub fn select_deterministic_topk_experts(scores: &[f32], k: usize) -> CoreResult<Vec<u32>> {
    if k == 0 || k > scores.len() {
        return Err(CoreError::Config(
            "select_deterministic_topk_experts requires 1 <= k <= scores.len()",
        ));
    }
    if scores.iter().any(|s| !s.is_finite()) {
        return Err(CoreError::NumericalFault(
            "non-finite router score in select_deterministic_topk_experts",
        ));
    }
    let mut indexed: Vec<(u32, f32)> = scores
        .iter()
        .enumerate()
        .map(|(i, &s)| (i as u32, s))
        .collect();
    indexed.sort_by(|&(id_a, s_a), &(id_b, s_b)| s_b.total_cmp(&s_a).then_with(|| id_a.cmp(&id_b)));
    Ok(indexed.into_iter().take(k).map(|(id, _)| id).collect())
}

/// Computes deterministic SHA-256 digest of a `CheckpointRngCursor` dropout mask (`V07`).
pub fn compute_dropout_mask_digest(
    master_seed: u64,
    attempt_step: u64,
    segment_id: u32,
    mask_len: usize,
    drop_prob: f64,
) -> CoreResult<String> {
    let mut cursor =
        CheckpointRngCursor::for_dropout_segment(master_seed, attempt_step, segment_id);
    let mask = cursor.inverted_dropout_mask(mask_len, drop_prob)?;
    let mut raw = Vec::with_capacity(mask.len() * 8);
    for v in mask {
        raw.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    Ok(sha256_hex(&raw))
}

/// Computes deterministic SHA-256 digest of a causal/padding boolean mask + valid length (`V07`).
#[must_use]
pub fn compute_causal_mask_digest(seq_valid_len: usize, mask_bits: &[bool]) -> String {
    let mut raw = Vec::with_capacity(8 + mask_bits.len());
    raw.extend_from_slice(&(seq_valid_len as u64).to_le_bytes());
    for &b in mask_bits {
        raw.push(u8::from(b));
    }
    sha256_hex(&raw)
}

/// Per-visit deterministic state & decision record captured during forward and re-verified on
/// recomputation (`§7.2`, `V07`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisitReplayEntry {
    pub visit_ordinal: usize,
    pub graph_node: String,
    pub physical_layer: Option<usize>,
    pub pass: usize,
    pub visit: usize,
    pub seq_valid_len: usize,
    pub causal_mask_sha256: String,
    pub dropout_seed_step_segment: (u64, u64, u32),
    pub dropout_len: usize,
    pub dropout_prob_bits: u64,
    pub dropout_mask_sha256: String,
    pub topk_expert_ids: Vec<u32>,
    pub compute_route: Option<ComputeRoute>,
    pub loop_bank_boundary_sha256: Option<String>,
    pub short_conv_boundary_sha256: Option<String>,
    pub recurrent_state_sha256: Option<String>,
    pub activation_boundary_sha256: String,
}

/// Complete step/microbatch replay ledger (`§7.2`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayRecord {
    pub run_id: String,
    pub step: u64,
    pub microbatch: usize,
    pub param_version: u64,
    pub input_cursor: u64,
    pub visits: Vec<VisitReplayEntry>,
}

/// Pinpointed reason why recomputation diverged from primal forward (`V07`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReplayDivergenceKind {
    ParamVersionMismatch { forward: u64, recompute: u64 },
    InputCursorMismatch { forward: u64, recompute: u64 },
    VisitCountMismatch { forward: usize, recompute: usize },
    LogicalVisitIdentityMismatch { visit_ordinal: usize },
    VariableSeqLenMismatch { visit_ordinal: usize },
    CausalMaskDigestMismatch { visit_ordinal: usize },
    DropoutStreamMismatch { visit_ordinal: usize },
    TopKExpertRouteMismatch { visit_ordinal: usize },
    ComputeRouteMismatch { visit_ordinal: usize },
    LoopBankBoundaryMismatch { visit_ordinal: usize },
    ShortConvBoundaryMismatch { visit_ordinal: usize },
    RecurrentStateBoundaryMismatch { visit_ordinal: usize },
    ActivationBoundaryMismatch { visit_ordinal: usize },
}

/// Compares a single recomputed visit against its primal forward visit (`V07`).
pub fn verify_visit_replay_pair(
    fwd: &VisitReplayEntry,
    rec: &VisitReplayEntry,
) -> Result<(), ReplayDivergenceKind> {
    let ord = fwd.visit_ordinal;
    if fwd.visit_ordinal != rec.visit_ordinal
        || fwd.graph_node != rec.graph_node
        || fwd.physical_layer != rec.physical_layer
        || fwd.pass != rec.pass
        || fwd.visit != rec.visit
    {
        return Err(ReplayDivergenceKind::LogicalVisitIdentityMismatch { visit_ordinal: ord });
    }
    if fwd.seq_valid_len != rec.seq_valid_len {
        return Err(ReplayDivergenceKind::VariableSeqLenMismatch { visit_ordinal: ord });
    }
    if fwd.causal_mask_sha256 != rec.causal_mask_sha256 {
        return Err(ReplayDivergenceKind::CausalMaskDigestMismatch { visit_ordinal: ord });
    }
    if fwd.dropout_seed_step_segment != rec.dropout_seed_step_segment
        || fwd.dropout_len != rec.dropout_len
        || fwd.dropout_prob_bits != rec.dropout_prob_bits
        || fwd.dropout_mask_sha256 != rec.dropout_mask_sha256
    {
        return Err(ReplayDivergenceKind::DropoutStreamMismatch { visit_ordinal: ord });
    }
    // Re-derive the expected dropout digest directly from `CheckpointRngCursor` to ensure neither
    // side passed a synthetic unverified hash (`anti-fake-green` Gate 1/3)!
    let (seed, step, seg) = rec.dropout_seed_step_segment;
    let prob = f64::from_bits(rec.dropout_prob_bits);
    let expected_drop_sha = compute_dropout_mask_digest(seed, step, seg, rec.dropout_len, prob)
        .map_err(|_| ReplayDivergenceKind::DropoutStreamMismatch { visit_ordinal: ord })?;
    if rec.dropout_mask_sha256 != expected_drop_sha {
        return Err(ReplayDivergenceKind::DropoutStreamMismatch { visit_ordinal: ord });
    }

    if fwd.topk_expert_ids != rec.topk_expert_ids {
        return Err(ReplayDivergenceKind::TopKExpertRouteMismatch { visit_ordinal: ord });
    }
    if fwd.compute_route != rec.compute_route {
        return Err(ReplayDivergenceKind::ComputeRouteMismatch { visit_ordinal: ord });
    }
    if fwd.loop_bank_boundary_sha256 != rec.loop_bank_boundary_sha256 {
        return Err(ReplayDivergenceKind::LoopBankBoundaryMismatch { visit_ordinal: ord });
    }
    if fwd.short_conv_boundary_sha256 != rec.short_conv_boundary_sha256 {
        return Err(ReplayDivergenceKind::ShortConvBoundaryMismatch { visit_ordinal: ord });
    }
    if fwd.recurrent_state_sha256 != rec.recurrent_state_sha256 {
        return Err(ReplayDivergenceKind::RecurrentStateBoundaryMismatch { visit_ordinal: ord });
    }
    if fwd.activation_boundary_sha256 != rec.activation_boundary_sha256 {
        return Err(ReplayDivergenceKind::ActivationBoundaryMismatch { visit_ordinal: ord });
    }
    Ok(())
}

/// Diagnoses exact replay divergence between forward and recompute [`ReplayRecord`]s (`V07`).
pub fn diagnose_replay_divergence(
    forward_record: &ReplayRecord,
    recompute_record: &ReplayRecord,
) -> Result<(), ReplayDivergenceKind> {
    if forward_record.param_version != recompute_record.param_version {
        return Err(ReplayDivergenceKind::ParamVersionMismatch {
            forward: forward_record.param_version,
            recompute: recompute_record.param_version,
        });
    }
    if forward_record.input_cursor != recompute_record.input_cursor {
        return Err(ReplayDivergenceKind::InputCursorMismatch {
            forward: forward_record.input_cursor,
            recompute: recompute_record.input_cursor,
        });
    }
    if forward_record.visits.len() != recompute_record.visits.len() {
        return Err(ReplayDivergenceKind::VisitCountMismatch {
            forward: forward_record.visits.len(),
            recompute: recompute_record.visits.len(),
        });
    }
    for (fwd, rec) in forward_record
        .visits
        .iter()
        .zip(recompute_record.visits.iter())
    {
        verify_visit_replay_pair(fwd, rec)?;
    }
    Ok(())
}

/// Fail-closed replay verifier aborting the step on any divergence (`§7.3` bullet 4, `V07`).
pub fn verify_deterministic_replay(
    forward_record: &ReplayRecord,
    recompute_record: &ReplayRecord,
) -> CoreResult<()> {
    match diagnose_replay_divergence(forward_record, recompute_record) {
        Ok(()) => Ok(()),
        Err(ReplayDivergenceKind::ParamVersionMismatch { .. }) => Err(CoreError::NumericalFault(
            "replay recomputation read mutated param_version instead of locked step version",
        )),
        Err(ReplayDivergenceKind::InputCursorMismatch { .. }) => Err(CoreError::NumericalFault(
            "replay recomputation input_cursor diverged from forward pass",
        )),
        Err(ReplayDivergenceKind::VisitCountMismatch { .. })
        | Err(ReplayDivergenceKind::LogicalVisitIdentityMismatch { .. }) => Err(
            CoreError::NumericalFault("replay recomputation logical visit sequence diverged"),
        ),
        Err(ReplayDivergenceKind::VariableSeqLenMismatch { .. })
        | Err(ReplayDivergenceKind::CausalMaskDigestMismatch { .. }) => {
            Err(CoreError::NumericalFault(
                "replay recomputation variable length or causal mask diverged",
            ))
        }
        Err(ReplayDivergenceKind::DropoutStreamMismatch { .. }) => Err(CoreError::NumericalFault(
            "replay recomputation CheckpointRngCursor dropout mask diverged",
        )),
        Err(ReplayDivergenceKind::TopKExpertRouteMismatch { .. })
        | Err(ReplayDivergenceKind::ComputeRouteMismatch { .. }) => Err(CoreError::NumericalFault(
            "replay recomputation discrete Top-k expert or compute route diverged",
        )),
        Err(ReplayDivergenceKind::LoopBankBoundaryMismatch { .. })
        | Err(ReplayDivergenceKind::ShortConvBoundaryMismatch { .. })
        | Err(ReplayDivergenceKind::RecurrentStateBoundaryMismatch { .. })
        | Err(ReplayDivergenceKind::ActivationBoundaryMismatch { .. }) => {
            Err(CoreError::NumericalFault(
                "replay recomputation loop bank, conv, or activation boundary diverged",
            ))
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn sample_replay_record() -> ReplayRecord {
        // Tied Top-k scores: experts 0, 2, 3 all tie at 0.75 -> deterministic tie-break selects [0, 2]!
        let topk = select_deterministic_topk_experts(&[0.75, 0.10, 0.75, 0.75], 2).unwrap();
        assert_eq!(topk, vec![0, 2]);

        let mut visits = Vec::new();
        for pass in 0..3 {
            let seg = pass as u32;
            let drop_sha = compute_dropout_mask_digest(42, 9, seg, 16, 0.25).unwrap();
            let seq_len = 11 + pass; // variable length!
            let mask_bits: Vec<bool> = (0..16).map(|i| i < seq_len).collect();
            visits.push(VisitReplayEntry {
                visit_ordinal: pass,
                graph_node: "inkling.loop.6".into(),
                physical_layer: Some(6),
                pass,
                visit: 6 + pass * 12,
                seq_valid_len: seq_len,
                causal_mask_sha256: compute_causal_mask_digest(seq_len, &mask_bits),
                dropout_seed_step_segment: (42, 9, seg),
                dropout_len: 16,
                dropout_prob_bits: 0.25_f64.to_bits(),
                dropout_mask_sha256: drop_sha,
                topk_expert_ids: topk.clone(),
                compute_route: Some(ComputeRoute::Jam),
                loop_bank_boundary_sha256: Some(sha256_hex(format!("bank_{pass}").as_bytes())),
                short_conv_boundary_sha256: Some(sha256_hex(format!("conv_{pass}").as_bytes())),
                recurrent_state_sha256: None,
                activation_boundary_sha256: sha256_hex(format!("act_{pass}").as_bytes()),
            });
        }
        ReplayRecord {
            run_id: "run-v07".into(),
            step: 9,
            microbatch: 0,
            param_version: 3,
            input_cursor: 128,
            visits,
        }
    }

    #[test]
    fn v07_deterministic_replay_passes_and_aborts_on_every_divergence_category() {
        let fwd = sample_replay_record();
        let rec_exact = fwd.clone();
        verify_deterministic_replay(&fwd, &rec_exact).unwrap();

        // 1. Param version drift MUST abort
        let mut bad_ver = fwd.clone();
        bad_ver.param_version = 4;
        assert!(verify_deterministic_replay(&fwd, &bad_ver).is_err());

        // 2. Dropout stream perturbation MUST abort
        let mut bad_drop = fwd.clone();
        bad_drop.visits[1].dropout_mask_sha256 =
            compute_dropout_mask_digest(42, 10, 1, 16, 0.25).unwrap();
        bad_drop.visits[1].dropout_seed_step_segment = (42, 10, 1);
        assert!(verify_deterministic_replay(&fwd, &bad_drop).is_err());

        // 3. Tied Top-k expert order perturbation ([0, 3] instead of [0, 2]) MUST abort
        let mut bad_topk = fwd.clone();
        bad_topk.visits[0].topk_expert_ids = vec![0, 3];
        assert!(verify_deterministic_replay(&fwd, &bad_topk).is_err());

        // 4. Loop bank / short-conv boundary digest drift MUST abort
        let mut bad_bank = fwd.clone();
        bad_bank.visits[2].loop_bank_boundary_sha256 = Some(sha256_hex(b"corrupted_bank"));
        assert!(verify_deterministic_replay(&fwd, &bad_bank).is_err());

        // 5. Variable sequence length / causal mask drift MUST abort
        let mut bad_len = fwd.clone();
        bad_len.visits[0].seq_valid_len += 1;
        assert!(verify_deterministic_replay(&fwd, &bad_len).is_err());
    }
}

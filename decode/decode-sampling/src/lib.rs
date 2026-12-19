//! `tensvode-decode-sampling` — Categorical inverse-CDF sampling, grammar-first sampling entrypoint,
//! and per-purpose rollbackable `ChaCha8Rng` streams bound to `(request_id, commit_version, slot_idx, purpose)`.

use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::VocabularyMask;
use tensvode_core_types::TokenId;
use tensvode_decode_core::{SamplingParams, SamplingRng};
use tensvode_decode_logits::{
    SamplingPolicyV1, compute_filtered_distribution_f64,
    compute_filtered_distribution_with_policy_f64,
};

/// Auditable per-step sampling decision record (`D08B`).
#[derive(Clone, Debug, PartialEq)]
pub struct SamplingStepAudit {
    pub policy_id: String,
    pub logical_pos: usize,
    pub candidate_count: usize,
    pub rng_purpose: DecodeRngPurpose,
    pub rng_cursor_before: u128,
    pub rng_cursor_after: u128,
    pub sampled_token: TokenId,
}

/// Separated random stream purposes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DecodeRngPurpose {
    DraftProposal = 1,
    AcceptanceThresholdU = 2,
    ResidualOrBonusSample = 3,
}

/// Deterministic, cursor-rollbackable `ChaCha8Rng` isolated by `(global_seed, request_id, commit_version, slot_idx, purpose)`.
#[derive(Clone, Debug)]
pub struct RollbackableChaCha8Stream {
    rng: ChaCha8Rng,
    committed_word_pos: u128,
}

impl RollbackableChaCha8Stream {
    #[must_use]
    pub fn bind(
        global_seed: u64,
        request_id: u64,
        commit_version: u64,
        slot_idx: u32,
        purpose: DecodeRngPurpose,
    ) -> Self {
        let mut seed = [0_u8; 32];
        seed[0..8].copy_from_slice(&global_seed.to_le_bytes());
        seed[8..16].copy_from_slice(&request_id.to_le_bytes());
        seed[16..24].copy_from_slice(&commit_version.to_le_bytes());
        seed[24..28].copy_from_slice(&slot_idx.to_le_bytes());
        seed[28..32].copy_from_slice(&(purpose as u32).to_le_bytes());
        let rng = ChaCha8Rng::from_seed(seed);
        let pos = rng.get_word_pos();
        Self {
            rng,
            committed_word_pos: pos,
        }
    }

    /// Draws a uniform `f64` in `[0.0, 1.0)` with 53-bit IEEE-754 mantissa resolution.
    pub fn next_f64_unit(&mut self) -> f64 {
        let bits = self.rng.next_u64() >> 11;
        (bits as f64) * (1.0_f64 / ((1_u64 << 53) as f64))
    }

    /// Snapshots current cursor on CAS commit success.
    pub fn commit_cursor(&mut self) {
        self.committed_word_pos = self.rng.get_word_pos();
    }

    /// Restores exact `ChaCha8Rng` word counter upon speculative rejection, cancellation, or CAS failure.
    pub fn rollback_to_committed(&mut self) {
        self.rng.set_word_pos(self.committed_word_pos);
    }

    #[must_use]
    pub fn current_word_pos(&self) -> u128 {
        self.rng.get_word_pos()
    }
}

/// Samples a token from a normalized FP64 distribution given uniform `u in [0.0, 1.0)`.
pub fn sample_from_probs_with_u(probs: &[f64], u: f64) -> CoreResult<TokenId> {
    if probs.is_empty() || !u.is_finite() || !(0.0..1.0).contains(&u) {
        return Err(CoreError::NumericalFault(
            "invalid probability slice or uniform sample u",
        ));
    }
    let mut cdf = 0.0_f64;
    let mut last_nonzero = None;
    for (idx, &p) in probs.iter().enumerate() {
        if p < 0.0 || !p.is_finite() {
            return Err(CoreError::NumericalFault(
                "negative or non-finite probability",
            ));
        }
        if p > 0.0 {
            last_nonzero = Some(idx);
            cdf += p;
            if u < cdf {
                return Ok(TokenId(idx as u32));
            }
        }
    }
    match last_nonzero {
        Some(idx) => Ok(TokenId(idx as u32)),
        None => Err(CoreError::NumericalFault("all probabilities are zero")),
    }
}

/// Grammar-first filtered sampling entrypoint.
pub fn sample_next_token(
    raw_logits: &[f32],
    history: &[TokenId],
    mask: Option<&VocabularyMask>,
    params: &SamplingParams,
    rng: &mut SamplingRng,
) -> CoreResult<(TokenId, Vec<f64>)> {
    let probs = compute_filtered_distribution_f64(raw_logits, history, mask, params)?;
    let u = rng.next_f64_unit();
    let tok = sample_from_probs_with_u(&probs, u)?;
    Ok((tok, probs))
}

/// Grammar-first filtered sampling entrypoint backed by rollbackable `ChaCha8Rng`.
pub fn sample_next_token_chacha8(
    raw_logits: &[f32],
    history: &[TokenId],
    mask: Option<&VocabularyMask>,
    params: &SamplingParams,
    stream: &mut RollbackableChaCha8Stream,
) -> CoreResult<(TokenId, Vec<f64>)> {
    let probs = compute_filtered_distribution_f64(raw_logits, history, mask, params)?;
    let u = stream.next_f64_unit();
    let tok = sample_from_probs_with_u(&probs, u)?;
    Ok((tok, probs))
}

/// Grammar-first versioned policy sampling backed by rollbackable `ChaCha8Rng` (`D08B`).
#[allow(clippy::too_many_arguments)]
pub fn sample_next_token_with_policy_chacha8(
    raw_logits: &[f32],
    history: &[TokenId],
    mask: Option<&VocabularyMask>,
    params: &SamplingParams,
    policy: &SamplingPolicyV1,
    logical_pos: usize,
    purpose: DecodeRngPurpose,
    stream: &mut RollbackableChaCha8Stream,
) -> CoreResult<(TokenId, Vec<f64>, SamplingStepAudit)> {
    let filtered =
        compute_filtered_distribution_with_policy_f64(raw_logits, history, mask, params, policy)?;
    let cursor_before = stream.current_word_pos();
    let u = stream.next_f64_unit();
    let tok = sample_from_probs_with_u(&filtered.probs, u)?;
    let cursor_after = stream.current_word_pos();
    let audit = SamplingStepAudit {
        policy_id: filtered.policy_id.to_string(),
        logical_pos,
        candidate_count: filtered.active_candidates,
        rng_purpose: purpose,
        rng_cursor_before: cursor_before,
        rng_cursor_after: cursor_after,
        sampled_token: tok,
    };
    Ok((tok, filtered.probs, audit))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn d08_policy_sampling_penalties_candidate_cap_and_cursor_replay() {
        // Exact D08C case: hist=[0, 0], logits=[4.0, 1.5], penalty=2.0, greedy (T=0).
        // PerOccurrence: 4.0 / 2^2 = 1.0 < 1.5 -> token 1!
        // UniqueToken:   4.0 / 2   = 2.0 > 1.5 -> token 0!
        let logits = [4.0_f32, 1.5];
        let hist = [TokenId(0), TokenId(0)];
        let params = SamplingParams {
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..SamplingParams::default()
        };
        let mut s_occ =
            RollbackableChaCha8Stream::bind(42, 1, 0, 0, DecodeRngPurpose::ResidualOrBonusSample);
        let p_occ = SamplingPolicyV1::legacy_compat();
        let (tok_occ, _, audit_occ) = sample_next_token_with_policy_chacha8(
            &logits,
            &hist,
            None,
            &params,
            &p_occ,
            0,
            DecodeRngPurpose::ResidualOrBonusSample,
            &mut s_occ,
        )
        .unwrap();
        assert_eq!(tok_occ, TokenId(1));
        assert_eq!(audit_occ.policy_id, "tv.sampling.legacy_per_occurrence.v1");

        let mut s_uniq =
            RollbackableChaCha8Stream::bind(42, 1, 0, 0, DecodeRngPurpose::ResidualOrBonusSample);
        let p_uniq = SamplingPolicyV1::unique_penalty(None);
        let (tok_uniq, _, _) = sample_next_token_with_policy_chacha8(
            &logits,
            &hist,
            None,
            &params,
            &p_uniq,
            0,
            DecodeRngPurpose::ResidualOrBonusSample,
            &mut s_uniq,
        )
        .unwrap();
        assert_eq!(tok_uniq, TokenId(0));

        // Rollback cursor yields identical token on replay!
        let flat = vec![1.0_f32; 256];
        let t_params = SamplingParams {
            temperature: 1.0,
            ..SamplingParams::default()
        };
        let mut s_rep =
            RollbackableChaCha8Stream::bind(99, 7, 1, 0, DecodeRngPurpose::ResidualOrBonusSample);
        let (t1, _, a1) = sample_next_token_with_policy_chacha8(
            &flat,
            &[],
            None,
            &t_params,
            &SamplingPolicyV1::legacy_compat(),
            3,
            DecodeRngPurpose::ResidualOrBonusSample,
            &mut s_rep,
        )
        .unwrap();
        assert_eq!(a1.candidate_count, 256);
        s_rep.rollback_to_committed();
        let (t2, _, a2) = sample_next_token_with_policy_chacha8(
            &flat,
            &[],
            None,
            &t_params,
            &SamplingPolicyV1::legacy_compat(),
            3,
            DecodeRngPurpose::ResidualOrBonusSample,
            &mut s_rep,
        )
        .unwrap();
        assert_eq!(t1, t2);
        assert_eq!(a1.rng_cursor_before, a2.rng_cursor_before);

        // Candidate cap 128 yields exact support of 128
        let (_, _, a_cap) = sample_next_token_with_policy_chacha8(
            &flat,
            &[],
            None,
            &t_params,
            &SamplingPolicyV1::unique_penalty(Some(128)),
            3,
            DecodeRngPurpose::ResidualOrBonusSample,
            &mut s_rep,
        )
        .unwrap();
        assert_eq!(a_cap.candidate_count, 128);
    }

    #[test]
    fn grammar_mask_precedes_top_k_and_chacha8_stream_rolls_back_deterministically() {
        let logits = [100.0_f32, 50.0, 10.0];
        let mut mask = VocabularyMask::deny_all(3);
        mask.set_allowed(TokenId(2), true);
        let params = SamplingParams {
            temperature: 1.0,
            top_k: Some(1),
            ..SamplingParams::default()
        };
        let mut rng = SamplingRng::new(42);
        let (tok, probs) = sample_next_token(&logits, &[], Some(&mask), &params, &mut rng).unwrap();
        assert_eq!(tok, TokenId(2));
        assert!((probs[2] - 1.0).abs() < 1e-12);

        let empty_mask = VocabularyMask::deny_all(3);
        let err =
            sample_next_token(&logits, &[], Some(&empty_mask), &params, &mut rng).unwrap_err();
        assert!(matches!(err, CoreError::GrammarDeadlock(_)));

        // Verify ChaCha8Rng purpose isolation & rollback cursor
        let mut stream = RollbackableChaCha8Stream::bind(
            20261211,
            77,
            3,
            0,
            DecodeRngPurpose::ResidualOrBonusSample,
        );
        let u1 = stream.next_f64_unit();
        let u2 = stream.next_f64_unit();
        stream.rollback_to_committed();
        assert_eq!(stream.next_f64_unit(), u1);
        stream.commit_cursor();
        let u2_again = stream.next_f64_unit();
        assert_eq!(u2_again, u2);
        stream.rollback_to_committed();
        assert_eq!(stream.next_f64_unit(), u2);
    }
}

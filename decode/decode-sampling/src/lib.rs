//! `tensvode-decode-sampling` — Categorical inverse-CDF sampling, grammar-first sampling entrypoint,
//! and per-purpose rollbackable `ChaCha8Rng` streams bound to `(request_id, commit_version, slot_idx, purpose)`.

use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::VocabularyMask;
use tensvode_core_types::TokenId;
use tensvode_decode_core::{SamplingParams, SamplingRng};
use tensvode_decode_logits::compute_filtered_distribution_f64;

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

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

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

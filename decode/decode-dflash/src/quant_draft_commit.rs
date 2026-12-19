//! Shared-head DFlash speculative draft verification & atomic rollback adapter (`Q61`).
//!
//! Delegates all core commit/rollback logic to the single shared implementation in
//! [`tensvode_decode_core::quant_draft_commit`].

use tensvode_core_error::CoreResult;
use tensvode_core_types::TokenId;
use tensvode_decode_core::SamplingParams;

pub use tensvode_decode_core::quant_draft_commit::{
    DraftCommitSpec, DraftVerifyCase, DraftVerifyOutcome, verify_and_commit_draft_prefix,
};

use crate::{DFlashProposal, FusedMtpDFlashProposal};

/// Validates a [`DFlashProposal`] together with [`SamplingParams`] through
/// [`verify_and_commit_draft_prefix`].
#[allow(clippy::too_many_arguments)]
pub fn verify_dflash_proposal<L: AsRef<[f32]>>(
    proposal: &DFlashProposal,
    target_vocab_size: usize,
    tied_embed_alias: bool,
    target_tied_embed_alias: bool,
    sampling: &SamplingParams,
    base_kv_pos: usize,
    eos_token_id: Option<TokenId>,
    cancelled: bool,
    target_logits_per_slot: &[L],
) -> CoreResult<DraftVerifyOutcome> {
    tensvode_decode_core::verify_draft_proposal_slices(
        "verify_dflash_proposal",
        &proposal.draft_tokens,
        &proposal.draft_raw_logits,
        proposal.has_exact_conditional_q,
        target_vocab_size,
        tied_embed_alias,
        target_tied_embed_alias,
        sampling,
        base_kv_pos,
        eos_token_id,
        cancelled,
        target_logits_per_slot,
    )
}

/// Validates a [`FusedMtpDFlashProposal`] together with [`SamplingParams`] through
/// [`verify_and_commit_draft_prefix`].
#[allow(clippy::too_many_arguments)]
pub fn verify_fused_dflash_proposal<L: AsRef<[f32]>>(
    proposal: &FusedMtpDFlashProposal,
    target_vocab_size: usize,
    tied_embed_alias: bool,
    target_tied_embed_alias: bool,
    sampling: &SamplingParams,
    base_kv_pos: usize,
    eos_token_id: Option<TokenId>,
    cancelled: bool,
    target_logits_per_slot: &[L],
) -> CoreResult<DraftVerifyOutcome> {
    tensvode_decode_core::verify_draft_proposal_slices(
        "verify_fused_dflash_proposal",
        &proposal.draft_tokens,
        &proposal.draft_raw_logits,
        proposal.has_exact_conditional_q,
        target_vocab_size,
        tied_embed_alias,
        target_tied_embed_alias,
        sampling,
        base_kv_pos,
        eos_token_id,
        cancelled,
        target_logits_per_slot,
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_error::QuantErrorCode;

    fn one_hot(vocab: usize, winner: u32) -> Vec<f32> {
        let mut out = vec![-1.0_f32; vocab];
        out[winner as usize] = 5.0;
        out
    }

    #[test]
    fn t_q61_draft_pos() {
        const VOCAB: usize = 16;
        const EOS: TokenId = TokenId(15);
        let spec = DraftCommitSpec::greedy_shared_head(VOCAB, true, 12, Some(EOS));
        let draft = [TokenId(3), TokenId(5), TokenId(7)];
        let out_all = verify_and_commit_draft_prefix(
            &spec,
            &draft,
            &[
                one_hot(VOCAB, 3),
                one_hot(VOCAB, 5),
                one_hot(VOCAB, 7),
                one_hot(VOCAB, 9),
            ],
        )
        .unwrap();
        assert_eq!(out_all.case, DraftVerifyCase::AllAccept);
        assert_eq!(out_all.rollback_kv_to_pos, 16);
        assert_eq!(out_all.rolled_back_slots, 0);

        let out_partial = verify_and_commit_draft_prefix(
            &spec,
            &draft,
            &[
                one_hot(VOCAB, 3),
                one_hot(VOCAB, 5),
                one_hot(VOCAB, 10),
                one_hot(VOCAB, 1),
            ],
        )
        .unwrap();
        assert_eq!(out_partial.case, DraftVerifyCase::PartialReject);
        assert_eq!(out_partial.rollback_kv_to_pos, 15);
        assert!(out_partial.rollback_compress_partial && out_partial.rollback_ngram_state);
    }

    #[test]
    fn t_q61_draft_neg() {
        const VOCAB: usize = 8;
        let draft = [TokenId(1), TokenId(2)];
        let logits = vec![one_hot(VOCAB, 1), one_hot(VOCAB, 2), one_hot(VOCAB, 3)];
        let prop = DFlashProposal {
            draft_tokens: draft.to_vec(),
            draft_raw_logits: vec![vec![0.0; VOCAB], vec![0.0; VOCAB]],
            has_exact_conditional_q: false,
        };
        let stochastic = SamplingParams {
            temperature: 0.7,
            ..SamplingParams::default()
        };
        assert_eq!(
            verify_dflash_proposal(
                &prop,
                VOCAB,
                true,
                true,
                &stochastic,
                0,
                None,
                false,
                &logits
            )
            .unwrap_err()
            .quant_code(),
            Some(QuantErrorCode::DomainMismatch)
        );
        let mut bad_prop = prop;
        bad_prop.draft_raw_logits = vec![vec![0.0; VOCAB + 1], vec![0.0; VOCAB + 1]];
        assert_eq!(
            verify_dflash_proposal(
                &bad_prop,
                VOCAB,
                true,
                true,
                &SamplingParams::default(),
                0,
                None,
                false,
                &logits,
            )
            .unwrap_err()
            .quant_code(),
            Some(QuantErrorCode::BlockGeometry)
        );
    }
}

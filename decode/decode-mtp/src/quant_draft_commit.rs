//! Shared-head MTP speculative draft verification & atomic rollback adapter (`Q61`).
//!
//! Delegates all core commit/rollback logic to the single shared implementation in
//! [`tensvode_decode_core::quant_draft_commit`].

use tensvode_core_error::CoreResult;
use tensvode_core_types::TokenId;
use tensvode_decode_core::SamplingParams;

pub use tensvode_decode_core::quant_draft_commit::{
    DraftCommitSpec, DraftVerifyCase, DraftVerifyOutcome, verify_and_commit_draft_prefix,
};

use crate::{FusedMtpDFlashProposal, MtpProposal};

/// Validates an [`MtpProposal`] together with [`SamplingParams`] through
/// [`verify_and_commit_draft_prefix`].
#[allow(clippy::too_many_arguments)]
pub fn verify_mtp_proposal<L: AsRef<[f32]>>(
    proposal: &MtpProposal,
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
        "verify_mtp_proposal",
        &proposal.draft_tokens,
        &proposal.draft_raw_logits,
        proposal.draft_tokens.len() <= 1,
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
pub fn verify_fused_mtp_proposal<L: AsRef<[f32]>>(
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
        "verify_fused_mtp_proposal",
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
    use tensvode_decode_core::greedy_argmax_checked;

    fn one_hot(vocab: usize, winner: u32) -> Vec<f32> {
        let mut out = vec![-1.0_f32; vocab];
        out[winner as usize] = 5.0;
        out
    }

    #[test]
    fn t_q61_draft_pos() {
        const VOCAB: usize = 16;
        const EOS: TokenId = TokenId(15);
        let spec = DraftCommitSpec::greedy_shared_head(VOCAB, true, 10, Some(EOS));
        let draft = [TokenId(2), TokenId(4), TokenId(6)];

        let out_all = verify_and_commit_draft_prefix(
            &spec,
            &draft,
            &[
                one_hot(VOCAB, 2),
                one_hot(VOCAB, 4),
                one_hot(VOCAB, 6),
                one_hot(VOCAB, 8),
            ],
        )
        .unwrap();
        assert_eq!(out_all.case, DraftVerifyCase::AllAccept);
        assert_eq!(out_all.rollback_kv_to_pos, 14);
        assert_eq!(out_all.rolled_back_slots, 0);

        let out_partial = verify_and_commit_draft_prefix(
            &spec,
            &draft,
            &[
                one_hot(VOCAB, 2),
                one_hot(VOCAB, 4),
                one_hot(VOCAB, 9),
                one_hot(VOCAB, 1),
            ],
        )
        .unwrap();
        assert_eq!(out_partial.case, DraftVerifyCase::PartialReject);
        assert_eq!(out_partial.rollback_kv_to_pos, 13);
        assert!(out_partial.rollback_compress_partial && out_partial.rollback_ngram_state);

        let out_full = verify_and_commit_draft_prefix(
            &spec,
            &draft,
            &[
                one_hot(VOCAB, 7),
                one_hot(VOCAB, 4),
                one_hot(VOCAB, 6),
                one_hot(VOCAB, 8),
            ],
        )
        .unwrap();
        assert_eq!(out_full.case, DraftVerifyCase::FullReject);
        assert_eq!(out_full.rollback_kv_to_pos, 11);

        let out_eos = verify_and_commit_draft_prefix(
            &spec,
            &draft,
            &[
                one_hot(VOCAB, 2),
                one_hot(VOCAB, EOS.0),
                one_hot(VOCAB, 6),
                one_hot(VOCAB, 8),
            ],
        )
        .unwrap();
        assert_eq!(out_eos.case, DraftVerifyCase::Eos);
        assert_eq!(out_eos.rollback_kv_to_pos, 12);

        let mut spec_cancel = spec;
        spec_cancel.cancelled = true;
        let out_cancel = verify_and_commit_draft_prefix(
            &spec_cancel,
            &draft,
            &[
                one_hot(VOCAB, 2),
                one_hot(VOCAB, 4),
                one_hot(VOCAB, 6),
                one_hot(VOCAB, 8),
            ],
        )
        .unwrap();
        assert_eq!(out_cancel.case, DraftVerifyCase::Cancelled);
        assert_eq!(out_cancel.rollback_kv_to_pos, 10);
        assert_eq!(
            greedy_argmax_checked(&one_hot(VOCAB, 5)).unwrap(),
            TokenId(5)
        );
    }

    #[test]
    fn t_q61_draft_neg() {
        const VOCAB: usize = 8;
        let draft = [TokenId(1), TokenId(2)];
        let logits = vec![one_hot(VOCAB, 1), one_hot(VOCAB, 2), one_hot(VOCAB, 3)];
        let mut spec_stoch = DraftCommitSpec::greedy_shared_head(VOCAB, true, 0, None);
        spec_stoch.temperature = 0.7;
        assert_eq!(
            verify_and_commit_draft_prefix(&spec_stoch, &draft, &logits)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::DomainMismatch)
        );
        let mut spec_vocab = DraftCommitSpec::greedy_shared_head(VOCAB, true, 0, None);
        spec_vocab.draft_vocab_size = VOCAB + 1;
        assert_eq!(
            verify_and_commit_draft_prefix(&spec_vocab, &draft, &logits)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::BlockGeometry)
        );
        let prop = MtpProposal {
            draft_tokens: draft.to_vec(),
            draft_raw_logits: vec![vec![0.0; VOCAB], vec![0.0; VOCAB]],
            draft_conditional_probs: draft
                .iter()
                .map(|&t| MtpProposal::point_mass_distribution(VOCAB, t).unwrap())
                .collect(),
            used_hidden_tap_conditioning: true,
        };
        let stochastic = SamplingParams {
            temperature: 0.8,
            ..SamplingParams::default()
        };
        assert_eq!(
            verify_mtp_proposal(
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
    }
}

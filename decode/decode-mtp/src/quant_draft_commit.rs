//! Shared-head MTP speculative draft verification & atomic rollback contract (`Q61`).
//!
//! Enforces strict vocabulary parity (`BlockGeometry`, exit 52), `tied_embed_alias` domain parity
//! (`DomainMismatch`, exit 54), and deterministic `temperature == 0.0` verification when an exact
//! conditional draft distribution is absent (`DomainMismatch`, exit 54).
//!
//! Handles all 4 speculative commit outcomes (`AllAccept`, `PartialReject`, `FullReject`,
//! `Eos`/`Cancelled`) with exact `rollback_kv_to_pos`, `rollback_compress_partial`, and
//! `rollback_ngram_state` directives so greedy output matches single-step (`K = 0`) target decode
//! token-for-token and state-for-state.

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_core_types::TokenId;
use tensvode_decode_core::SamplingParams;

use crate::{FusedMtpDFlashProposal, MtpProposal};

/// Shared-head speculative draft commit specification validated before verifying target logits.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftCommitSpec {
    /// Target model vocabulary size (`> 0`).
    pub vocab_size: usize,
    /// Draft head vocabulary size (must strictly equal `vocab_size`, else `BlockGeometry` exit 52).
    pub draft_vocab_size: usize,
    /// Whether the MTP draft head uses the target's tied embedding / LM head alias.
    pub tied_embed_alias: bool,
    /// Whether the target model exposes the matching tied embedding / LM head alias.
    pub target_tied_embed_alias: bool,
    /// Sampling temperature (`0.0` required whenever exact draft distribution is absent).
    pub temperature: f64,
    /// Whether the drafter supplies exact normalized autoregressive conditional distributions `q_i`.
    pub has_exact_draft_distribution: bool,
    /// Optional EOS token terminating acceptance immediately and rolling back post-EOS draft slots.
    pub eos_token_id: Option<TokenId>,
    /// Cooperative cancellation flag rolling back all speculative writes to `base_kv_pos`.
    pub cancelled: bool,
    /// Committed KV sequence length prior to running the speculative verification pass.
    pub base_kv_pos: usize,
    /// Whether the target session holds compressed partial KV state (`compress_kv` / `kv_state/score_state`).
    pub has_compress_partial_state: bool,
    /// Whether the target session holds rolling `NgramHashState` (e.g. DeepSeek-V4.1 Engram).
    pub has_ngram_state: bool,
}

impl DraftCommitSpec {
    /// Builds a deterministic greedy (`temperature = 0.0`) shared-head MTP commit specification.
    #[must_use]
    pub fn greedy_shared_head(
        vocab_size: usize,
        tied_embed_alias: bool,
        base_kv_pos: usize,
        eos_token_id: Option<TokenId>,
    ) -> Self {
        Self {
            vocab_size,
            draft_vocab_size: vocab_size,
            tied_embed_alias,
            target_tied_embed_alias: tied_embed_alias,
            temperature: 0.0,
            has_exact_draft_distribution: false,
            eos_token_id,
            cancelled: false,
            base_kv_pos,
            has_compress_partial_state: true,
            has_ngram_state: true,
        }
    }

    /// Validates `vocab_size`, `tied_embed_alias`, `eos_token_id`, and `temperature == 0.0`.
    pub fn validate(&self) -> CoreResult<()> {
        if self.vocab_size == 0 || self.draft_vocab_size == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "DraftCommitSpec::validate",
                format!(
                    "vocab sizes must be >= 1 (target={}, draft={})",
                    self.vocab_size, self.draft_vocab_size
                ),
            ));
        }
        if self.vocab_size != self.draft_vocab_size {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "DraftCommitSpec::validate",
                format!(
                    "draft_vocab_size ({}) != target vocab_size ({})",
                    self.draft_vocab_size, self.vocab_size
                ),
            ));
        }
        if let Some(eos) = self.eos_token_id
            && (eos.0 as usize) >= self.vocab_size
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "DraftCommitSpec::validate",
                format!(
                    "eos_token_id ({}) >= vocab_size ({})",
                    eos.0, self.vocab_size
                ),
            ));
        }
        if self.tied_embed_alias != self.target_tied_embed_alias {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "DraftCommitSpec::validate",
                format!(
                    "tied_embed_alias mismatch: draft={}, target={}",
                    self.tied_embed_alias, self.target_tied_embed_alias
                ),
            ));
        }
        if !self.temperature.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "DraftCommitSpec::validate",
                "sampling temperature must be finite",
            ));
        }
        if self.temperature != 0.0 {
            let detail = if !self.has_exact_draft_distribution {
                format!(
                    "stochastic speculation (temperature={}) refused without exact conditional draft distribution",
                    self.temperature
                )
            } else {
                format!(
                    "greedy draft commit verification requires temperature == 0.0, got {}",
                    self.temperature
                )
            };
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "DraftCommitSpec::validate",
                detail,
            ));
        }
        Ok(())
    }
}

/// Classification of a speculative draft verification round across all 4 commit/rollback paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DraftVerifyCase {
    AllAccept,
    PartialReject,
    FullReject,
    Eos,
    Cancelled,
}

/// Atomic commit & rollback outcome produced by [`verify_and_commit_draft_prefix`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftVerifyOutcome {
    pub case: DraftVerifyCase,
    /// Exact tokens committed for this round (`accepted_draft_count + 1` unless cancelled).
    pub accepted_tokens: Vec<TokenId>,
    /// Number of drafted tokens accepted verbatim before first mismatch or EOS.
    pub accepted_draft_count: usize,
    /// Exact committed KV cache position after atomic rollback of any rejected/post-EOS/cancelled slots.
    pub rollback_kv_to_pos: usize,
    /// Count of speculative slots rolled back (`0` on clean all-accept).
    pub rolled_back_slots: usize,
    /// Whether compressed partial KV state (`compress_kv` / `kv_state` / `score_state`) must be rolled back.
    pub rollback_compress_partial: bool,
    /// Whether rolling `NgramHashState` must be rolled back to the committed checkpoint.
    pub rollback_ngram_state: bool,
    /// True if EOS terminated emission during this verification round.
    pub eos_reached: bool,
    /// True if cooperative cancellation rolled back all speculative mutations to `base_kv_pos`.
    pub cancelled: bool,
}

/// Verifies a speculative draft prefix against greedy target logits (`draft_tokens.len() + 1`
/// slots) and computes the exact atomic commit & rollback contract (`Q61`).
pub fn verify_and_commit_draft_prefix<L: AsRef<[f32]>>(
    spec: &DraftCommitSpec,
    draft_tokens: &[TokenId],
    target_logits_per_slot: &[L],
) -> CoreResult<DraftVerifyOutcome> {
    spec.validate()?;

    let draft_len = draft_tokens.len();
    if target_logits_per_slot.len() != draft_len + 1 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "verify_and_commit_draft_prefix",
            format!(
                "expected {} target logit slices (draft_len + 1), got {}",
                draft_len + 1,
                target_logits_per_slot.len()
            ),
        ));
    }
    for (idx, &tok) in draft_tokens.iter().enumerate() {
        if (tok.0 as usize) >= spec.vocab_size {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "verify_and_commit_draft_prefix",
                format!(
                    "draft token[{idx}]={} exceeds vocab_size {}",
                    tok.0, spec.vocab_size
                ),
            ));
        }
    }
    for (slot, slice) in target_logits_per_slot.iter().enumerate() {
        let logits = slice.as_ref();
        if logits.len() != spec.vocab_size {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "verify_and_commit_draft_prefix",
                format!(
                    "target_logits_per_slot[{slot}] len {} != vocab_size {}",
                    logits.len(),
                    spec.vocab_size
                ),
            ));
        }
    }

    // Case 4a: Cooperative cancel rolls back ALL speculative slots (including slot 0) to `base_kv_pos`.
    if spec.cancelled {
        return Ok(DraftVerifyOutcome {
            case: DraftVerifyCase::Cancelled,
            accepted_tokens: Vec::new(),
            accepted_draft_count: 0,
            rollback_kv_to_pos: spec.base_kv_pos,
            rolled_back_slots: draft_len + 1,
            rollback_compress_partial: spec.has_compress_partial_state,
            rollback_ngram_state: spec.has_ngram_state,
            eos_reached: false,
            cancelled: true,
        });
    }

    // Validate finite logits across all speculative target slots before committing any token.
    let mut target_argmax = Vec::with_capacity(draft_len + 1);
    for slice in target_logits_per_slot {
        target_argmax.push(greedy_argmax_checked(slice.as_ref())?);
    }

    let mut accepted_tokens = Vec::with_capacity(draft_len + 1);
    let mut accepted_draft_count = 0_usize;

    for slot in 0..draft_len {
        let target_tok = target_argmax[slot];
        accepted_tokens.push(target_tok);

        // Case 4b: EOS hit before end of draft -> stop immediately and roll back post-EOS slots.
        if spec.eos_token_id == Some(target_tok) {
            let rollback_kv_to_pos = spec.base_kv_pos.checked_add(slot + 1).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "verify_and_commit_draft_prefix",
                    "KV position cursor overflow on EOS commit",
                )
            })?;
            let rolled_back_slots = draft_len - slot;
            return Ok(DraftVerifyOutcome {
                case: DraftVerifyCase::Eos,
                accepted_tokens,
                accepted_draft_count,
                rollback_kv_to_pos,
                rolled_back_slots,
                rollback_compress_partial: spec.has_compress_partial_state && rolled_back_slots > 0,
                rollback_ngram_state: spec.has_ngram_state && rolled_back_slots > 0,
                eos_reached: true,
                cancelled: false,
            });
        }

        if draft_tokens[slot] == target_tok {
            accepted_draft_count += 1;
        } else {
            // Case 2 / Case 3: Partial-reject (`slot > 0`) or Full-reject (`slot == 0`).
            let rollback_kv_to_pos = spec.base_kv_pos.checked_add(slot + 1).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "verify_and_commit_draft_prefix",
                    "KV position cursor overflow on rejection commit",
                )
            })?;
            let rolled_back_slots = draft_len - slot;
            let case = if slot == 0 {
                DraftVerifyCase::FullReject
            } else {
                DraftVerifyCase::PartialReject
            };
            return Ok(DraftVerifyOutcome {
                case,
                accepted_tokens,
                accepted_draft_count,
                rollback_kv_to_pos,
                rolled_back_slots,
                rollback_compress_partial: spec.has_compress_partial_state && rolled_back_slots > 0,
                rollback_ngram_state: spec.has_ngram_state && rolled_back_slots > 0,
                eos_reached: false,
                cancelled: false,
            });
        }
    }

    // Case 1 (or bonus-slot EOS): all `draft_len` tokens matched; append bonus token from slot `draft_len`.
    let bonus_tok = target_argmax[draft_len];
    accepted_tokens.push(bonus_tok);
    let rollback_kv_to_pos = spec.base_kv_pos.checked_add(draft_len + 1).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "verify_and_commit_draft_prefix",
            "KV position cursor overflow on all-accept commit",
        )
    })?;
    let eos_reached = spec.eos_token_id == Some(bonus_tok);
    let case = if eos_reached {
        DraftVerifyCase::Eos
    } else {
        DraftVerifyCase::AllAccept
    };

    Ok(DraftVerifyOutcome {
        case,
        accepted_tokens,
        accepted_draft_count,
        rollback_kv_to_pos,
        rolled_back_slots: 0,
        rollback_compress_partial: false,
        rollback_ngram_state: false,
        eos_reached,
        cancelled: false,
    })
}

/// Convenience helper validating an [`MtpProposal`] together with [`SamplingParams`] through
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
    let draft_vocab_size = if proposal.draft_tokens.is_empty() {
        target_vocab_size
    } else {
        let Some(first) = proposal.draft_raw_logits.first() else {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "verify_mtp_proposal",
                "non-empty draft proposal must include draft_raw_logits for vocab parity verification",
            ));
        };
        let w = first.len();
        if proposal.draft_raw_logits.len() != proposal.draft_tokens.len()
            || proposal.draft_raw_logits.iter().any(|row| row.len() != w)
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "verify_mtp_proposal",
                "draft_raw_logits slot count or vocab width is inconsistent",
            ));
        }
        w
    };
    let spec = DraftCommitSpec {
        vocab_size: target_vocab_size,
        draft_vocab_size,
        tied_embed_alias,
        target_tied_embed_alias,
        temperature: sampling.temperature,
        has_exact_draft_distribution: proposal.draft_tokens.len() <= 1,
        eos_token_id,
        cancelled,
        base_kv_pos,
        has_compress_partial_state: true,
        has_ngram_state: true,
    };
    verify_and_commit_draft_prefix(&spec, &proposal.draft_tokens, target_logits_per_slot)
}

/// Convenience helper validating a [`FusedMtpDFlashProposal`] together with [`SamplingParams`]
/// through [`verify_and_commit_draft_prefix`].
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
    let draft_vocab_size = if proposal.draft_tokens.is_empty() {
        target_vocab_size
    } else {
        let Some(first) = proposal.draft_raw_logits.first() else {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "verify_mtp_proposal",
                "non-empty draft proposal must include draft_raw_logits for vocab parity verification",
            ));
        };
        let w = first.len();
        if proposal.draft_raw_logits.len() != proposal.draft_tokens.len()
            || proposal.draft_raw_logits.iter().any(|row| row.len() != w)
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "verify_mtp_proposal",
                "draft_raw_logits slot count or vocab width is inconsistent",
            ));
        }
        w
    };
    let spec = DraftCommitSpec {
        vocab_size: target_vocab_size,
        draft_vocab_size,
        tied_embed_alias,
        target_tied_embed_alias,
        temperature: sampling.temperature,
        has_exact_draft_distribution: proposal.has_exact_conditional_q,
        eos_token_id,
        cancelled,
        base_kv_pos,
        has_compress_partial_state: true,
        has_ngram_state: true,
    };
    verify_and_commit_draft_prefix(&spec, &proposal.draft_tokens, target_logits_per_slot)
}

fn greedy_argmax_checked(logits: &[f32]) -> CoreResult<TokenId> {
    if logits.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "verify_and_commit_draft_prefix",
            "target logits slice must be non-empty",
        ));
    }
    let mut best_id = 0_usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "verify_and_commit_draft_prefix",
                format!("non-finite target logit at vocab index {idx}"),
            ));
        }
        if v > best_val {
            best_val = v;
            best_id = idx;
        }
    }
    u32::try_from(best_id).map(TokenId).map_err(|_| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "verify_and_commit_draft_prefix",
            "vocab index exceeds u32::MAX",
        )
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn one_hot_logits(vocab: usize, winner: u32) -> Vec<f32> {
        let mut out = vec![-1.0_f32; vocab];
        out[winner as usize] = 5.0;
        out
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct MockSessionState {
        kv_tokens: Vec<TokenId>,
        compress_partial_acc: Vec<u64>,
        ngram_hash_history: Vec<u64>,
    }

    impl MockSessionState {
        fn new() -> Self {
            Self {
                kv_tokens: Vec::new(),
                compress_partial_acc: Vec::new(),
                ngram_hash_history: Vec::new(),
            }
        }

        fn step_target(&mut self, input_tok: TokenId, vocab: usize, eos: TokenId) -> Vec<f32> {
            let pos = self.kv_tokens.len();
            self.kv_tokens.push(input_tok);
            let prev_acc = self.compress_partial_acc.last().copied().unwrap_or(0);
            self.compress_partial_acc.push(
                prev_acc
                    .wrapping_mul(31)
                    .wrapping_add(u64::from(input_tok.0) + 7),
            );
            let prev_ng = self.ngram_hash_history.last().copied().unwrap_or(17);
            self.ngram_hash_history
                .push(prev_ng.rotate_left(5) ^ u64::from(input_tok.0).wrapping_mul(131));

            // Deterministic target next token depending on full session state; hits EOS at pos == 19.
            let next_tok = if pos == 19 {
                eos
            } else {
                let raw = ((self.compress_partial_acc[pos] ^ self.ngram_hash_history[pos])
                    % ((vocab as u64) - 1)) as u32;
                TokenId(raw)
            };
            one_hot_logits(vocab, next_tok.0)
        }

        fn apply_rollback(&mut self, outcome: &DraftVerifyOutcome) {
            self.kv_tokens.truncate(outcome.rollback_kv_to_pos);
            if outcome.rollback_compress_partial {
                self.compress_partial_acc
                    .truncate(outcome.rollback_kv_to_pos);
            }
            if outcome.rollback_ngram_state {
                self.ngram_hash_history.truncate(outcome.rollback_kv_to_pos);
            }
        }
    }

    #[test]
    fn t_q61_draft_pos() {
        const VOCAB: usize = 16;
        const EOS: TokenId = TokenId(15);

        // 1. Case 1 — All-Accept (`K = 3` draft tokens + bonus token, 0 rollback).
        let spec_all = DraftCommitSpec::greedy_shared_head(VOCAB, true, 10, Some(EOS));
        let draft = [TokenId(2), TokenId(4), TokenId(6)];
        let logits_all = vec![
            one_hot_logits(VOCAB, 2),
            one_hot_logits(VOCAB, 4),
            one_hot_logits(VOCAB, 6),
            one_hot_logits(VOCAB, 8),
        ];
        let out_all = verify_and_commit_draft_prefix(&spec_all, &draft, &logits_all).unwrap();
        assert_eq!(out_all.case, DraftVerifyCase::AllAccept);
        assert_eq!(out_all.accepted_draft_count, 3);
        assert_eq!(
            out_all.accepted_tokens,
            vec![TokenId(2), TokenId(4), TokenId(6), TokenId(8)]
        );
        assert_eq!(out_all.rollback_kv_to_pos, 14);
        assert_eq!(out_all.rolled_back_slots, 0);
        assert!(!out_all.rollback_compress_partial);
        assert!(!out_all.rollback_ngram_state);
        assert!(!out_all.eos_reached);
        assert!(!out_all.cancelled);

        // 2. Case 2 — Partial-Reject (slot 0,1 accepted; slot 2 rejected -> target correction token).
        let logits_partial = vec![
            one_hot_logits(VOCAB, 2),
            one_hot_logits(VOCAB, 4),
            one_hot_logits(VOCAB, 9),
            one_hot_logits(VOCAB, 1),
        ];
        let out_partial =
            verify_and_commit_draft_prefix(&spec_all, &draft, &logits_partial).unwrap();
        assert_eq!(out_partial.case, DraftVerifyCase::PartialReject);
        assert_eq!(out_partial.accepted_draft_count, 2);
        assert_eq!(
            out_partial.accepted_tokens,
            vec![TokenId(2), TokenId(4), TokenId(9)]
        );
        assert_eq!(out_partial.rollback_kv_to_pos, 13);
        assert_eq!(out_partial.rolled_back_slots, 1);
        assert!(out_partial.rollback_compress_partial);
        assert!(out_partial.rollback_ngram_state);

        // 3. Case 3 — Full-Reject (slot 0 rejected -> only target correction token committed).
        let logits_full_rej = vec![
            one_hot_logits(VOCAB, 7),
            one_hot_logits(VOCAB, 4),
            one_hot_logits(VOCAB, 6),
            one_hot_logits(VOCAB, 8),
        ];
        let out_full_rej =
            verify_and_commit_draft_prefix(&spec_all, &draft, &logits_full_rej).unwrap();
        assert_eq!(out_full_rej.case, DraftVerifyCase::FullReject);
        assert_eq!(out_full_rej.accepted_draft_count, 0);
        assert_eq!(out_full_rej.accepted_tokens, vec![TokenId(7)]);
        assert_eq!(out_full_rej.rollback_kv_to_pos, 11);
        assert_eq!(out_full_rej.rolled_back_slots, 3);
        assert!(out_full_rej.rollback_compress_partial);
        assert!(out_full_rej.rollback_ngram_state);

        // 4a. Case 4 (EOS mid-draft) -> terminates at EOS and rolls back post-EOS slots.
        let logits_eos = vec![
            one_hot_logits(VOCAB, 2),
            one_hot_logits(VOCAB, EOS.0),
            one_hot_logits(VOCAB, 6),
            one_hot_logits(VOCAB, 8),
        ];
        let out_eos = verify_and_commit_draft_prefix(&spec_all, &draft, &logits_eos).unwrap();
        assert_eq!(out_eos.case, DraftVerifyCase::Eos);
        assert!(out_eos.eos_reached);
        assert_eq!(out_eos.accepted_draft_count, 1);
        assert_eq!(out_eos.accepted_tokens, vec![TokenId(2), EOS]);
        assert_eq!(out_eos.rollback_kv_to_pos, 12);
        assert_eq!(out_eos.rolled_back_slots, 2);
        assert!(out_eos.rollback_compress_partial);
        assert!(out_eos.rollback_ngram_state);

        // 4b. Case 4 (Cancel) -> emits 0 tokens and rolls back ALL speculative writes to `base_kv_pos`.
        let mut spec_cancel = spec_all.clone();
        spec_cancel.cancelled = true;
        let out_cancel = verify_and_commit_draft_prefix(&spec_cancel, &draft, &logits_all).unwrap();
        assert_eq!(out_cancel.case, DraftVerifyCase::Cancelled);
        assert!(out_cancel.cancelled);
        assert!(out_cancel.accepted_tokens.is_empty());
        assert_eq!(out_cancel.rollback_kv_to_pos, 10);
        assert_eq!(out_cancel.rolled_back_slots, 4);
        assert!(out_cancel.rollback_compress_partial);
        assert!(out_cancel.rollback_ngram_state);

        // 5. Multi-step end-to-end equivalence: speculative MTP + atomic rollback vs K=0 baseline.
        let mut k0_state = MockSessionState::new();
        let mut k0_tokens = Vec::new();
        let mut k0_frontier = TokenId(1);
        loop {
            let logits = k0_state.step_target(k0_frontier, VOCAB, EOS);
            let next = greedy_argmax_checked(&logits).unwrap();
            k0_tokens.push(next);
            if next == EOS {
                break;
            }
            k0_frontier = next;
        }

        let mut spec_state = MockSessionState::new();
        let mut spec_tokens = Vec::new();
        let mut frontier = TokenId(1);
        let mut round = 0_usize;
        let mut injected_cancel = false;

        loop {
            let base_pos = spec_state.kv_tokens.len();
            // Craft draft tokens exercising all-accept, partial-reject, full-reject, cancel, and EOS.
            let remaining = k0_tokens.len().saturating_sub(spec_tokens.len());
            let draft_k = remaining.min(3);
            let mut draft_toks = Vec::with_capacity(draft_k);
            for offset in 0..draft_k {
                let ground = k0_tokens[spec_tokens.len() + offset];
                let d = match round % 3 {
                    0 => ground,                                      // all-accept
                    1 if offset == 1 => TokenId((ground.0 + 1) % 14), // partial-reject
                    2 if offset == 0 => TokenId((ground.0 + 2) % 14), // full-reject
                    _ => ground,
                };
                draft_toks.push(d);
            }

            let mut target_window = Vec::with_capacity(draft_k + 1);
            target_window.push(spec_state.step_target(frontier, VOCAB, EOS));
            for &dt in &draft_toks {
                target_window.push(spec_state.step_target(dt, VOCAB, EOS));
            }

            let cancel_this_round = !injected_cancel && round == 2;
            if cancel_this_round {
                injected_cancel = true;
            }
            let mut spec = DraftCommitSpec::greedy_shared_head(VOCAB, true, base_pos, Some(EOS));
            spec.cancelled = cancel_this_round;

            let outcome =
                verify_and_commit_draft_prefix(&spec, &draft_toks, &target_window).unwrap();
            spec_state.apply_rollback(&outcome);

            if outcome.cancelled {
                // State must be restored identically to `base_pos` before retrying!
                assert_eq!(spec_state.kv_tokens.len(), base_pos);
                assert_eq!(spec_state.compress_partial_acc.len(), base_pos);
                assert_eq!(spec_state.ngram_hash_history.len(), base_pos);
                round += 1;
                continue;
            }

            for tok in outcome.accepted_tokens {
                spec_tokens.push(tok);
                frontier = tok;
            }
            if outcome.eos_reached {
                break;
            }
            round += 1;
        }

        // Exact token-for-token AND state-for-state identity with K = 0 single-step greedy decode!
        assert_eq!(spec_tokens, k0_tokens);
        assert_eq!(spec_state, k0_state);
    }

    #[test]
    fn t_q61_draft_neg() {
        const VOCAB: usize = 8;
        let draft = [TokenId(1), TokenId(2)];
        let logits = vec![
            one_hot_logits(VOCAB, 1),
            one_hot_logits(VOCAB, 2),
            one_hot_logits(VOCAB, 3),
        ];

        // 1. Stochastic temperature without exact draft distribution -> DomainMismatch (exit 54)!
        let mut spec_stoch = DraftCommitSpec::greedy_shared_head(VOCAB, true, 0, None);
        spec_stoch.temperature = 0.7;
        spec_stoch.has_exact_draft_distribution = false;
        let err_stoch = verify_and_commit_draft_prefix(&spec_stoch, &draft, &logits).unwrap_err();
        assert_eq!(err_stoch.quant_code(), Some(QuantErrorCode::DomainMismatch));
        assert_eq!(err_stoch.cli_exit_code(), 54);

        // 2. Mismatched `tied_embed_alias` -> DomainMismatch (exit 54)!
        let mut spec_alias = DraftCommitSpec::greedy_shared_head(VOCAB, true, 0, None);
        spec_alias.target_tied_embed_alias = false;
        let err_alias = verify_and_commit_draft_prefix(&spec_alias, &draft, &logits).unwrap_err();
        assert_eq!(err_alias.quant_code(), Some(QuantErrorCode::DomainMismatch));
        assert_eq!(err_alias.cli_exit_code(), 54);

        // 3. Mismatched `vocab_size` -> BlockGeometry (exit 52)!
        let mut spec_vocab = DraftCommitSpec::greedy_shared_head(VOCAB, true, 0, None);
        spec_vocab.draft_vocab_size = VOCAB + 1;
        let err_vocab = verify_and_commit_draft_prefix(&spec_vocab, &draft, &logits).unwrap_err();
        assert_eq!(err_vocab.quant_code(), Some(QuantErrorCode::BlockGeometry));
        assert_eq!(err_vocab.cli_exit_code(), 52);

        // 4. Target logits width mismatch, wrong slot count, and out-of-range draft token -> BlockGeometry (exit 52)!
        let spec_ok = DraftCommitSpec::greedy_shared_head(VOCAB, true, 0, None);
        let bad_width = vec![
            one_hot_logits(VOCAB, 1),
            one_hot_logits(VOCAB + 2, 2),
            one_hot_logits(VOCAB, 3),
        ];
        assert_eq!(
            verify_and_commit_draft_prefix(&spec_ok, &draft, &bad_width)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::BlockGeometry)
        );
        assert_eq!(
            verify_and_commit_draft_prefix(&spec_ok, &draft, &logits[..2])
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::BlockGeometry)
        );
        assert_eq!(
            verify_and_commit_draft_prefix(&spec_ok, &[TokenId(1), TokenId(99)], &logits)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::BlockGeometry)
        );

        // 5. Non-finite target logit or NaN temperature -> ScaleUnderflowOrNan (exit 53)!
        let mut bad_nan = logits.clone();
        bad_nan[1][0] = f32::NAN;
        let err_nan = verify_and_commit_draft_prefix(&spec_ok, &draft, &bad_nan).unwrap_err();
        assert_eq!(
            err_nan.quant_code(),
            Some(QuantErrorCode::ScaleUnderflowOrNan)
        );
        assert_eq!(err_nan.cli_exit_code(), 53);

        let mut spec_nan_temp = spec_ok.clone();
        spec_nan_temp.temperature = f64::NAN;
        assert_eq!(
            verify_and_commit_draft_prefix(&spec_nan_temp, &draft, &logits)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::ScaleUnderflowOrNan)
        );

        // 6. Helper `verify_mtp_proposal` also rejects stochastic `SamplingParams` with exit 54!
        let prop = MtpProposal {
            draft_tokens: draft.to_vec(),
            draft_raw_logits: vec![vec![0.0; VOCAB], vec![0.0; VOCAB]],
            used_hidden_tap_conditioning: true,
        };
        let stochastic_sampling = SamplingParams {
            temperature: 0.8,
            ..SamplingParams::default()
        };
        assert_eq!(
            verify_mtp_proposal(
                &prop,
                VOCAB,
                true,
                true,
                &stochastic_sampling,
                0,
                None,
                false,
                &logits,
            )
            .unwrap_err()
            .quant_code(),
            Some(QuantErrorCode::DomainMismatch)
        );
    }
}

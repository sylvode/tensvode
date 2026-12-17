//! Shared speculative draft verification & atomic rollback contract (`Q61`).
//!
//! Single shared implementation consumed by `tensvode-decode-mtp` and `tensvode-decode-dflash`.
//! Enforces strict vocabulary parity (`BlockGeometry`, exit 52), `tied_embed_alias` domain parity
//! (`DomainMismatch`, exit 54), and deterministic `temperature == 0.0` verification when an exact
//! conditional draft distribution is absent (`DomainMismatch`, exit 54).

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_core_types::TokenId;

use crate::SamplingParams;

/// Shared-head speculative draft commit specification validated before verifying target logits.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftCommitSpec {
    /// Target model vocabulary size (`> 0`).
    pub vocab_size: usize,
    /// Draft head vocabulary size (must strictly equal `vocab_size`, else `BlockGeometry` exit 52).
    pub draft_vocab_size: usize,
    /// Whether the draft head uses the target's tied embedding / LM head alias.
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
    /// Builds a deterministic greedy (`temperature = 0.0`) shared-head commit specification.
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
    pub accepted_tokens: Vec<TokenId>,
    pub accepted_draft_count: usize,
    pub rollback_kv_to_pos: usize,
    pub rolled_back_slots: usize,
    pub rollback_compress_partial: bool,
    pub rollback_ngram_state: bool,
    pub eos_reached: bool,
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

    let mut target_argmax = Vec::with_capacity(draft_len + 1);
    for slice in target_logits_per_slot {
        target_argmax.push(greedy_argmax_checked(slice.as_ref())?);
    }

    let mut accepted_tokens = Vec::with_capacity(draft_len + 1);
    let mut accepted_draft_count = 0_usize;

    for slot in 0..draft_len {
        let target_tok = target_argmax[slot];
        accepted_tokens.push(target_tok);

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

/// Shared proposal-slice validator called by `decode-mtp` and `decode-dflash` wrappers.
#[allow(clippy::too_many_arguments)]
pub fn verify_draft_proposal_slices<L: AsRef<[f32]>>(
    op_name: &'static str,
    draft_tokens: &[TokenId],
    draft_raw_logits: &[Vec<f32>],
    has_exact_draft_distribution: bool,
    target_vocab_size: usize,
    tied_embed_alias: bool,
    target_tied_embed_alias: bool,
    sampling: &SamplingParams,
    base_kv_pos: usize,
    eos_token_id: Option<TokenId>,
    cancelled: bool,
    target_logits_per_slot: &[L],
) -> CoreResult<DraftVerifyOutcome> {
    let draft_vocab_size = if draft_tokens.is_empty() {
        target_vocab_size
    } else {
        let Some(first) = draft_raw_logits.first() else {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                op_name,
                "non-empty draft proposal must include draft_raw_logits for vocab parity verification",
            ));
        };
        let w = first.len();
        if draft_raw_logits.len() != draft_tokens.len()
            || draft_raw_logits.iter().any(|row| row.len() != w)
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                op_name,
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
        has_exact_draft_distribution,
        eos_token_id,
        cancelled,
        base_kv_pos,
        has_compress_partial_state: true,
        has_ngram_state: true,
    };
    verify_and_commit_draft_prefix(&spec, draft_tokens, target_logits_per_slot)
}

/// Checked greedy argmax rejecting empty slices and non-finite logits.
pub fn greedy_argmax_checked(logits: &[f32]) -> CoreResult<TokenId> {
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

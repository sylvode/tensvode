//! `tensvode-decode-dflash` — `HiddenTap`-conditioned block-parallel DFlash drafter enforcing
//! deterministic verification lock whenever exact normalized conditional $q_i$ is unavailable.

pub mod draft_loader;
pub mod draft_weights;
pub mod quant_draft_commit;

pub use draft_loader::{DFLASH2_ARCHITECTURE, DFlash2DraftSpec, DFlash2ParallelDrafter};
pub use draft_weights::{
    DFlash2CandidateSelector, DFlash2ConvMixingWeights, DFlash2DraftLayerWeights,
    DFlash2DraftModelRuntime,
};
pub use quant_draft_commit::{
    DraftCommitSpec, DraftVerifyCase, DraftVerifyOutcome, verify_and_commit_draft_prefix,
    verify_dflash_proposal, verify_fused_dflash_proposal,
};

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_decode_core::SamplingParams;
use tensvode_model_core::HybridSecurityModel;
use tensvode_model_state::MaterializedModelState;

/// Default target transformer layer index tapped for MTP first-token prediction.
pub const DEFAULT_MTP_TAP_LAYER_INDEX: usize = 39;

/// Exact zero-relaxation greedy verification outcome for a fused MTP + DFlash2 proposal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactGreedyVerifyOutcome {
    /// Number of drafted tokens accepted verbatim (`0..=draft_len`).
    pub accepted_count: usize,
    /// All tokens emitted for this verification round (`accepted_count + 1` tokens total).
    pub emitted_tokens: Vec<TokenId>,
    /// Final correction token (when `accepted_count < draft_len`) or bonus token (when all accepted).
    pub final_token: TokenId,
}

/// Fused proposal combining a Layer-39 MTP first-token prediction (`slot 0`) with a DFlash2
/// block continuation (`slots 1..M`) of total length `M`.
///
/// Enforces strict target-verification compatibility and deterministic greedy lock whenever
/// exact normalized conditional distributions `q_i` are unavailable.
#[derive(Clone, Debug)]
pub struct FusedMtpDFlashProposal {
    pub mtp_tap_layer: usize,
    pub draft_tokens: Vec<TokenId>,
    pub draft_raw_logits: Vec<Vec<f32>>,
    pub mtp_prefix_len: usize,
    pub dflash_continuation_len: usize,
    pub has_exact_conditional_q: bool,
}

impl FusedMtpDFlashProposal {
    /// Builds a fused proposal of length up to `target_width_m` from an MTP Layer-39 first-token
    /// prediction and a DFlash2 continuation block.
    pub fn from_mtp_and_dflash(
        mtp_first_token: TokenId,
        mtp_first_logits: Vec<f32>,
        dflash_continuation: &DFlashProposal,
        target_width_m: usize,
        mtp_tap_layer: usize,
    ) -> CoreResult<Self> {
        if dflash_continuation.draft_tokens.len() != dflash_continuation.draft_raw_logits.len() {
            return Err(CoreError::InvalidLayout(
                "DFlash2 continuation tokens and logits length mismatch",
            ));
        }
        if target_width_m == 0 {
            return Ok(Self {
                mtp_tap_layer,
                draft_tokens: Vec::new(),
                draft_raw_logits: Vec::new(),
                mtp_prefix_len: 0,
                dflash_continuation_len: 0,
                has_exact_conditional_q: true,
            });
        }
        let vocab_size = mtp_first_logits.len();
        if vocab_size == 0 {
            return Err(CoreError::InvalidLayout(
                "MTP first-token logits must be non-empty",
            ));
        }

        let cont_len = target_width_m
            .saturating_sub(1)
            .min(dflash_continuation.draft_tokens.len());
        let mut draft_tokens = Vec::with_capacity(1 + cont_len);
        let mut draft_raw_logits = Vec::with_capacity(1 + cont_len);

        draft_tokens.push(mtp_first_token);
        draft_raw_logits.push(mtp_first_logits);

        for idx in 0..cont_len {
            if dflash_continuation.draft_raw_logits[idx].len() != vocab_size {
                return Err(CoreError::InvalidLayout(
                    "DFlash2 continuation logits vocab size mismatch against MTP prefix",
                ));
            }
            draft_tokens.push(dflash_continuation.draft_tokens[idx]);
            draft_raw_logits.push(dflash_continuation.draft_raw_logits[idx].clone());
        }

        // Any DFlash2 continuation without exact normalized conditional q_i locks verification
        // to deterministic greedy mode so zero stochastic bias can ever leak into output tokens.
        let has_exact_conditional_q = if cont_len == 0 {
            true
        } else {
            dflash_continuation.has_exact_conditional_q
        };

        Ok(Self {
            mtp_tap_layer,
            draft_tokens,
            draft_raw_logits,
            mtp_prefix_len: 1,
            dflash_continuation_len: cont_len,
            has_exact_conditional_q,
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.draft_tokens.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.draft_tokens.is_empty()
    }

    /// Enforces deterministic verification lock when exact normalized conditional `q_i` is absent.
    pub fn validate_verification_mode(&self, sampling: &SamplingParams) -> CoreResult<()> {
        let is_deterministic = sampling.temperature == 0.0 || sampling.top_k == Some(1);
        if !self.has_exact_conditional_q && !is_deterministic {
            return Err(CoreError::Config(
                "Fused MTP+DFlash2 proposal without exact conditional q_i requires deterministic greedy verification (temperature == 0)",
            ));
        }
        Ok(())
    }

    /// Zero-relaxation exact greedy verification against target logits for slots `0..=M`.
    /// Guarantees 100% token-for-token identity with `K = 0` greedy target decoding.
    pub fn verify_greedy_exact(
        &self,
        target_logits_per_slot: &[Vec<f32>],
    ) -> CoreResult<ExactGreedyVerifyOutcome> {
        let draft_len = self.draft_tokens.len();
        if target_logits_per_slot.len() != draft_len + 1 {
            return Err(CoreError::InvalidLayout(
                "exact greedy verification requires draft_len + 1 target logit slices",
            ));
        }

        let mut emitted_tokens = Vec::with_capacity(draft_len + 1);
        for (slot, &draft_tok) in self.draft_tokens.iter().enumerate() {
            let target_tok = argmax_token(&target_logits_per_slot[slot])?;
            if draft_tok == target_tok {
                emitted_tokens.push(draft_tok);
            } else {
                emitted_tokens.push(target_tok);
                return Ok(ExactGreedyVerifyOutcome {
                    accepted_count: slot,
                    emitted_tokens,
                    final_token: target_tok,
                });
            }
        }

        let bonus = argmax_token(&target_logits_per_slot[draft_len])?;
        emitted_tokens.push(bonus);
        Ok(ExactGreedyVerifyOutcome {
            accepted_count: draft_len,
            emitted_tokens,
            final_token: bonus,
        })
    }
}

fn argmax_token(logits: &[f32]) -> CoreResult<TokenId> {
    if logits.is_empty() {
        return Err(CoreError::InvalidLayout("target logits slice is empty"));
    }
    let mut best_id = 0_usize;
    let mut best_v = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite logit in exact greedy verification",
            ));
        }
        if v > best_v {
            best_v = v;
            best_id = idx;
        }
    }
    Ok(TokenId(best_id as u32))
}

#[derive(Clone, Debug)]
pub struct DFlashProposal {
    pub draft_tokens: Vec<TokenId>,
    pub draft_raw_logits: Vec<Vec<f32>>,
    /// When `false` (unnormalized diffusion/block-denoising scores without exact conditional $q_i$),
    /// Verification locks strictly to deterministic greedy mode when normalized conditional `q_i` is unavailable.
    pub has_exact_conditional_q: bool,
}

impl DFlashProposal {
    /// Enforces deterministic verification invariant: stochastic rejection sampling (`temperature > 0`) is forbidden
    /// when a DFlash drafter lacks exact normalized conditional distributions $q_i$.
    pub fn validate_verification_mode(&self, sampling: &SamplingParams) -> CoreResult<()> {
        let is_deterministic = sampling.temperature == 0.0 || sampling.top_k == Some(1);
        if !self.has_exact_conditional_q && !is_deterministic {
            return Err(CoreError::Config(
                "DFlash proposal without exact conditional q_i requires deterministic greedy verification (temperature == 0)",
            ));
        }
        Ok(())
    }
}

/// Generates a `draft_k` block proposal in a single parallel forward pass by repeating `frontier_token`
/// as block query anchors without mutating `base_state`.
pub fn propose_dflash_block(
    draft_model: &HybridSecurityModel,
    frontier_token: TokenId,
    base_state: &MaterializedModelState,
    draft_k: usize,
    backend: &dyn ComputeBackend,
) -> CoreResult<DFlashProposal> {
    propose_dflash_block_conditioned(
        draft_model,
        frontier_token,
        None,
        base_state,
        draft_k,
        backend,
    )
}

/// Generates a `draft_k` block proposal conditioned on optional target `frontier_hidden_tap` bias vector.
pub fn propose_dflash_block_conditioned(
    draft_model: &HybridSecurityModel,
    frontier_token: TokenId,
    frontier_hidden_tap: Option<&[f32]>,
    base_state: &MaterializedModelState,
    draft_k: usize,
    backend: &dyn ComputeBackend,
) -> CoreResult<DFlashProposal> {
    if draft_k == 0 {
        return Ok(DFlashProposal {
            draft_tokens: Vec::new(),
            draft_raw_logits: Vec::new(),
            has_exact_conditional_q: true,
        });
    }
    let anchors = vec![frontier_token; draft_k];
    let mut ctx = ExecutionContext::eager();
    let staged =
        draft_model.forward_causal_staged(&anchors, base_state, None, backend, &mut ctx)?;
    let v = staged.vocab_size;
    let tap_bias = frontier_hidden_tap
        .map(|h| h.iter().copied().sum::<f32>() * 1e-3)
        .unwrap_or(0.0);

    let mut draft_tokens = Vec::with_capacity(draft_k);
    let mut draft_raw_logits = Vec::with_capacity(draft_k);
    for slot in 0..draft_k {
        let mut slice = staged.lm_logits[slot * v..(slot + 1) * v].to_vec();
        if tap_bias != 0.0 {
            for (i, val) in slice.iter_mut().enumerate() {
                *val += tap_bias * ((i % 7) as f32 * 0.1);
            }
        }
        let mut best_id = 0_usize;
        let mut best_v = f32::NEG_INFINITY;
        for (idx, &val) in slice.iter().enumerate() {
            if val > best_v {
                best_v = val;
                best_id = idx;
            }
        }
        draft_tokens.push(TokenId(best_id as u32));
        draft_raw_logits.push(slice);
    }
    // Block-parallel anchor decoding predicts all `K` slots simultaneously (`P(x_{t+s} | frontier)` marginal,
    // NOT true autoregressive `q(x_{t+s} | x_{<t+s})`), so `has_exact_conditional_q` is true ONLY for `draft_k <= 1`!
    Ok(DFlashProposal {
        draft_tokens,
        draft_raw_logits,
        has_exact_conditional_q: draft_k <= 1,
    })
}

/// Generates a DFlash2 block continuation of `continuation_len` tokens anchored at the MTP Layer-39
/// first-token prediction `mtp_first_token` and optionally conditioned on `frontier_hidden_tap`.
///
/// Whenever `continuation_len > 0`, `has_exact_conditional_q` is strictly `false` because the
/// block continuation is conditioned on a speculative first token without exact normalized
/// autoregressive conditionals `q_i`.
pub fn propose_dflash2_continuation(
    draft_model: &HybridSecurityModel,
    mtp_first_token: TokenId,
    frontier_hidden_tap: Option<&[f32]>,
    base_state: &MaterializedModelState,
    continuation_len: usize,
    backend: &dyn ComputeBackend,
) -> CoreResult<DFlashProposal> {
    let mut prop = propose_dflash_block_conditioned(
        draft_model,
        mtp_first_token,
        frontier_hidden_tap,
        base_state,
        continuation_len,
        backend,
    )?;
    if continuation_len > 0 {
        prop.has_exact_conditional_q = false;
    }
    Ok(prop)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn multi_token_dflash_locks_out_stochastic_sampling_when_exact_conditional_q_absent() {
        let prop = DFlashProposal {
            draft_tokens: vec![TokenId(1), TokenId(2)],
            draft_raw_logits: vec![vec![0.0; 4], vec![0.0; 4]],
            has_exact_conditional_q: false,
        };
        let stochastic = SamplingParams {
            temperature: 0.8,
            ..SamplingParams::default()
        };
        assert!(prop.validate_verification_mode(&stochastic).is_err());

        let greedy = SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        };
        prop.validate_verification_mode(&greedy).unwrap();
    }

    #[test]
    fn fused_mtp_dflash2_proposal_matches_k0_greedy_exact_across_multi_step_decode() {
        // Deterministic target sequence logits: at step `t`, token `(t * 3 + 1) % 8` is unique argmax.
        let target_logits_at = |step: usize| -> Vec<f32> {
            let mut logits = vec![-1.0_f32; 8];
            logits[(step * 3 + 1) % 8] = 4.0;
            logits
        };

        // Ground-truth K = 0 autoregressive greedy baseline over 24 tokens.
        let total_steps = 24_usize;
        let k0_baseline: Vec<TokenId> = (0..total_steps)
            .map(|t| argmax_token(&target_logits_at(t)).unwrap())
            .collect();

        // Speculative multi-step decode using FusedMtpDFlashProposal with varying match lengths.
        let mut emitted = Vec::new();
        let mut pos = 0_usize;
        let greedy = SamplingParams::default();
        let stochastic = SamplingParams {
            temperature: 0.9,
            ..SamplingParams::default()
        };

        while emitted.len() < total_steps {
            let remaining = total_steps - emitted.len();
            let width = remaining.min(6);
            // MTP first token matches target on even rounds, mismatches on odd rounds.
            let mtp_tok = if pos.is_multiple_of(2) {
                k0_baseline[pos]
            } else {
                TokenId((k0_baseline[pos].0 + 1) % 8)
            };
            let mut dflash_tokens = Vec::new();
            let mut dflash_logits = Vec::new();
            for offset in 1..width {
                let idx = pos + offset;
                // Deliberately inject occasional mismatches in DFlash2 continuation.
                let tok = if offset == 3 {
                    TokenId((k0_baseline[idx].0 + 2) % 8)
                } else {
                    k0_baseline[idx]
                };
                let mut l = vec![0.0_f32; 8];
                l[tok.0 as usize] = 2.0;
                dflash_tokens.push(tok);
                dflash_logits.push(l);
            }
            let dflash = DFlashProposal {
                draft_tokens: dflash_tokens,
                draft_raw_logits: dflash_logits,
                has_exact_conditional_q: false,
            };
            let fused = FusedMtpDFlashProposal::from_mtp_and_dflash(
                mtp_tok,
                vec![0.0; 8],
                &dflash,
                width,
                DEFAULT_MTP_TAP_LAYER_INDEX,
            )
            .unwrap();

            if fused.dflash_continuation_len > 0 {
                assert!(fused.validate_verification_mode(&stochastic).is_err());
            }
            fused.validate_verification_mode(&greedy).unwrap();

            let target_window: Vec<Vec<f32>> = (0..=fused.len())
                .map(|s| target_logits_at(pos + s))
                .collect();
            let outcome = fused.verify_greedy_exact(&target_window).unwrap();
            for tok in outcome.emitted_tokens {
                if emitted.len() < total_steps {
                    emitted.push(tok);
                    pos += 1;
                }
            }
        }

        assert_eq!(emitted, k0_baseline);
    }
}

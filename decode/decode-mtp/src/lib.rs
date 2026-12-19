//! `tensvode-decode-mtp` — Native Multi-Token Prediction (MTP) drafter conditioned on target
//! `HiddenTapBuffer` frontier hidden features or lightweight draft chain.

pub mod quant_draft_commit;
pub use quant_draft_commit::{
    DraftCommitSpec, DraftVerifyCase, DraftVerifyOutcome, verify_and_commit_draft_prefix,
    verify_fused_mtp_proposal, verify_mtp_proposal,
};

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_decode_core::SamplingParams;
use tensvode_model_core::HybridSecurityModel;
use tensvode_model_state::MaterializedModelState;

/// Default target transformer layer index tapped for MTP first-token prediction.
pub const DEFAULT_MTP_TAP_LAYER_INDEX: usize = 39;

/// Single-step MTP prediction produced from a tapped target hidden state at `tap_layer_index`.
#[derive(Clone, Debug)]
pub struct MtpFirstTokenPrediction {
    pub tap_layer_index: usize,
    pub token: TokenId,
    pub raw_logits: Vec<f32>,
    /// A single first-token distribution conditioned on the committed prefix has exact conditional `q_0`.
    pub has_exact_conditional_q: bool,
}

/// Exact zero-relaxation greedy verification outcome for a fused proposal.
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
/// Strictly preserves exact target-verification compatibility and locks verification to
/// deterministic greedy mode whenever exact normalized conditional `q_i` is absent.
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
    /// Fuses a Layer-39 MTP first-token proposal with a DFlash2 block continuation up to `target_width_m`.
    pub fn fuse(
        mtp_first: &MtpProposal,
        dflash_continuation_tokens: &[TokenId],
        dflash_continuation_logits: &[Vec<f32>],
        dflash_has_exact_conditional_q: bool,
        target_width_m: usize,
        mtp_tap_layer: usize,
    ) -> CoreResult<Self> {
        if dflash_continuation_tokens.len() != dflash_continuation_logits.len() {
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
        if mtp_first.draft_tokens.is_empty()
            || mtp_first.draft_tokens.len() != mtp_first.draft_raw_logits.len()
        {
            return Err(CoreError::InvalidLayout(
                "MTP first-token proposal must contain at least one aligned token and logit slice",
            ));
        }

        let vocab_size = mtp_first.draft_raw_logits[0].len();
        if vocab_size == 0 {
            return Err(CoreError::InvalidLayout(
                "MTP first-token logits must be non-empty",
            ));
        }

        let cont_len = target_width_m
            .saturating_sub(1)
            .min(dflash_continuation_tokens.len());
        let mut draft_tokens = Vec::with_capacity(1 + cont_len);
        let mut draft_raw_logits = Vec::with_capacity(1 + cont_len);

        draft_tokens.push(mtp_first.draft_tokens[0]);
        draft_raw_logits.push(mtp_first.draft_raw_logits[0].clone());

        for idx in 0..cont_len {
            if dflash_continuation_logits[idx].len() != vocab_size {
                return Err(CoreError::InvalidLayout(
                    "DFlash2 continuation logits vocab size mismatch against MTP prefix",
                ));
            }
            draft_tokens.push(dflash_continuation_tokens[idx]);
            draft_raw_logits.push(dflash_continuation_logits[idx].clone());
        }

        let has_exact_conditional_q = if cont_len == 0 {
            true
        } else {
            dflash_has_exact_conditional_q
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

    /// Enforces deterministic greedy lock whenever exact normalized conditional `q_i` is absent.
    pub fn validate_verification_mode(&self, sampling: &SamplingParams) -> CoreResult<()> {
        let is_deterministic = sampling.temperature == 0.0 || sampling.top_k == Some(1);
        if !self.has_exact_conditional_q && !is_deterministic {
            return Err(CoreError::Config(
                "Fused MTP+DFlash2 proposal without exact conditional q_i requires deterministic greedy verification (temperature == 0)",
            ));
        }
        Ok(())
    }

    /// Zero-relaxation greedy verification against target logits for slots `0..=M`.
    /// Every emitted token is strictly identical to `argmax` of the target model (`K = 0` baseline).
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
pub struct MtpProposal {
    pub draft_tokens: Vec<TokenId>,
    pub draft_raw_logits: Vec<Vec<f32>>,
    /// True per-slot conditional proposal distribution `q_i` (`D07A`).
    /// For deterministic argmax selection of token `c`, this is the exact point mass `delta_c`.
    pub draft_conditional_probs: Vec<Vec<f64>>,
    pub used_hidden_tap_conditioning: bool,
}

impl MtpProposal {
    /// Constructs the exact deterministic point-mass distribution `delta_c` (`q[c] = 1.0`).
    pub fn point_mass_distribution(vocab_size: usize, token: TokenId) -> CoreResult<Vec<f64>> {
        let idx = token.0 as usize;
        if vocab_size == 0 || idx >= vocab_size {
            return Err(CoreError::InvalidLayout(
                "point_mass_distribution token out of vocabulary bounds",
            ));
        }
        let mut q = vec![0.0_f64; vocab_size];
        q[idx] = 1.0;
        Ok(q)
    }
}

/// Auxiliary multi-step MTP projection bank (`step_heads[s]: [hidden_dim, vocab_size]`) predicting
/// future offsets `+1..=+K` directly from the target model's tapped final hidden state!
#[derive(Clone, Debug)]
pub struct MtpAuxiliaryHeadBank {
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub step_proj_weights: Vec<Vec<f32>>,
}

impl MtpAuxiliaryHeadBank {
    pub fn propose_from_hidden_tap(
        &self,
        frontier_hidden: &[f32],
        draft_k: usize,
        backend: &dyn ComputeBackend,
    ) -> CoreResult<MtpProposal> {
        if frontier_hidden.len() != self.hidden_dim {
            return Err(CoreError::InvalidLayout(
                "MtpAuxiliaryHeadBank frontier_hidden dimension mismatch",
            ));
        }
        let steps = draft_k.min(self.step_proj_weights.len());
        let mut draft_tokens = Vec::with_capacity(steps);
        let mut draft_raw_logits = Vec::with_capacity(steps);
        let mut draft_conditional_probs = Vec::with_capacity(steps);
        let mut ctx = ExecutionContext::eager();

        for w in self.step_proj_weights.iter().take(steps) {
            if w.len() != self.hidden_dim.saturating_mul(self.vocab_size) {
                return Err(CoreError::InvalidLayout(
                    "MTP head projection weight mismatch",
                ));
            }
            let logits = backend.matmul_f32(
                frontier_hidden,
                w,
                1,
                self.hidden_dim,
                self.vocab_size,
                &mut ctx,
            )?;
            let mut best_id = 0_usize;
            let mut best_v = f32::NEG_INFINITY;
            for (idx, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_id = idx;
                }
            }
            let tok = TokenId(best_id as u32);
            let q_point = MtpProposal::point_mass_distribution(logits.len(), tok)?;
            draft_tokens.push(tok);
            draft_raw_logits.push(logits);
            draft_conditional_probs.push(q_point);
        }
        Ok(MtpProposal {
            draft_tokens,
            draft_raw_logits,
            draft_conditional_probs,
            used_hidden_tap_conditioning: true,
        })
    }

    /// Proposes the single Layer-39 MTP first-token prediction from a tapped target hidden state.
    pub fn propose_first_token_from_layer_tap(
        &self,
        tap_layer_index: usize,
        frontier_hidden: &[f32],
        backend: &dyn ComputeBackend,
    ) -> CoreResult<MtpFirstTokenPrediction> {
        if self.step_proj_weights.is_empty() {
            return Err(CoreError::InvalidLayout(
                "MtpAuxiliaryHeadBank requires at least one projection head for first-token prediction",
            ));
        }
        let mut proposal = self.propose_from_hidden_tap(frontier_hidden, 1, backend)?;
        let token = proposal.draft_tokens.pop().ok_or(CoreError::InvalidLayout(
            "MTP first-token proposal was empty",
        ))?;
        let raw_logits = proposal
            .draft_raw_logits
            .pop()
            .ok_or(CoreError::InvalidLayout(
                "MTP first-token logits were empty",
            ))?;
        Ok(MtpFirstTokenPrediction {
            tap_layer_index,
            token,
            raw_logits,
            has_exact_conditional_q: true,
        })
    }
}

/// Proposes `draft_k` speculative tokens sequentially on a disposable scratch copy of `base_state`
/// starting from `frontier_token` (never mutating `base_state`!).
pub fn propose_mtp_chain(
    draft_model: &HybridSecurityModel,
    frontier_token: TokenId,
    base_state: &MaterializedModelState,
    draft_k: usize,
    backend: &dyn ComputeBackend,
) -> CoreResult<MtpProposal> {
    let mut draft_tokens = Vec::with_capacity(draft_k);
    let mut draft_raw_logits = Vec::with_capacity(draft_k);
    let mut draft_conditional_probs = Vec::with_capacity(draft_k);
    let mut scratch_state = base_state.clone();
    let mut cur_tok = frontier_token;
    let mut ctx = ExecutionContext::eager();

    for _ in 0..draft_k {
        let staged = draft_model.forward_causal_staged(
            &[cur_tok],
            &scratch_state,
            None,
            backend,
            &mut ctx,
        )?;
        scratch_state = staged.commit_at_slot(
            &scratch_state,
            0,
            draft_model.config.num_kv_heads,
            draft_model.config.head_dim,
        )?;
        let mut best_id = 0_usize;
        let mut best_v = f32::NEG_INFINITY;
        for (idx, &v) in staged.lm_logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_id = idx;
            }
        }
        let next_tok = TokenId(best_id as u32);
        let q_point = MtpProposal::point_mass_distribution(staged.lm_logits.len(), next_tok)?;
        draft_tokens.push(next_tok);
        draft_raw_logits.push(staged.lm_logits);
        draft_conditional_probs.push(q_point);
        cur_tok = next_tok;
    }

    Ok(MtpProposal {
        draft_tokens,
        draft_raw_logits,
        draft_conditional_probs,
        used_hidden_tap_conditioning: false,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_backend_device::{BackendKind, DeviceDescriptor};
    use tensvode_core_dtype::DType;
    use tensvode_core_types::{ByteSize, DeviceId};

    struct MiniBackend(DeviceDescriptor);
    impl ComputeBackend for MiniBackend {
        fn descriptor(&self) -> &DeviceDescriptor {
            &self.0
        }
        fn supports_op(&self, _: tensvode_backend_core::LogicalOpKind, _: DType, _: bool) -> bool {
            true
        }
        fn matmul_f32(
            &self,
            a: &[f32],
            b: &[f32],
            m: usize,
            k: usize,
            n: usize,
            _: &mut ExecutionContext<'_>,
        ) -> CoreResult<Vec<f32>> {
            let mut out = vec![0.0; m * n];
            for r in 0..m {
                for c in 0..n {
                    for p in 0..k {
                        out[r * n + c] += a[r * k + p] * b[p * n + c];
                    }
                }
            }
            Ok(out)
        }
        fn rmsnorm_f32(
            &self,
            x: &[f32],
            _: &[f32],
            _: f32,
            _: usize,
            _: &mut ExecutionContext<'_>,
        ) -> CoreResult<Vec<f32>> {
            Ok(x.to_vec())
        }
    }

    #[test]
    fn mtp_auxiliary_head_bank_proposes_multi_step_tokens_from_hidden_tap() {
        let b = MiniBackend(DeviceDescriptor {
            id: DeviceId(0),
            generation: 1,
            kind: BackendKind::Cpu,
            name: "mini".to_string(),
            arch_tag: "scalar".to_string(),
            unified_memory: true,
            total_memory: ByteSize(1024),
            warp_or_simd_width: 1,
            supported_dtypes: vec![DType::FP32],
        });
        let bank = MtpAuxiliaryHeadBank {
            hidden_dim: 2,
            vocab_size: 3,
            step_proj_weights: vec![
                vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0], // favors token 1
                vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0], // favors token 2
            ],
        };
        let prop = bank.propose_from_hidden_tap(&[1.0, 1.0], 2, &b).unwrap();
        assert!(prop.used_hidden_tap_conditioning);
        assert_eq!(prop.draft_tokens, vec![TokenId(1), TokenId(2)]);
    }

    #[test]
    fn fused_mtp_dflash_proposal_locks_stochastic_mode_and_verifies_exact_greedy() {
        let b = MiniBackend(DeviceDescriptor {
            id: DeviceId(0),
            generation: 1,
            kind: BackendKind::Cpu,
            name: "mini".to_string(),
            arch_tag: "scalar".to_string(),
            unified_memory: true,
            total_memory: ByteSize(1024),
            warp_or_simd_width: 1,
            supported_dtypes: vec![DType::FP32],
        });
        let bank = MtpAuxiliaryHeadBank {
            hidden_dim: 2,
            vocab_size: 4,
            step_proj_weights: vec![vec![0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0]],
        };
        let first = bank
            .propose_first_token_from_layer_tap(DEFAULT_MTP_TAP_LAYER_INDEX, &[1.0, 1.0], &b)
            .unwrap();
        assert_eq!(first.tap_layer_index, DEFAULT_MTP_TAP_LAYER_INDEX);
        assert_eq!(first.token, TokenId(1));
        assert!(first.has_exact_conditional_q);

        let q0 = MtpProposal::point_mass_distribution(first.raw_logits.len(), first.token).unwrap();
        let mtp_prop = MtpProposal {
            draft_tokens: vec![first.token],
            draft_raw_logits: vec![first.raw_logits],
            draft_conditional_probs: vec![q0],
            used_hidden_tap_conditioning: true,
        };
        let dflash_tokens = vec![TokenId(2), TokenId(3), TokenId(0)];
        let dflash_logits = vec![
            vec![0.1, 0.2, 3.0, 0.4],
            vec![0.1, 0.2, 0.3, 4.0],
            vec![5.0, 0.2, 0.3, 0.4],
        ];
        let fused = FusedMtpDFlashProposal::fuse(
            &mtp_prop,
            &dflash_tokens,
            &dflash_logits,
            false,
            4,
            DEFAULT_MTP_TAP_LAYER_INDEX,
        )
        .unwrap();
        assert_eq!(fused.len(), 4);
        assert_eq!(fused.mtp_prefix_len, 1);
        assert_eq!(fused.dflash_continuation_len, 3);
        assert!(!fused.has_exact_conditional_q);

        // Stochastic verification must be rejected when exact conditional q_i is absent.
        let stochastic = SamplingParams {
            temperature: 0.7,
            ..SamplingParams::default()
        };
        assert!(fused.validate_verification_mode(&stochastic).is_err());

        // Deterministic greedy verification succeeds.
        let greedy = SamplingParams::default();
        fused.validate_verification_mode(&greedy).unwrap();

        // Target agrees on slots 0 and 1, disagrees on slot 2 (prefers token 0 instead of 3).
        let target_logits = vec![
            vec![0.0, 5.0, 0.0, 0.0], // argmax = 1 (matches MTP slot 0)
            vec![0.0, 0.0, 5.0, 0.0], // argmax = 2 (matches DFlash2 slot 1)
            vec![5.0, 0.0, 0.0, 0.0], // argmax = 0 (rejects DFlash2 slot 2 = 3)
            vec![0.0, 0.0, 0.0, 5.0], // unused after mismatch
            vec![0.0, 1.0, 0.0, 0.0], // bonus unused after mismatch
        ];
        let outcome = fused.verify_greedy_exact(&target_logits).unwrap();
        assert_eq!(outcome.accepted_count, 2);
        assert_eq!(outcome.final_token, TokenId(0));
        assert_eq!(
            outcome.emitted_tokens,
            vec![TokenId(1), TokenId(2), TokenId(0)]
        );
    }
}

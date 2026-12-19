//! `tensvode-decode-speculative` — Adaptive draft-length (`K`) speculative coordinator with
//! automatic `K = 0` fallback on missing `HiddenTap` or low acceptance, plus purpose-separated
//! rollbackable RNG cursors `(request_id, commit_version, slot_idx, rng_purpose)`.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::RequestId;
use tensvode_decode_core::SamplingParams;
use tensvode_decode_dflash::{
    DEFAULT_MTP_TAP_LAYER_INDEX, DFlashProposal, ExactGreedyVerifyOutcome, FusedMtpDFlashProposal,
};
use tensvode_decode_mtp::MtpProposal;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpeculativeMode {
    Disabled,
    Mtp,
    DFlash,
    HybridMtpDFlash,
}

/// Purpose-separated RNG stream domain preventing draft rolls from perturbing target verification draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SpeculativeRngPurpose {
    DraftProposal = 1,
    TargetAcceptCoin = 2,
    ResidualOrBonusSample = 3,
}

/// Deterministic, rollback-safe stateless counter-based RNG cursor bound to `(request_id, commit_version, slot_idx, purpose)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PurposeSeparatedRngCursor {
    pub base_seed: u64,
    pub request_id: RequestId,
    pub commit_version: u64,
}

impl PurposeSeparatedRngCursor {
    #[must_use]
    pub const fn new(base_seed: u64, request_id: RequestId, commit_version: u64) -> Self {
        Self {
            base_seed,
            request_id,
            commit_version,
        }
    }

    /// Advances monotonically ONLY when `decode-commit` atomically accepts a round; rejected draft tails
    /// leave future committed versions deterministic and free of draft-length side effects!
    #[must_use]
    pub const fn advance_committed_version(self) -> Self {
        Self {
            commit_version: self.commit_version.saturating_add(1),
            ..self
        }
    }

    /// Draws an independent uniform `f64 in [0.0, 1.0)` via SplitMix64 mixing of `(base_seed, request_id, commit_version, slot_idx, purpose)`.
    #[must_use]
    pub fn draw_unit_f64(&self, slot_idx: u32, purpose: SpeculativeRngPurpose) -> f64 {
        let mut z = self
            .base_seed
            .wrapping_add(self.request_id.0.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .wrapping_add(self.commit_version.wrapping_mul(0xbf58_476d_1ce4_e5b9))
            .wrapping_add(u64::from(slot_idx).wrapping_mul(0x94d0_49bb_1331_11eb))
            .wrapping_add(u64::from(purpose as u8).wrapping_mul(0xd6e8_feb8_6659_fd93));
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }
}

#[derive(Clone, Debug)]
pub struct AdaptiveSpeculativeController {
    pub mode: SpeculativeMode,
    pub max_draft_k: usize,
    current_k: usize,
    ema_accept_rate: f64,
    hidden_tap_available: bool,
}

impl AdaptiveSpeculativeController {
    #[must_use]
    pub fn new(mode: SpeculativeMode, initial_k: usize, max_draft_k: usize) -> Self {
        let capped = initial_k.min(max_draft_k);
        Self {
            mode,
            max_draft_k,
            current_k: if mode == SpeculativeMode::Disabled {
                0
            } else {
                capped
            },
            ema_accept_rate: 0.75,
            hidden_tap_available: true,
        }
    }

    /// Notifies the controller whether the target model's `HiddenTapBuffer` probe is active for this step;
    /// if missing on a `HiddenTap`-dependent mode (`Mtp` / `DFlash`), automatically falls back to `K = 0`.
    pub fn set_hidden_tap_available(&mut self, available: bool) {
        self.hidden_tap_available = available;
    }

    #[must_use]
    pub const fn recommended_k(&self) -> usize {
        if matches!(self.mode, SpeculativeMode::Disabled) || !self.hidden_tap_available {
            0
        } else {
            self.current_k
        }
    }

    #[must_use]
    pub const fn ema_acceptance_rate(&self) -> f64 {
        self.ema_accept_rate
    }

    pub fn observe_round(&mut self, proposed_k: usize, accepted_a: usize) {
        if proposed_k == 0 || matches!(self.mode, SpeculativeMode::Disabled) {
            return;
        }
        let rate = (accepted_a as f64) / (proposed_k as f64);
        self.ema_accept_rate = 0.8 * self.ema_accept_rate + 0.2 * rate;
        if self.ema_accept_rate > 0.80 && self.current_k < self.max_draft_k {
            self.current_k += 1;
        } else if self.ema_accept_rate < 0.20 {
            // Very low acceptance rate: cut draft overhead down to K = 0 autoregressive path!
            self.current_k = 0;
        } else if self.ema_accept_rate < 0.35 && self.current_k > 1 {
            self.current_k -= 1;
        } else if self.ema_accept_rate >= 0.40 && self.current_k == 0 && self.max_draft_k > 0 {
            self.current_k = 1;
        }
    }
}

/// Adaptive per-token speculative verify width controller (`M = 2..=8` by default).
///
/// Tracks an exponential moving average (EMA) of per-round acceptance rate and adapts the next
/// verify width `M`:
/// - widens `M` smoothly up to `max_width` under high acceptance (e.g. code or structured reasoning),
/// - shrinks `M` down to `min_width` under moderate acceptance (e.g. high-entropy prose),
/// - falls back to `K = 0` when EMA acceptance drops below `disable_threshold` or when `HiddenTap`
///   is unavailable,
/// - strictly caps the returned width to `remaining_budget`.
#[derive(Clone, Debug)]
pub struct AdaptiveVerifyWidthController {
    pub min_width: usize,
    pub max_width: usize,
    pub disable_threshold: f64,
    pub alpha: f64,
    widen_threshold: f64,
    shrink_threshold: f64,
    current_width: usize,
    ema_acceptance: f64,
    disabled: bool,
}

impl Default for AdaptiveVerifyWidthController {
    fn default() -> Self {
        Self::new(2, 8, 0.20, 0.25)
    }
}

impl AdaptiveVerifyWidthController {
    #[must_use]
    pub fn new(min_width: usize, max_width: usize, disable_threshold: f64, alpha: f64) -> Self {
        let clamped_max = max_width.max(min_width);
        let clamped_disable = if disable_threshold.is_finite() {
            disable_threshold.clamp(0.0, 1.0)
        } else {
            0.20
        };
        let clamped_alpha = if alpha.is_finite() {
            alpha.clamp(0.01, 1.0)
        } else {
            0.25
        };
        let shrink_threshold = 0.50_f64.max(clamped_disable + 0.05).min(0.95);
        let widen_threshold = 0.75_f64.max(shrink_threshold + 0.05).min(0.99);
        let initial_ema = 0.5 * (shrink_threshold + widen_threshold);

        Self {
            min_width,
            max_width: clamped_max,
            disable_threshold: clamped_disable,
            alpha: clamped_alpha,
            widen_threshold,
            shrink_threshold,
            current_width: min_width,
            ema_acceptance: initial_ema,
            disabled: clamped_max == 0,
        }
    }

    /// Updates EMA acceptance rate from a completed speculative verification round and adapts
    /// the next verify width `M` across `min_width..=max_width` (or `0` on collapse).
    pub fn observe_round(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let clamped_accepted = accepted.min(drafted);
        let round_rate = (clamped_accepted as f64) / (drafted as f64);
        self.ema_acceptance = (1.0 - self.alpha) * self.ema_acceptance + self.alpha * round_rate;

        if self.ema_acceptance < self.disable_threshold {
            self.disabled = true;
            self.current_width = 0;
        } else if self.ema_acceptance >= self.widen_threshold {
            self.disabled = false;
            if self.current_width < self.min_width {
                self.current_width = self.min_width;
            } else if self.current_width < self.max_width {
                self.current_width += 1;
            }
        } else if self.ema_acceptance < self.shrink_threshold {
            self.disabled = false;
            if self.current_width > self.min_width {
                self.current_width -= 1;
            } else {
                self.current_width = self.min_width;
            }
        } else if self.disabled {
            self.disabled = false;
            self.current_width = self.min_width;
        }
    }

    /// Returns the recommended verify width `M` for the next decode step, enforcing:
    /// - `0` whenever `HiddenTap` is unavailable (`!has_hidden_tap`),
    /// - `0` whenever acceptance has collapsed below `disable_threshold`,
    /// - exact cap at `remaining_budget`.
    #[must_use]
    pub const fn recommended_width(&self, has_hidden_tap: bool, remaining_budget: usize) -> usize {
        if !has_hidden_tap || self.disabled || self.current_width == 0 || remaining_budget == 0 {
            0
        } else if self.current_width < remaining_budget {
            self.current_width
        } else {
            remaining_budget
        }
    }

    #[must_use]
    pub const fn ema_acceptance_rate(&self) -> f64 {
        self.ema_acceptance
    }

    #[must_use]
    pub const fn current_width(&self) -> usize {
        self.current_width
    }

    #[must_use]
    pub const fn is_disabled(&self) -> bool {
        self.disabled
    }
}

/// Hybrid Layer-39 MTP + DFlash2 zero-relaxation speculative drafter coordinator.
///
/// Combines `AdaptiveVerifyWidthController` (`M = 2..=8` with automatic `K = 0` fallback) with
/// `FusedMtpDFlashProposal` construction and exact zero-relaxation verification.
#[derive(Clone, Debug)]
pub struct HybridMtpDFlashCoordinator {
    pub width_controller: AdaptiveVerifyWidthController,
    pub mtp_tap_layer: usize,
}

impl Default for HybridMtpDFlashCoordinator {
    fn default() -> Self {
        Self::new(AdaptiveVerifyWidthController::default())
    }
}

impl HybridMtpDFlashCoordinator {
    #[must_use]
    pub const fn new(width_controller: AdaptiveVerifyWidthController) -> Self {
        Self {
            width_controller,
            mtp_tap_layer: DEFAULT_MTP_TAP_LAYER_INDEX,
        }
    }

    #[must_use]
    pub const fn with_tap_layer(mut self, mtp_tap_layer: usize) -> Self {
        self.mtp_tap_layer = mtp_tap_layer;
        self
    }

    #[must_use]
    pub const fn planned_verify_width(
        &self,
        has_hidden_tap: bool,
        remaining_budget: usize,
    ) -> usize {
        self.width_controller
            .recommended_width(has_hidden_tap, remaining_budget)
    }

    /// Builds a fused Layer-39 MTP + DFlash2 proposal bounded by the controller's recommended width
    /// `M` and validates strict deterministic greedy verification compatibility.
    pub fn build_fused_proposal(
        &self,
        mtp_proposal: &MtpProposal,
        dflash_continuation: &DFlashProposal,
        has_hidden_tap: bool,
        remaining_budget: usize,
        sampling: &SamplingParams,
    ) -> CoreResult<FusedMtpDFlashProposal> {
        let target_m = self.planned_verify_width(has_hidden_tap, remaining_budget);
        if target_m == 0 {
            return Ok(FusedMtpDFlashProposal {
                mtp_tap_layer: self.mtp_tap_layer,
                draft_tokens: Vec::new(),
                draft_raw_logits: Vec::new(),
                mtp_prefix_len: 0,
                dflash_continuation_len: 0,
                has_exact_conditional_q: true,
            });
        }
        if mtp_proposal.draft_tokens.is_empty()
            || mtp_proposal.draft_tokens.len() != mtp_proposal.draft_raw_logits.len()
        {
            return Err(CoreError::InvalidLayout(
                "HybridMtpDFlashCoordinator requires a non-empty aligned MTP first-token proposal",
            ));
        }

        let fused = FusedMtpDFlashProposal::from_mtp_and_dflash(
            mtp_proposal.draft_tokens[0],
            mtp_proposal.draft_raw_logits[0].clone(),
            dflash_continuation,
            target_m,
            self.mtp_tap_layer,
        )?;
        fused.validate_verification_mode(sampling)?;
        Ok(fused)
    }

    /// Executes zero-relaxation greedy verification against target logits and feeds `(drafted, accepted)`
    /// back into `AdaptiveVerifyWidthController`.
    pub fn verify_and_observe_greedy(
        &mut self,
        proposal: &FusedMtpDFlashProposal,
        target_logits_per_slot: &[Vec<f32>],
        sampling: &SamplingParams,
    ) -> CoreResult<ExactGreedyVerifyOutcome> {
        proposal.validate_verification_mode(sampling)?;
        let outcome = proposal.verify_greedy_exact(target_logits_per_slot)?;
        self.width_controller
            .observe_round(proposal.len(), outcome.accepted_count);
        Ok(outcome)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_types::TokenId;

    #[test]
    fn switches_to_k0_on_missing_tap_or_severe_rejections_and_isolates_rng_purposes() {
        let mut ctrl = AdaptiveSpeculativeController::new(SpeculativeMode::Mtp, 3, 4);
        assert_eq!(ctrl.recommended_k(), 3);
        ctrl.set_hidden_tap_available(false);
        assert_eq!(ctrl.recommended_k(), 0);
        ctrl.set_hidden_tap_available(true);

        for _ in 0..10 {
            ctrl.observe_round(3, 0);
        }
        assert_eq!(ctrl.recommended_k(), 0);

        let cur = PurposeSeparatedRngCursor::new(42, RequestId(7), 1);
        let u_draft = cur.draw_unit_f64(0, SpeculativeRngPurpose::DraftProposal);
        let u_coin = cur.draw_unit_f64(0, SpeculativeRngPurpose::TargetAcceptCoin);
        let u_res = cur.draw_unit_f64(0, SpeculativeRngPurpose::ResidualOrBonusSample);
        assert!((0.0..1.0).contains(&u_draft));
        assert_ne!(u_draft, u_coin);
        assert_ne!(u_coin, u_res);
    }

    #[test]
    fn adaptive_verify_width_scales_2_to_8_shrinks_on_prose_and_falls_back_to_zero() {
        let mut ctrl = AdaptiveVerifyWidthController::default();
        assert_eq!(ctrl.min_width, 2);
        assert_eq!(ctrl.max_width, 8);
        assert_eq!(ctrl.recommended_width(true, 64), 2);
        assert_eq!(ctrl.recommended_width(false, 64), 0);
        assert_eq!(ctrl.recommended_width(true, 1), 1);
        assert_eq!(ctrl.recommended_width(true, 0), 0);

        // Regime 1: High acceptance (code / structured thinking) -> smoothly scales from M = 2 to M = 8.
        let mut observed_widths = vec![ctrl.recommended_width(true, 64)];
        for _ in 0..12 {
            let w = ctrl.recommended_width(true, 64);
            ctrl.observe_round(w, w);
            observed_widths.push(ctrl.recommended_width(true, 64));
        }
        assert_eq!(*observed_widths.last().unwrap(), 8);
        // Verify monotonic widening with step <= 1 (smooth scaling across 2..=8).
        for pair in observed_widths.windows(2) {
            assert!(pair[1] >= pair[0]);
            assert!(pair[1] - pair[0] <= 1);
        }
        // Budget cap still enforced at M = 8.
        assert_eq!(ctrl.recommended_width(true, 5), 5);
        assert_eq!(ctrl.recommended_width(false, 64), 0);

        // Regime 2: Moderate acceptance (prose entropy ~0.35) -> smoothly shrinks back to M = 2 (not 0).
        for _ in 0..20 {
            let w = ctrl.recommended_width(true, 64);
            let accepted = ((w as f64) * 0.35).round() as usize;
            ctrl.observe_round(w, accepted);
        }
        assert_eq!(ctrl.recommended_width(true, 64), 2);
        assert!(!ctrl.is_disabled());

        // Regime 3: Acceptance collapse -> falls back to K = 0.
        for _ in 0..10 {
            let w = ctrl.recommended_width(true, 64);
            ctrl.observe_round(w.max(2), 0);
        }
        assert!(ctrl.is_disabled());
        assert_eq!(ctrl.recommended_width(true, 64), 0);
    }

    #[test]
    fn hybrid_mtp_dflash_coordinator_matches_k0_greedy_baseline_across_multi_step_decode() {
        let vocab = 10_usize;
        let total_tokens = 48_usize;

        // Deterministic target model logits: unique argmax at every position.
        let target_logits_at = |pos: usize| -> Vec<f32> {
            let mut logits = vec![-2.0_f32; vocab];
            let winner = (pos * 7 + 3) % vocab;
            logits[winner] = 5.0;
            logits
        };

        let k0_baseline: Vec<TokenId> = (0..total_tokens)
            .map(|pos| {
                let logits = target_logits_at(pos);
                let mut best_id = 0_usize;
                let mut best_v = f32::NEG_INFINITY;
                for (i, &v) in logits.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_id = i;
                    }
                }
                TokenId(best_id as u32)
            })
            .collect();

        let mut coord = HybridMtpDFlashCoordinator::default();
        let greedy = SamplingParams::default();
        let stochastic = SamplingParams {
            temperature: 0.8,
            ..SamplingParams::default()
        };

        let mut emitted = Vec::with_capacity(total_tokens);
        let mut pos = 0_usize;
        let mut peak_width = 0_usize;

        while emitted.len() < total_tokens {
            let remaining = total_tokens - emitted.len();
            // Simulate missing HiddenTap on one step to confirm K = 0 fallback still emits exact target token.
            let has_hidden_tap = pos != 19;
            let planned_m = coord.planned_verify_width(has_hidden_tap, remaining);
            peak_width = peak_width.max(planned_m);

            // First half: high acceptance (code/thinking regime); second half: partial mismatches (prose regime).
            let high_accept_regime = pos < 24;
            let mtp_tok = if high_accept_regime || (pos % 3) != 0 {
                k0_baseline[pos]
            } else {
                TokenId((k0_baseline[pos].0 + 1) % (vocab as u32))
            };
            let mut mtp_logits = vec![0.0_f32; vocab];
            mtp_logits[mtp_tok.0 as usize] = 3.0;
            let mtp_prop = MtpProposal {
                draft_tokens: vec![mtp_tok],
                draft_raw_logits: vec![mtp_logits],
                draft_conditional_probs: vec![
                    MtpProposal::point_mass_distribution(vocab, mtp_tok).unwrap(),
                ],
                used_hidden_tap_conditioning: has_hidden_tap,
            };

            let cont_len = planned_m.saturating_sub(1);
            let mut dflash_tokens = Vec::with_capacity(cont_len);
            let mut dflash_logits = Vec::with_capacity(cont_len);
            for offset in 1..=cont_len {
                let idx = pos + offset;
                let tok = if high_accept_regime || offset == 1 {
                    k0_baseline[idx]
                } else {
                    TokenId((k0_baseline[idx].0 + 2) % (vocab as u32))
                };
                let mut l = vec![0.0_f32; vocab];
                l[tok.0 as usize] = 2.5;
                dflash_tokens.push(tok);
                dflash_logits.push(l);
            }
            let dflash_prop = DFlashProposal {
                draft_tokens: dflash_tokens,
                draft_raw_logits: dflash_logits,
                has_exact_conditional_q: cont_len == 0,
            };

            // Verify stochastic mode is rejected whenever DFlash2 continuation lacks exact q_i.
            if planned_m >= 2 {
                assert!(
                    coord
                        .build_fused_proposal(
                            &mtp_prop,
                            &dflash_prop,
                            has_hidden_tap,
                            remaining,
                            &stochastic,
                        )
                        .is_err()
                );
            }

            let fused = coord
                .build_fused_proposal(&mtp_prop, &dflash_prop, has_hidden_tap, remaining, &greedy)
                .unwrap();
            assert_eq!(fused.len(), planned_m);

            let target_window: Vec<Vec<f32>> = (0..=fused.len())
                .map(|s| target_logits_at(pos + s))
                .collect();
            let outcome = coord
                .verify_and_observe_greedy(&fused, &target_window, &greedy)
                .unwrap();

            for tok in outcome.emitted_tokens {
                if emitted.len() < total_tokens {
                    emitted.push(tok);
                    pos += 1;
                }
            }
        }

        assert!(
            peak_width >= 4,
            "expected controller to widen under high acceptance"
        );
        assert_eq!(emitted, k0_baseline);
    }
}

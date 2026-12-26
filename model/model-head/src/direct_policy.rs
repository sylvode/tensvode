//! Direct policy heads (`D06`, `§3.2–§3.3`, `§6.1–§6.2`, `A-N1-03`, `A-N2-02`, `A-N2-03`):
//! - [`JointChoiceHeadC1`] (`C1` default bias-free `[k_max, hidden_dim]` joint position readout)
//! - [`SpanPooledSemanticHeadC0`] & [`VersionedActionEmbeddingCache`] (`C0` span-pooled scorer)
//! - [`SingleTokenChoiceBaseline`] (`B` single-token vocabulary classification baseline)
//! - [`JevAgentReferenceImporter`] (`C2` isolated full-attention paper reference importer)

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ir::{
    ActionCandidateV1, ActionDecisionStatus, ActionScoreRowV1, HeadBundle, HeadTensorEntry,
    MAX_ACTION_CANDIDATES_WIRE, TV_NATIVE_DIRECT_HEAD_SCHEMA_V1, is_valid_lower_sha256,
    is_valid_wire_id_token,
};

/// Default numerical tie tolerance for top `rank_score` comparison (`A-N1-03`, `A-N2-02`).
pub const DEFAULT_CHOICE_TIE_EPS: f64 = 1e-12;

/// Single-pass evaluation result shared across `C1`, `C0`, and single-token baseline `B`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DirectChoiceEvaluation {
    pub status: ActionDecisionStatus,
    pub reason: String,
    pub selected_id: Option<String>,
    /// Strictly aligned in request candidate order (`scores[i].action_id == candidates[i].action_id`).
    pub scores: Vec<ActionScoreRowV1>,
    /// Stable descending ranking by `rank_score`, tie-broken deterministically by `action_id`.
    pub ranked_ids: Vec<String>,
    /// Raw unmasked logits prior to `-inf` illegal-slot masking.
    pub raw_unmasked_logits: Vec<f32>,
    pub legal_count: usize,
}

/// Pure analytical backward output for [`JointChoiceHeadC1::loss_and_grads`].
#[derive(Clone, Debug, PartialEq)]
pub struct ChoiceHeadBackward {
    pub loss_numerator: f64,
    pub valid_count: usize,
    pub excluded_single_item: bool,
    pub abstention_supervised: bool,
    pub probs: Vec<f32>,
    /// Parameter gradient `[k_max, hidden_dim]` (zero on `>= K` and `!legal_mask[i]`).
    pub d_w_choice: Vec<f32>,
    /// Input adjoint wrt `h_choice` (`[hidden_dim]`).
    pub d_h_choice: Vec<f32>,
}

/// Diagnostic report measuring `C1` order stability across candidate permutations (`A-N2-02`).
#[derive(Clone, Debug, PartialEq)]
pub struct PermutationOrderStabilityReport {
    pub trial_count: usize,
    pub top1_agreement_count: usize,
    pub order_stability_rate: f64,
    pub mean_prob_l1_shift: f64,
}

fn validate_candidates_and_mask(
    candidates: &[ActionCandidateV1],
    legal_mask: &[bool],
    max_cap: usize,
) -> CoreResult<()> {
    let hard_cap = max_cap.min(MAX_ACTION_CANDIDATES_WIRE);
    if candidates.len() != legal_mask.len() {
        return Err(CoreError::InvalidLayout(
            "candidates length does not match legal_mask length",
        ));
    }
    if candidates.len() > hard_cap {
        return Err(CoreError::InvalidLayout(
            "candidate count exceeds head capacity (silent truncation forbidden)",
        ));
    }
    let mut seen = BTreeSet::new();
    for c in candidates {
        if !is_valid_wire_id_token(&c.action_id) {
            return Err(CoreError::Config("invalid candidate action_id wire token"));
        }
        if !seen.insert(c.action_id.as_str()) {
            return Err(CoreError::InvalidLayout("duplicate candidate action_id"));
        }
    }
    Ok(())
}

fn finalize_masked_choice_scores(
    candidates: &[ActionCandidateV1],
    raw_logits: &[f64],
    legal_mask: &[bool],
    tie_eps: f64,
) -> CoreResult<DirectChoiceEvaluation> {
    let k = candidates.len();
    if k == 0 {
        return Ok(DirectChoiceEvaluation {
            status: ActionDecisionStatus::NeedsCandidates,
            reason: "empty_candidates".to_string(),
            selected_id: None,
            scores: Vec::new(),
            ranked_ids: Vec::new(),
            raw_unmasked_logits: Vec::new(),
            legal_count: 0,
        });
    }
    if raw_logits.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NumericalFault("non-finite raw choice logit"));
    }
    let raw_f32: Vec<f32> = raw_logits.iter().map(|&v| v as f32).collect();
    let legal_count = legal_mask.iter().filter(|&&ok| ok).count();

    if legal_count == 0 {
        let rows: Vec<ActionScoreRowV1> = candidates
            .iter()
            .zip(raw_logits.iter())
            .map(|(c, &s)| ActionScoreRowV1 {
                action_id: c.action_id.clone(),
                rank_score: s,
                choice_prob: None,
            })
            .collect();
        let mut ranked: Vec<(f64, String)> = rows
            .iter()
            .map(|r| (r.rank_score, r.action_id.clone()))
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        return Ok(DirectChoiceEvaluation {
            status: ActionDecisionStatus::Abstain,
            reason: "all_candidates_masked".to_string(),
            selected_id: None,
            scores: rows,
            ranked_ids: ranked.into_iter().map(|(_, id)| id).collect(),
            raw_unmasked_logits: raw_f32,
            legal_count: 0,
        });
    }

    // Mask illegal slots (`!legal_mask[i]`) to `-inf` BEFORE softmax (`§3.3`, `A-N2-02`).
    let mut max_legal = f64::NEG_INFINITY;
    let mut min_legal = f64::INFINITY;
    for (&s, &ok) in raw_logits.iter().zip(legal_mask.iter()) {
        if ok {
            max_legal = max_legal.max(s);
            min_legal = min_legal.min(s);
        }
    }
    let illegal_rank_floor = min_legal - 1.0e6;
    let mut exps = vec![0.0_f64; k];
    let mut sum_exp = 0.0_f64;
    for i in 0..k {
        if legal_mask[i] {
            let e = (raw_logits[i] - max_legal).exp();
            exps[i] = e;
            sum_exp += e;
        }
    }
    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return Err(CoreError::NumericalFault("degenerate softmax denominator"));
    }

    let mut scores = Vec::with_capacity(k);
    for i in 0..k {
        let rank_score = if legal_mask[i] {
            raw_logits[i]
        } else {
            illegal_rank_floor
        };
        let prob = if legal_mask[i] {
            exps[i] / sum_exp
        } else {
            0.0
        };
        scores.push(ActionScoreRowV1 {
            action_id: candidates[i].action_id.clone(),
            rank_score,
            choice_prob: Some(prob),
        });
    }

    let mut ranked_idx: Vec<usize> = (0..k).collect();
    ranked_idx.sort_by(|&a, &b| {
        scores[b]
            .rank_score
            .total_cmp(&scores[a].rank_score)
            .then_with(|| scores[a].action_id.cmp(&scores[b].action_id))
    });
    let ranked_ids: Vec<String> = ranked_idx
        .iter()
        .map(|&i| scores[i].action_id.clone())
        .collect();

    // Never treat a single candidate (or sole unmasked option) with p=1.0 as globally selected (`§3.3`, `A-N1-03`).
    if k == 1 || legal_count == 1 {
        return Ok(DirectChoiceEvaluation {
            status: ActionDecisionStatus::Abstain,
            reason: if k == 1 {
                "single_candidate_abstain".to_string()
            } else {
                "single_legal_candidate_abstain".to_string()
            },
            selected_id: None,
            scores,
            ranked_ids,
            raw_unmasked_logits: raw_f32,
            legal_count,
        });
    }

    let eps = tie_eps.max(0.0);
    let tie_count = (0..k)
        .filter(|&i| legal_mask[i] && (scores[i].rank_score - max_legal).abs() <= eps)
        .count();
    if tie_count != 1 {
        return Ok(DirectChoiceEvaluation {
            status: ActionDecisionStatus::Abstain,
            reason: "tied_top_rank_score".to_string(),
            selected_id: None,
            scores,
            ranked_ids,
            raw_unmasked_logits: raw_f32,
            legal_count,
        });
    }

    let best_id = scores[ranked_idx[0]].action_id.clone();
    Ok(DirectChoiceEvaluation {
        status: ActionDecisionStatus::Selected,
        reason: "ok".to_string(),
        selected_id: Some(best_id),
        scores,
        ranked_ids,
        raw_unmasked_logits: raw_f32,
        legal_count,
    })
}

/// Remaps acceptable label indices synchronously under a candidate permutation where
/// `old_to_new[old_idx] = new_idx` (`§6.1`, `C02`).
pub fn remap_acceptable_indices_under_permutation(
    acceptable_indices: &[usize],
    old_to_new: &[usize],
) -> CoreResult<Vec<usize>> {
    let k = old_to_new.len();
    let mut seen_dst = vec![false; k];
    for &dst in old_to_new {
        if dst >= k || seen_dst[dst] {
            return Err(CoreError::InvalidLayout(
                "old_to_new is not a valid bijection over 0..K",
            ));
        }
        seen_dst[dst] = true;
    }
    let mut out = Vec::with_capacity(acceptable_indices.len());
    for &idx in acceptable_indices {
        if idx >= k {
            return Err(CoreError::InvalidLayout(
                "acceptable index exceeds candidate count during permutation remap",
            ));
        }
        out.push(old_to_new[idx]);
    }
    Ok(out)
}

// ============================================================================
// 1. `C1` Joint Choice Head (`JointChoiceHeadC1`, Primary Default `§3.3`)
// ============================================================================

/// Bias-free `[k_max, hidden_dim]` joint choice readout (`s = W_choice h_choice`, `§3.3`).
#[derive(Clone, Debug, PartialEq)]
pub struct JointChoiceHeadC1 {
    pub k_max: usize,
    pub hidden_dim: usize,
    /// Row-major `[k_max, hidden_dim]` (`32 * 2304 = 73,728` FP32 parameters on Mini).
    pub w_choice: Vec<f32>,
}

impl JointChoiceHeadC1 {
    pub fn try_new_seeded(k_max: usize, hidden_dim: usize, seed: u64) -> CoreResult<Self> {
        if k_max == 0 || k_max > MAX_ACTION_CANDIDATES_WIRE || hidden_dim == 0 {
            return Err(CoreError::InvalidLayout(
                "JointChoiceHeadC1 requires k_max in 1..=255 and hidden_dim > 0",
            ));
        }
        let len = k_max
            .checked_mul(hidden_dim)
            .ok_or(CoreError::InvalidLayout(
                "JointChoiceHeadC1 weight size overflow",
            ))?;
        let scale = (1.0_f32 / (hidden_dim as f32).sqrt()) * 0.25;
        let mut rng = seed ^ 0x4331_4A4F_494E_5401;
        let w_choice = (0..len)
            .map(|_| {
                rng = rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (((rng >> 33) as f32 / (u32::MAX >> 1) as f32) - 1.0) * scale
            })
            .collect();
        Ok(Self {
            k_max,
            hidden_dim,
            w_choice,
        })
    }

    pub fn validate(&self) -> CoreResult<()> {
        if self.k_max == 0
            || self.k_max > MAX_ACTION_CANDIDATES_WIRE
            || self.hidden_dim == 0
            || self.k_max.checked_mul(self.hidden_dim) != Some(self.w_choice.len())
        {
            return Err(CoreError::InvalidLayout("JointChoiceHeadC1 shape mismatch"));
        }
        if self.w_choice.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "JointChoiceHeadC1 contains non-finite weights",
            ));
        }
        Ok(())
    }

    #[must_use]
    pub fn param_count(&self) -> usize {
        self.w_choice.len()
    }

    /// Evaluates `s = W_choice h_choice` once, masking illegal & padding slots (`>= K` or `!legal`)
    /// to `-inf` before softmax (`§3.3`, `A-N1-03`, `A-N2-02`).
    pub fn evaluate(
        &self,
        h_choice: &[f32],
        candidates: &[ActionCandidateV1],
        legal_mask: &[bool],
        tie_eps: f64,
    ) -> CoreResult<DirectChoiceEvaluation> {
        self.validate()?;
        if h_choice.len() != self.hidden_dim || h_choice.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::InvalidLayout(
                "JointChoiceHeadC1 h_choice dimension mismatch or non-finite value",
            ));
        }
        validate_candidates_and_mask(candidates, legal_mask, self.k_max)?;
        let k = candidates.len();
        let mut raw_logits = Vec::with_capacity(k);
        for slot in 0..k {
            let row = &self.w_choice[slot * self.hidden_dim..(slot + 1) * self.hidden_dim];
            let dot: f64 = row
                .iter()
                .zip(h_choice.iter())
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum();
            raw_logits.push(dot);
        }
        finalize_masked_choice_scores(candidates, &raw_logits, legal_mask, tie_eps)
    }

    /// Pure training backward supporting single-label CE, acceptable-set `-log sum_{i in A} p_i`,
    /// abstention entropy supervision when `acceptable_indices` is empty, and single-item exclusion
    /// from positive choice supervision (`§6.1`, `§6.2`). Zero in-place mutation!
    pub fn loss_and_grads(
        &self,
        h_choice: &[f32],
        legal_mask: &[bool],
        acceptable_indices: &[usize],
    ) -> CoreResult<ChoiceHeadBackward> {
        self.validate()?;
        if h_choice.len() != self.hidden_dim || h_choice.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::InvalidLayout(
                "JointChoiceHeadC1 backward h_choice mismatch or non-finite",
            ));
        }
        let k = legal_mask.len();
        if k > self.k_max {
            return Err(CoreError::InvalidLayout(
                "JointChoiceHeadC1 backward legal_mask exceeds k_max",
            ));
        }

        let mut unique_acc = BTreeSet::new();
        for &idx in acceptable_indices {
            if idx >= k {
                return Err(CoreError::InvalidLayout(
                    "acceptable_indices entry out of candidate bounds",
                ));
            }
            if !legal_mask[idx] {
                return Err(CoreError::InvalidLayout(
                    "acceptable_indices cannot reference an illegal masked candidate",
                ));
            }
            unique_acc.insert(idx);
        }

        let legal_count = legal_mask.iter().filter(|&&ok| ok).count();
        // Exclude K <= 1 or single-legal sets from positive choice supervision (`§6.1`).
        if k <= 1 || legal_count <= 1 {
            return Ok(ChoiceHeadBackward {
                loss_numerator: 0.0,
                valid_count: 0,
                excluded_single_item: true,
                abstention_supervised: false,
                probs: vec![0.0; k],
                d_w_choice: vec![0.0; self.w_choice.len()],
                d_h_choice: vec![0.0; self.hidden_dim],
            });
        }

        let mut logits = vec![f64::NEG_INFINITY; k];
        let mut max_legal = f64::NEG_INFINITY;
        for (slot, &ok) in legal_mask.iter().enumerate() {
            if ok {
                let row = &self.w_choice[slot * self.hidden_dim..(slot + 1) * self.hidden_dim];
                let dot: f64 = row
                    .iter()
                    .zip(h_choice.iter())
                    .map(|(&w, &x)| f64::from(w) * f64::from(x))
                    .sum();
                logits[slot] = dot;
                max_legal = max_legal.max(dot);
            }
        }
        let mut sum_exp = 0.0_f64;
        for slot in 0..k {
            if legal_mask[slot] {
                sum_exp += (logits[slot] - max_legal).exp();
            }
        }
        let lse_all = max_legal + sum_exp.ln();
        let mut probs_f64 = vec![0.0_f64; k];
        for slot in 0..k {
            if legal_mask[slot] {
                probs_f64[slot] = (logits[slot] - lse_all).exp();
            }
        }

        let mut d_logits = vec![0.0_f64; k];
        let (loss_numerator, abstention_supervised) = if unique_acc.is_empty() {
            // Abstention supervision (`§6.1`: "缺正确项单训弃权"): uniform cross-entropy over legal options
            let inv_l = 1.0_f64 / (legal_count as f64);
            let mut loss = 0.0_f64;
            for slot in 0..k {
                if legal_mask[slot] {
                    loss -= inv_l * (logits[slot] - lse_all);
                    d_logits[slot] = probs_f64[slot] - inv_l;
                }
            }
            (loss, true)
        } else {
            // Acceptable-set objective `-log sum_{i in A} p_i` (reduces to standard CE when |A| == 1)
            let max_acc = unique_acc
                .iter()
                .map(|&i| logits[i])
                .fold(f64::NEG_INFINITY, f64::max);
            let sum_acc: f64 = unique_acc
                .iter()
                .map(|&i| (logits[i] - max_acc).exp())
                .sum();
            let lse_acc = max_acc + sum_acc.ln();
            let loss = (lse_all - lse_acc).max(0.0);
            for slot in 0..k {
                if legal_mask[slot] {
                    let q_slot = if unique_acc.contains(&slot) {
                        (logits[slot] - lse_acc).exp()
                    } else {
                        0.0
                    };
                    d_logits[slot] = probs_f64[slot] - q_slot;
                }
            }
            (loss, false)
        };

        let mut d_w_choice = vec![0.0_f32; self.w_choice.len()];
        let mut d_h_f64 = vec![0.0_f64; self.hidden_dim];
        for (slot, &g) in d_logits.iter().enumerate() {
            if !legal_mask[slot] {
                continue;
            }
            let w_row = &self.w_choice[slot * self.hidden_dim..(slot + 1) * self.hidden_dim];
            let dw_row = &mut d_w_choice[slot * self.hidden_dim..(slot + 1) * self.hidden_dim];
            for d in 0..self.hidden_dim {
                dw_row[d] = (g * f64::from(h_choice[d])) as f32;
                d_h_f64[d] += f64::from(w_row[d]) * g;
            }
        }

        Ok(ChoiceHeadBackward {
            loss_numerator,
            valid_count: 1,
            excluded_single_item: false,
            abstention_supervised,
            probs: probs_f64.into_iter().map(|p| p as f32).collect(),
            d_w_choice,
            d_h_choice: d_h_f64.into_iter().map(|v| v as f32).collect(),
        })
    }

    /// Evaluates order stability across `(h_choice, candidates)` permutation trials (`A-N2-02`).
    pub fn measure_permutation_stability(
        &self,
        trials: &[(&[f32], &[ActionCandidateV1], &[bool])],
        tie_eps: f64,
    ) -> CoreResult<PermutationOrderStabilityReport> {
        if trials.is_empty() {
            return Err(CoreError::Config(
                "empty trials in measure_permutation_stability",
            ));
        }
        let ref_eval = self.evaluate(trials[0].0, trials[0].1, trials[0].2, tie_eps)?;
        let ref_probs: BTreeMap<&str, f64> = ref_eval
            .scores
            .iter()
            .map(|r| (r.action_id.as_str(), r.choice_prob.unwrap_or(0.0)))
            .collect();

        let mut agree = 0_usize;
        let mut l1_sum = 0.0_f64;
        for &(h, cands, mask) in trials {
            let ev = self.evaluate(h, cands, mask, tie_eps)?;
            if ev.selected_id == ref_eval.selected_id {
                agree += 1;
            }
            let mut l1 = 0.0_f64;
            for row in &ev.scores {
                let p0 = *ref_probs
                    .get(row.action_id.as_str())
                    .ok_or(CoreError::InvalidLayout("trial candidate ID mismatch"))?;
                l1 += (row.choice_prob.unwrap_or(0.0) - p0).abs();
            }
            l1_sum += l1;
        }
        let n = trials.len();
        Ok(PermutationOrderStabilityReport {
            trial_count: n,
            top1_agreement_count: agree,
            order_stability_rate: (agree as f64) / (n as f64),
            mean_prob_l1_shift: l1_sum / (n as f64),
        })
    }

    pub fn to_head_bundle(
        &self,
        bundle_id: impl Into<String>,
        base_content_sha256: impl Into<String>,
        graph_semantic_digest: impl Into<String>,
        observer_spec_digest: impl Into<String>,
        provenance: impl Into<String>,
    ) -> CoreResult<HeadBundle> {
        self.validate()?;
        Ok(HeadBundle {
            schema: TV_NATIVE_DIRECT_HEAD_SCHEMA_V1.to_string(),
            bundle_id: bundle_id.into(),
            base_content_sha256: base_content_sha256.into(),
            graph_semantic_digest: graph_semantic_digest.into(),
            observer_spec_digest: observer_spec_digest.into(),
            candidate_codec_version: 1,
            calibration_temp: 1.0,
            provenance: provenance.into(),
            tensors: vec![HeadTensorEntry {
                name: "direct.c1.weight".to_string(),
                shape: vec![self.k_max, self.hidden_dim],
                values: self.w_choice.clone(),
            }],
            signature_hex: None,
        })
    }

    pub fn from_head_bundle(bundle: &HeadBundle) -> CoreResult<Self> {
        if bundle.schema != TV_NATIVE_DIRECT_HEAD_SCHEMA_V1 {
            return Err(CoreError::ArtifactVerify(
                "JointChoiceHeadC1 requires tv-native-direct-head/v1 schema",
            ));
        }
        let w = bundle
            .tensors
            .iter()
            .find(|t| t.name == "direct.c1.weight")
            .ok_or(CoreError::InvalidLayout(
                "tv-native-direct-head/v1 missing `direct.c1.weight`",
            ))?;
        if w.shape.len() != 2 {
            return Err(CoreError::InvalidLayout(
                "`direct.c1.weight` must be rank-2 [k_max, hidden_dim]",
            ));
        }
        let head = Self {
            k_max: w.shape[0],
            hidden_dim: w.shape[1],
            w_choice: w.values.clone(),
        };
        head.validate()?;
        Ok(head)
    }
}

// ============================================================================
// 2. `C0` Span-Pooled Semantic Scorer & Versioned Cache (`§3.3`, `A-N2-02`)
// ============================================================================

/// Tokenized candidate semantic spans `(operation, object_ref, args_summary)` (`§3.2–§3.3`).
/// Never hashes `action_id` or position index; preserves duplicate-description / distinct-object negatives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateTokenSpans {
    pub operation_tokens: Vec<u32>,
    pub object_ref_tokens: Vec<u32>,
    pub args_summary_tokens: Vec<u32>,
}

impl CandidateTokenSpans {
    pub fn validate(&self, vocab_size: usize) -> CoreResult<()> {
        if self.operation_tokens.is_empty()
            || self.object_ref_tokens.is_empty()
            || self.args_summary_tokens.is_empty()
        {
            return Err(CoreError::InvalidLayout(
                "CandidateTokenSpans requires non-empty operation, object_ref, and args_summary spans",
            ));
        }
        let oob = self
            .operation_tokens
            .iter()
            .chain(&self.object_ref_tokens)
            .chain(&self.args_summary_tokens)
            .any(|&t| (t as usize) >= vocab_size);
        if oob {
            return Err(CoreError::InvalidLayout(
                "CandidateTokenSpans token ID exceeds vocab_size",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ActionEmbeddingCacheKey {
    pub encoder_id: String,
    pub encoder_param_version: u64,
    pub domain: String,
    pub operation: String,
    pub object_ref: String,
    pub args_digest: String,
}

/// Versioned candidate embedding cache invalidating `E_i` whenever `encoder_param_version` changes (`§3.3`).
#[derive(Clone, Debug, Default)]
pub struct VersionedActionEmbeddingCache {
    active_encoder_id: String,
    active_param_version: u64,
    entries: BTreeMap<ActionEmbeddingCacheKey, Vec<f32>>,
    pub hits: u64,
    pub misses: u64,
    pub version_invalidations: u64,
}

impl VersionedActionEmbeddingCache {
    #[must_use]
    pub fn new(encoder_id: impl Into<String>, param_version: u64) -> Self {
        Self {
            active_encoder_id: encoder_id.into(),
            active_param_version: param_version,
            entries: BTreeMap::new(),
            hits: 0,
            misses: 0,
            version_invalidations: 0,
        }
    }

    #[must_use]
    pub const fn active_param_version(&self) -> u64 {
        self.active_param_version
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Advances `active_param_version` (e.g. after an optimizer update on trainable embeddings/projections),
    /// purging all stale cached `E_i` vectors immediately (`§3.3`).
    pub fn bump_encoder_param_version(&mut self, new_version: u64) {
        if new_version != self.active_param_version {
            self.version_invalidations += self.entries.len() as u64;
            self.entries.clear();
            self.active_param_version = new_version;
        }
    }

    pub fn get(&mut self, key: &ActionEmbeddingCacheKey) -> Option<&[f32]> {
        if key.encoder_id != self.active_encoder_id
            || key.encoder_param_version != self.active_param_version
        {
            self.misses += 1;
            return None;
        }
        if let Some(v) = self.entries.get(key) {
            self.hits += 1;
            Some(v.as_slice())
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert(&mut self, key: ActionEmbeddingCacheKey, vec: Vec<f32>) -> CoreResult<()> {
        if key.encoder_id != self.active_encoder_id
            || key.encoder_param_version != self.active_param_version
        {
            return Err(CoreError::ArtifactVerify(
                "cannot insert stale encoder_param_version into VersionedActionEmbeddingCache",
            ));
        }
        self.entries.insert(key, vec);
        Ok(())
    }
}

/// `C0` span-pooled semantic scorer (`s_i = u(h_state) · E_i`, permutation-invariant by `action_id`, `§3.3`).
#[derive(Clone, Debug, PartialEq)]
pub struct SpanPooledSemanticHeadC0 {
    pub hidden_dim: usize,
    pub embed_dim: usize,
    pub action_dim: usize,
    pub encoder_id: String,
    pub encoder_param_version: u64,
    /// State query projection `[action_dim, hidden_dim]`.
    pub state_proj: Vec<f32>,
    pub state_bias: Vec<f32>,
    /// Segmented span projection `[action_dim, 3 * embed_dim]` over `[mean(op), mean(obj), mean(args)]`.
    pub span_proj: Vec<f32>,
    pub span_bias: Vec<f32>,
}

impl SpanPooledSemanticHeadC0 {
    pub fn try_new_seeded(
        hidden_dim: usize,
        embed_dim: usize,
        action_dim: usize,
        encoder_id: impl Into<String>,
        seed: u64,
    ) -> CoreResult<Self> {
        if hidden_dim == 0 || embed_dim == 0 || action_dim == 0 {
            return Err(CoreError::InvalidLayout(
                "SpanPooledSemanticHeadC0 requires positive dimensions",
            ));
        }
        let span_in = embed_dim
            .checked_mul(3)
            .ok_or(CoreError::InvalidLayout("span_in overflow"))?;
        let mut rng = seed ^ 0x4330_5350_414E_0002;
        let mut draw = |scale: f32| -> f32 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((rng >> 33) as f32 / (u32::MAX >> 1) as f32) - 1.0) * scale
        };
        let s_st = (1.0_f32 / (hidden_dim as f32).sqrt()) * 0.25;
        let s_sp = (1.0_f32 / (span_in as f32).sqrt()) * 0.25;
        Ok(Self {
            hidden_dim,
            embed_dim,
            action_dim,
            encoder_id: encoder_id.into(),
            encoder_param_version: 1,
            state_proj: (0..(action_dim * hidden_dim)).map(|_| draw(s_st)).collect(),
            state_bias: vec![0.0; action_dim],
            span_proj: (0..(action_dim * span_in)).map(|_| draw(s_sp)).collect(),
            span_bias: vec![0.0; action_dim],
        })
    }

    pub fn validate(&self) -> CoreResult<()> {
        let span_in = self.embed_dim.saturating_mul(3);
        if self.hidden_dim == 0
            || self.embed_dim == 0
            || self.action_dim == 0
            || self.state_proj.len() != self.action_dim * self.hidden_dim
            || self.state_bias.len() != self.action_dim
            || self.span_proj.len() != self.action_dim * span_in
            || self.span_bias.len() != self.action_dim
        {
            return Err(CoreError::InvalidLayout(
                "SpanPooledSemanticHeadC0 shape mismatch",
            ));
        }
        if self
            .state_proj
            .iter()
            .chain(&self.state_bias)
            .chain(&self.span_proj)
            .chain(&self.span_bias)
            .any(|v| !v.is_finite())
        {
            return Err(CoreError::NumericalFault(
                "SpanPooledSemanticHeadC0 contains non-finite weights",
            ));
        }
        Ok(())
    }

    fn pool_span_tokens(
        token_embeddings: &[f32],
        vocab_size: usize,
        embed_dim: usize,
        tokens: &[u32],
    ) -> CoreResult<Vec<f64>> {
        if tokens.is_empty() {
            return Err(CoreError::InvalidLayout("empty span tokens in C0 pooler"));
        }
        let mut acc = vec![0.0_f64; embed_dim];
        let inv = 1.0_f64 / (tokens.len() as f64);
        for &tok in tokens {
            let idx = tok as usize;
            if idx >= vocab_size {
                return Err(CoreError::InvalidLayout("token ID out of vocab bounds"));
            }
            let row = &token_embeddings[idx * embed_dim..(idx + 1) * embed_dim];
            for (d, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(CoreError::NumericalFault("non-finite token embedding"));
                }
                acc[d] += f64::from(v) * inv;
            }
        }
        Ok(acc)
    }

    /// Encodes one candidate's `(operation, object_ref, args_summary)` spans into `E_i in R^{action_dim}`,
    /// consulting and populating `cache` iff `cache.active_param_version() == self.encoder_param_version`.
    pub fn encode_candidate_span(
        &self,
        domain: &str,
        cand: &ActionCandidateV1,
        spans: &CandidateTokenSpans,
        token_embeddings: &[f32],
        vocab_size: usize,
        mut cache: Option<&mut VersionedActionEmbeddingCache>,
    ) -> CoreResult<Vec<f32>> {
        self.validate()?;
        if vocab_size == 0 || token_embeddings.len() != vocab_size * self.embed_dim {
            return Err(CoreError::InvalidLayout(
                "token_embeddings shape does not match vocab_size * embed_dim",
            ));
        }
        spans.validate(vocab_size)?;

        let key = ActionEmbeddingCacheKey {
            encoder_id: self.encoder_id.clone(),
            encoder_param_version: self.encoder_param_version,
            domain: domain.to_string(),
            operation: cand.operation.clone(),
            object_ref: cand.object_ref.clone(),
            args_digest: cand.args_digest.clone(),
        };
        if let Some(c) = cache.as_deref_mut()
            && let Some(hit) = c.get(&key)
        {
            return Ok(hit.to_vec());
        }

        let op_mean = Self::pool_span_tokens(
            token_embeddings,
            vocab_size,
            self.embed_dim,
            &spans.operation_tokens,
        )?;
        let obj_mean = Self::pool_span_tokens(
            token_embeddings,
            vocab_size,
            self.embed_dim,
            &spans.object_ref_tokens,
        )?;
        let arg_mean = Self::pool_span_tokens(
            token_embeddings,
            vocab_size,
            self.embed_dim,
            &spans.args_summary_tokens,
        )?;

        let span_in = self.embed_dim * 3;
        let mut concat = Vec::with_capacity(span_in);
        concat.extend_from_slice(&op_mean);
        concat.extend_from_slice(&obj_mean);
        concat.extend_from_slice(&arg_mean);

        let mut e_i = vec![0.0_f32; self.action_dim];
        for a in 0..self.action_dim {
            let row = &self.span_proj[a * span_in..(a + 1) * span_in];
            let dot: f64 = row
                .iter()
                .zip(concat.iter())
                .map(|(&w, &x)| f64::from(w) * x)
                .sum();
            e_i[a] = (dot + f64::from(self.span_bias[a])) as f32;
        }
        if let Some(c) = cache {
            c.insert(key, e_i.clone())?;
        }
        Ok(e_i)
    }

    /// Evaluates all candidates via `u(h_state) · E_i` (strictly permutation-invariant by `action_id`, `A-N2-02`).
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &self,
        domain: &str,
        h_state: &[f32],
        candidates: &[ActionCandidateV1],
        candidate_spans: &[CandidateTokenSpans],
        legal_mask: &[bool],
        token_embeddings: &[f32],
        vocab_size: usize,
        mut cache: Option<&mut VersionedActionEmbeddingCache>,
        tie_eps: f64,
    ) -> CoreResult<DirectChoiceEvaluation> {
        self.validate()?;
        if h_state.len() != self.hidden_dim || h_state.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::InvalidLayout(
                "SpanPooledSemanticHeadC0 h_state mismatch or non-finite",
            ));
        }
        if candidates.len() != candidate_spans.len() {
            return Err(CoreError::InvalidLayout(
                "candidates length does not match candidate_spans length",
            ));
        }
        validate_candidates_and_mask(candidates, legal_mask, MAX_ACTION_CANDIDATES_WIRE)?;
        if candidates.is_empty() {
            return finalize_masked_choice_scores(candidates, &[], legal_mask, tie_eps);
        }

        let mut u_state = vec![0.0_f64; self.action_dim];
        for (a, slot) in u_state.iter_mut().enumerate() {
            let row = &self.state_proj[a * self.hidden_dim..(a + 1) * self.hidden_dim];
            let dot: f64 = row
                .iter()
                .zip(h_state.iter())
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum();
            *slot = dot + f64::from(self.state_bias[a]);
        }

        let mut raw_logits = Vec::with_capacity(candidates.len());
        for (cand, spans) in candidates.iter().zip(candidate_spans.iter()) {
            let e_i = self.encode_candidate_span(
                domain,
                cand,
                spans,
                token_embeddings,
                vocab_size,
                cache.as_deref_mut(),
            )?;
            let dot: f64 = u_state
                .iter()
                .zip(e_i.iter())
                .map(|(&u, &e)| u * f64::from(e))
                .sum();
            raw_logits.push(dot);
        }
        finalize_masked_choice_scores(candidates, &raw_logits, legal_mask, tie_eps)
    }
}

// ============================================================================
// 3. Single-Token Vocabulary Choice Baseline `B` (`D06`, `§13.3`)
// ============================================================================

/// Single-token LM head classification baseline selecting over explicit candidate token IDs.
#[derive(Clone, Copy, Debug, Default)]
pub struct SingleTokenChoiceBaseline;

impl SingleTokenChoiceBaseline {
    pub fn evaluate(
        lm_logits: &[f32],
        candidates: &[ActionCandidateV1],
        option_token_ids: &[u32],
        legal_mask: &[bool],
        tie_eps: f64,
    ) -> CoreResult<DirectChoiceEvaluation> {
        if lm_logits.is_empty() || lm_logits.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "SingleTokenChoiceBaseline requires non-empty finite lm_logits",
            ));
        }
        if candidates.len() != option_token_ids.len() {
            return Err(CoreError::InvalidLayout(
                "SingleTokenChoiceBaseline candidates vs option_token_ids length mismatch",
            ));
        }
        validate_candidates_and_mask(candidates, legal_mask, MAX_ACTION_CANDIDATES_WIRE)?;
        let mut seen_toks = BTreeSet::new();
        let mut raw_logits = Vec::with_capacity(candidates.len());
        for &tid in option_token_ids {
            let idx = tid as usize;
            if idx >= lm_logits.len() || !seen_toks.insert(tid) {
                return Err(CoreError::InvalidLayout(
                    "SingleTokenChoiceBaseline duplicate or out-of-vocab option_token_id",
                ));
            }
            raw_logits.push(f64::from(lm_logits[idx]));
        }
        finalize_masked_choice_scores(candidates, &raw_logits, legal_mask, tie_eps)
    }
}

// ============================================================================
// 4. `C2` Isolated JevAgent Paper Reference Importer (`§3.3`, `A-N2-03`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JevAgentPaddingSide {
    Left,
    Right,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JevAgentImportProvenance {
    /// Synthetic micro-isomorphic fixture: NEVER qualifies as real-weight reproduction (`A-N2-03`).
    MicroIsomorphicFixture { fixture_id: String },
    /// Verified external JevAgent research weights (isolated non-commercial research scope).
    RealUpstreamWeights { weights_sha256: String },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JevAgentReferenceConfig {
    pub tokenizer_sha256: String,
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub max_options: usize,
    pub padding_side: JevAgentPaddingSide,
    pub provenance: JevAgentImportProvenance,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JevAgentReferenceReceipt {
    pub provenance: JevAgentImportProvenance,
    /// Strictly `false` whenever `provenance` is `MicroIsomorphicFixture` (`A-N2-03`).
    pub real_weights_reproduced: bool,
    pub last_valid_token_index: usize,
    pub isolated_from_production_prefix_cache: bool,
    pub evaluation: DirectChoiceEvaluation,
}

/// Isolated `taoszhang/JevAgent` (`5f997abbea50fe3ee5aaf6b4b8f581c34627980d`) paper reference
/// importer (`§3.3`, `A-N2-03`). Refuses production causal prefix cache sharing and fails closed
/// with [`CoreError::Unsupported`] when full-attention ops or required real weights are absent.
#[derive(Clone, Debug)]
pub struct JevAgentReferenceImporter {
    pub config: JevAgentReferenceConfig,
    pub linear_head_weight: Vec<f32>, // [max_options, hidden_dim]
}

impl JevAgentReferenceImporter {
    pub fn try_import(
        config: JevAgentReferenceConfig,
        actual_vocab_rows: usize,
        linear_head_shape: &[usize],
        linear_head_weight: Vec<f32>,
        attempt_production_causal_prefix_reuse: bool,
        backend_supports_full_bidirectional_candidate_attn: bool,
        require_real_upstream_weights: bool,
    ) -> CoreResult<Self> {
        if attempt_production_causal_prefix_reuse {
            return Err(CoreError::Unsupported(
                "C2 JevAgent full-attention candidate visibility forbids prefix cache reuse with production causal trunks",
            ));
        }
        if !backend_supports_full_bidirectional_candidate_attn {
            return Err(CoreError::Unsupported(
                "backend lacks full bidirectional candidate attention op required by C2 JevAgent reference",
            ));
        }
        if !is_valid_lower_sha256(&config.tokenizer_sha256) {
            return Err(CoreError::ArtifactVerify(
                "JevAgentReferenceImporter requires valid lowercase SHA-256 tokenizer_sha256",
            ));
        }
        if config.vocab_size == 0 || actual_vocab_rows != config.vocab_size {
            return Err(CoreError::InvalidLayout(
                "JevAgentReferenceImporter embedding vocab row count mismatch against config.vocab_size",
            ));
        }
        if config.hidden_dim == 0
            || config.max_options == 0
            || config.max_options > MAX_ACTION_CANDIDATES_WIRE
            || linear_head_shape != [config.max_options, config.hidden_dim]
            || linear_head_weight.len() != config.max_options * config.hidden_dim
        {
            return Err(CoreError::InvalidLayout(
                "JevAgentReferenceImporter linear readout head shape mismatch",
            ));
        }
        if linear_head_weight.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "JevAgentReferenceImporter contains non-finite linear readout weight",
            ));
        }
        match &config.provenance {
            JevAgentImportProvenance::MicroIsomorphicFixture { fixture_id } => {
                if fixture_id.trim().is_empty() {
                    return Err(CoreError::Config("empty micro-fixture identifier"));
                }
                if require_real_upstream_weights {
                    return Err(CoreError::Unsupported(
                        "real JevAgent upstream weights absent: micro-fixture cannot satisfy real-weight reproduction gate",
                    ));
                }
            }
            JevAgentImportProvenance::RealUpstreamWeights { weights_sha256 } => {
                if !is_valid_lower_sha256(weights_sha256) {
                    return Err(CoreError::ArtifactVerify(
                        "invalid real JevAgent weights_sha256",
                    ));
                }
            }
        }
        Ok(Self {
            config,
            linear_head_weight,
        })
    }

    /// Extracts the hidden state at the **last valid non-padding token** (`valid_mask[t] == true`),
    /// enforcing declared left/right padding structure and never reading rightmost padding (`§3.2`, `A-N2-03`).
    pub fn extract_last_valid_hidden<'a>(
        &self,
        seq_hidden: &'a [f32],
        valid_mask: &[bool],
    ) -> CoreResult<(usize, &'a [f32])> {
        let seq_len = valid_mask.len();
        if seq_len == 0 || seq_hidden.len() != seq_len * self.config.hidden_dim {
            return Err(CoreError::InvalidLayout(
                "JevAgentReferenceImporter sequence hidden or valid_mask length mismatch",
            ));
        }
        let first_valid = valid_mask
            .iter()
            .position(|&v| v)
            .ok_or(CoreError::InvalidLayout(
                "JevAgentReferenceImporter sequence has zero valid non-padding tokens",
            ))?;
        let last_valid = valid_mask
            .iter()
            .rposition(|&v| v)
            .ok_or(CoreError::InvalidLayout("missing last valid token"))?;

        // Verify padding contiguity matches `config.padding_side`
        match self.config.padding_side {
            JevAgentPaddingSide::Right => {
                if first_valid != 0 || valid_mask[..=last_valid].iter().any(|&v| !v) {
                    return Err(CoreError::InvalidLayout(
                        "right-padded sequence contains leading or interior padding holes",
                    ));
                }
            }
            JevAgentPaddingSide::Left => {
                if last_valid != seq_len - 1 || valid_mask[first_valid..].iter().any(|&v| !v) {
                    return Err(CoreError::InvalidLayout(
                        "left-padded sequence contains trailing or interior padding holes",
                    ));
                }
            }
        }
        let h = &seq_hidden
            [last_valid * self.config.hidden_dim..(last_valid + 1) * self.config.hidden_dim];
        if h.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite hidden state at last valid token in JevAgentReferenceImporter",
            ));
        }
        Ok((last_valid, h))
    }

    /// Evaluates isolated C2 reference readout and stamps truthful provenance (`A-N2-03`).
    pub fn evaluate_sequence(
        &self,
        seq_hidden: &[f32],
        valid_mask: &[bool],
        candidates: &[ActionCandidateV1],
        legal_mask: &[bool],
        tie_eps: f64,
    ) -> CoreResult<JevAgentReferenceReceipt> {
        let (last_idx, h_last) = self.extract_last_valid_hidden(seq_hidden, valid_mask)?;
        let c1_view = JointChoiceHeadC1 {
            k_max: self.config.max_options,
            hidden_dim: self.config.hidden_dim,
            w_choice: self.linear_head_weight.clone(),
        };
        let evaluation = c1_view.evaluate(h_last, candidates, legal_mask, tie_eps)?;
        let real_weights_reproduced = matches!(
            self.config.provenance,
            JevAgentImportProvenance::RealUpstreamWeights { .. }
        );
        Ok(JevAgentReferenceReceipt {
            provenance: self.config.provenance.clone(),
            real_weights_reproduced,
            last_valid_token_index: last_idx,
            isolated_from_production_prefix_cache: true,
            evaluation,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_model_ir::ActionCandidateKind;

    fn make_cands(n: usize) -> Vec<ActionCandidateV1> {
        (0..n)
            .map(|i| ActionCandidateV1 {
                action_id: format!("act_{i:02}"),
                operation: "read_log".into(),
                description: "Read build log".into(), // intentionally identical description!
                object_ref: format!("job-{i:02}"),
                args_digest: format!("{:064x}", i + 1),
                kind: ActionCandidateKind::Bound,
                cost_estimate_ms: Some(40),
            })
            .collect()
    }

    #[test]
    fn a_n1_03_c1_enforces_0_1_2_17_32_33_255_256_tie_and_no_silent_truncation() {
        let c1_32 = JointChoiceHeadC1::try_new_seeded(32, 8, 42).unwrap();
        let h = [0.4_f32, -0.3, 0.7, 0.1, -0.5, 0.2, 0.6, -0.8];

        // Mini default 32 x 2304 parameter count check (`§3.3`: exact 73,728 params)
        let c1_mini = JointChoiceHeadC1::try_new_seeded(32, 2304, 1).unwrap();
        assert_eq!(c1_mini.param_count(), 73_728);

        // K = 0 -> NeedsCandidates
        let ev0 = c1_32
            .evaluate(&h, &[], &[], DEFAULT_CHOICE_TIE_EPS)
            .unwrap();
        assert_eq!(ev0.status, ActionDecisionStatus::NeedsCandidates);

        // K = 1 -> Abstain (never emit Selected with fake p=1.0!)
        let c1 = make_cands(1);
        let ev1 = c1_32
            .evaluate(&h, &c1, &[true], DEFAULT_CHOICE_TIE_EPS)
            .unwrap();
        assert_eq!(ev1.status, ActionDecisionStatus::Abstain);
        assert!(ev1.selected_id.is_none());

        // K = 2, 12, 17, 32 -> Selected with exact request-order IDs; K = 33 on k_max=32 fails closed!
        for k in [2_usize, 12, 17, 32] {
            let ck = make_cands(k);
            let ev = c1_32
                .evaluate(&h, &ck, &vec![true; k], DEFAULT_CHOICE_TIE_EPS)
                .unwrap();
            assert_eq!(ev.status, ActionDecisionStatus::Selected);
            assert_eq!(ev.scores.len(), k);
            let sum_p: f64 = ev.scores.iter().map(|s| s.choice_prob.unwrap()).sum();
            assert!((sum_p - 1.0).abs() < 1e-6);
        }
        assert!(
            c1_32
                .evaluate(&h, &make_cands(33), &[true; 33], DEFAULT_CHOICE_TIE_EPS)
                .is_err()
        );

        // K = 255 works on k_max = 255; K = 256 fails closed!
        let c1_255 = JointChoiceHeadC1::try_new_seeded(255, 8, 42).unwrap();
        assert_eq!(
            c1_255
                .evaluate(&h, &make_cands(255), &[true; 255], DEFAULT_CHOICE_TIE_EPS)
                .unwrap()
                .scores
                .len(),
            255
        );
        assert!(
            c1_255
                .evaluate(&h, &make_cands(256), &[true; 256], DEFAULT_CHOICE_TIE_EPS)
                .is_err()
        );

        // Tied top score -> Abstain
        let mut tied_head = c1_32.clone();
        tied_head.w_choice.copy_within(0..8, 8);
        tied_head.w_choice.copy_within(0..8, 16);
        let ev_tie = tied_head
            .evaluate(
                &h,
                &make_cands(3),
                &[true, true, true],
                DEFAULT_CHOICE_TIE_EPS,
            )
            .unwrap();
        assert_eq!(ev_tie.status, ActionDecisionStatus::Abstain);
        assert!(ev_tie.selected_id.is_none());
    }

    #[test]
    fn a_n2_02_c0_permutation_invariance_duplicate_descriptions_mask_zero_and_c1_fd_grads() {
        let c0 = SpanPooledSemanticHeadC0::try_new_seeded(6, 4, 5, "enc_v1", 77).unwrap();
        let vocab_size = 32_usize;
        let tok_emb: Vec<f32> = (0..(vocab_size * 4))
            .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.08)
            .collect();
        let h_state = [0.3_f32, -0.5, 0.2, 0.7, -0.1, 0.4];

        // 19 candidates sharing identical description/operation tokens `[1, 2]` and args `[3]`,
        // differing ONLY in `object_ref_tokens` `[4 + i]` -> must score distinctly and be 100% permutation-invariant!
        let cands = make_cands(19);
        let spans: Vec<CandidateTokenSpans> = (0..19)
            .map(|i| CandidateTokenSpans {
                operation_tokens: vec![1, 2],
                object_ref_tokens: vec![4 + (i as u32)],
                args_summary_tokens: vec![3],
            })
            .collect();
        let mut mask = vec![true; 19];
        mask[3] = false;
        mask[11] = false;

        let mut cache = VersionedActionEmbeddingCache::new("enc_v1", 1);
        let ev_orig = c0
            .evaluate(
                "ci",
                &h_state,
                &cands,
                &spans,
                &mask,
                &tok_emb,
                vocab_size,
                Some(&mut cache),
                DEFAULT_CHOICE_TIE_EPS,
            )
            .unwrap();
        assert_eq!(ev_orig.scores[3].choice_prob, Some(0.0));
        assert_eq!(ev_orig.scores[11].choice_prob, Some(0.0));
        assert_ne!(ev_orig.scores[0].rank_score, ev_orig.scores[1].rank_score);
        assert_eq!(cache.len(), 19);

        // Reverse candidate order -> cache hits + exact same score & probability per action_id!
        let mut rev_cands = cands.clone();
        rev_cands.reverse();
        let mut rev_spans = spans.clone();
        rev_spans.reverse();
        let mut rev_mask = mask.clone();
        rev_mask.reverse();
        let ev_rev = c0
            .evaluate(
                "ci",
                &h_state,
                &rev_cands,
                &rev_spans,
                &rev_mask,
                &tok_emb,
                vocab_size,
                Some(&mut cache),
                DEFAULT_CHOICE_TIE_EPS,
            )
            .unwrap();
        assert_eq!(cache.hits, 19);
        assert_eq!(ev_orig.selected_id, ev_rev.selected_id);
        for row in &ev_orig.scores {
            let r_rev = ev_rev
                .scores
                .iter()
                .find(|x| x.action_id == row.action_id)
                .unwrap();
            assert!((row.rank_score - r_rev.rank_score).abs() < 1e-12);
            assert!((row.choice_prob.unwrap() - r_rev.choice_prob.unwrap()).abs() < 1e-12);
        }

        // Bumping encoder_param_version invalidates all 19 cached vectors!
        cache.bump_encoder_param_version(2);
        assert!(cache.is_empty());
        assert_eq!(cache.version_invalidations, 19);

        // Verify C1 acceptable-set & abstention backward against central finite differences
        let c1 = JointChoiceHeadC1::try_new_seeded(6, 4, 99).unwrap();
        let hc = [0.5_f32, -0.25, 0.75, -0.4];
        let lmask = [true, false, true, true, true];
        let acc = [0_usize, 3];
        let bwd = c1.loss_and_grads(&hc, &lmask, &acc).unwrap();
        assert_eq!(bwd.valid_count, 1);
        // Illegal slot 1 and padded slot 5 have exact 0 gradient
        assert!(bwd.d_w_choice[4..8].iter().all(|&g| g == 0.0));
        assert!(bwd.d_w_choice[20..24].iter().all(|&g| g == 0.0));

        let eps = 1e-3_f32;
        for d in 0..4 {
            let mut hp = hc;
            hp[d] += eps;
            let mut hm = hc;
            hm[d] -= eps;
            let lp = c1.loss_and_grads(&hp, &lmask, &acc).unwrap().loss_numerator;
            let lm = c1.loss_and_grads(&hm, &lmask, &acc).unwrap().loss_numerator;
            let fd = ((lp - lm) / (2.0 * f64::from(eps))) as f32;
            assert!((bwd.d_h_choice[d] - fd).abs() < 1e-3);
        }

        // Single-item exclusion & synchronous permutation label remap (`§6.1`)
        assert_eq!(
            c1.loss_and_grads(&hc, &[true], &[0]).unwrap().valid_count,
            0
        );
        assert_eq!(
            remap_acceptable_indices_under_permutation(&[0, 2], &[2, 0, 1]).unwrap(),
            vec![2, 1]
        );
        assert!(
            c1.loss_and_grads(&hc, &lmask, &[])
                .unwrap()
                .abstention_supervised
        );
    }

    #[test]
    fn a_n2_03_c2_jev_agent_reference_isolates_prefix_extracts_last_valid_and_tags_micro_honestly()
    {
        let cfg = JevAgentReferenceConfig {
            tokenizer_sha256: "b".repeat(64),
            vocab_size: 128,
            hidden_dim: 4,
            max_options: 8,
            padding_side: JevAgentPaddingSide::Right,
            provenance: JevAgentImportProvenance::MicroIsomorphicFixture {
                fixture_id: "jev_micro_v1".into(),
            },
        };
        let w: Vec<f32> = (0..32).map(|i| ((i as f32) - 15.0) * 0.05).collect();

        // Refuses production causal prefix reuse, missing full-attn backend, wrong vocab rows, and micro-as-real!
        assert!(matches!(
            JevAgentReferenceImporter::try_import(
                cfg.clone(),
                128,
                &[8, 4],
                w.clone(),
                true,
                true,
                false
            ),
            Err(CoreError::Unsupported(_))
        ));
        assert!(matches!(
            JevAgentReferenceImporter::try_import(
                cfg.clone(),
                128,
                &[8, 4],
                w.clone(),
                false,
                false,
                false
            ),
            Err(CoreError::Unsupported(_))
        ));
        assert!(
            JevAgentReferenceImporter::try_import(
                cfg.clone(),
                127,
                &[8, 4],
                w.clone(),
                false,
                true,
                false
            )
            .is_err()
        );
        assert!(matches!(
            JevAgentReferenceImporter::try_import(
                cfg.clone(),
                128,
                &[8, 4],
                w.clone(),
                false,
                true,
                true
            ),
            Err(CoreError::Unsupported(_))
        ));

        // Right-padded sequence: extracts token 1 (NOT padded token 3 with garbage/huge values!)
        let imp = JevAgentReferenceImporter::try_import(cfg, 128, &[8, 4], w, false, true, false)
            .unwrap();
        let seq_hidden = vec![
            0.1_f32,
            0.2,
            0.3,
            0.4, // tok 0
            0.5,
            -0.4,
            0.8,
            0.2, // tok 1 (last valid!)
            999.0,
            -999.0,
            999.0,
            -999.0, // tok 2 (pad)
            f32::NAN,
            0.0,
            0.0,
            0.0, // tok 3 (pad — must never be read!)
        ];
        let rcpt = imp
            .evaluate_sequence(
                &seq_hidden,
                &[true, true, false, false],
                &make_cands(3),
                &[true, true, true],
                DEFAULT_CHOICE_TIE_EPS,
            )
            .unwrap();
        assert_eq!(rcpt.last_valid_token_index, 1);
        assert!(!rcpt.real_weights_reproduced);
        assert!(rcpt.isolated_from_production_prefix_cache);
    }
}

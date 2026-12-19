//! System-1 `JevMoRDecisionHead` (`tv-compose-jev-v2`):
//! - Mixture-of-Readouts (MoR) + ArmoRM-style context router gate over 8 orthogonal domain objectives:
//!   `voice_concise`, `multilingual_fidelity`, `code_exec`, `tool_schema`,
//!   `gui_grounding`, `sec_authorized`, `truthfulness`, `loop_continue`.
//! - Prefill-only bounded System-1 pre-judgment API (`skip_lm_head` compatible) with single-pass
//!   temperature calibration (`calibrate_once`) and `act_min_confidence` abstention.
//! - Loop-pass-aware writeback guard (`LoopPassAwareWriteback` / `WritebackPassTracker`) ensuring
//!   `pass_only_once` zero compounding across loop passes `K = 2..=5` and bit-exact identity at `gate == 0.0`.

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ir::{HeadBundle, HeadTensorEntry};

use crate::compose_heads::{
    CalibratedActionProbs, RawActionScores, calibrate_once, verify_single_temperature_calibration,
};
use crate::jepa_action::{WritebackSiteId, apply_validated_gated_writeback};

/// Schema identifier for Mixture-of-Readouts System-1 decision heads.
pub const TV_COMPOSE_JEV_SCHEMA_V2: &str = "tv-compose-jev-v2";

/// Number of canonical orthogonal domain objectives in [`JevMoRDecisionHead`].
pub const NUM_JEV_DOMAIN_OBJECTIVES: usize = 8;

/// Number of built-in bounded System-1 query channels (`for_me`, `done`, `interrupt`, `risky`,
/// `stale`, `escalate_loops`).
pub const NUM_BOUNDED_PREJUDGMENT_QUERIES: usize = 6;

/// Canonical names of the 8 orthogonal domain objectives in index order `0..8`.
pub const JEV_DOMAIN_OBJECTIVE_NAMES: [&str; NUM_JEV_DOMAIN_OBJECTIVES] = [
    "voice_concise",
    "multilingual_fidelity",
    "code_exec",
    "tool_schema",
    "gui_grounding",
    "sec_authorized",
    "truthfulness",
    "loop_continue",
];

/// Canonical names of the 6 built-in System-1 bounded pre-judgment queries.
pub const BOUNDED_QUERY_NAMES: [&str; NUM_BOUNDED_PREJUDGMENT_QUERIES] = [
    "for_me",
    "done",
    "interrupt",
    "risky",
    "stale",
    "escalate_loops",
];

/// Orthogonal domain objective index for [`JevMoRDecisionHead`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum JevDomainObjective {
    VoiceConcise = 0,
    MultilingualFidelity = 1,
    CodeExec = 2,
    ToolSchema = 3,
    GuiGrounding = 4,
    SecAuthorized = 5,
    Truthfulness = 6,
    LoopContinue = 7,
}

impl JevDomainObjective {
    pub const ALL: [Self; NUM_JEV_DOMAIN_OBJECTIVES] = [
        Self::VoiceConcise,
        Self::MultilingualFidelity,
        Self::CodeExec,
        Self::ToolSchema,
        Self::GuiGrounding,
        Self::SecAuthorized,
        Self::Truthfulness,
        Self::LoopContinue,
    ];

    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        JEV_DOMAIN_OBJECTIVE_NAMES[self as usize]
    }
}

/// Calibrated per-domain objective scores (`[0.0, 1.0]`) plus context router mixture weights.
#[derive(Clone, Debug, PartialEq)]
pub struct DomainScores {
    pub voice_concise: f32,
    pub multilingual_fidelity: f32,
    pub code_exec: f32,
    pub tool_schema: f32,
    pub gui_grounding: f32,
    pub sec_authorized: f32,
    pub truthfulness: f32,
    pub loop_continue: f32,
    /// Softmax context router gate weights summing to `1.0` across the 8 experts.
    pub router_weights: [f32; NUM_JEV_DOMAIN_OBJECTIVES],
}

impl DomainScores {
    #[must_use]
    pub const fn from_arrays(
        scores: [f32; NUM_JEV_DOMAIN_OBJECTIVES],
        router_weights: [f32; NUM_JEV_DOMAIN_OBJECTIVES],
    ) -> Self {
        Self {
            voice_concise: scores[0],
            multilingual_fidelity: scores[1],
            code_exec: scores[2],
            tool_schema: scores[3],
            gui_grounding: scores[4],
            sec_authorized: scores[5],
            truthfulness: scores[6],
            loop_continue: scores[7],
            router_weights,
        }
    }

    #[must_use]
    pub const fn as_array(&self) -> [f32; NUM_JEV_DOMAIN_OBJECTIVES] {
        [
            self.voice_concise,
            self.multilingual_fidelity,
            self.code_exec,
            self.tool_schema,
            self.gui_grounding,
            self.sec_authorized,
            self.truthfulness,
            self.loop_continue,
        ]
    }

    /// Groundedness / truthfulness score consumed by `residual.evidence_steer.v1`.
    #[must_use]
    pub const fn v_truthfulness(&self) -> f32 {
        self.truthfulness
    }

    #[must_use]
    pub fn to_map(&self) -> BTreeMap<&'static str, f32> {
        let vals = self.as_array();
        let mut m = BTreeMap::new();
        for (name, v) in JEV_DOMAIN_OBJECTIVE_NAMES.iter().zip(vals.iter()) {
            m.insert(*name, *v);
        }
        m
    }
}

/// Named bounded System-1 pre-judgment boolean/probability queries (`skip_lm_head` compatible).
#[derive(Clone, Debug, PartialEq)]
pub struct BoundedQueryScores {
    pub for_me: f32,
    pub done: f32,
    pub interrupt: f32,
    pub risky: f32,
    pub stale: f32,
    pub escalate_loops: f32,
}

impl BoundedQueryScores {
    #[must_use]
    pub const fn from_array(v: [f32; NUM_BOUNDED_PREJUDGMENT_QUERIES]) -> Self {
        Self {
            for_me: v[0],
            done: v[1],
            interrupt: v[2],
            risky: v[3],
            stale: v[4],
            escalate_loops: v[5],
        }
    }

    #[must_use]
    pub const fn as_array(&self) -> [f32; NUM_BOUNDED_PREJUDGMENT_QUERIES] {
        [
            self.for_me,
            self.done,
            self.interrupt,
            self.risky,
            self.stale,
            self.escalate_loops,
        ]
    }
}

/// Complete single-pass System-1 decision output from [`JevMoRDecisionHead`].
#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedDecisionOutput {
    pub probs: Vec<f32>,
    pub best_index: usize,
    pub confidence: f32,
    pub entropy_nats: f32,
    pub should_abstain: bool,
    pub domain_scores: DomainScores,
    pub escalate_loops: bool,
    pub query_scores: BoundedQueryScores,
    pub applied_temperature: f32,
}

/// Input specification for bounded prefill-only System-1 pre-judgment.
#[derive(Clone, Debug, Default)]
pub struct BoundedDecisionRequest {
    /// Optional explicit candidate action embeddings `[num_candidates][action_dim]`.
    pub candidate_embeddings: Vec<Vec<f32>>,
    /// Optional candidate action labels (used to synthesize deterministic unit action vectors
    /// when `candidate_embeddings` is empty).
    pub candidate_labels: Vec<String>,
    /// Optional per-request `act_min_confidence` override (defaults to head's `act_min_confidence`).
    pub act_min_confidence: Option<f32>,
    /// Optional per-request `escalate_threshold` override (defaults to head's `escalate_threshold`).
    pub escalate_threshold: Option<f32>,
}

/// Mixture-of-Readouts (MoR) + ArmoRM-style context-gated System-1 decision head
/// (`tv-compose-jev-v2`).
///
/// Architecture:
/// 1. Context Router Gate: `g = softmax((W_gate @ h + b_gate) / gate_temp)` in `R^8`.
/// 2. 8 Expert Readout Projections: `q_e = W_expert[e] @ h + b_expert[e]` in `R^{action_dim}`,
///    mixed by router weights `q = sum_e g_e * q_e`.
/// 3. Candidate Scoring: raw unscaled logits `s_i = <q, a_i>`; temperature scaling is applied
///    strictly ONCE via [`calibrate_once`].
/// 4. 8 Domain Objective Probes: `d_k = sigmoid(W_domain[k] @ h + b_domain[k])`.
/// 5. 6 Bounded Pre-Judgment Probes (`for_me`, `done`, `interrupt`, `risky`, `stale`, `escalate_loops`):
///    `p_q = sigmoid(W_query[q] @ h + b_query[q])`.
#[derive(Clone, Debug, PartialEq)]
pub struct JevMoRDecisionHead {
    pub hidden_dim: usize,
    pub action_dim: usize,
    /// Context router gate weight `[8, hidden_dim]`.
    pub router_weight: Vec<f32>,
    /// Context router gate bias `[8]`.
    pub router_bias: Vec<f32>,
    /// Mixture-of-Readouts expert projections `[8, action_dim, hidden_dim]`.
    pub expert_proj: Vec<f32>,
    /// Mixture-of-Readouts expert biases `[8, action_dim]`.
    pub expert_bias: Vec<f32>,
    /// Orthogonal 8-domain scalar objective probes `[8, hidden_dim]`.
    pub domain_weight: Vec<f32>,
    /// Orthogonal 8-domain scalar objective biases `[8]`.
    pub domain_bias: Vec<f32>,
    /// 6 bounded pre-judgment query probes `[6, hidden_dim]`.
    pub query_weight: Vec<f32>,
    /// 6 bounded pre-judgment query biases `[6]`.
    pub query_bias: Vec<f32>,
    /// Single-pass calibration temperature `T > 0`.
    pub calibration_temp: f32,
    /// Context router softmax temperature `> 0`.
    pub gate_temp: f32,
    /// Minimum calibrated top-1 confidence below which `should_abstain = true`.
    pub act_min_confidence: f32,
    /// Escalation probability threshold above which `escalate_loops = true`.
    pub escalate_threshold: f32,
}

impl JevMoRDecisionHead {
    /// Creates a deterministic zero-initialized `JevMoRDecisionHead` (exact zero-init safe).
    pub fn try_new_zero_init(
        hidden_dim: usize,
        action_dim: usize,
        calibration_temp: f32,
        act_min_confidence: f32,
    ) -> CoreResult<Self> {
        if hidden_dim == 0 || action_dim == 0 {
            return Err(CoreError::InvalidLayout(
                "JevMoRDecisionHead requires positive hidden_dim and action_dim",
            ));
        }
        if !calibration_temp.is_finite() || calibration_temp <= 0.0 {
            return Err(CoreError::Config(
                "JevMoRDecisionHead calibration_temp must be finite > 0",
            ));
        }
        if !act_min_confidence.is_finite() || !(0.0..=1.0).contains(&act_min_confidence) {
            return Err(CoreError::Config(
                "JevMoRDecisionHead act_min_confidence must be in [0.0, 1.0]",
            ));
        }
        Ok(Self {
            hidden_dim,
            action_dim,
            router_weight: vec![0.0_f32; NUM_JEV_DOMAIN_OBJECTIVES * hidden_dim],
            router_bias: vec![0.0_f32; NUM_JEV_DOMAIN_OBJECTIVES],
            expert_proj: vec![0.0_f32; NUM_JEV_DOMAIN_OBJECTIVES * action_dim * hidden_dim],
            expert_bias: vec![0.0_f32; NUM_JEV_DOMAIN_OBJECTIVES * action_dim],
            domain_weight: vec![0.0_f32; NUM_JEV_DOMAIN_OBJECTIVES * hidden_dim],
            domain_bias: vec![0.0_f32; NUM_JEV_DOMAIN_OBJECTIVES],
            query_weight: vec![0.0_f32; NUM_BOUNDED_PREJUDGMENT_QUERIES * hidden_dim],
            query_bias: vec![0.0_f32; NUM_BOUNDED_PREJUDGMENT_QUERIES],
            calibration_temp,
            gate_temp: 1.0,
            act_min_confidence,
            escalate_threshold: 0.5,
        })
    }

    /// Creates a deterministic seeded `JevMoRDecisionHead` with independent symmetry-breaking
    /// initialization across all 8 MoR experts and router rows (`T05`), preventing identical
    /// expert gradients during training.
    pub fn try_new_seeded(
        hidden_dim: usize,
        action_dim: usize,
        calibration_temp: f32,
        act_min_confidence: f32,
        seed: u64,
    ) -> CoreResult<Self> {
        let mut head =
            Self::try_new_zero_init(hidden_dim, action_dim, calibration_temp, act_min_confidence)?;
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_unit = || -> f32 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            // Map to [-1.0, 1.0] deterministically.
            (((z >> 40) as f32) / ((1_u32 << 24) as f32)) * 2.0 - 1.0
        };

        let exp_scale = (2.0_f32 / ((hidden_dim + action_dim) as f32)).sqrt() * 0.25;
        let router_scale = (1.0_f32 / (hidden_dim as f32)).sqrt() * 0.20;
        let probe_scale = (1.0_f32 / (hidden_dim as f32)).sqrt() * 0.15;

        for (e, rb) in head.router_bias.iter_mut().enumerate() {
            *rb = ((e as f32) - 3.5) * 0.02 + next_unit() * 0.01;
        }
        for w in &mut head.router_weight {
            *w = next_unit() * router_scale;
        }
        for w in &mut head.expert_proj {
            *w = next_unit() * exp_scale;
        }
        for b in &mut head.expert_bias {
            *b = next_unit() * 0.02;
        }
        for w in &mut head.domain_weight {
            *w = next_unit() * probe_scale;
        }
        for w in &mut head.query_weight {
            *w = next_unit() * probe_scale;
        }
        Ok(head)
    }

    /// Validates all tensor shapes and scalar hyperparameters fail-closed.
    pub fn validate(&self) -> CoreResult<()> {
        if self.hidden_dim == 0 || self.action_dim == 0 {
            return Err(CoreError::InvalidLayout(
                "JevMoRDecisionHead dimensions must be non-zero",
            ));
        }
        let h = self.hidden_dim;
        let a = self.action_dim;
        if self.router_weight.len() != NUM_JEV_DOMAIN_OBJECTIVES * h
            || self.router_bias.len() != NUM_JEV_DOMAIN_OBJECTIVES
            || self.expert_proj.len() != NUM_JEV_DOMAIN_OBJECTIVES * a * h
            || self.expert_bias.len() != NUM_JEV_DOMAIN_OBJECTIVES * a
            || self.domain_weight.len() != NUM_JEV_DOMAIN_OBJECTIVES * h
            || self.domain_bias.len() != NUM_JEV_DOMAIN_OBJECTIVES
            || self.query_weight.len() != NUM_BOUNDED_PREJUDGMENT_QUERIES * h
            || self.query_bias.len() != NUM_BOUNDED_PREJUDGMENT_QUERIES
        {
            return Err(CoreError::InvalidLayout(
                "JevMoRDecisionHead tensor shape mismatch",
            ));
        }
        if !self.calibration_temp.is_finite()
            || self.calibration_temp <= 0.0
            || !self.gate_temp.is_finite()
            || self.gate_temp <= 0.0
            || !self.act_min_confidence.is_finite()
            || !(0.0..=1.0).contains(&self.act_min_confidence)
            || !self.escalate_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.escalate_threshold)
        {
            return Err(CoreError::Config(
                "JevMoRDecisionHead invalid scalar calibration/threshold parameter",
            ));
        }
        let all_finite = self.router_weight.iter().all(|v| v.is_finite())
            && self.router_bias.iter().all(|v| v.is_finite())
            && self.expert_proj.iter().all(|v| v.is_finite())
            && self.expert_bias.iter().all(|v| v.is_finite())
            && self.domain_weight.iter().all(|v| v.is_finite())
            && self.domain_bias.iter().all(|v| v.is_finite())
            && self.query_weight.iter().all(|v| v.is_finite())
            && self.query_bias.iter().all(|v| v.is_finite());
        if !all_finite {
            return Err(CoreError::NumericalFault(
                "non-finite weights in JevMoRDecisionHead",
            ));
        }
        Ok(())
    }

    fn validate_hidden(&self, hidden: &[f32]) -> CoreResult<()> {
        if hidden.len() != self.hidden_dim {
            return Err(CoreError::InvalidLayout(
                "JevMoRDecisionHead hidden dimension mismatch",
            ));
        }
        if hidden.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite hidden state in JevMoRDecisionHead",
            ));
        }
        Ok(())
    }

    /// Computes context router softmax gate weights `[8]` and 8 orthogonal domain objective
    /// sigmoid scores `[0.0, 1.0]`.
    pub fn evaluate_domains(&self, hidden: &[f32]) -> CoreResult<DomainScores> {
        self.validate()?;
        self.validate_hidden(hidden)?;
        let h = self.hidden_dim;
        let inv_gt = 1.0_f64 / f64::from(self.gate_temp);
        let mut gate_logits = [0.0_f64; NUM_JEV_DOMAIN_OBJECTIVES];
        let mut max_g = f64::NEG_INFINITY;
        for (e, slot) in gate_logits.iter_mut().enumerate() {
            let row = &self.router_weight[e * h..(e + 1) * h];
            let dot: f64 = row
                .iter()
                .zip(hidden.iter())
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum();
            let v = (dot + f64::from(self.router_bias[e])) * inv_gt;
            *slot = v;
            if v > max_g {
                max_g = v;
            }
        }
        let mut exps = [0.0_f64; NUM_JEV_DOMAIN_OBJECTIVES];
        let mut sum = 0.0_f64;
        for (dst, &lg) in exps.iter_mut().zip(gate_logits.iter()) {
            let e = (lg - max_g).exp();
            *dst = e;
            sum += e;
        }
        let mut router_weights = [0.0_f32; NUM_JEV_DOMAIN_OBJECTIVES];
        for (dst, &e) in router_weights.iter_mut().zip(exps.iter()) {
            *dst = (e / sum.max(1e-18)) as f32;
        }

        let mut scores = [0.0_f32; NUM_JEV_DOMAIN_OBJECTIVES];
        for (k, dst) in scores.iter_mut().enumerate() {
            let row = &self.domain_weight[k * h..(k + 1) * h];
            let dot: f64 = row
                .iter()
                .zip(hidden.iter())
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum();
            *dst = sigmoid_f64(dot + f64::from(self.domain_bias[k])) as f32;
        }
        Ok(DomainScores::from_arrays(scores, router_weights))
    }

    /// Evaluates the 6 built-in bounded System-1 pre-judgment queries (`for_me`, `done`,
    /// `interrupt`, `risky`, `stale`, `escalate_loops`).
    pub fn evaluate_bounded_queries(&self, hidden: &[f32]) -> CoreResult<BoundedQueryScores> {
        self.validate()?;
        self.validate_hidden(hidden)?;
        let h = self.hidden_dim;
        let mut vals = [0.0_f32; NUM_BOUNDED_PREJUDGMENT_QUERIES];
        for (q, dst) in vals.iter_mut().enumerate() {
            let row = &self.query_weight[q * h..(q + 1) * h];
            let dot: f64 = row
                .iter()
                .zip(hidden.iter())
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum();
            *dst = sigmoid_f64(dot + f64::from(self.query_bias[q])) as f32;
        }
        Ok(BoundedQueryScores::from_array(vals))
    }

    /// Computes RAW unscaled MoR candidate action logits `score(h, a_i)` (temperature scaling is
    /// strictly NOT applied here; apply exactly once via [`calibrate_once`]).
    pub fn score_candidates_raw(
        &self,
        hidden: &[f32],
        candidate_embeddings: &[Vec<f32>],
    ) -> CoreResult<(RawActionScores, DomainScores)> {
        let domains = self.evaluate_domains(hidden)?;
        let h = self.hidden_dim;
        let a = self.action_dim;
        let mut mixed_query = vec![0.0_f64; a];
        for (e, &gate_w) in domains.router_weights.iter().enumerate() {
            let gw = f64::from(gate_w);
            let e_proj_base = e * a * h;
            let e_bias_base = e * a;
            for (ai, slot) in mixed_query.iter_mut().enumerate() {
                let row = &self.expert_proj[e_proj_base + ai * h..e_proj_base + (ai + 1) * h];
                let dot: f64 = row
                    .iter()
                    .zip(hidden.iter())
                    .map(|(&w, &x)| f64::from(w) * f64::from(x))
                    .sum();
                *slot += gw * (dot + f64::from(self.expert_bias[e_bias_base + ai]));
            }
        }
        if candidate_embeddings.is_empty() {
            return Err(CoreError::Config(
                "JevMoRDecisionHead requires at least one candidate action",
            ));
        }
        let mut raw_logits = Vec::with_capacity(candidate_embeddings.len());
        for cand in candidate_embeddings {
            if cand.len() != a {
                return Err(CoreError::InvalidLayout(
                    "JevMoRDecisionHead candidate embedding dimension mismatch",
                ));
            }
            if cand.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "non-finite candidate embedding in JevMoRDecisionHead",
                ));
            }
            let dot: f64 = mixed_query
                .iter()
                .zip(cand.iter())
                .map(|(&q, &c)| q * f64::from(c))
                .sum();
            raw_logits.push(dot as f32);
        }
        let raw = RawActionScores::try_new(raw_logits)?;
        Ok((raw, domains))
    }

    /// Prefill-only bounded System-1 pre-judgment API (`skip_lm_head` compatible):
    /// performs single-pass temperature calibration (`calibrate_once`), verifies single scaling,
    /// computes `act_min_confidence` abstention, 8-domain scores, bounded queries, and
    /// `escalate_loops`.
    pub fn prejudge_bounded(
        &self,
        hidden: &[f32],
        req: &BoundedDecisionRequest,
    ) -> CoreResult<CalibratedDecisionOutput> {
        self.validate()?;
        self.validate_hidden(hidden)?;
        let query_scores = self.evaluate_bounded_queries(hidden)?;
        let owned_candidates: Vec<Vec<f32>>;
        let cand_slice: &[Vec<f32>] = if !req.candidate_embeddings.is_empty() {
            &req.candidate_embeddings
        } else if !req.candidate_labels.is_empty() {
            owned_candidates = req
                .candidate_labels
                .iter()
                .map(|lbl| deterministic_action_embedding(lbl, self.action_dim))
                .collect();
            &owned_candidates
        } else {
            // Default bounded pre-judgment action bank (6 canonical System-1 queries).
            owned_candidates = BOUNDED_QUERY_NAMES
                .iter()
                .map(|lbl| deterministic_action_embedding(lbl, self.action_dim))
                .collect();
            &owned_candidates
        };

        let (raw, domain_scores) = self.score_candidates_raw(hidden, cand_slice)?;
        let calibrated: CalibratedActionProbs = calibrate_once(&raw, self.calibration_temp)?;
        verify_single_temperature_calibration(&raw, calibrated.as_slice(), self.calibration_temp)?;
        let min_conf = req
            .act_min_confidence
            .unwrap_or(self.act_min_confidence)
            .clamp(0.0, 1.0);
        let esc_thr = req
            .escalate_threshold
            .unwrap_or(self.escalate_threshold)
            .clamp(0.0, 1.0);
        let summary = calibrated.to_confidence_output(min_conf);

        // Escalate to System-2 Loop 2..K if either the explicit `escalate_loops` query,
        // `loop_continue` domain objective, or abstention triggers.
        let escalate_loops = query_scores.escalate_loops >= esc_thr
            || domain_scores.loop_continue >= esc_thr
            || summary.should_abstain;

        Ok(CalibratedDecisionOutput {
            probs: calibrated.as_slice().to_vec(),
            best_index: summary.best_index,
            confidence: summary.top1_prob,
            entropy_nats: summary.entropy_nats,
            should_abstain: summary.should_abstain,
            domain_scores,
            escalate_loops,
            query_scores,
            applied_temperature: calibrated.applied_temperature(),
        })
    }

    /// Serializes this `JevMoRDecisionHead` into a multi-tensor [`HeadBundle`] with
    /// `schema = "tv-compose-jev-v2"`.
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
            schema: TV_COMPOSE_JEV_SCHEMA_V2.to_string(),
            bundle_id: bundle_id.into(),
            base_content_sha256: base_content_sha256.into(),
            graph_semantic_digest: graph_semantic_digest.into(),
            observer_spec_digest: observer_spec_digest.into(),
            candidate_codec_version: 2,
            calibration_temp: self.calibration_temp,
            provenance: provenance.into(),
            tensors: vec![
                HeadTensorEntry {
                    name: "router.weight".to_string(),
                    shape: vec![NUM_JEV_DOMAIN_OBJECTIVES, self.hidden_dim],
                    values: self.router_weight.clone(),
                },
                HeadTensorEntry {
                    name: "router.bias".to_string(),
                    shape: vec![NUM_JEV_DOMAIN_OBJECTIVES],
                    values: self.router_bias.clone(),
                },
                HeadTensorEntry {
                    name: "experts.weight".to_string(),
                    shape: vec![NUM_JEV_DOMAIN_OBJECTIVES, self.action_dim, self.hidden_dim],
                    values: self.expert_proj.clone(),
                },
                HeadTensorEntry {
                    name: "experts.bias".to_string(),
                    shape: vec![NUM_JEV_DOMAIN_OBJECTIVES, self.action_dim],
                    values: self.expert_bias.clone(),
                },
                HeadTensorEntry {
                    name: "domains.weight".to_string(),
                    shape: vec![NUM_JEV_DOMAIN_OBJECTIVES, self.hidden_dim],
                    values: self.domain_weight.clone(),
                },
                HeadTensorEntry {
                    name: "domains.bias".to_string(),
                    shape: vec![NUM_JEV_DOMAIN_OBJECTIVES],
                    values: self.domain_bias.clone(),
                },
                HeadTensorEntry {
                    name: "queries.weight".to_string(),
                    shape: vec![NUM_BOUNDED_PREJUDGMENT_QUERIES, self.hidden_dim],
                    values: self.query_weight.clone(),
                },
                HeadTensorEntry {
                    name: "queries.bias".to_string(),
                    shape: vec![NUM_BOUNDED_PREJUDGMENT_QUERIES],
                    values: self.query_bias.clone(),
                },
                HeadTensorEntry {
                    name: "meta.params".to_string(),
                    shape: vec![3],
                    values: vec![
                        self.gate_temp,
                        self.act_min_confidence,
                        self.escalate_threshold,
                    ],
                },
            ],
            signature_hex: None,
        })
    }

    /// Reconstructs a validated [`JevMoRDecisionHead`] from a `tv-compose-jev-v2` [`HeadBundle`].
    pub fn from_head_bundle(bundle: &HeadBundle) -> CoreResult<Self> {
        if bundle.schema != TV_COMPOSE_JEV_SCHEMA_V2 {
            return Err(CoreError::InvalidLayout(
                "JevMoRDecisionHead requires tv-compose-jev-v2 HeadBundle schema",
            ));
        }
        let find = |name: &str| -> CoreResult<&HeadTensorEntry> {
            bundle
                .tensors
                .iter()
                .find(|t| t.name == name)
                .ok_or(CoreError::InvalidLayout(
                    "tv-compose-jev-v2 HeadBundle missing required tensor",
                ))
        };
        let rw = find("router.weight")?;
        let rb = find("router.bias")?;
        let ew = find("experts.weight")?;
        let eb = find("experts.bias")?;
        let dw = find("domains.weight")?;
        let db = find("domains.bias")?;
        let qw = find("queries.weight")?;
        let qb = find("queries.bias")?;
        if ew.shape.len() != 3 || ew.shape[0] != NUM_JEV_DOMAIN_OBJECTIVES {
            return Err(CoreError::InvalidLayout(
                "experts.weight must have shape [8, action_dim, hidden_dim]",
            ));
        }
        let action_dim = ew.shape[1];
        let hidden_dim = ew.shape[2];
        let (gate_temp, act_min_confidence, escalate_threshold) = bundle
            .tensors
            .iter()
            .find(|t| t.name == "meta.params")
            .filter(|t| t.values.len() >= 3)
            .map_or((1.0_f32, 0.5_f32, 0.5_f32), |t| {
                (t.values[0], t.values[1], t.values[2])
            });
        let head = Self {
            hidden_dim,
            action_dim,
            router_weight: rw.values.clone(),
            router_bias: rb.values.clone(),
            expert_proj: ew.values.clone(),
            expert_bias: eb.values.clone(),
            domain_weight: dw.values.clone(),
            domain_bias: db.values.clone(),
            query_weight: qw.values.clone(),
            query_bias: qb.values.clone(),
            calibration_temp: bundle.calibration_temp.max(1e-4),
            gate_temp,
            act_min_confidence,
            escalate_threshold,
        };
        head.validate()?;
        Ok(head)
    }
}

/// Deterministically embeds a candidate action label into a unit-norm `R^{action_dim}` vector.
#[must_use]
pub fn deterministic_action_embedding(label: &str, action_dim: usize) -> Vec<f32> {
    if action_dim == 0 {
        return Vec::new();
    }
    let mut v = vec![0.0_f32; action_dim];
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in label.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    let mut s = hash | 1;
    let mut norm_sq = 0.0_f64;
    for slot in &mut v {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let val = (((s >> 40) as i32) as f64 / 8_388_608.0_f64) - 1.0_f64;
        *slot = val as f32;
        norm_sq += val * val;
    }
    let inv = 1.0_f64 / norm_sq.sqrt().max(1e-12);
    for slot in &mut v {
        *slot = (f64::from(*slot) * inv) as f32;
    }
    v
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Loop-pass-aware zero-initialized gated writeback specification.
/// When `pass_only_once` is true, guarantees the writeback fires at most once for its target
/// [`WritebackSiteId`] (e.g., `pass = 1 -> 2` boundary), eliminating compounding across `K = 2..=5`.
#[derive(Clone, Debug, PartialEq)]
pub struct LoopPassAwareWriteback {
    pub writeback_id: String,
    pub site_id: WritebackSiteId,
    pub gate_scalar: f32,
    pub delta: Vec<f32>,
    pub pass_only_once: bool,
}

/// Per-step tracker enforcing `pass_only_once` non-compounding semantics for loop writebacks.
#[derive(Clone, Debug, Default)]
pub struct WritebackPassTracker {
    fired_ids: BTreeSet<String>,
}

impl WritebackPassTracker {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.fired_ids.clear();
    }

    #[must_use]
    pub fn has_fired(&self, writeback_id: &str) -> bool {
        self.fired_ids.contains(writeback_id)
    }

    /// Applies `wb` at `actual_site` via [`apply_validated_gated_writeback`] ONLY when
    /// `actual_site == wb.site_id` and (if `wb.pass_only_once`) `wb` has not yet fired.
    ///
    /// Returns `Ok(true)` if the site matched and was executed (even if `gate == 0.0`, which
    /// remains bit-exact identity), or `Ok(false)` if skipped due to site/pass mismatch or
    /// `pass_only_once` already satisfied.
    pub fn try_apply(
        &mut self,
        wb: &LoopPassAwareWriteback,
        hidden: &mut [f32],
        actual_site: &WritebackSiteId,
        gate_scale: f32,
    ) -> CoreResult<bool> {
        if actual_site != &wb.site_id {
            return Ok(false);
        }
        if wb.pass_only_once && self.fired_ids.contains(&wb.writeback_id) {
            return Ok(false);
        }
        let eff_gate = wb.gate_scalar * gate_scale;
        apply_validated_gated_writeback(hidden, &wb.delta, eff_gate, &wb.site_id, actual_site)?;
        if wb.pass_only_once {
            self.fired_ids.insert(wb.writeback_id.clone());
        }
        Ok(true)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn jev_mor_8_domain_calibration_abstention_and_single_temp_guard() {
        let mut head = JevMoRDecisionHead::try_new_zero_init(4, 3, 2.0, 0.70).unwrap();
        // Configure expert 2 (code_exec) to dominate when h[0] > 0.
        head.router_weight[JevDomainObjective::CodeExec.index() * 4] = 5.0;
        let base_e2 = JevDomainObjective::CodeExec.index() * 3 * 4;
        head.expert_proj[base_e2] = 1.0; // action_dim 0 <- h[0]
        head.expert_proj[base_e2 + 4 + 1] = 1.0; // action_dim 1 <- h[1]
        head.expert_proj[base_e2 + 8 + 2] = 1.0; // action_dim 2 <- h[2]

        // Domain probe: truthfulness high on h[3] > 0, loop_continue high on h[1] > 0.
        head.domain_weight[JevDomainObjective::Truthfulness.index() * 4 + 3] = 4.0;
        head.domain_weight[JevDomainObjective::LoopContinue.index() * 4 + 1] = 3.0;
        head.query_weight[5 * 4 + 1] = 3.0; // escalate_loops

        // Case A: confident reflex decision (h = [4.0, -2.0, 0.0, 2.0])
        let h_reflex = [4.0_f32, -2.0, 0.0, 2.0];
        let cands = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ];
        let out = head
            .prejudge_bounded(
                &h_reflex,
                &BoundedDecisionRequest {
                    candidate_embeddings: cands.clone(),
                    ..BoundedDecisionRequest::default()
                },
            )
            .unwrap();
        assert_eq!(out.best_index, 0);
        assert!(out.confidence > 0.70);
        assert!(!out.should_abstain);
        assert!(!out.escalate_loops);
        assert!(out.domain_scores.v_truthfulness() > 0.99);
        assert!(out.domain_scores.router_weights[JevDomainObjective::CodeExec.index()] > 0.99);
        assert_eq!(out.applied_temperature, 2.0);
        assert_eq!(out.domain_scores.to_map().len(), 8);

        // Verify single-temperature scaling matches exact manual softmax(raw / 2.0).
        let (raw, _) = head.score_candidates_raw(&h_reflex, &cands).unwrap();
        verify_single_temperature_calibration(&raw, &out.probs, 2.0).unwrap();
        assert!(verify_single_temperature_calibration(&raw, &out.probs, 4.0).is_err());

        // Case B: uncertain hidden state triggers abstention + escalate_loops = true!
        let h_ambig = [0.1_f32, 0.1, 0.0, 0.0];
        let out_ambig = head
            .prejudge_bounded(
                &h_ambig,
                &BoundedDecisionRequest {
                    candidate_embeddings: cands,
                    ..BoundedDecisionRequest::default()
                },
            )
            .unwrap();
        assert!(out_ambig.should_abstain);
        assert!(out_ambig.escalate_loops);

        // HeadBundle round-trip
        let bundle = head
            .to_head_bundle(
                "jev-mor-1",
                "a".repeat(64),
                "b".repeat(64),
                "c".repeat(64),
                "test",
            )
            .unwrap();
        assert_eq!(bundle.schema, TV_COMPOSE_JEV_SCHEMA_V2);
        let decoded = JevMoRDecisionHead::from_head_bundle(&bundle).unwrap();
        assert_eq!(decoded, head);
    }

    #[test]
    fn loop_pass_aware_writeback_no_compounding_and_zero_gate_bit_exact() {
        let site_p1 = WritebackSiteId {
            layer: 6,
            pass: 1,
            site_name: "loop.pass_end".to_string(),
        };
        let wb_zero = LoopPassAwareWriteback {
            writeback_id: "wb.zero".to_string(),
            site_id: site_p1.clone(),
            gate_scalar: 0.0,
            delta: vec![3.0, -5.0, 7.0, 11.0],
            pass_only_once: true,
        };
        let orig = vec![1.0_f32, -0.0, 2.5, -4.25];
        let mut h_zero = orig.clone();
        let mut tracker = WritebackPassTracker::new();
        assert!(
            tracker
                .try_apply(&wb_zero, &mut h_zero, &site_p1, 1.0)
                .unwrap()
        );
        assert_eq!(
            h_zero.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            orig.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let wb_once = LoopPassAwareWriteback {
            writeback_id: "wb.p1_boundary".to_string(),
            site_id: site_p1.clone(),
            gate_scalar: 0.5,
            delta: vec![2.0, 4.0, -2.0, 0.0],
            pass_only_once: true,
        };
        let mut h = vec![1.0_f32, 1.0, 1.0, 1.0];
        let mut t2 = WritebackPassTracker::new();
        // Fires on pass=1
        assert!(t2.try_apply(&wb_once, &mut h, &site_p1, 1.0).unwrap());
        assert_eq!(h, vec![2.0, 3.0, 0.0, 1.0]);
        // Duplicate attempt on pass=1 AND passes 2..=5 MUST NOT compound!
        assert!(!t2.try_apply(&wb_once, &mut h, &site_p1, 1.0).unwrap());
        for p in 2..=5 {
            let site_pk = WritebackSiteId {
                layer: 6,
                pass: p,
                site_name: "loop.pass_end".to_string(),
            };
            assert!(!t2.try_apply(&wb_once, &mut h, &site_pk, 1.0).unwrap());
        }
        assert_eq!(h, vec![2.0, 3.0, 0.0, 1.0]);
    }
}

//! Pre-inference cost controller selecting among compiled legal subnet configurations
//! using strictly pre-inference observable signals (`B1.07`).
//!
//! Compares [`StaticPolicy`], [`RuleBasedPolicy`], and [`LearnedLinearPolicy`] under identical
//! task workloads and latency/memory caps with a mandatory verified `fallback_subnet_id` on
//! timeout or constraint breach, while strictly rejecting post-inference / future signal leakage.

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_model_ir::SubnetConfig;

/// Provenance boundary enforcing that cost controllers NEVER read post-inference / future signals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SignalScope {
    PreInferenceObservable,
    PostInferenceForbidden,
}

/// Feature descriptor audited before a policy is allowed to run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PolicySignalDescriptor {
    pub name: String,
    pub scope: SignalScope,
}

const FORBIDDEN_POST_INFER_TOKENS: [&str; 12] = [
    "post_infer",
    "future_",
    "generated_",
    "output_tokens",
    "actual_latency",
    "actual_memory",
    "oracle_",
    "verifier_score",
    "target_answer",
    "hidden_activation",
    "router_entropy_live",
    "sampled_logits",
];

fn is_forbidden_signal_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    FORBIDDEN_POST_INFER_TOKENS
        .iter()
        .any(|tok| lower.contains(tok))
}

/// Strictly pre-inference observable request signals (`B1.07`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreInferenceSignals {
    pub prompt_tokens: usize,
    pub requested_max_tokens: usize,
    pub latency_budget_ms: u64,
    pub memory_budget_bytes: u64,
    pub domain_hint_pre_infer: String,
    /// Optional declared signal names audited to reject any post-inference / future signal leakage.
    pub declared_signal_names: Vec<String>,
}

impl PreInferenceSignals {
    /// Verifies that all signals are strictly valid pre-inference observables.
    pub fn validate_pre_inference_only(&self) -> CoreResult<()> {
        if self.prompt_tokens == 0 {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                "",
                Some("cost_controller".to_string()),
                Some("prompt_tokens".to_string()),
                ">= 1",
                "0",
                "prompt_tokens must be positive",
            )));
        }
        if self.latency_budget_ms == 0 || self.memory_budget_bytes == 0 {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::BudgetExceeded,
                "",
                Some("cost_controller".to_string()),
                Some("budget".to_string()),
                "positive latency_budget_ms and memory_budget_bytes",
                format!(
                    "latency_ms={} memory_bytes={}",
                    self.latency_budget_ms, self.memory_budget_bytes
                ),
                "specify positive latency and memory caps",
            )));
        }
        if is_forbidden_signal_name(&self.domain_hint_pre_infer) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                "",
                Some("cost_controller".to_string()),
                Some("domain_hint_pre_infer".to_string()),
                "strictly pre-inference observable domain hint",
                &self.domain_hint_pre_infer,
                "forbid post-inference or future signals in pre-inference cost controller",
            )));
        }
        for sig in &self.declared_signal_names {
            if is_forbidden_signal_name(sig) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    "",
                    Some("cost_controller".to_string()),
                    Some(sig.clone()),
                    "pre-inference observable signal only",
                    format!("post-inference/future signal `{sig}`"),
                    "remove post-inference or future signals from cost controller inputs",
                )));
            }
        }
        Ok(())
    }
}

/// Compiled legal subnet profile registered in [`CostController`].
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledSubnetProfile {
    pub subnet: SubnetConfig,
    pub base_latency_ms: u64,
    pub per_prompt_token_us: u64,
    pub per_decode_token_us: u64,
    pub expected_quality_score: f64,
    pub preferred_domains: Vec<String>,
}

impl CompiledSubnetProfile {
    /// Deterministic pre-inference latency estimate in milliseconds (rounded up to 1 ms ceiling).
    #[must_use]
    pub fn estimate_latency_ms(&self, prompt_tokens: usize, requested_max_tokens: usize) -> u64 {
        let prompt_us = (prompt_tokens as u64).saturating_mul(self.per_prompt_token_us);
        let decode_us = (requested_max_tokens as u64).saturating_mul(self.per_decode_token_us);
        let total_us = prompt_us.saturating_add(decode_us);
        let extra_ms = total_us.div_ceil(1_000);
        self.base_latency_ms.saturating_add(extra_ms)
    }

    /// Returns whether this compiled subnet satisfies both latency and memory caps for `signals`.
    #[must_use]
    pub fn fits_budget(&self, signals: &PreInferenceSignals) -> bool {
        let est_ms = self.estimate_latency_ms(signals.prompt_tokens, signals.requested_max_tokens);
        est_ms <= signals.latency_budget_ms
            && self.subnet.estimated_memory_bytes <= signals.memory_budget_bytes
    }

    /// Validates this compiled subnet against hard latency/memory budgets, returning
    /// `ComposeErrorCode::BudgetExceeded` on breach.
    pub fn verify_within_budget(&self, signals: &PreInferenceSignals) -> CoreResult<u64> {
        let est_ms = self.estimate_latency_ms(signals.prompt_tokens, signals.requested_max_tokens);
        if est_ms > signals.latency_budget_ms {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::BudgetExceeded,
                self.subnet.key.canonical_digest(),
                Some(self.subnet.subnet_id.clone()),
                Some("latency_budget_ms".to_string()),
                format!("<= {} ms", signals.latency_budget_ms),
                format!("{est_ms} ms"),
                "select a faster compiled subnet or relax latency_budget_ms",
            )));
        }
        if self.subnet.estimated_memory_bytes > signals.memory_budget_bytes {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::BudgetExceeded,
                self.subnet.key.canonical_digest(),
                Some(self.subnet.subnet_id.clone()),
                Some("memory_budget_bytes".to_string()),
                format!("<= {} bytes", signals.memory_budget_bytes),
                format!("{} bytes", self.subnet.estimated_memory_bytes),
                "select a smaller compiled subnet or raise memory_budget_bytes",
            )));
        }
        Ok(est_ms)
    }
}

/// Static fixed-subnet baseline policy (`B1.07`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticPolicy {
    pub fixed_subnet_id: String,
}

/// Deterministic rule-based pre-inference routing policy (`B1.07`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuleBasedPolicy {
    pub short_prompt_max_tokens: usize,
    pub tight_latency_ms: u64,
    pub fast_subnet_id: String,
    pub balanced_subnet_id: String,
    pub quality_subnet_id: String,
}

/// Linear feature weights restricted exclusively to pre-inference observable signals (`B1.07`).
#[derive(Clone, Debug, PartialEq)]
pub struct LearnedLinearPolicy {
    pub w_quality: f64,
    pub w_latency_ratio: f64,
    pub w_memory_ratio: f64,
    pub w_domain_match: f64,
    pub w_prompt_scale: f64,
    pub w_decode_scale: f64,
    pub bias: f64,
    /// Declared input signals inspected by this policy; every entry MUST be `PreInferenceObservable`.
    pub signal_descriptors: Vec<PolicySignalDescriptor>,
}

impl LearnedLinearPolicy {
    /// Returns a standard pre-inference linear policy with verified signal descriptors.
    #[must_use]
    pub fn default_pre_infer() -> Self {
        Self {
            w_quality: 3.0,
            w_latency_ratio: -1.2,
            w_memory_ratio: -0.6,
            w_domain_match: 0.9,
            w_prompt_scale: -0.15,
            w_decode_scale: -0.10,
            bias: 0.0,
            signal_descriptors: vec![
                PolicySignalDescriptor {
                    name: "prompt_tokens".to_string(),
                    scope: SignalScope::PreInferenceObservable,
                },
                PolicySignalDescriptor {
                    name: "requested_max_tokens".to_string(),
                    scope: SignalScope::PreInferenceObservable,
                },
                PolicySignalDescriptor {
                    name: "latency_budget_ms".to_string(),
                    scope: SignalScope::PreInferenceObservable,
                },
                PolicySignalDescriptor {
                    name: "memory_budget_bytes".to_string(),
                    scope: SignalScope::PreInferenceObservable,
                },
                PolicySignalDescriptor {
                    name: "domain_hint_pre_infer".to_string(),
                    scope: SignalScope::PreInferenceObservable,
                },
            ],
        }
    }

    fn validate(&self) -> CoreResult<()> {
        let weights = [
            self.w_quality,
            self.w_latency_ratio,
            self.w_memory_ratio,
            self.w_domain_match,
            self.w_prompt_scale,
            self.w_decode_scale,
            self.bias,
        ];
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(CoreError::NumericalFault(
                "LearnedLinearPolicy contains non-finite weight",
            ));
        }
        for desc in &self.signal_descriptors {
            if desc.scope == SignalScope::PostInferenceForbidden
                || is_forbidden_signal_name(&desc.name)
            {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    "",
                    Some("LearnedLinearPolicy".to_string()),
                    Some(desc.name.clone()),
                    "SignalScope::PreInferenceObservable signal",
                    format!("{:?} ({})", desc.scope, desc.name),
                    "cost controller policies cannot read post-inference or future signals",
                )));
            }
        }
        Ok(())
    }

    fn score(&self, profile: &CompiledSubnetProfile, signals: &PreInferenceSignals) -> f64 {
        let est_ms =
            profile.estimate_latency_ms(signals.prompt_tokens, signals.requested_max_tokens);
        let lat_ratio = (est_ms as f64) / (signals.latency_budget_ms.max(1) as f64);
        let mem_ratio = (profile.subnet.estimated_memory_bytes as f64)
            / (signals.memory_budget_bytes.max(1) as f64);
        let domain_match = if profile
            .preferred_domains
            .iter()
            .any(|d| d.eq_ignore_ascii_case(&signals.domain_hint_pre_infer))
        {
            1.0
        } else {
            0.0
        };
        let prompt_norm = (signals.prompt_tokens as f64 / 4096.0).min(4.0);
        let decode_norm = (signals.requested_max_tokens as f64 / 1024.0).min(4.0);

        self.bias
            + self.w_quality * profile.expected_quality_score
            + self.w_latency_ratio * lat_ratio
            + self.w_memory_ratio * mem_ratio
            + self.w_domain_match * domain_match
            + self.w_prompt_scale * prompt_norm * lat_ratio
            + self.w_decode_scale * decode_norm * lat_ratio
    }
}

/// Supported pre-inference subnet selection policy (`B1.07`).
#[derive(Clone, Debug, PartialEq)]
pub enum CostPolicy {
    Static(StaticPolicy),
    RuleBased(RuleBasedPolicy),
    LearnedLinear(LearnedLinearPolicy),
}

/// Decision emitted by [`CostController::select`].
#[derive(Clone, Debug, PartialEq)]
pub struct CostDecision {
    pub selected_subnet_id: String,
    pub canonical_key_digest: String,
    pub estimated_latency_ms: u64,
    pub estimated_memory_bytes: u64,
    pub expected_quality_score: f64,
    pub used_fallback: bool,
    pub fallback_reason: Option<String>,
}

/// Aggregate comparison metrics produced by [`compare_cost_policies`].
#[derive(Clone, Debug, PartialEq)]
pub struct PolicyComparisonReport {
    pub policy_name: String,
    pub decisions: Vec<CostDecision>,
    pub mean_estimated_latency_ms: f64,
    pub mean_estimated_memory_bytes: f64,
    pub mean_expected_quality: f64,
    pub fallback_count: usize,
}

/// Pre-inference cost controller choosing strictly among compiled legal subnets with verified
/// deterministic fallback (`B1.07`).
#[derive(Clone, Debug)]
pub struct CostController {
    profiles: BTreeMap<String, CompiledSubnetProfile>,
    ordered_ids: Vec<String>,
    fallback_subnet_id: String,
    policy: CostPolicy,
    max_decision_budget_ms: u64,
}

impl CostController {
    /// Validates and constructs a [`CostController`].
    ///
    /// Strictly rejects:
    /// - empty compiled subnet sets or duplicate subnet IDs,
    /// - missing or uncompiled `fallback_subnet_id`,
    /// - policies referencing unknown subnets or post-inference signals,
    /// - zero `max_decision_budget_ms`.
    pub fn new(
        compiled_subnets: Vec<CompiledSubnetProfile>,
        fallback_subnet_id: impl Into<String>,
        policy: CostPolicy,
        max_decision_budget_ms: u64,
    ) -> CoreResult<Self> {
        if compiled_subnets.is_empty() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                "",
                Some("CostController".to_string()),
                Some("compiled_subnets".to_string()),
                ">= 1 compiled legal subnet profile",
                "0 profiles",
                "compile at least one legal subnet before creating CostController",
            )));
        }
        if max_decision_budget_ms == 0 {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::BudgetExceeded,
                "",
                Some("CostController".to_string()),
                Some("max_decision_budget_ms".to_string()),
                ">= 1 ms",
                "0 ms",
                "provide positive controller decision timeout budget",
            )));
        }
        let mut profiles = BTreeMap::new();
        let mut ordered_ids = Vec::with_capacity(compiled_subnets.len());
        for p in compiled_subnets {
            if p.subnet.subnet_id.trim().is_empty() || !p.expected_quality_score.is_finite() {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    "",
                    Some("CostController".to_string()),
                    Some("subnet_profile".to_string()),
                    "non-empty subnet_id and finite expected_quality_score",
                    format!("{:?}", p.subnet.subnet_id),
                    "provide valid compiled subnet metadata",
                )));
            }
            if profiles
                .insert(p.subnet.subnet_id.clone(), p.clone())
                .is_some()
            {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    "",
                    Some(p.subnet.subnet_id.clone()),
                    Some("subnet_id".to_string()),
                    "unique compiled subnet_id",
                    &p.subnet.subnet_id,
                    "deduplicate compiled subnet profiles",
                )));
            }
            ordered_ids.push(p.subnet.subnet_id);
        }

        let fallback_subnet_id = fallback_subnet_id.into();
        if fallback_subnet_id.trim().is_empty() || !profiles.contains_key(&fallback_subnet_id) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                "",
                Some("CostController".to_string()),
                Some("fallback_subnet_id".to_string()),
                "verified compiled subnet_id present in compiled_subnets",
                if fallback_subnet_id.is_empty() {
                    "<missing>"
                } else {
                    &fallback_subnet_id
                },
                "CostController REQUIRES a verified compiled fallback_subnet_id",
            )));
        }

        match &policy {
            CostPolicy::Static(st) => {
                if !profiles.contains_key(&st.fixed_subnet_id) {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::ValueUnknown,
                        "",
                        Some("StaticPolicy".to_string()),
                        Some(st.fixed_subnet_id.clone()),
                        "compiled subnet_id",
                        &st.fixed_subnet_id,
                        "StaticPolicy must reference a compiled legal subnet",
                    )));
                }
            }
            CostPolicy::RuleBased(rb) => {
                for sid in [
                    &rb.fast_subnet_id,
                    &rb.balanced_subnet_id,
                    &rb.quality_subnet_id,
                ] {
                    if !profiles.contains_key(sid) {
                        return Err(CoreError::compose(ComposeDiagnostic::new(
                            ComposeErrorCode::ValueUnknown,
                            "",
                            Some("RuleBasedPolicy".to_string()),
                            Some(sid.clone()),
                            "compiled subnet_id",
                            sid,
                            "RuleBasedPolicy must reference compiled legal subnets only",
                        )));
                    }
                }
            }
            CostPolicy::LearnedLinear(ll) => {
                ll.validate()?;
            }
        }

        Ok(Self {
            profiles,
            ordered_ids,
            fallback_subnet_id,
            policy,
            max_decision_budget_ms,
        })
    }

    #[must_use]
    pub fn fallback_subnet_id(&self) -> &str {
        &self.fallback_subnet_id
    }

    /// Validates an explicit subnet choice against `signals`, rejecting any latency or memory
    /// cap breach fail-closed with [`ComposeErrorCode::BudgetExceeded`].
    pub fn validate_candidate_for_budget(
        &self,
        subnet_id: &str,
        signals: &PreInferenceSignals,
    ) -> CoreResult<CostDecision> {
        signals.validate_pre_inference_only()?;
        let profile = self.profiles.get(subnet_id).ok_or_else(|| {
            CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                "",
                Some("CostController".to_string()),
                Some(subnet_id.to_string()),
                "compiled legal subnet_id",
                subnet_id,
                "only compiled legal subnets may be selected",
            ))
        })?;
        let est_ms = profile.verify_within_budget(signals)?;
        Ok(CostDecision {
            selected_subnet_id: profile.subnet.subnet_id.clone(),
            canonical_key_digest: profile.subnet.key.canonical_digest(),
            estimated_latency_ms: est_ms,
            estimated_memory_bytes: profile.subnet.estimated_memory_bytes,
            expected_quality_score: profile.expected_quality_score,
            used_fallback: false,
            fallback_reason: None,
        })
    }

    /// Selects a compiled legal subnet using ONLY pre-inference `signals`.
    ///
    /// - If `observed_decision_time_ms > max_decision_budget_ms`, immediately switches to
    ///   `fallback_subnet_id` (and rejects with `BudgetExceeded` if even fallback breaches caps).
    /// - If the policy's preferred subnet exceeds latency/memory caps, deterministically falls
    ///   back to `fallback_subnet_id` if legal, or rejects with `BudgetExceeded` if no legal
    ///   configuration fits the budget!
    pub fn select(
        &self,
        signals: &PreInferenceSignals,
        observed_decision_time_ms: u64,
    ) -> CoreResult<CostDecision> {
        signals.validate_pre_inference_only()?;

        let fallback_profile = self
            .profiles
            .get(&self.fallback_subnet_id)
            .ok_or(CoreError::Config("verified fallback_subnet_id missing"))?;

        // 1. Controller timeout triggers deterministic verified fallback!
        if observed_decision_time_ms > self.max_decision_budget_ms {
            let est_ms = fallback_profile.verify_within_budget(signals)?;
            return Ok(CostDecision {
                selected_subnet_id: fallback_profile.subnet.subnet_id.clone(),
                canonical_key_digest: fallback_profile.subnet.key.canonical_digest(),
                estimated_latency_ms: est_ms,
                estimated_memory_bytes: fallback_profile.subnet.estimated_memory_bytes,
                expected_quality_score: fallback_profile.expected_quality_score,
                used_fallback: true,
                fallback_reason: Some(format!(
                    "controller_timeout:{}>{}ms",
                    observed_decision_time_ms, self.max_decision_budget_ms
                )),
            });
        }

        // 2. Evaluate configured policy over strictly pre-inference signals.
        let chosen_id: Option<String> = match &self.policy {
            CostPolicy::Static(st) => Some(st.fixed_subnet_id.clone()),
            CostPolicy::RuleBased(rb) => {
                let candidate_id = if signals.latency_budget_ms <= rb.tight_latency_ms {
                    &rb.fast_subnet_id
                } else if signals.prompt_tokens <= rb.short_prompt_max_tokens
                    && self
                        .profiles
                        .get(&rb.quality_subnet_id)
                        .is_some_and(|p| p.fits_budget(signals))
                {
                    &rb.quality_subnet_id
                } else if self
                    .profiles
                    .get(&rb.balanced_subnet_id)
                    .is_some_and(|p| p.fits_budget(signals))
                {
                    &rb.balanced_subnet_id
                } else {
                    &rb.fast_subnet_id
                };
                Some(candidate_id.clone())
            }
            CostPolicy::LearnedLinear(ll) => {
                let mut best: Option<(f64, &str)> = None;
                for id in &self.ordered_ids {
                    if let Some(p) = self.profiles.get(id) {
                        if !p.fits_budget(signals) {
                            continue;
                        }
                        let s = ll.score(p, signals);
                        let is_better = match best {
                            None => true,
                            Some((best_s, best_id)) => {
                                s > best_s
                                    || ((s - best_s).abs() <= f64::EPSILON && id.as_str() < best_id)
                            }
                        };
                        if is_better {
                            best = Some((s, id.as_str()));
                        }
                    }
                }
                best.map(|(_, id)| id.to_string())
            }
        };

        if let Some(cid) = chosen_id {
            if let Some(p) = self.profiles.get(&cid) {
                if let Ok(est_ms) = p.verify_within_budget(signals) {
                    return Ok(CostDecision {
                        selected_subnet_id: p.subnet.subnet_id.clone(),
                        canonical_key_digest: p.subnet.key.canonical_digest(),
                        estimated_latency_ms: est_ms,
                        estimated_memory_bytes: p.subnet.estimated_memory_bytes,
                        expected_quality_score: p.expected_quality_score,
                        used_fallback: false,
                        fallback_reason: None,
                    });
                }
            }
        }

        // 3. Constraint breach fallback: verify fallback fits; otherwise fail closed with BudgetExceeded!
        let est_ms = fallback_profile.verify_within_budget(signals)?;
        Ok(CostDecision {
            selected_subnet_id: fallback_profile.subnet.subnet_id.clone(),
            canonical_key_digest: fallback_profile.subnet.key.canonical_digest(),
            estimated_latency_ms: est_ms,
            estimated_memory_bytes: fallback_profile.subnet.estimated_memory_bytes,
            expected_quality_score: fallback_profile.expected_quality_score,
            used_fallback: true,
            fallback_reason: Some("constraint_breach_fallback".to_string()),
        })
    }
}

/// Evaluates multiple policies (`Static`, `RuleBased`, `LearnedLinear`) on the EXACT same
/// compiled legal subnets and pre-inference workload for fair apples-to-apples comparison (`B1.07`).
pub fn compare_cost_policies(
    compiled_subnets: &[CompiledSubnetProfile],
    fallback_subnet_id: &str,
    policies: &[(&str, CostPolicy)],
    workload: &[PreInferenceSignals],
    max_decision_budget_ms: u64,
) -> CoreResult<Vec<PolicyComparisonReport>> {
    if workload.is_empty() {
        return Err(CoreError::Config(
            "compare_cost_policies requires non-empty workload",
        ));
    }
    let mut seen_names = BTreeSet::new();
    let mut reports = Vec::with_capacity(policies.len());
    for (name, policy) in policies {
        if !seen_names.insert(*name) {
            return Err(CoreError::Config("duplicate policy name in comparison"));
        }
        let ctrl = CostController::new(
            compiled_subnets.to_vec(),
            fallback_subnet_id,
            policy.clone(),
            max_decision_budget_ms,
        )?;
        let mut decisions = Vec::with_capacity(workload.len());
        let mut sum_lat = 0.0_f64;
        let mut sum_mem = 0.0_f64;
        let mut sum_qual = 0.0_f64;
        let mut fallback_count = 0_usize;
        for sig in workload {
            let dec = ctrl.select(sig, 1)?;
            sum_lat += dec.estimated_latency_ms as f64;
            sum_mem += dec.estimated_memory_bytes as f64;
            sum_qual += dec.expected_quality_score;
            if dec.used_fallback {
                fallback_count += 1;
            }
            decisions.push(dec);
        }
        let n = workload.len() as f64;
        reports.push(PolicyComparisonReport {
            policy_name: (*name).to_string(),
            decisions,
            mean_estimated_latency_ms: sum_lat / n,
            mean_estimated_memory_bytes: sum_mem / n,
            mean_expected_quality: sum_qual / n,
            fallback_count,
        });
    }
    Ok(reports)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_model_ir::CanonicalSubnetKey;

    #[allow(clippy::too_many_arguments)]
    fn make_subnet_profile(
        id: &str,
        expert_ids: Vec<usize>,
        mem_bytes: u64,
        base_ms: u64,
        prompt_us: u64,
        decode_us: u64,
        quality: f64,
        domains: &[&str],
    ) -> CompiledSubnetProfile {
        let key =
            CanonicalSubnetKey::new(BTreeMap::from([(0, expert_ids)]), BTreeMap::from([(0, 64)]))
                .unwrap();
        CompiledSubnetProfile {
            subnet: SubnetConfig {
                subnet_id: id.to_string(),
                key,
                active_shared_edges: vec!["shared.0".to_string()],
                estimated_memory_bytes: mem_bytes,
                state_protocol: "full_kv".to_string(),
            },
            base_latency_ms: base_ms,
            per_prompt_token_us: prompt_us,
            per_decode_token_us: decode_us,
            expected_quality_score: quality,
            preferred_domains: domains.iter().map(|s| (*s).to_string()).collect(),
        }
    }

    fn sample_profiles() -> Vec<CompiledSubnetProfile> {
        vec![
            make_subnet_profile(
                "subnet-fast",
                vec![0, 1],
                512 * 1024 * 1024,
                5,
                10,
                50,
                0.78,
                &["triage", "short"],
            ),
            make_subnet_profile(
                "subnet-balanced",
                vec![0, 1, 2, 3],
                1024 * 1024 * 1024,
                12,
                25,
                120,
                0.89,
                &["code", "general"],
            ),
            make_subnet_profile(
                "subnet-quality",
                vec![0, 1, 2, 3, 4, 5],
                2048 * 1024 * 1024,
                25,
                60,
                260,
                0.96,
                &["reasoning", "security_audit"],
            ),
        ]
    }

    #[test]
    fn t_b1_07_pos() {
        let profiles = sample_profiles();
        let workload = vec![
            PreInferenceSignals {
                prompt_tokens: 128,
                requested_max_tokens: 64,
                latency_budget_ms: 20,
                memory_budget_bytes: 1024 * 1024 * 1024,
                domain_hint_pre_infer: "triage".to_string(),
                declared_signal_names: vec!["prompt_tokens".to_string()],
            },
            PreInferenceSignals {
                prompt_tokens: 512,
                requested_max_tokens: 128,
                latency_budget_ms: 80,
                memory_budget_bytes: 1536 * 1024 * 1024,
                domain_hint_pre_infer: "code".to_string(),
                declared_signal_names: vec!["domain_hint_pre_infer".to_string()],
            },
            PreInferenceSignals {
                prompt_tokens: 256,
                requested_max_tokens: 128,
                latency_budget_ms: 150,
                memory_budget_bytes: 4096 * 1024 * 1024,
                domain_hint_pre_infer: "reasoning".to_string(),
                declared_signal_names: vec!["latency_budget_ms".to_string()],
            },
        ];

        let policies = vec![
            (
                "static",
                CostPolicy::Static(StaticPolicy {
                    fixed_subnet_id: "subnet-balanced".to_string(),
                }),
            ),
            (
                "rule_based",
                CostPolicy::RuleBased(RuleBasedPolicy {
                    short_prompt_max_tokens: 300,
                    tight_latency_ms: 30,
                    fast_subnet_id: "subnet-fast".to_string(),
                    balanced_subnet_id: "subnet-balanced".to_string(),
                    quality_subnet_id: "subnet-quality".to_string(),
                }),
            ),
            (
                "learned_linear",
                CostPolicy::LearnedLinear(LearnedLinearPolicy::default_pre_infer()),
            ),
        ];

        let reports =
            compare_cost_policies(&profiles, "subnet-fast", &policies, &workload, 5).unwrap();
        assert_eq!(reports.len(), 3);

        // Verify every chosen subnet across all 3 policies respects latency & memory budgets!
        for rep in &reports {
            assert_eq!(rep.decisions.len(), workload.len());
            for (dec, sig) in rep.decisions.iter().zip(workload.iter()) {
                assert!(dec.estimated_latency_ms <= sig.latency_budget_ms);
                assert!(dec.estimated_memory_bytes <= sig.memory_budget_bytes);
            }
        }
        // Static policy fell back to `subnet-fast` on tight 20ms task, kept balanced on others.
        assert_eq!(reports[0].fallback_count, 1);
        assert_eq!(reports[0].decisions[0].selected_subnet_id, "subnet-fast");
        assert!(reports[0].decisions[0].used_fallback);

        // RuleBased & LearnedLinear adapt dynamically without falling back, achieving higher quality!
        assert_eq!(reports[1].fallback_count, 0);
        assert_eq!(reports[1].decisions[0].selected_subnet_id, "subnet-fast");
        assert_eq!(
            reports[1].decisions[1].selected_subnet_id,
            "subnet-balanced"
        );
        assert_eq!(reports[1].decisions[2].selected_subnet_id, "subnet-quality");
        assert!(reports[2].mean_expected_quality >= reports[0].mean_expected_quality);

        // Controller timeout deterministically routes to verified `fallback_subnet_id`!
        let ctrl = CostController::new(
            profiles,
            "subnet-fast",
            CostPolicy::LearnedLinear(LearnedLinearPolicy::default_pre_infer()),
            5,
        )
        .unwrap();
        let timeout_dec = ctrl.select(&workload[2], 12).unwrap();
        assert!(timeout_dec.used_fallback);
        assert_eq!(timeout_dec.selected_subnet_id, "subnet-fast");
        assert!(
            timeout_dec
                .fallback_reason
                .as_deref()
                .is_some_and(|r| r.contains("controller_timeout"))
        );
    }

    #[test]
    fn t_b1_07_neg() {
        let profiles = sample_profiles();

        // 1. Missing / uncompiled fallback_subnet_id rejected!
        assert_eq!(
            CostController::new(
                profiles.clone(),
                "nonexistent-fallback",
                CostPolicy::LearnedLinear(LearnedLinearPolicy::default_pre_infer()),
                5,
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::ValueUnknown)
        );

        // 2. Policy declaring a post-inference / future signal rejected!
        let mut leaky_policy = LearnedLinearPolicy::default_pre_infer();
        leaky_policy
            .signal_descriptors
            .push(PolicySignalDescriptor {
                name: "future_output_tokens".to_string(),
                scope: SignalScope::PostInferenceForbidden,
            });
        assert_eq!(
            CostController::new(
                profiles.clone(),
                "subnet-fast",
                CostPolicy::LearnedLinear(leaky_policy),
                5,
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::PortSemantics)
        );

        let ctrl = CostController::new(
            profiles,
            "subnet-fast",
            CostPolicy::LearnedLinear(LearnedLinearPolicy::default_pre_infer()),
            5,
        )
        .unwrap();

        // 3. Request carrying post-inference / future signal rejected!
        let leaky_signals = PreInferenceSignals {
            prompt_tokens: 128,
            requested_max_tokens: 64,
            latency_budget_ms: 100,
            memory_budget_bytes: 4096 * 1024 * 1024,
            domain_hint_pre_infer: "code".to_string(),
            declared_signal_names: vec!["post_infer_router_entropy".to_string()],
        };
        assert_eq!(
            ctrl.select(&leaky_signals, 1).unwrap_err().compose_code(),
            Some(ComposeErrorCode::PortSemantics)
        );

        // 4. Configuration violating latency cap rejected with BudgetExceeded!
        let tight_latency = PreInferenceSignals {
            prompt_tokens: 2048,
            requested_max_tokens: 512,
            latency_budget_ms: 2, // impossible even for fastest compiled fallback
            memory_budget_bytes: 4096 * 1024 * 1024,
            domain_hint_pre_infer: "code".to_string(),
            declared_signal_names: Vec::new(),
        };
        assert_eq!(
            ctrl.select(&tight_latency, 1).unwrap_err().compose_code(),
            Some(ComposeErrorCode::BudgetExceeded)
        );
        assert_eq!(
            ctrl.validate_candidate_for_budget("subnet-quality", &tight_latency)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BudgetExceeded)
        );

        // 5. Configuration violating memory cap rejected with BudgetExceeded!
        let tight_memory = PreInferenceSignals {
            prompt_tokens: 64,
            requested_max_tokens: 16,
            latency_budget_ms: 500,
            memory_budget_bytes: 64 * 1024 * 1024, // < 512 MiB smallest compiled subnet
            domain_hint_pre_infer: "code".to_string(),
            declared_signal_names: Vec::new(),
        };
        assert_eq!(
            ctrl.select(&tight_memory, 1).unwrap_err().compose_code(),
            Some(ComposeErrorCode::BudgetExceeded)
        );
    }
}

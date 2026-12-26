//! In-graph dynamic compute router [`RoutePolicyHead`] and mixed-request [`RouteBucketBatcher`]
//! (`D09`, `§5.1–§5.3`, `§6.2`, `C08`, `C11`).
//!
//! - Evaluates `G_r = E[Q_r - Q_direct] - lambda_compute * delta_cost_r - rho * delta_risk_r`
//!   strictly over the legal `ComputeRoute` intersection and remaining latency budget
//!   (`queue_wait_ms + p95_incremental_ms + reserve_ms <= remaining_budget_ms`).
//! - Never reads uncomputed JAM outputs or future execution latencies (`§5.2`).
//! - Never deducts action/compute cost twice when `Q_r` already includes net utility (`C11`).
//! - Restricts post-forecast second gate strictly to `{Direct (select), Text, Abstain}` (`§5.2`).
//! - Pure-function paired counterfactual backward (`loss_and_grads_paired_pure`) masking unmeasured
//!   routes, supporting tied-optimal route target distributions, and never differentiating `argmax`.
//! - [`RouteBucketBatcher`] groups requests by 7-tuple bucket key, splits at route branch points,
//!   isolates mid-stream cancellations & stale callbacks, and restores exact `action_id` row order (`C08`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ir::{
    ActionScoreRowV1, ComputeRoute, HeadBundle, HeadTensorEntry, RouteCaps, RoutePlan,
    TV_NATIVE_ROUTER_HEAD_SCHEMA_V1,
};

use crate::choice_calibration::canonical_k_bucket;

pub const NUM_COMPUTE_ROUTES: usize = 7;
pub const NUM_ROUTE_SCALAR_FEATURES: usize = 8;

pub const ALL_COMPUTE_ROUTES: [ComputeRoute; NUM_COMPUTE_ROUTES] = [
    ComputeRoute::Direct,
    ComputeRoute::Linear,
    ComputeRoute::Jam,
    ComputeRoute::ContinueTrunk,
    ComputeRoute::Text,
    ComputeRoute::Clarify,
    ComputeRoute::Abstain,
];

#[must_use]
pub const fn route_to_index(route: ComputeRoute) -> usize {
    match route {
        ComputeRoute::Direct => 0,
        ComputeRoute::Linear => 1,
        ComputeRoute::Jam => 2,
        ComputeRoute::ContinueTrunk => 3,
        ComputeRoute::Text => 4,
        ComputeRoute::Clarify => 5,
        ComputeRoute::Abstain => 6,
    }
}

/// Offline-frozen per-device route cost & risk delta entry (`§5.2`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RouteCostEntry {
    pub p95_incremental_ms: u64,
    pub delta_compute_cost: f32,
    pub delta_risk: f32,
}

/// Offline-frozen per-device table of incremental P95 latencies, compute costs, and risk deltas.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrozenRouteCostTable {
    pub entries: [RouteCostEntry; NUM_COMPUTE_ROUTES],
}

impl Default for FrozenRouteCostTable {
    fn default() -> Self {
        Self {
            entries: [
                RouteCostEntry {
                    p95_incremental_ms: 0,
                    delta_compute_cost: 0.0,
                    delta_risk: 0.0,
                }, // Direct
                RouteCostEntry {
                    p95_incremental_ms: 15,
                    delta_compute_cost: 0.15,
                    delta_risk: 0.0,
                }, // Linear
                RouteCostEntry {
                    p95_incremental_ms: 65,
                    delta_compute_cost: 0.65,
                    delta_risk: 0.0,
                }, // Jam
                RouteCostEntry {
                    p95_incremental_ms: 120,
                    delta_compute_cost: 1.20,
                    delta_risk: 0.0,
                }, // ContinueTrunk
                RouteCostEntry {
                    p95_incremental_ms: 180,
                    delta_compute_cost: 1.80,
                    delta_risk: 0.0,
                }, // Text
                RouteCostEntry {
                    p95_incremental_ms: 10,
                    delta_compute_cost: 0.10,
                    delta_risk: -0.05,
                }, // Clarify
                RouteCostEntry {
                    p95_incremental_ms: 0,
                    delta_compute_cost: 0.0,
                    delta_risk: -0.10,
                }, // Abstain
            ],
        }
    }
}

impl FrozenRouteCostTable {
    #[must_use]
    pub const fn get(&self, route: ComputeRoute) -> RouteCostEntry {
        self.entries[route_to_index(route)]
    }
}

/// Prevents double cost deduction when comparing or supervising route quality (`§5.2`, `C11`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteUtilityAccounting {
    /// Predicted/measured `Q_r` is raw quality (action cost may already be inside `Q_r`, while
    /// incremental compute penalty `lambda_compute * delta_cost_r` is deducted once here).
    RawQualityDeductComputeOnce,
    /// `Q_r` already represents net utility after compute penalty; deduct ZERO extra compute cost!
    NetUtilityComputeAlreadyDeducted,
}

/// Strictly time-`t` observable router inputs (`§5.2`).
/// Contains ZERO uncomputed JAM outputs, ZERO future tool receipts, and ZERO actual execution times!
#[derive(Clone, Debug)]
pub struct RouteObservationFeatures<'a> {
    pub h_state: &'a [f32],
    pub h_choice: &'a [f32],
    pub candidate_count: usize,
    pub bound_ratio: f32,
    pub needs_args_count: usize,
    pub direct_entropy_nats: f32,
    pub top1_prob: f32,
    pub top2_margin: f32,
    pub direct_calibrated_supported: bool,
    pub risk_level: f32,
    pub history_progress: f32,
    pub remaining_budget_ms: u64,
    pub queue_wait_ms: u64,
    pub action_only_request: bool,
    pub snapshot_valid: bool,
    pub cancelled: bool,
}

impl RouteObservationFeatures<'_> {
    pub fn scalar_vector(&self) -> CoreResult<[f32; NUM_ROUTE_SCALAR_FEATURES]> {
        let k_norm = (self.candidate_count.min(32) as f32) / 32.0;
        let needs_args_flag = if self.needs_args_count > 0 { 1.0 } else { 0.0 };
        let budget_norm = ((self.remaining_budget_ms.min(2000)) as f32) / 2000.0;
        let arr = [
            k_norm,
            self.bound_ratio,
            needs_args_flag,
            self.direct_entropy_nats,
            self.top1_prob,
            self.top2_margin,
            self.risk_level,
            budget_norm + 0.1 * self.history_progress,
        ];
        if arr.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite scalar in RouteObservationFeatures",
            ));
        }
        Ok(arr)
    }
}

/// First-stage routing decision with explicit legal set, rejected route reasons, and net gains.
#[derive(Clone, Debug, PartialEq)]
pub struct InitialRouteDecision {
    pub plan: RoutePlan,
    pub legal_feasible_routes: Vec<ComputeRoute>,
    pub rejected_routes: BTreeMap<String, String>,
    pub expected_net_gains: [f32; NUM_COMPUTE_ROUTES],
    pub needs_candidates: bool,
    pub reason: String,
}

/// Inputs to the post-forecast second gate (`§5.2`, `C11`).
#[derive(Clone, Debug, PartialEq)]
pub struct PostForecastGateInput {
    pub actual_remaining_budget_ms: u64,
    pub reserve_ms: u64,
    pub text_p95_incremental_ms: u64,
    pub allow_text: bool,
    pub valid_forecast_count: usize,
    pub policy_conflict: bool,
    pub forecast_calibrated_supported: bool,
    pub calibrated_p_correct: Option<f64>,
    pub min_post_forecast_p_correct: f64,
}

/// Second-gate outcome strictly restricted to `{Direct (select), Text, Abstain}` (`§5.2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PostForecastGateDecision {
    pub route: ComputeRoute,
    pub reason: String,
}

/// Paired counterfactual route measurements on the exact same snapshot & seed (`§5.2`, `§6.1`).
/// Unmeasured routes (`measured_mask[r] == false`) are strictly masked out!
#[derive(Clone, Debug, PartialEq)]
pub struct PairedRouteSupervision {
    pub measured_mask: [bool; NUM_COMPUTE_ROUTES],
    pub measured_net_gains: [f32; NUM_COMPUTE_ROUTES],
    /// Optional target distribution over legal measured optimal routes (supports tied optima!).
    pub optimal_route_target_dist: Option<[f32; NUM_COMPUTE_ROUTES]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RoutePolicyGradients {
    pub d_state_proj: Vec<f32>,
    pub d_choice_proj: Vec<f32>,
    pub d_head_weight: Vec<f32>,
    pub d_head_bias: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RoutePolicyPureBackward {
    pub huber_loss_numerator: f64,
    pub route_ce_loss_numerator: f64,
    pub valid_gain_pairs: usize,
    pub valid_route_ce_count: usize,
    pub grads: RoutePolicyGradients,
    pub d_h_state: Vec<f32>,
    pub d_h_choice: Vec<f32>,
}

/// Learnable in-graph dynamic compute router (`TV_NATIVE_ROUTER_HEAD_SCHEMA_V1`).
#[derive(Clone, Debug, PartialEq)]
pub struct RoutePolicyHead {
    pub hidden_dim: usize,
    pub proj_dim: usize,
    pub lambda_compute: f32,
    pub rho_risk: f32,
    pub min_direct_confidence: f32,
    pub min_direct_margin: f32,
    pub min_upgrade_gain: f32,
    /// `[proj_dim, hidden_dim]` lightweight projection on `h_state`.
    pub state_proj: Vec<f32>,
    /// `[proj_dim, hidden_dim]` lightweight projection on `h_choice`.
    pub choice_proj: Vec<f32>,
    /// `[NUM_COMPUTE_ROUTES, 2 * proj_dim + NUM_ROUTE_SCALAR_FEATURES]` predicting `E[Q_r - Q_direct]`.
    pub head_weight: Vec<f32>,
    pub head_bias: Vec<f32>,
}

impl RoutePolicyHead {
    #[must_use]
    pub const fn feature_dim(proj_dim: usize) -> usize {
        2 * proj_dim + NUM_ROUTE_SCALAR_FEATURES
    }

    pub fn try_new_seeded(hidden_dim: usize, proj_dim: usize, seed: u64) -> CoreResult<Self> {
        if hidden_dim == 0 || proj_dim == 0 {
            return Err(CoreError::InvalidLayout(
                "RoutePolicyHead requires positive hidden_dim and proj_dim",
            ));
        }
        let fdim = Self::feature_dim(proj_dim);
        let mut rng = seed ^ 0x524F_5554_455F_4844;
        let mut draw = |scale: f32| -> f32 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((rng >> 33) as f32 / (u32::MAX >> 1) as f32) - 1.0) * scale
        };
        let sp_scale = (1.0_f32 / (hidden_dim as f32).sqrt()) * 0.20;
        let hd_scale = (1.0_f32 / (fdim as f32).sqrt()) * 0.15;
        Ok(Self {
            hidden_dim,
            proj_dim,
            lambda_compute: 0.05,
            rho_risk: 0.10,
            min_direct_confidence: 0.70,
            min_direct_margin: 0.15,
            min_upgrade_gain: 0.0,
            state_proj: (0..(proj_dim * hidden_dim))
                .map(|_| draw(sp_scale))
                .collect(),
            choice_proj: (0..(proj_dim * hidden_dim))
                .map(|_| draw(sp_scale))
                .collect(),
            head_weight: (0..(NUM_COMPUTE_ROUTES * fdim))
                .map(|_| draw(hd_scale))
                .collect(),
            head_bias: vec![0.0; NUM_COMPUTE_ROUTES],
        })
    }

    pub fn validate(&self) -> CoreResult<()> {
        let fdim = Self::feature_dim(self.proj_dim);
        if self.hidden_dim == 0
            || self.proj_dim == 0
            || self.state_proj.len() != self.proj_dim * self.hidden_dim
            || self.choice_proj.len() != self.proj_dim * self.hidden_dim
            || self.head_weight.len() != NUM_COMPUTE_ROUTES * fdim
            || self.head_bias.len() != NUM_COMPUTE_ROUTES
        {
            return Err(CoreError::InvalidLayout("RoutePolicyHead shape mismatch"));
        }
        if ![
            self.lambda_compute,
            self.rho_risk,
            self.min_direct_confidence,
            self.min_direct_margin,
            self.min_upgrade_gain,
        ]
        .iter()
        .all(|v| v.is_finite())
            || self.lambda_compute < 0.0
            || self.rho_risk < 0.0
            || self
                .state_proj
                .iter()
                .chain(&self.choice_proj)
                .chain(&self.head_weight)
                .chain(&self.head_bias)
                .any(|v| !v.is_finite())
        {
            return Err(CoreError::NumericalFault(
                "RoutePolicyHead contains non-finite weights or negative penalty scalar",
            ));
        }
        Ok(())
    }

    /// Predicts `E[Q_r - Q_direct]` (`Direct` anchored at `0.0`) from time-`t` features.
    pub fn predict_quality_deltas(
        &self,
        obs: &RouteObservationFeatures<'_>,
    ) -> CoreResult<([f32; NUM_COMPUTE_ROUTES], Vec<f64>)> {
        self.validate()?;
        if obs.h_state.len() != self.hidden_dim
            || obs.h_choice.len() != self.hidden_dim
            || obs
                .h_state
                .iter()
                .chain(obs.h_choice.iter())
                .any(|v| !v.is_finite())
        {
            return Err(CoreError::InvalidLayout(
                "RoutePolicyHead h_state/h_choice dimension mismatch or non-finite value",
            ));
        }
        let scalars = obs.scalar_vector()?;
        let fdim = Self::feature_dim(self.proj_dim);
        let mut z = Vec::with_capacity(fdim);
        for p in 0..self.proj_dim {
            let r = &self.state_proj[p * self.hidden_dim..(p + 1) * self.hidden_dim];
            let dot: f64 = r
                .iter()
                .zip(obs.h_state.iter())
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum();
            z.push(dot.tanh());
        }
        for p in 0..self.proj_dim {
            let r = &self.choice_proj[p * self.hidden_dim..(p + 1) * self.hidden_dim];
            let dot: f64 = r
                .iter()
                .zip(obs.h_choice.iter())
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum();
            z.push(dot.tanh());
        }
        for &s in &scalars {
            z.push(f64::from(s));
        }

        let mut deltas = [0.0_f32; NUM_COMPUTE_ROUTES];
        for r_idx in 1..NUM_COMPUTE_ROUTES {
            let row = &self.head_weight[r_idx * fdim..(r_idx + 1) * fdim];
            let dot: f64 = row
                .iter()
                .zip(z.iter())
                .map(|(&w, &zv)| f64::from(w) * zv)
                .sum();
            deltas[r_idx] = (dot + f64::from(self.head_bias[r_idx])) as f32;
        }
        deltas[route_to_index(ComputeRoute::Direct)] = 0.0;
        Ok((deltas, z))
    }

    /// Computes `G_r = E[Q_r - Q_direct] - lambda_compute * delta_cost_r - rho * delta_risk_r`,
    /// deducting compute cost **at most once** according to `accounting` (`§5.2`, `C11`).
    pub fn compute_net_gains(
        &self,
        quality_deltas: &[f32; NUM_COMPUTE_ROUTES],
        cost_table: &FrozenRouteCostTable,
        accounting: RouteUtilityAccounting,
    ) -> [f32; NUM_COMPUTE_ROUTES] {
        let mut gains = [0.0_f32; NUM_COMPUTE_ROUTES];
        for r in ALL_COMPUTE_ROUTES {
            let idx = route_to_index(r);
            if r == ComputeRoute::Direct {
                gains[idx] = 0.0;
                continue;
            }
            let c = cost_table.get(r);
            let compute_pen = match accounting {
                RouteUtilityAccounting::RawQualityDeductComputeOnce => {
                    self.lambda_compute * c.delta_compute_cost
                }
                RouteUtilityAccounting::NetUtilityComputeAlreadyDeducted => 0.0,
            };
            gains[idx] = quality_deltas[idx] - compute_pen - self.rho_risk * c.delta_risk;
        }
        gains
    }

    /// Executes the initial time-`t` routing decision (`§5.2`, `C11`, `A-N4-03`).
    #[allow(clippy::too_many_arguments)]
    pub fn decide_initial_route(
        &self,
        obs: &RouteObservationFeatures<'_>,
        model_allowed_routes: &[ComputeRoute],
        policy_allowed_routes: &[ComputeRoute],
        caps: &RouteCaps,
        cost_table: &FrozenRouteCostTable,
        accounting: RouteUtilityAccounting,
        baseline_passes: usize,
        generation_passes: usize,
    ) -> CoreResult<InitialRouteDecision> {
        let (q_deltas, _) = self.predict_quality_deltas(obs)?;
        let net_gains = self.compute_net_gains(&q_deltas, cost_table, accounting);
        let mut rejected_routes = BTreeMap::new();

        if obs.cancelled || !obs.snapshot_valid {
            return Ok(self.terminal_abstain_decision(
                if obs.cancelled {
                    "request_cancelled"
                } else {
                    "snapshot_invalidated"
                },
                baseline_passes,
                rejected_routes,
                net_gains,
                false,
            ));
        }

        // Empty-candidate handling (`§5.2` step 1)
        if obs.candidate_count == 0 {
            if !obs.action_only_request
                && caps.allow_text
                && model_allowed_routes.contains(&ComputeRoute::Text)
                && caps.allowed_routes.contains(&ComputeRoute::Text)
                && policy_allowed_routes.contains(&ComputeRoute::Text)
            {
                let text_cost = cost_table.get(ComputeRoute::Text);
                let req_ms = obs
                    .queue_wait_ms
                    .saturating_add(text_cost.p95_incremental_ms)
                    .saturating_add(caps.reserve_ms);
                if req_ms <= obs.remaining_budget_ms {
                    return Ok(InitialRouteDecision {
                        plan: RoutePlan {
                            selected_route: ComputeRoute::Text,
                            baseline_passes,
                            recommended_passes: generation_passes,
                            scheduled_passes: generation_passes,
                            need_final_hidden: true,
                            need_logits: true,
                            schedule_writeback: false,
                            expected_net_gain: net_gains[route_to_index(ComputeRoute::Text)],
                            p95_incremental_ms: text_cost.p95_incremental_ms,
                        },
                        legal_feasible_routes: vec![ComputeRoute::Text],
                        rejected_routes,
                        expected_net_gains: net_gains,
                        needs_candidates: false,
                        reason: "no_candidates_ordinary_text_generation".to_string(),
                    });
                }
                rejected_routes.insert(
                    ComputeRoute::Text.as_str().to_string(),
                    "p95_plus_reserve_exceeds_budget".to_string(),
                );
            }
            return Ok(self.terminal_abstain_decision(
                "needs_candidates",
                baseline_passes,
                rejected_routes,
                net_gains,
                true,
            ));
        }

        // Intersect model ∩ caps ∩ risk-policy ∩ budget (`§5.2` steps 1 & 4)
        let mut feasible = Vec::new();
        for r in ALL_COMPUTE_ROUTES {
            let name = r.as_str().to_string();
            if !model_allowed_routes.contains(&r)
                || !caps.allowed_routes.contains(&r)
                || !policy_allowed_routes.contains(&r)
            {
                rejected_routes.insert(name, "disallowed_by_route_lattice".to_string());
                continue;
            }
            if matches!(r, ComputeRoute::Text | ComputeRoute::ContinueTrunk) && !caps.allow_text {
                rejected_routes.insert(name, "text_disabled_by_caps".to_string());
                continue;
            }
            if matches!(r, ComputeRoute::Linear | ComputeRoute::Jam) && caps.max_predictions == 0 {
                rejected_routes.insert(name, "predictions_disabled_by_caps".to_string());
                continue;
            }
            if r == ComputeRoute::Direct {
                if obs.candidate_count < 2 {
                    rejected_routes.insert(name, "single_candidate_cannot_direct_select".into());
                    continue;
                }
                if !obs.direct_calibrated_supported {
                    rejected_routes.insert(name, "missing_stage1_calibration".into());
                    continue;
                }
                if obs.needs_args_count > 0 {
                    rejected_routes.insert(name, "candidate_requires_arg_completion".into());
                    continue;
                }
            }
            let c = cost_table.get(r);
            let needed_ms = obs
                .queue_wait_ms
                .saturating_add(c.p95_incremental_ms)
                .saturating_add(caps.reserve_ms);
            if needed_ms > obs.remaining_budget_ms {
                rejected_routes.insert(name, "p95_plus_reserve_exceeds_budget".to_string());
                continue;
            }
            feasible.push(r);
        }

        if feasible.is_empty() {
            return Ok(self.terminal_abstain_decision(
                "budget_or_policy_exhausted_all_routes",
                baseline_passes,
                rejected_routes,
                net_gains,
                false,
            ));
        }

        // Low-risk calibrated fast-path (`§5.2` step 3)
        if feasible.contains(&ComputeRoute::Direct)
            && obs.top1_prob >= self.min_direct_confidence
            && obs.top2_margin >= self.min_direct_margin
            && obs.risk_level <= 0.25
        {
            return Ok(InitialRouteDecision {
                plan: RoutePlan {
                    selected_route: ComputeRoute::Direct,
                    baseline_passes,
                    recommended_passes: 1,
                    scheduled_passes: 1,
                    need_final_hidden: false,
                    need_logits: false,
                    schedule_writeback: false,
                    expected_net_gain: 0.0,
                    p95_incremental_ms: 0,
                },
                legal_feasible_routes: feasible,
                rejected_routes,
                expected_net_gains: net_gains,
                needs_candidates: false,
                reason: "calibrated_high_margin_direct".to_string(),
            });
        }

        // Select feasible non-Abstain upgrade route maximizing `G_r` above `min_upgrade_gain`.
        let mut best_route: Option<ComputeRoute> = None;
        let mut best_gain = f32::NEG_INFINITY;
        for &r in &feasible {
            if r == ComputeRoute::Abstain {
                continue;
            }
            let g = net_gains[route_to_index(r)];
            if g > best_gain {
                best_gain = g;
                best_route = Some(r);
            }
        }

        let selected = match best_route {
            Some(r) if best_gain >= self.min_upgrade_gain => r,
            _ => ComputeRoute::Abstain,
        };
        let c = cost_table.get(selected);
        let is_deep = matches!(selected, ComputeRoute::ContinueTrunk | ComputeRoute::Text);
        let sched_passes = if is_deep && caps.allowed_depths.contains(&generation_passes) {
            generation_passes
        } else {
            1.max(*caps.allowed_depths.first().unwrap_or(&baseline_passes))
        };
        Ok(InitialRouteDecision {
            plan: RoutePlan {
                selected_route: selected,
                baseline_passes,
                recommended_passes: if is_deep { generation_passes } else { 1 },
                scheduled_passes: sched_passes,
                need_final_hidden: is_deep,
                need_logits: selected == ComputeRoute::Text,
                schedule_writeback: is_deep && caps.allow_writeback && sched_passes >= 3,
                expected_net_gain: net_gains[route_to_index(selected)],
                p95_incremental_ms: c.p95_incremental_ms,
            },
            legal_feasible_routes: feasible,
            rejected_routes,
            expected_net_gains: net_gains,
            needs_candidates: false,
            reason: if selected == ComputeRoute::Abstain {
                "low_expected_gain_abstain".to_string()
            } else {
                "max_expected_net_gain".to_string()
            },
        })
    }

    fn terminal_abstain_decision(
        &self,
        reason: &str,
        baseline_passes: usize,
        rejected_routes: BTreeMap<String, String>,
        net_gains: [f32; NUM_COMPUTE_ROUTES],
        needs_candidates: bool,
    ) -> InitialRouteDecision {
        InitialRouteDecision {
            plan: RoutePlan {
                selected_route: ComputeRoute::Abstain,
                baseline_passes,
                recommended_passes: 1,
                scheduled_passes: 1,
                need_final_hidden: false,
                need_logits: false,
                schedule_writeback: false,
                expected_net_gain: 0.0,
                p95_incremental_ms: 0,
            },
            legal_feasible_routes: vec![ComputeRoute::Abstain],
            rejected_routes,
            expected_net_gains: net_gains,
            needs_candidates,
            reason: reason.to_string(),
        }
    }

    /// Post-forecast second gate strictly restricted to `{Direct (select), Text, Abstain}` (`§5.2`, `C11`).
    /// Never runs a second predictor pass and never unconditionally accepts rank-1 without coverage & calibration!
    pub fn decide_post_forecast_gate(
        &self,
        input: &PostForecastGateInput,
    ) -> CoreResult<PostForecastGateDecision> {
        if !input.min_post_forecast_p_correct.is_finite()
            || !(0.0..=1.0).contains(&input.min_post_forecast_p_correct)
        {
            return Err(CoreError::Config("invalid min_post_forecast_p_correct"));
        }
        if input.actual_remaining_budget_ms < input.reserve_ms {
            return Ok(PostForecastGateDecision {
                route: ComputeRoute::Abstain,
                reason: "post_forecast_budget_below_reserve".to_string(),
            });
        }
        if input.policy_conflict {
            return Ok(PostForecastGateDecision {
                route: ComputeRoute::Abstain,
                reason: "post_forecast_policy_conflict".to_string(),
            });
        }
        if input.valid_forecast_count >= 2
            && input.forecast_calibrated_supported
            && let Some(pc) = input.calibrated_p_correct
            && pc.is_finite()
            && pc >= input.min_post_forecast_p_correct
        {
            return Ok(PostForecastGateDecision {
                route: ComputeRoute::Direct,
                reason: "post_forecast_calibrated_select".to_string(),
            });
        }

        // Forecast lacked valid coverage or failed Stage-2 calibration threshold:
        // escalate to same-trunk `Text` iff allowed and within remaining budget, otherwise `Abstain`!
        let text_needed = input
            .text_p95_incremental_ms
            .saturating_add(input.reserve_ms);
        if input.allow_text && text_needed <= input.actual_remaining_budget_ms {
            Ok(PostForecastGateDecision {
                route: ComputeRoute::Text,
                reason: "post_forecast_ambiguous_escalate_text".to_string(),
            })
        } else {
            Ok(PostForecastGateDecision {
                route: ComputeRoute::Abstain,
                reason: "post_forecast_insufficient_calibration_or_budget_abstain".to_string(),
            })
        }
    }

    /// Pure-function paired counterfactual backward (`§5.2`, `§6.2`):
    /// - Masks unmeasured routes (`!sup.measured_mask[r]`).
    /// - Supports tied-optimal soft target route distributions (`sup.optimal_route_target_dist`).
    /// - Never differentiates through discrete `argmax` and mutates ZERO weights in place!
    pub fn loss_and_grads_paired_pure(
        &self,
        obs: &RouteObservationFeatures<'_>,
        cost_table: &FrozenRouteCostTable,
        accounting: RouteUtilityAccounting,
        sup: &PairedRouteSupervision,
        huber_delta: f32,
    ) -> CoreResult<RoutePolicyPureBackward> {
        if !huber_delta.is_finite() || huber_delta <= 0.0 {
            return Err(CoreError::Config("huber_delta must be finite and > 0"));
        }
        let (q_deltas, z) = self.predict_quality_deltas(obs)?;
        let pred_gains = self.compute_net_gains(&q_deltas, cost_table, accounting);
        let fdim = Self::feature_dim(self.proj_dim);

        let mut d_logits = [0.0_f64; NUM_COMPUTE_ROUTES];
        let mut huber_num = 0.0_f64;
        let mut valid_pairs = 0_usize;
        let delta64 = f64::from(huber_delta);

        // 1. Paired counterfactual net-gain Huber regression on measured routes (`r != Direct`)
        for r_idx in 1..NUM_COMPUTE_ROUTES {
            if !sup.measured_mask[r_idx] {
                continue;
            }
            let target = sup.measured_net_gains[r_idx];
            if !target.is_finite() {
                return Err(CoreError::NumericalFault(
                    "non-finite measured_net_gain in PairedRouteSupervision",
                ));
            }
            let diff = f64::from(pred_gains[r_idx]) - f64::from(target);
            let abs_d = diff.abs();
            let (loss, grad) = if abs_d <= delta64 {
                (0.5 * diff * diff, diff)
            } else {
                (delta64 * (abs_d - 0.5 * delta64), delta64 * diff.signum())
            };
            huber_num += loss;
            d_logits[r_idx] += grad;
            valid_pairs += 1;
        }

        // 2. Best-legal-route soft cross-entropy over measured routes (supports tied optimal distribution!)
        let mut route_ce_num = 0.0_f64;
        let mut valid_ce = 0_usize;
        if let Some(ref target_dist) = sup.optimal_route_target_dist {
            let measured_cnt = sup.measured_mask.iter().filter(|&&m| m).count();
            if measured_cnt >= 2 {
                let mut t_sum = 0.0_f64;
                let mut max_g = f64::NEG_INFINITY;
                for r_idx in 0..NUM_COMPUTE_ROUTES {
                    let t_r = f64::from(target_dist[r_idx]);
                    if !t_r.is_finite() || t_r < 0.0 || (!sup.measured_mask[r_idx] && t_r > 0.0) {
                        return Err(CoreError::InvalidLayout(
                            "optimal_route_target_dist assigns mass to unmeasured route or negative value",
                        ));
                    }
                    t_sum += t_r;
                    if sup.measured_mask[r_idx] {
                        max_g = max_g.max(f64::from(pred_gains[r_idx]));
                    }
                }
                if (t_sum - 1.0).abs() > 1e-4 {
                    return Err(CoreError::NumericalFault(
                        "optimal_route_target_dist must sum to 1.0 across measured legal routes",
                    ));
                }
                let sum_exp: f64 = (0..NUM_COMPUTE_ROUTES)
                    .filter(|&r| sup.measured_mask[r])
                    .map(|r| (f64::from(pred_gains[r]) - max_g).exp())
                    .sum();
                let lse = max_g + sum_exp.ln();
                for r_idx in 0..NUM_COMPUTE_ROUTES {
                    if !sup.measured_mask[r_idx] {
                        continue;
                    }
                    let log_p = f64::from(pred_gains[r_idx]) - lse;
                    let p = log_p.exp();
                    let t_r = f64::from(target_dist[r_idx]);
                    route_ce_num -= t_r * log_p;
                    // Direct (`r_idx == 0`) is anchored at 0.0 so its parameters carry 0 gradient.
                    if r_idx > 0 {
                        d_logits[r_idx] += p - t_r;
                    }
                }
                valid_ce = 1;
            }
        }

        // Backprop through linear head `[NUM_COMPUTE_ROUTES, fdim]` and tanh projections `state_proj`, `choice_proj`
        let mut d_head_weight = vec![0.0_f32; NUM_COMPUTE_ROUTES * fdim];
        let mut d_head_bias = vec![0.0_f32; NUM_COMPUTE_ROUTES];
        let mut d_z = vec![0.0_f64; fdim];

        for r_idx in 1..NUM_COMPUTE_ROUTES {
            let g = d_logits[r_idx];
            if g == 0.0 {
                continue;
            }
            d_head_bias[r_idx] = g as f32;
            let w_row = &self.head_weight[r_idx * fdim..(r_idx + 1) * fdim];
            let dw_row = &mut d_head_weight[r_idx * fdim..(r_idx + 1) * fdim];
            for j in 0..fdim {
                dw_row[j] = (g * z[j]) as f32;
                d_z[j] += f64::from(w_row[j]) * g;
            }
        }

        let mut d_state_proj = vec![0.0_f32; self.proj_dim * self.hidden_dim];
        let mut d_choice_proj = vec![0.0_f32; self.proj_dim * self.hidden_dim];
        let mut d_h_state_64 = vec![0.0_f64; self.hidden_dim];
        let mut d_h_choice_64 = vec![0.0_f64; self.hidden_dim];

        for p in 0..self.proj_dim {
            let dtanh_s = d_z[p] * (1.0 - z[p] * z[p]);
            let rs = &self.state_proj[p * self.hidden_dim..(p + 1) * self.hidden_dim];
            let drs = &mut d_state_proj[p * self.hidden_dim..(p + 1) * self.hidden_dim];
            for d in 0..self.hidden_dim {
                drs[d] = (dtanh_s * f64::from(obs.h_state[d])) as f32;
                d_h_state_64[d] += f64::from(rs[d]) * dtanh_s;
            }

            let zc = z[self.proj_dim + p];
            let dtanh_c = d_z[self.proj_dim + p] * (1.0 - zc * zc);
            let rc = &self.choice_proj[p * self.hidden_dim..(p + 1) * self.hidden_dim];
            let drc = &mut d_choice_proj[p * self.hidden_dim..(p + 1) * self.hidden_dim];
            for d in 0..self.hidden_dim {
                drc[d] = (dtanh_c * f64::from(obs.h_choice[d])) as f32;
                d_h_choice_64[d] += f64::from(rc[d]) * dtanh_c;
            }
        }

        Ok(RoutePolicyPureBackward {
            huber_loss_numerator: huber_num,
            route_ce_loss_numerator: route_ce_num,
            valid_gain_pairs: valid_pairs,
            valid_route_ce_count: valid_ce,
            grads: RoutePolicyGradients {
                d_state_proj,
                d_choice_proj,
                d_head_weight,
                d_head_bias,
            },
            d_h_state: d_h_state_64.into_iter().map(|v| v as f32).collect(),
            d_h_choice: d_h_choice_64.into_iter().map(|v| v as f32).collect(),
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
        let fdim = Self::feature_dim(self.proj_dim);
        Ok(HeadBundle {
            schema: TV_NATIVE_ROUTER_HEAD_SCHEMA_V1.to_string(),
            bundle_id: bundle_id.into(),
            base_content_sha256: base_content_sha256.into(),
            graph_semantic_digest: graph_semantic_digest.into(),
            observer_spec_digest: observer_spec_digest.into(),
            candidate_codec_version: 1,
            calibration_temp: 1.0,
            provenance: provenance.into(),
            tensors: vec![
                HeadTensorEntry {
                    name: "router.state_proj".to_string(),
                    shape: vec![self.proj_dim, self.hidden_dim],
                    values: self.state_proj.clone(),
                },
                HeadTensorEntry {
                    name: "router.choice_proj".to_string(),
                    shape: vec![self.proj_dim, self.hidden_dim],
                    values: self.choice_proj.clone(),
                },
                HeadTensorEntry {
                    name: "router.head.weight".to_string(),
                    shape: vec![NUM_COMPUTE_ROUTES, fdim],
                    values: self.head_weight.clone(),
                },
                HeadTensorEntry {
                    name: "router.head.bias".to_string(),
                    shape: vec![NUM_COMPUTE_ROUTES],
                    values: self.head_bias.clone(),
                },
                HeadTensorEntry {
                    name: "router.hyperparams".to_string(),
                    shape: vec![5],
                    values: vec![
                        self.lambda_compute,
                        self.rho_risk,
                        self.min_direct_confidence,
                        self.min_direct_margin,
                        self.min_upgrade_gain,
                    ],
                },
            ],
            signature_hex: None,
        })
    }

    pub fn from_head_bundle(bundle: &HeadBundle) -> CoreResult<Self> {
        if bundle.schema != TV_NATIVE_ROUTER_HEAD_SCHEMA_V1 {
            return Err(CoreError::ArtifactVerify(
                "RoutePolicyHead requires tv-native-router-head/v1 schema",
            ));
        }
        let find = |name: &str| -> CoreResult<&HeadTensorEntry> {
            bundle
                .tensors
                .iter()
                .find(|t| t.name == name)
                .ok_or(CoreError::InvalidLayout(
                    "tv-native-router-head/v1 missing required tensor",
                ))
        };
        let sp = find("router.state_proj")?;
        let cp = find("router.choice_proj")?;
        let hw = find("router.head.weight")?;
        let hb = find("router.head.bias")?;
        let hp = find("router.hyperparams")?;
        if sp.shape.len() != 2 || cp.shape != sp.shape || hp.values.len() != 5 {
            return Err(CoreError::InvalidLayout("invalid router HeadBundle shapes"));
        }
        let head = Self {
            hidden_dim: sp.shape[1],
            proj_dim: sp.shape[0],
            lambda_compute: hp.values[0],
            rho_risk: hp.values[1],
            min_direct_confidence: hp.values[2],
            min_direct_margin: hp.values[3],
            min_upgrade_gain: hp.values[4],
            state_proj: sp.values.clone(),
            choice_proj: cp.values.clone(),
            head_weight: hw.values.clone(),
            head_bias: hb.values.clone(),
        };
        head.validate()?;
        Ok(head)
    }
}

// ============================================================================
// 2. `RouteBucketBatcher` — Homogeneous Bucket, Branch Split & Rejoin (`§5.3`, `C08`)
// ============================================================================

/// 7-tuple batching key grouping compatible requests (`§5.3`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RouteBatchBucketKey {
    pub generation_id: u64,
    pub family: String,
    pub depth: usize,
    pub device: String,
    pub dtype: String,
    pub k_bucket: String,
    pub seq_bucket: u32,
}

impl RouteBatchBucketKey {
    pub fn for_request(
        generation_id: u64,
        family: impl Into<String>,
        depth: usize,
        device: impl Into<String>,
        dtype: impl Into<String>,
        candidate_count: usize,
        seq_len: usize,
    ) -> CoreResult<Self> {
        let k_bucket = match candidate_count {
            0 => "k0".to_string(),
            1 => "k1".to_string(),
            k => canonical_k_bucket(k)?,
        };
        let seq_bucket = (seq_len.max(1).next_power_of_two()).min(1_048_576) as u32;
        Ok(Self {
            generation_id,
            family: family.into(),
            depth,
            device: device.into(),
            dtype: dtype.into(),
            k_bucket,
            seq_bucket,
        })
    }
}

/// Tracked per-request row slot inside [`RouteBucketBatcher`] (`C08`, `V06`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchRowSlot {
    pub original_row_index: usize,
    pub request_id: String,
    pub generation_id: u64,
    pub slot_epoch: u64,
    pub bucket_key: RouteBatchBucketKey,
    pub position_offset: usize,
    pub state_page_id: u64,
    pub candidate_action_ids: Vec<String>,
    pub assigned_route: Option<ComputeRoute>,
    pub cancelled: bool,
    pub committed_stream_tokens: usize,
}

/// Disjoint per-route active sub-batch excluding mid-stream cancelled slots (`§5.3`, `C08`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BranchedRouteSubBatch {
    pub route: ComputeRoute,
    pub row_indices: Vec<usize>,
    pub request_ids: Vec<String>,
}

/// Output delivered by a branch executor for one request before ID-checked rejoin.
#[derive(Clone, Debug, PartialEq)]
pub struct BranchExecutionOutput {
    pub request_id: String,
    pub executed_route: ComputeRoute,
    pub scores: Vec<ActionScoreRowV1>,
    pub generated_tokens: Vec<u32>,
}

/// Final rejoined per-request result aligned strictly to original batch row & candidate IDs (`C08`).
#[derive(Clone, Debug, PartialEq)]
pub struct RejoinedBatchRow {
    pub original_row_index: usize,
    pub request_id: String,
    pub cancelled: bool,
    pub committed_stream_tokens: usize,
    pub executed_route: ComputeRoute,
    pub aligned_scores: Vec<ActionScoreRowV1>,
    pub generated_tokens: Vec<u32>,
}

/// Manages bucket grouping, branch splitting, mid-stream cancellation isolation, late callback
/// lease verification, and exact `action_id` rejoin (`§5.3`, `C08`).
#[derive(Clone, Debug, Default)]
pub struct RouteBucketBatcher {
    slots: Vec<BatchRowSlot>,
    next_epoch: u64,
}

impl RouteBucketBatcher {
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            next_epoch: 1,
        }
    }

    #[must_use]
    pub fn slots(&self) -> &[BatchRowSlot] {
        &self.slots
    }

    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_request(
        &mut self,
        request_id: impl Into<String>,
        bucket_key: RouteBatchBucketKey,
        position_offset: usize,
        state_page_id: u64,
        candidate_action_ids: Vec<String>,
    ) -> CoreResult<usize> {
        let req_id = request_id.into();
        if req_id.trim().is_empty()
            || self.slots.iter().any(|s| s.request_id == req_id)
            || self
                .slots
                .iter()
                .any(|s| !s.cancelled && s.state_page_id == state_page_id)
        {
            return Err(CoreError::Config(
                "duplicate request_id or aliased state_page_id in RouteBucketBatcher",
            ));
        }
        let mut seen = BTreeSet::new();
        for id in &candidate_action_ids {
            if id.trim().is_empty() || !seen.insert(id.as_str()) {
                return Err(CoreError::InvalidLayout(
                    "empty or duplicate candidate action_id in RouteBucketBatcher",
                ));
            }
        }
        let row_idx = self.slots.len();
        let epoch = self.next_epoch;
        self.next_epoch += 1;
        self.slots.push(BatchRowSlot {
            original_row_index: row_idx,
            request_id: req_id,
            generation_id: bucket_key.generation_id,
            slot_epoch: epoch,
            bucket_key,
            position_offset,
            state_page_id,
            candidate_action_ids,
            assigned_route: None,
            cancelled: false,
            committed_stream_tokens: 0,
        });
        Ok(row_idx)
    }

    /// Groups active non-cancelled row indices by exact 7-tuple [`RouteBatchBucketKey`].
    #[must_use]
    pub fn group_prefill_buckets(&self) -> BTreeMap<RouteBatchBucketKey, Vec<usize>> {
        let mut map: BTreeMap<RouteBatchBucketKey, Vec<usize>> = BTreeMap::new();
        for s in &self.slots {
            if !s.cancelled {
                map.entry(s.bucket_key.clone())
                    .or_default()
                    .push(s.original_row_index);
            }
        }
        map
    }

    /// Splits requests at route branch points, excluding cancelled requests so short `Direct`
    /// requests never wait on slow `Text` decode sub-batches (`§5.3`, `C08`).
    pub fn split_by_route(
        &mut self,
        route_assignments: &[(usize, ComputeRoute)],
    ) -> CoreResult<Vec<BranchedRouteSubBatch>> {
        for &(row_idx, route) in route_assignments {
            let slot = self.slots.get_mut(row_idx).ok_or(CoreError::InvalidLayout(
                "row_idx out of bounds in split_by_route",
            ))?;
            if !slot.cancelled {
                slot.assigned_route = Some(route);
            }
        }
        let mut by_route: BTreeMap<ComputeRoute, (Vec<usize>, Vec<String>)> = BTreeMap::new();
        for s in &self.slots {
            if s.cancelled {
                continue;
            }
            if let Some(r) = s.assigned_route {
                let entry = by_route.entry(r).or_default();
                entry.0.push(s.original_row_index);
                entry.1.push(s.request_id.clone());
            }
        }
        Ok(by_route
            .into_iter()
            .map(
                |(route, (row_indices, request_ids))| BranchedRouteSubBatch {
                    route,
                    row_indices,
                    request_ids,
                },
            )
            .collect())
    }

    /// Cancels an in-flight request mid-stream, freezing its `committed_stream_tokens` and isolating
    /// its `state_page_id` from remaining active sub-batches (`C08`).
    pub fn cancel_request(
        &mut self,
        request_id: &str,
        committed_stream_tokens: usize,
    ) -> CoreResult<()> {
        let slot = self
            .slots
            .iter_mut()
            .find(|s| s.request_id == request_id)
            .ok_or(CoreError::Config("unknown request_id in cancel_request"))?;
        slot.cancelled = true;
        slot.committed_stream_tokens = committed_stream_tokens;
        Ok(())
    }

    /// Verifies an async device completion callback belongs to the live `(generation_id, slot_epoch)`.
    /// Late callbacks from older generations/epochs or cancelled slots are rejected (`C08`, `V06`).
    pub fn verify_device_callback_lease(
        &self,
        row_idx: usize,
        callback_generation_id: u64,
        callback_slot_epoch: u64,
    ) -> CoreResult<()> {
        let slot = self
            .slots
            .get(row_idx)
            .ok_or(CoreError::InvalidLayout("callback row_idx out of bounds"))?;
        if slot.generation_id != callback_generation_id || slot.slot_epoch != callback_slot_epoch {
            return Err(CoreError::ArtifactVerify(
                "stale device callback rejected: generation_id or slot_epoch mismatch",
            ));
        }
        if slot.cancelled {
            return Err(CoreError::Cancelled(
                "late device callback arrived for cancelled request slot",
            ));
        }
        Ok(())
    }

    /// Rejoins branch outputs in exact `original_row_index` order and realigns candidate scores
    /// strictly by each request's original `candidate_action_ids` (`C08`).
    pub fn rejoin_and_align(
        &self,
        branch_outputs: Vec<BranchExecutionOutput>,
    ) -> CoreResult<Vec<RejoinedBatchRow>> {
        let mut by_req: BTreeMap<String, BranchExecutionOutput> = BTreeMap::new();
        for out in branch_outputs {
            if by_req.insert(out.request_id.clone(), out).is_some() {
                return Err(CoreError::InvalidLayout(
                    "duplicate request_id in branch_outputs during rejoin",
                ));
            }
        }

        let mut rejoined = Vec::with_capacity(self.slots.len());
        for s in &self.slots {
            if s.cancelled {
                rejoined.push(RejoinedBatchRow {
                    original_row_index: s.original_row_index,
                    request_id: s.request_id.clone(),
                    cancelled: true,
                    committed_stream_tokens: s.committed_stream_tokens,
                    executed_route: ComputeRoute::Abstain,
                    aligned_scores: Vec::new(),
                    generated_tokens: Vec::new(),
                });
                continue;
            }
            let out = by_req
                .remove(&s.request_id)
                .ok_or(CoreError::InvalidLayout(
                    "missing branch output for non-cancelled request during rejoin",
                ))?;
            let aligned_scores = if out.scores.is_empty() {
                Vec::new()
            } else {
                if out.scores.len() != s.candidate_action_ids.len() {
                    return Err(CoreError::InvalidLayout(
                        "branch score count mismatch against original candidate_action_ids",
                    ));
                }
                let mut score_map: BTreeMap<String, ActionScoreRowV1> = BTreeMap::new();
                for row in out.scores {
                    if score_map.insert(row.action_id.clone(), row).is_some() {
                        return Err(CoreError::InvalidLayout(
                            "duplicate action_id in branch scores",
                        ));
                    }
                }
                let mut ordered = Vec::with_capacity(s.candidate_action_ids.len());
                for id in &s.candidate_action_ids {
                    let row = score_map.remove(id).ok_or(CoreError::InvalidLayout(
                        "cross-request or missing action_id detected during rejoin_and_align",
                    ))?;
                    ordered.push(row);
                }
                ordered
            };

            rejoined.push(RejoinedBatchRow {
                original_row_index: s.original_row_index,
                request_id: s.request_id.clone(),
                cancelled: false,
                committed_stream_tokens: out.generated_tokens.len(),
                executed_route: out.executed_route,
                aligned_scores,
                generated_tokens: out.generated_tokens,
            });
        }
        Ok(rejoined)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn sample_caps(budget_ms: u64) -> RouteCaps {
        RouteCaps {
            allowed_routes: ALL_COMPUTE_ROUTES.to_vec(),
            allowed_depths: vec![1, 3],
            budget_ms,
            reserve_ms: 10,
            allow_text: true,
            allow_writeback: false,
            allow_remote: false,
            max_predictions: 1,
            strict_mode: true,
        }
    }

    #[test]
    fn c11_router_enforces_budget_no_double_cost_uncalibrated_block_and_second_gate_restriction() {
        let mut head = RoutePolicyHead::try_new_seeded(8, 4, 2026).unwrap();
        head.min_upgrade_gain = 0.01;
        // Force JAM quality delta = +0.12, Linear = +0.02, Text = +0.20
        head.head_weight.fill(0.0);
        head.head_bias[route_to_index(ComputeRoute::Linear)] = 0.02;
        head.head_bias[route_to_index(ComputeRoute::Jam)] = 0.12;
        head.head_bias[route_to_index(ComputeRoute::Text)] = 0.20;

        let hs = [0.2_f32; 8];
        let hc = [-0.1_f32; 8];
        // Spec §5.2 example: remaining = 90ms, reserve = 10ms -> Text (180+10 > 90) rejected; JAM (65+10 <= 90) selected!
        let obs = RouteObservationFeatures {
            h_state: &hs,
            h_choice: &hc,
            candidate_count: 4,
            bound_ratio: 1.0,
            needs_args_count: 0,
            direct_entropy_nats: 1.1,
            top1_prob: 0.45, // ambiguous -> needs upgrade
            top2_margin: 0.05,
            direct_calibrated_supported: false, // uncalibrated direct MUST NOT auto-select!
            risk_level: 0.1,
            history_progress: 0.3,
            remaining_budget_ms: 90,
            queue_wait_ms: 0,
            action_only_request: false,
            snapshot_valid: true,
            cancelled: false,
        };
        let costs = FrozenRouteCostTable::default();
        let dec = head
            .decide_initial_route(
                &obs,
                &ALL_COMPUTE_ROUTES,
                &ALL_COMPUTE_ROUTES,
                &sample_caps(90),
                &costs,
                RouteUtilityAccounting::RawQualityDeductComputeOnce,
                3,
                3,
            )
            .unwrap();
        assert_eq!(dec.plan.selected_route, ComputeRoute::Jam);
        assert!(dec.rejected_routes.contains_key("text"));
        assert!(dec.rejected_routes.contains_key("direct"));

        // Anti-double-cost check (`C11`): when `NetUtilityComputeAlreadyDeducted`, compute cost is NOT deducted again!
        let g_deducted = head.compute_net_gains(
            &[0.0, 0.05, 0.12, 0.0, 0.0, 0.0, 0.0],
            &costs,
            RouteUtilityAccounting::RawQualityDeductComputeOnce,
        );
        let g_already_net = head.compute_net_gains(
            &[0.0, 0.05, 0.12, 0.0, 0.0, 0.0, 0.0],
            &costs,
            RouteUtilityAccounting::NetUtilityComputeAlreadyDeducted,
        );
        assert!(
            (g_already_net[route_to_index(ComputeRoute::Jam)]
                - g_deducted[route_to_index(ComputeRoute::Jam)]
                - head.lambda_compute * costs.get(ComputeRoute::Jam).delta_compute_cost)
                .abs()
                < 1e-6
        );

        // Post-forecast second gate (`§5.2`, `C11`): zero valid predictions or missing calibration NEVER accepts rank-1!
        let g2_abstain = head
            .decide_post_forecast_gate(&PostForecastGateInput {
                actual_remaining_budget_ms: 25,
                reserve_ms: 10,
                text_p95_incremental_ms: 180,
                allow_text: true,
                valid_forecast_count: 0,
                policy_conflict: false,
                forecast_calibrated_supported: true,
                calibrated_p_correct: Some(0.95),
                min_post_forecast_p_correct: 0.70,
            })
            .unwrap();
        assert_eq!(g2_abstain.route, ComputeRoute::Abstain);

        let g2_select = head
            .decide_post_forecast_gate(&PostForecastGateInput {
                actual_remaining_budget_ms: 25,
                reserve_ms: 10,
                text_p95_incremental_ms: 180,
                allow_text: true,
                valid_forecast_count: 3,
                policy_conflict: false,
                forecast_calibrated_supported: true,
                calibrated_p_correct: Some(0.84),
                min_post_forecast_p_correct: 0.70,
            })
            .unwrap();
        assert_eq!(g2_select.route, ComputeRoute::Direct);
    }

    #[test]
    fn paired_counterfactual_backward_masks_unmeasured_supports_ties_and_matches_fd() {
        let head = RoutePolicyHead::try_new_seeded(6, 3, 77).unwrap();
        let hs = [0.3_f32, -0.4, 0.5, 0.1, -0.2, 0.6];
        let hc = [-0.2_f32, 0.7, -0.1, 0.4, 0.3, -0.5];
        let obs = RouteObservationFeatures {
            h_state: &hs,
            h_choice: &hc,
            candidate_count: 4,
            bound_ratio: 1.0,
            needs_args_count: 0,
            direct_entropy_nats: 0.9,
            top1_prob: 0.55,
            top2_margin: 0.10,
            direct_calibrated_supported: true,
            risk_level: 0.1,
            history_progress: 0.2,
            remaining_budget_ms: 400,
            queue_wait_ms: 0,
            action_only_request: false,
            snapshot_valid: true,
            cancelled: false,
        };
        let costs = FrozenRouteCostTable::default();
        // Measure ONLY Direct (0), Linear (1), Jam (2); tied optimal target [0.0, 0.5, 0.5, 0..]
        let sup = PairedRouteSupervision {
            measured_mask: [true, true, true, false, false, false, false],
            measured_net_gains: [0.0, 0.08, 0.08, 999.0, -999.0, 0.0, 0.0], // unmeasured garbage masked!
            optimal_route_target_dist: Some([0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0]),
        };
        let bwd = head
            .loss_and_grads_paired_pure(
                &obs,
                &costs,
                RouteUtilityAccounting::RawQualityDeductComputeOnce,
                &sup,
                1.0,
            )
            .unwrap();
        assert_eq!(bwd.valid_gain_pairs, 2);
        assert_eq!(bwd.valid_route_ce_count, 1);
        // Unmeasured route rows 3..7 must have exact 0 bias gradient
        assert!(bwd.grads.d_head_bias[3..].iter().all(|&g| g == 0.0));

        let eps = 1e-3_f32;
        for d in 0..6 {
            let mut hsp = hs;
            hsp[d] += eps;
            let mut hsm = hs;
            hsm[d] -= eps;
            let obsp = RouteObservationFeatures {
                h_state: &hsp,
                ..obs.clone()
            };
            let obsm = RouteObservationFeatures {
                h_state: &hsm,
                ..obs.clone()
            };
            let bp = head
                .loss_and_grads_paired_pure(
                    &obsp,
                    &costs,
                    RouteUtilityAccounting::RawQualityDeductComputeOnce,
                    &sup,
                    1.0,
                )
                .unwrap();
            let bm = head
                .loss_and_grads_paired_pure(
                    &obsm,
                    &costs,
                    RouteUtilityAccounting::RawQualityDeductComputeOnce,
                    &sup,
                    1.0,
                )
                .unwrap();
            let lp = bp.huber_loss_numerator + bp.route_ce_loss_numerator;
            let lm = bm.huber_loss_numerator + bm.route_ce_loss_numerator;
            let fd = ((lp - lm) / (2.0 * f64::from(eps))) as f32;
            assert!((bwd.d_h_state[d] - fd).abs() < 1e-3);
        }
    }

    #[test]
    fn c08_route_bucket_batcher_splits_mixed_k_isolates_cancellation_and_rejoins_by_id() {
        let mut batcher = RouteBucketBatcher::new();
        // K=0 text, K=1 single, K=3 direct, K=5 JAM (cancelled mid-stream!)
        let k0 = RouteBatchBucketKey::for_request(1, "inkling2_fixed", 3, "cuda", "bf16", 0, 120)
            .unwrap();
        let k1 = RouteBatchBucketKey::for_request(1, "inkling2_fixed", 1, "cuda", "bf16", 1, 80)
            .unwrap();
        let k3 = RouteBatchBucketKey::for_request(1, "inkling2_fixed", 1, "cuda", "bf16", 3, 200)
            .unwrap();
        let k5 = RouteBatchBucketKey::for_request(1, "inkling2_fixed", 1, "cuda", "bf16", 5, 210)
            .unwrap();

        let r0 = batcher
            .enqueue_request("req_text", k0, 0, 100, vec![])
            .unwrap();
        let r1 = batcher
            .enqueue_request("req_k1", k1, 0, 101, vec!["only".into()])
            .unwrap();
        let r2 = batcher
            .enqueue_request(
                "req_k3",
                k3,
                0,
                102,
                vec!["c_first".into(), "a_sec".into(), "b_third".into()],
            )
            .unwrap();
        let r3 = batcher
            .enqueue_request("req_cancel", k5, 0, 103, vec!["x1".into(), "x2".into()])
            .unwrap();

        assert_eq!(batcher.group_prefill_buckets().len(), 4);
        batcher.cancel_request("req_cancel", 7).unwrap();

        // Late callback on cancelled slot or wrong generation/epoch MUST fail closed (`C08`, `V06`)!
        let ep2 = batcher.slots()[r2].slot_epoch;
        assert!(batcher.verify_device_callback_lease(r2, 1, ep2).is_ok());
        assert!(batcher.verify_device_callback_lease(r2, 2, ep2).is_err());
        assert!(
            batcher
                .verify_device_callback_lease(r3, 1, batcher.slots()[r3].slot_epoch)
                .is_err()
        );

        let subs = batcher
            .split_by_route(&[
                (r0, ComputeRoute::Text),
                (r1, ComputeRoute::Abstain),
                (r2, ComputeRoute::Direct),
                (r3, ComputeRoute::Jam),
            ])
            .unwrap();
        assert_eq!(subs.len(), 3); // cancelled r3 excluded!

        // Return permuted scores on req_k3 -> rejoin MUST restore exact request candidate order `["c_first", "a_sec", "b_third"]`!
        let rejoined = batcher
            .rejoin_and_align(vec![
                BranchExecutionOutput {
                    request_id: "req_k3".into(),
                    executed_route: ComputeRoute::Direct,
                    scores: vec![
                        ActionScoreRowV1 {
                            action_id: "b_third".into(),
                            rank_score: 0.5,
                            choice_prob: Some(0.1),
                        },
                        ActionScoreRowV1 {
                            action_id: "c_first".into(),
                            rank_score: 2.0,
                            choice_prob: Some(0.7),
                        },
                        ActionScoreRowV1 {
                            action_id: "a_sec".into(),
                            rank_score: 1.0,
                            choice_prob: Some(0.2),
                        },
                    ],
                    generated_tokens: vec![],
                },
                BranchExecutionOutput {
                    request_id: "req_text".into(),
                    executed_route: ComputeRoute::Text,
                    scores: vec![],
                    generated_tokens: vec![101, 102, 103],
                },
                BranchExecutionOutput {
                    request_id: "req_k1".into(),
                    executed_route: ComputeRoute::Abstain,
                    scores: vec![ActionScoreRowV1 {
                        action_id: "only".into(),
                        rank_score: 1.0,
                        choice_prob: Some(1.0),
                    }],
                    generated_tokens: vec![],
                },
            ])
            .unwrap();

        assert_eq!(rejoined.len(), 4);
        assert_eq!(
            rejoined[r2]
                .aligned_scores
                .iter()
                .map(|s| s.action_id.as_str())
                .collect::<Vec<_>>(),
            vec!["c_first", "a_sec", "b_third"]
        );
        assert!(rejoined[r3].cancelled);
        assert_eq!(rejoined[r3].committed_stream_tokens, 7);
    }
}

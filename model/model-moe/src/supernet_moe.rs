//! Native sparse MoE supernet forward pass (`B1.04`) with logical source-ID
//! pool routing, SwiGLU and ReLU-squared experts, independent gated shared expert,
//! teacher/student state isolation enforcement, backward route traces, and exact
//! independent child extraction.

use std::collections::{BTreeMap, BTreeSet};
use tensvode_core_error::{CoreError, CoreResult};

use crate::{GatedSharedExpert, dense_matvec, silu_f32};

/// Supported FFN activation functions for native supernet experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SupernetActivation {
    SwiGlu,
    ReluSquared,
}

/// Execution role for verifying strict teacher/student state isolation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SupernetStateRole {
    Teacher,
    Student,
    Standalone,
}

/// Isolated execution state scope passed to [`SupernetMoeLayer::forward_subnet_checked`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SupernetStateScope {
    pub state_id: u64,
    pub role: SupernetStateRole,
    pub teacher_state_id: Option<u64>,
}

/// One expert residing inside a [`SupernetMoeLayer`] logical pool.
#[derive(Clone, Debug, PartialEq)]
pub struct SupernetExpert {
    pub source_id: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub activation: SupernetActivation,
    /// `[intermediate_dim, hidden_dim]` row-major (`Some` for `SwiGlu`, `None` for `ReluSquared`).
    pub gate_proj: Option<Vec<f32>>,
    /// `[intermediate_dim, hidden_dim]` row-major.
    pub up_proj: Vec<f32>,
    /// `[hidden_dim, intermediate_dim]` row-major.
    pub down_proj: Vec<f32>,
    /// Whether this expert's weights are currently resident/loaded for execution.
    pub loaded: bool,
}

struct ExpertTraceVectors {
    gate_pre: Option<Vec<f32>>,
    up_pre: Vec<f32>,
    post_act: Vec<f32>,
    output: Vec<f32>,
}

impl SupernetExpert {
    pub fn validate(&self, expected_hidden: usize) -> CoreResult<()> {
        if self.hidden_dim == 0 || self.intermediate_dim == 0 || self.hidden_dim != expected_hidden
        {
            return Err(CoreError::InvalidLayout(
                "SupernetExpert hidden_dim or intermediate_dim invalid",
            ));
        }
        let hf = self
            .hidden_dim
            .checked_mul(self.intermediate_dim)
            .ok_or(CoreError::InvalidLayout("SupernetExpert shape overflow"))?;
        if self.up_proj.len() != hf || self.down_proj.len() != hf {
            return Err(CoreError::InvalidLayout(
                "SupernetExpert up_proj/down_proj length mismatch",
            ));
        }
        match self.activation {
            SupernetActivation::SwiGlu => {
                let gate = self.gate_proj.as_ref().ok_or(CoreError::InvalidLayout(
                    "SwiGlu SupernetExpert missing gate_proj",
                ))?;
                if gate.len() != hf || gate.iter().any(|v| !v.is_finite()) {
                    return Err(CoreError::InvalidLayout(
                        "SwiGlu SupernetExpert invalid or non-finite gate_proj",
                    ));
                }
            }
            SupernetActivation::ReluSquared => {
                if self.gate_proj.is_some() {
                    return Err(CoreError::InvalidLayout(
                        "ReluSquared SupernetExpert must not contain gate_proj",
                    ));
                }
            }
        }
        if self.up_proj.iter().any(|v| !v.is_finite())
            || self.down_proj.iter().any(|v| !v.is_finite())
        {
            return Err(CoreError::NumericalFault(
                "SupernetExpert contains non-finite projection weights",
            ));
        }
        Ok(())
    }

    /// Evaluates one token `x` (`[hidden_dim]`), returning gate/up pre-activations, post-activation, and output.
    fn forward_with_trace(&self, x: &[f32]) -> CoreResult<ExpertTraceVectors> {
        let up_pre = dense_matvec(&self.up_proj, x, self.intermediate_dim, self.hidden_dim);
        let (gate_pre, post_act) = match self.activation {
            SupernetActivation::SwiGlu => {
                let gate_w = self.gate_proj.as_ref().ok_or(CoreError::InvalidLayout(
                    "SwiGlu SupernetExpert missing gate_proj",
                ))?;
                let gp = dense_matvec(gate_w, x, self.intermediate_dim, self.hidden_dim);
                let act: Vec<f32> = gp
                    .iter()
                    .zip(up_pre.iter())
                    .map(|(&g, &u)| silu_f32(g) * u)
                    .collect();
                (Some(gp), act)
            }
            SupernetActivation::ReluSquared => {
                let act: Vec<f32> = up_pre
                    .iter()
                    .map(|&u| {
                        let r = u.max(0.0);
                        r * r
                    })
                    .collect();
                (None, act)
            }
        };
        let out = dense_matvec(
            &self.down_proj,
            &post_act,
            self.hidden_dim,
            self.intermediate_dim,
        );
        if out.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "SupernetExpert produced non-finite output",
            ));
        }
        Ok(ExpertTraceVectors {
            gate_pre,
            up_pre,
            post_act,
            output: out,
        })
    }
}

/// Per-selected-expert forward activations and weights captured for exact backward VJP.
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertRouteTraceEntry {
    pub source_id: usize,
    pub pool_slot: usize,
    pub router_logit: f32,
    pub weight: f32,
    pub gate_pre_activation: Option<Vec<f32>>,
    pub pre_activation: Vec<f32>,
    pub post_activation: Vec<f32>,
    pub expert_output: Vec<f32>,
}

/// Complete per-token routing & shared-branch trace emitted by [`SupernetMoeLayer`].
#[derive(Clone, Debug, PartialEq)]
pub struct SupernetRouteTrace {
    pub token_index: usize,
    pub active_source_ids: Vec<usize>,
    pub selected: Vec<ExpertRouteTraceEntry>,
    pub shared_output: Option<Vec<f32>>,
    pub shared_applied_count: usize,
    pub state_id: u64,
}

/// Forward output and backward route traces from [`SupernetMoeLayer::forward_subnet`].
#[derive(Clone, Debug, PartialEq)]
pub struct SupernetForwardOutput {
    pub hidden: Vec<f32>,
    pub route_trace: Vec<SupernetRouteTrace>,
}

/// Native sparse supernet MoE layer managing a logical expert pool keyed by original
/// `source_id`, a router gate aligned to the pool, and an independent gated shared expert.
#[derive(Clone, Debug)]
pub struct SupernetMoeLayer {
    pub layer_index: usize,
    pub hidden_dim: usize,
    pub top_k: usize,
    pub experts: Vec<SupernetExpert>,
    /// `[experts.len(), hidden_dim]` row-major router projection aligned with `experts`.
    pub router_weight: Vec<f32>,
    pub shared_expert: Option<GatedSharedExpert>,
    /// Optional bound teacher state ID; student passes reusing this ID are strictly rejected.
    pub teacher_state_id: Option<u64>,
}

impl SupernetMoeLayer {
    /// Validates pool consistency, unique source IDs, router shape, and expert finiteness.
    pub fn validate(&self) -> CoreResult<()> {
        if self.hidden_dim == 0 || self.top_k == 0 || self.experts.is_empty() {
            return Err(CoreError::Config(
                "SupernetMoeLayer requires hidden_dim > 0, top_k > 0, and >= 1 expert",
            ));
        }
        if self.top_k > self.experts.len() {
            return Err(CoreError::Config(
                "SupernetMoeLayer top_k exceeds expert pool size",
            ));
        }
        let expected_router =
            self.experts
                .len()
                .checked_mul(self.hidden_dim)
                .ok_or(CoreError::InvalidLayout(
                    "SupernetMoeLayer router size overflow",
                ))?;
        if self.router_weight.len() != expected_router
            || self.router_weight.iter().any(|v| !v.is_finite())
        {
            return Err(CoreError::InvalidLayout(
                "SupernetMoeLayer invalid or non-finite router_weight",
            ));
        }
        let mut seen_ids = BTreeSet::new();
        for exp in &self.experts {
            if !seen_ids.insert(exp.source_id) {
                return Err(CoreError::Config(
                    "SupernetMoeLayer duplicate source_id in expert pool",
                ));
            }
            exp.validate(self.hidden_dim)?;
        }
        if let Some(shared) = &self.shared_expert {
            if shared.hidden_dim != self.hidden_dim
                || shared.intermediate_dim == 0
                || shared.shared_expert_gate.len() != self.hidden_dim
            {
                return Err(CoreError::InvalidLayout(
                    "SupernetMoeLayer invalid shared_expert dimensions",
                ));
            }
        }
        Ok(())
    }

    /// Executes sparse top-k forward over `active_source_ids` for one or more packed tokens
    /// (`x.len() == rows * hidden_dim`) using an isolated state ID.
    ///
    /// Strictly rejects teacher state reuse (`Some(isolated_state_id) == self.teacher_state_id`),
    /// unloaded/unlisted experts, duplicate active IDs, and non-finite activations.
    pub fn forward_subnet(
        &self,
        x: &[f32],
        active_source_ids: &[usize],
        isolated_state_id: u64,
    ) -> CoreResult<SupernetForwardOutput> {
        let scope = SupernetStateScope {
            state_id: isolated_state_id,
            role: if self.teacher_state_id.is_some() {
                SupernetStateRole::Student
            } else {
                SupernetStateRole::Standalone
            },
            teacher_state_id: self.teacher_state_id,
        };
        self.forward_subnet_checked(x, active_source_ids, &scope, false)
    }

    /// Checked forward entry explicitly guarding against teacher state reuse and duplicate
    /// shared branch addition across composed/residual paths.
    pub fn forward_subnet_checked(
        &self,
        x: &[f32],
        active_source_ids: &[usize],
        scope: &SupernetStateScope,
        shared_already_applied: bool,
    ) -> CoreResult<SupernetForwardOutput> {
        self.validate()?;
        if scope.role == SupernetStateRole::Student {
            let forbidden_teacher = scope.teacher_state_id.or(self.teacher_state_id);
            if forbidden_teacher == Some(scope.state_id) {
                return Err(CoreError::Config(
                    "student forward forbidden from reusing teacher state_id",
                ));
            }
        }
        if shared_already_applied && self.shared_expert.is_some() {
            return Err(CoreError::Config(
                "duplicate shared expert branch addition rejected",
            ));
        }
        if x.is_empty() || x.len() % self.hidden_dim != 0 {
            return Err(CoreError::InvalidLayout(
                "SupernetMoeLayer input length must be a positive multiple of hidden_dim",
            ));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "SupernetMoeLayer input contains non-finite value",
            ));
        }

        // Resolve active_source_ids -> pool slots, rejecting duplicates, missing, or unloaded experts.
        if active_source_ids.len() < self.top_k {
            return Err(CoreError::Config(
                "active_source_ids count smaller than top_k",
            ));
        }
        let source_to_slot: BTreeMap<usize, usize> = self
            .experts
            .iter()
            .enumerate()
            .map(|(slot, exp)| (exp.source_id, slot))
            .collect();
        let mut active_set = BTreeSet::new();
        let mut canonical_active: Vec<(usize, usize)> = Vec::with_capacity(active_source_ids.len());
        for &src_id in active_source_ids {
            if !active_set.insert(src_id) {
                return Err(CoreError::Config(
                    "duplicate source_id in active_source_ids",
                ));
            }
            let &pool_slot = source_to_slot.get(&src_id).ok_or(CoreError::Config(
                "requested active source_id does not exist in supernet pool",
            ))?;
            if !self.experts[pool_slot].loaded {
                return Err(CoreError::Config(
                    "cannot route to unloaded expert in supernet pool",
                ));
            }
            canonical_active.push((src_id, pool_slot));
        }
        // Sort canonically by ascending source_id so routing & reductions are permutation-invariant.
        canonical_active.sort_unstable_by_key(|&(src_id, _)| src_id);
        let canonical_active_ids: Vec<usize> =
            canonical_active.iter().map(|&(src_id, _)| src_id).collect();

        let rows = x.len() / self.hidden_dim;
        let mut hidden = vec![0.0_f32; x.len()];
        let mut route_trace = Vec::with_capacity(rows);

        for tok in 0..rows {
            let tok_x = &x[tok * self.hidden_dim..(tok + 1) * self.hidden_dim];
            // Compute logits ONLY over active loaded experts.
            let mut scored: Vec<(usize, usize, f32)> = Vec::with_capacity(canonical_active.len());
            let mut max_logit = f64::NEG_INFINITY;
            for &(src_id, pool_slot) in &canonical_active {
                let row_w = &self.router_weight
                    [pool_slot * self.hidden_dim..(pool_slot + 1) * self.hidden_dim];
                let mut dot = 0.0_f32;
                for (&w, &xi) in row_w.iter().zip(tok_x.iter()) {
                    dot = w.mul_add(xi, dot);
                }
                if !dot.is_finite() {
                    return Err(CoreError::NumericalFault(
                        "non-finite router logit in SupernetMoeLayer",
                    ));
                }
                max_logit = max_logit.max(f64::from(dot));
                scored.push((src_id, pool_slot, dot));
            }

            // Softmax over active experts in canonical ascending source_id order.
            let mut probs: Vec<(usize, usize, f32, f64)> = Vec::with_capacity(scored.len());
            let mut exp_sum = 0.0_f64;
            for &(src_id, pool_slot, logit) in &scored {
                let e = (f64::from(logit) - max_logit).exp();
                exp_sum += e;
                probs.push((src_id, pool_slot, logit, e));
            }
            for item in &mut probs {
                item.3 /= exp_sum;
            }

            // Select top-k by probability desc, logit desc, source_id asc.
            probs.sort_by(|a, b| {
                b.3.total_cmp(&a.3)
                    .then_with(|| b.2.total_cmp(&a.2))
                    .then_with(|| a.0.cmp(&b.0))
            });
            probs.truncate(self.top_k);

            let top_sum: f64 = probs.iter().map(|p| p.3).sum();
            if !top_sum.is_finite() || top_sum <= 0.0 {
                return Err(CoreError::NumericalFault(
                    "zero top-k probability sum in SupernetMoeLayer",
                ));
            }

            // Independent gated shared expert applied strictly once.
            let (mut tok_out, shared_output, shared_applied_count) =
                if let Some(shared) = &self.shared_expert {
                    let s_out = shared.forward_token(tok_x)?;
                    (s_out.clone(), Some(s_out), 1_usize)
                } else {
                    (vec![0.0_f32; self.hidden_dim], None, 0_usize)
                };

            let mut selected_entries = Vec::with_capacity(self.top_k);
            for (src_id, pool_slot, logit, prob) in probs {
                if !active_set.contains(&src_id) || !self.experts[pool_slot].loaded {
                    return Err(CoreError::Config(
                        "selected expert violated active/loaded invariant",
                    ));
                }
                let weight = (prob / top_sum) as f32;
                let trace_vecs = self.experts[pool_slot].forward_with_trace(tok_x)?;
                for (dst, &ev) in tok_out.iter_mut().zip(trace_vecs.output.iter()) {
                    *dst = ev.mul_add(weight, *dst);
                }
                selected_entries.push(ExpertRouteTraceEntry {
                    source_id: src_id,
                    pool_slot,
                    router_logit: logit,
                    weight,
                    gate_pre_activation: trace_vecs.gate_pre,
                    pre_activation: trace_vecs.up_pre,
                    post_activation: trace_vecs.post_act,
                    expert_output: trace_vecs.output,
                });
            }

            if tok_out.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "SupernetMoeLayer produced non-finite token hidden output",
                ));
            }
            hidden[tok * self.hidden_dim..(tok + 1) * self.hidden_dim].copy_from_slice(&tok_out);
            route_trace.push(SupernetRouteTrace {
                token_index: tok,
                active_source_ids: canonical_active_ids.clone(),
                selected: selected_entries,
                shared_output,
                shared_applied_count,
                state_id: scope.state_id,
            });
        }

        Ok(SupernetForwardOutput {
            hidden,
            route_trace,
        })
    }

    /// Extracts an independently owned standalone child [`SupernetMoeLayer`] containing
    /// ONLY `active_source_ids` and an independent clone of `shared_expert`.
    pub fn extract_independent_child(&self, active_source_ids: &[usize]) -> CoreResult<Self> {
        self.validate()?;
        if active_source_ids.len() < self.top_k {
            return Err(CoreError::Config(
                "extract_independent_child requires active_source_ids.len() >= top_k",
            ));
        }
        let source_to_slot: BTreeMap<usize, usize> = self
            .experts
            .iter()
            .enumerate()
            .map(|(slot, exp)| (exp.source_id, slot))
            .collect();
        let mut seen = BTreeSet::new();
        let mut child_experts = Vec::with_capacity(active_source_ids.len());
        let mut child_router = Vec::with_capacity(active_source_ids.len() * self.hidden_dim);

        for &src_id in active_source_ids {
            if !seen.insert(src_id) {
                return Err(CoreError::Config(
                    "duplicate source_id in extract_independent_child",
                ));
            }
            let &pool_slot = source_to_slot.get(&src_id).ok_or(CoreError::Config(
                "source_id not found in supernet during child extraction",
            ))?;
            if !self.experts[pool_slot].loaded {
                return Err(CoreError::Config(
                    "cannot extract unloaded expert into standalone child",
                ));
            }
            child_experts.push(self.experts[pool_slot].clone());
            child_router.extend_from_slice(
                &self.router_weight[pool_slot * self.hidden_dim..(pool_slot + 1) * self.hidden_dim],
            );
        }

        let child = Self {
            layer_index: self.layer_index,
            hidden_dim: self.hidden_dim,
            top_k: self.top_k,
            experts: child_experts,
            router_weight: child_router,
            shared_expert: self.shared_expert.clone(),
            teacher_state_id: None,
        };
        child.validate()?;
        Ok(child)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn build_supernet(activation: SupernetActivation) -> SupernetMoeLayer {
        let hidden_dim = 4;
        let inter_dim = 4;
        let source_ids = [0_usize, 2, 4, 7];
        let mut experts = Vec::new();
        let mut router_weight = Vec::new();

        for (idx, &src_id) in source_ids.iter().enumerate() {
            let s = (idx as f32 + 1.0) * 0.25;
            let gate_proj = match activation {
                SupernetActivation::SwiGlu => Some(
                    (0..inter_dim * hidden_dim)
                        .map(|i| (((i + src_id) % 5) as f32 - 2.0) * 0.2 * s)
                        .collect(),
                ),
                SupernetActivation::ReluSquared => None,
            };
            let up_proj: Vec<f32> = (0..inter_dim * hidden_dim)
                .map(|i| (((i * 3 + src_id) % 7) as f32 - 3.0) * 0.15 * s)
                .collect();
            let down_proj: Vec<f32> = (0..hidden_dim * inter_dim)
                .map(|i| (((i * 5 + src_id) % 7) as f32 - 3.0) * 0.18 * s)
                .collect();
            experts.push(SupernetExpert {
                source_id: src_id,
                hidden_dim,
                intermediate_dim: inter_dim,
                activation,
                gate_proj,
                up_proj,
                down_proj,
                loaded: true,
            });
            router_weight.extend_from_slice(&[
                0.5 + (src_id as f32) * 0.1,
                -0.25 * (idx as f32),
                0.3,
                -0.1 * (src_id as f32),
            ]);
        }

        let shared_expert = Some(GatedSharedExpert {
            hidden_dim,
            intermediate_dim: inter_dim,
            gate_proj: vec![0.2; inter_dim * hidden_dim],
            up_proj: vec![0.3; inter_dim * hidden_dim],
            down_proj: vec![0.25; hidden_dim * inter_dim],
            shared_expert_gate: vec![0.4, -0.2, 0.1, 0.3],
        });

        SupernetMoeLayer {
            layer_index: 0,
            hidden_dim,
            top_k: 2,
            experts,
            router_weight,
            shared_expert,
            teacher_state_id: Some(9001),
        }
    }

    #[test]
    fn t_b1_04_pos() {
        for act in [SupernetActivation::SwiGlu, SupernetActivation::ReluSquared] {
            let supernet = build_supernet(act);
            let x = vec![
                1.0_f32, -0.5, 0.75, 0.25, // token 0
                -0.4, 1.2, 0.3, -0.8, // token 1
            ];

            for subnet in [&[0, 2, 4, 7][..], &[0, 2], &[2, 4, 7], &[2, 7], &[7, 2]] {
                let super_out = supernet.forward_subnet(&x, subnet, 1001).unwrap();
                let child = supernet.extract_independent_child(subnet).unwrap();
                let child_out = child.forward_subnet(&x, subnet, 2002).unwrap();

                // Numerical parity between supernet fixed-subnet forward and extracted standalone child.
                assert_eq!(super_out.hidden.len(), child_out.hidden.len());
                for (&a, &b) in super_out.hidden.iter().zip(child_out.hidden.iter()) {
                    assert!((a - b).abs() <= 1e-6, "parity mismatch: {a} vs {b}");
                }
                assert_eq!(super_out.route_trace.len(), 2);
                for (st, ct) in super_out
                    .route_trace
                    .iter()
                    .zip(child_out.route_trace.iter())
                {
                    assert_eq!(st.shared_applied_count, 1);
                    assert_eq!(ct.shared_applied_count, 1);
                    assert_eq!(st.selected.len(), 2);
                    assert_eq!(ct.selected.len(), 2);
                    for (se, ce) in st.selected.iter().zip(ct.selected.iter()) {
                        assert_eq!(se.source_id, ce.source_id);
                        assert!((se.weight - ce.weight).abs() <= 1e-6);
                        assert_eq!(se.pre_activation, ce.pre_activation);
                        assert_eq!(se.post_activation, ce.post_activation);
                        assert_eq!(se.expert_output, ce.expert_output);
                    }
                }
            }

            // Dropping parent supernet must leave extracted child fully operational.
            let standalone = supernet.extract_independent_child(&[2, 7]).unwrap();
            let expected = supernet.forward_subnet(&x, &[2, 7], 1001).unwrap().hidden;
            drop(supernet);
            let after_drop = standalone.forward_subnet(&x, &[2, 7], 3003).unwrap().hidden;
            assert_eq!(after_drop, expected);
        }
    }

    #[test]
    fn t_b1_04_neg() {
        let mut supernet = build_supernet(SupernetActivation::SwiGlu);
        let x = [1.0_f32, 0.5, -0.5, 0.25];

        // 1. Student reusing teacher state_id (9001) MUST be rejected.
        assert!(supernet.forward_subnet(&x, &[2, 7], 9001).is_err());

        // 2. Duplicate shared expert branch addition MUST be rejected.
        let ok_scope = SupernetStateScope {
            state_id: 1002,
            role: SupernetStateRole::Student,
            teacher_state_id: Some(9001),
        };
        assert!(
            supernet
                .forward_subnet_checked(&x, &[2, 7], &ok_scope, true)
                .is_err()
        );

        // 3. Selecting an unloaded expert MUST be rejected.
        supernet.experts[3].loaded = false; // expert source_id 7 unloaded
        assert!(supernet.forward_subnet(&x, &[2, 7], 1002).is_err());
        assert!(supernet.extract_independent_child(&[2, 7]).is_err());

        // 4. Selecting an expert outside pool or fewer than top_k MUST be rejected.
        assert!(supernet.forward_subnet(&x, &[2, 99], 1002).is_err());
        assert!(supernet.forward_subnet(&x, &[2], 1002).is_err());
        assert!(supernet.forward_subnet(&x, &[2, 2], 1002).is_err());
    }
}

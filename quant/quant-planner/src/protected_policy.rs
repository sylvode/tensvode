//! Universal Protected-Layer Mixed-Precision Policy for `Inkling-2`, `Qwen4`, `Gemma 4`,
//! `DeepSeek-V4.1`, and general HF/GGUF model families (`T3.4`).
//!
//! Enforces a hard precision floor (`>= 4.0 bpw` / FP8) on sensitive non-FFN roles:
//! - `Router`
//! - `AttentionQkvO` (`q_proj`, `k_proj`, `v_proj`, `o_proj`)
//! - `Embed`
//! - `LmHead`
//! - `JevHead` (System-1 `JevMoRDecisionHead` / `tv-compose-jev-v2`)
//! - `DsparkHead` (speculative drafting head)
//!
//! While permitting `MoeExpertFfn` projections to compress cleanly down to `1.5–2.25 bpw`
//! inside the deterministic MCKP mixed-precision planner (`select_mixed_precision`).

use serde::{Deserialize, Serialize};
use tensvode_quant_core::{CancelToken, CoreError, CoreResult, QuantErrorCode};

use crate::plan_types::{DecisionItem, PlanConstraints, SelectedPlan};
use crate::solver::select_mixed_precision;

/// Supported model family profiles for generalized mixed-precision planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelFamilyPlanProfile {
    DeepSeekV41,
    Inkling2,
    Qwen4,
    Gemma4,
    DenseHf,
}

/// Functional role of a weight tensor governed by [`ProtectedLayerPolicy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LayerRoleKind {
    Router,
    AttentionQkvO,
    Embed,
    LmHead,
    JevHead,
    DsparkHead,
    MoeExpertFfn,
    DenseFfn,
    LoopNorm,
}

impl LayerRoleKind {
    /// Returns `true` for roles that MUST stay at `>= 4-bit / FP8` under default protection.
    #[must_use]
    pub const fn is_protected(self) -> bool {
        matches!(
            self,
            Self::Router
                | Self::AttentionQkvO
                | Self::Embed
                | Self::LmHead
                | Self::JevHead
                | Self::DsparkHead
                | Self::LoopNorm
        )
    }

    /// Infers a canonical [`LayerRoleKind`] from standard HF / GGUF / Inkling-2 tensor names.
    #[must_use]
    pub fn classify_tensor_name(name: &str) -> Self {
        let lower = name.to_ascii_lowercase();
        if lower.contains("jev_head")
            || lower.contains("jev_mor")
            || lower.contains("readout.")
            || lower.contains("writeback.")
            || lower.contains("writeback_gate")
        {
            return Self::JevHead;
        }
        if lower.contains("dspark") || lower.contains("mtp.") || lower.contains("eh_proj") {
            return Self::DsparkHead;
        }
        if lower.contains("lm_head") || lower.contains("output.weight") {
            return Self::LmHead;
        }
        if lower.contains("embed_tokens")
            || lower.contains("token_embd")
            || lower.contains("tok_embeddings")
        {
            return Self::Embed;
        }
        if lower.contains("router")
            || lower.contains("ffn_gate_inp")
            || lower.ends_with(".gate.weight")
            || lower.ends_with(".gate.bias")
        {
            return Self::Router;
        }
        if lower.contains("q_proj")
            || lower.contains("k_proj")
            || lower.contains("v_proj")
            || lower.contains("o_proj")
            || lower.contains("attn_q")
            || lower.contains("attn_k")
            || lower.contains("attn_v")
            || lower.contains("attn_output")
            || lower.contains("wq_du")
            || lower.contains("wk_dv")
            || lower.contains("wv_dv")
            || lower.contains("wo_ud")
            || lower.contains("gate_attn")
            || lower.contains("attn_sink_proj")
            || lower.contains("rel_logits_proj")
            || lower.contains("attn_res.")
            || lower.contains("vision")
            || lower.contains("mm_projector")
        {
            return Self::AttentionQkvO;
        }
        if lower.contains("norm") || lower.contains("sconv") {
            return Self::LoopNorm;
        }
        if lower.contains("experts")
            || lower.contains("_exps")
            || lower.contains("w13_weight")
            || lower.contains("w2_weight")
        {
            return Self::MoeExpertFfn;
        }
        Self::DenseFfn
    }
}

/// Explicit precision floors enforced before and after mixed-precision MCKP planning.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProtectedLayerPolicy {
    /// Minimum bits-per-weight (`bpw_x100`, e.g., `400` = `4.00 bpw` / INT4 / FP8) for protected roles.
    pub protected_min_bpw_x100: u32,
    /// Minimum bits-per-weight allowed for MoE Expert FFN layers (default `150` = `1.50 bpw`).
    pub moe_expert_min_bpw_x100: u32,
    /// Minimum bits-per-weight allowed for dense FFN layers (default `250` = `2.50 bpw`).
    pub dense_ffn_min_bpw_x100: u32,
    /// Minimum bits-per-weight for `Embed` and `LmHead` (`>= protected_min_bpw_x100`; `800` = 8-bit).
    #[serde(default)]
    pub embed_lm_head_min_bpw_x100: u32,
    /// Minimum bits-per-weight for `JevHead` + `ZeroInitGatedWriteback` (`1600` = BF16).
    #[serde(default)]
    pub jev_head_min_bpw_x100: u32,
}

impl Default for ProtectedLayerPolicy {
    fn default() -> Self {
        Self {
            protected_min_bpw_x100: 400, // >= 4-bit / FP8 on Router, Attn, Embed, LM-Head, JEV, dspark
            moe_expert_min_bpw_x100: 150, // 1.50..2.25 bpw allowed for MoE Experts FFN
            dense_ffn_min_bpw_x100: 250,
            embed_lm_head_min_bpw_x100: 400,
            jev_head_min_bpw_x100: 400,
        }
    }
}

impl ProtectedLayerPolicy {
    /// Strict production mixed-precision policy for `Inkling-2-Mini` 128-expert `~2.0 bpw` `TVQPACK`:
    /// - `Router >= 4.0 bpw`
    /// - `AttentionQkvO >= 4.0 bpw`
    /// - `Embed` / `LmHead >= 8.0 bpw`
    /// - `JevHead` + `ZeroInitGatedWriteback == 16.0 bpw` (BF16)
    /// - `128 MoE Experts -> 1.50..=2.25 bpw` (`~2.0 bpw` target)
    #[must_use]
    pub const fn inkling2_2bpw_production() -> Self {
        Self {
            protected_min_bpw_x100: 400,
            moe_expert_min_bpw_x100: 150,
            dense_ffn_min_bpw_x100: 250,
            embed_lm_head_min_bpw_x100: 800,
            jev_head_min_bpw_x100: 1600,
        }
    }

    #[must_use]
    pub const fn min_bpw_x100_for_role(&self, role: LayerRoleKind) -> u32 {
        match role {
            LayerRoleKind::JevHead => {
                if self.jev_head_min_bpw_x100 > self.protected_min_bpw_x100 {
                    self.jev_head_min_bpw_x100
                } else {
                    self.protected_min_bpw_x100
                }
            }
            LayerRoleKind::Embed | LayerRoleKind::LmHead => {
                if self.embed_lm_head_min_bpw_x100 > self.protected_min_bpw_x100 {
                    self.embed_lm_head_min_bpw_x100
                } else {
                    self.protected_min_bpw_x100
                }
            }
            r if r.is_protected() => self.protected_min_bpw_x100,
            LayerRoleKind::MoeExpertFfn => self.moe_expert_min_bpw_x100,
            LayerRoleKind::DenseFfn => self.dense_ffn_min_bpw_x100,
            _ => self.protected_min_bpw_x100,
        }
    }
}

/// Decision item annotated with its functional [`LayerRoleKind`] for policy-enforced planning.
#[derive(Clone, Debug)]
pub struct ProtectedDecisionItem {
    pub role: LayerRoleKind,
    pub item: DecisionItem,
}

/// Result of family-aware protected-layer mixed-precision planning.
#[derive(Clone, Debug)]
pub struct ProtectedFamilyPlan {
    pub profile: ModelFamilyPlanProfile,
    pub policy: ProtectedLayerPolicy,
    pub plan: SelectedPlan,
    pub protected_item_count: usize,
    pub moe_expert_item_count: usize,
}

/// Filters candidate options strictly by [`ProtectedLayerPolicy`], executes deterministic
/// `select_mixed_precision`, and verifies that every protected layer meets its `>= 4-bit / FP8`
/// floor while permitting MoE experts to compress down to `1.50–2.25 bpw`.
pub fn build_family_mixed_precision_plan(
    profile: ModelFamilyPlanProfile,
    items: Vec<ProtectedDecisionItem>,
    constraints: &PlanConstraints,
    policy: &ProtectedLayerPolicy,
    cancel: &CancelToken,
) -> CoreResult<ProtectedFamilyPlan> {
    if items.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "build_family_mixed_precision_plan",
            "decision items list must be non-empty",
        ));
    }

    let mut filtered_items = Vec::with_capacity(items.len());
    let mut role_by_item_id = std::collections::BTreeMap::new();
    let mut protected_item_count = 0_usize;
    let mut moe_expert_item_count = 0_usize;

    for pdi in items {
        let floor = policy.min_bpw_x100_for_role(pdi.role);
        if pdi.role.is_protected() {
            protected_item_count += 1;
        } else if pdi.role == LayerRoleKind::MoeExpertFfn {
            moe_expert_item_count += 1;
        }
        role_by_item_id.insert(pdi.item.item_id.clone(), pdi.role);

        let mut item = pdi.item;
        item.options.retain(|opt| opt.bits_x100 >= floor);
        if item.options.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "build_family_mixed_precision_plan",
                format!(
                    "item `{}` (role {:?}) has zero candidates meeting protected floor >= {:.2} bpw",
                    item.item_id,
                    pdi.role,
                    f64::from(floor) / 100.0
                ),
            ));
        }
        filtered_items.push(item);
    }

    let plan = select_mixed_precision(&filtered_items, constraints, cancel)?.into_result()?;

    // Post-solve invariant audit: verify every selected protected item strictly obeys the floor.
    for choice in &plan.choices {
        if let Some(&role) = role_by_item_id.get(&choice.item_id) {
            let floor = policy.min_bpw_x100_for_role(role);
            if choice.bits_x100 < floor {
                return Err(CoreError::quant(
                    QuantErrorCode::BudgetInfeasible,
                    "build_family_mixed_precision_plan",
                    format!(
                        "selected choice for protected item `{}` violated floor: {} < {}",
                        choice.item_id, choice.bits_x100, floor
                    ),
                ));
            }
        }
    }

    Ok(ProtectedFamilyPlan {
        profile,
        policy: *policy,
        plan,
        protected_item_count,
        moe_expert_item_count,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;
    use crate::capacity::BASELINE_CONTEXT_TOKENS_1M;
    use crate::memory_ledger::{MemoryDomainCeiling, MemoryDomainId};
    use crate::plan_types::{CandidateOption, DecisionItem, PlanConstraints};

    fn mk_opt(id: &str, bits_x100: u32, bytes: u64, loss: f64) -> CandidateOption {
        CandidateOption {
            option_id: id.to_string(),
            format_id: format!("fmt.{id}"),
            bits_x100,
            index_bits: u128::from(bits_x100) * 80,
            bytes_by_domain: BTreeMap::from([("unified:0".to_string(), bytes)]),
            distortion_loss: loss,
            decode_latency_us: 100,
        }
    }

    #[test]
    fn t3_inkling2_protected_layer_policy_enforces_4bit_floor_and_compresses_moe_experts() {
        let all_opts = || {
            vec![
                mk_opt("ih4_1p75", 175, 1750, 0.08),
                mk_opt("iq2_2p25", 225, 2250, 0.04),
                mk_opt("int4_4p00", 400, 4000, 0.01),
                mk_opt("fp8_8p00", 800, 8000, 0.001),
            ]
        };
        let names = [
            ("blk.0.ffn_gate_inp.weight", LayerRoleKind::Router),
            ("blk.0.attn_q.weight", LayerRoleKind::AttentionQkvO),
            ("token_embd.weight", LayerRoleKind::Embed),
            ("lm_head.weight", LayerRoleKind::LmHead),
            ("jev_mor.expert_proj", LayerRoleKind::JevHead),
            ("dspark.eh_proj.weight", LayerRoleKind::DsparkHead),
            ("blk.4.ffn_down_exps.weight", LayerRoleKind::MoeExpertFfn),
            ("blk.5.ffn_up_exps.weight", LayerRoleKind::MoeExpertFfn),
        ];
        let mut items = Vec::new();
        for (layer_idx, (name, expected_role)) in names.iter().enumerate() {
            let inferred = LayerRoleKind::classify_tensor_name(name);
            assert_eq!(inferred, *expected_role, "misclassified {name}");
            items.push(ProtectedDecisionItem {
                role: inferred,
                item: DecisionItem {
                    item_id: (*name).to_string(),
                    layer_idx: layer_idx as u32,
                    role: format!("{inferred:?}"),
                    scalar_count: 8_000,
                    options: all_opts(),
                },
            });
        }
        // Tight memory ceiling (28_000 B): 6 protected * 4000 B = 24_000 B -> remaining 4_000 B
        // forces MoE experts to compress cleanly to 1.75 / 2.25 bpw while protected stay >= 4.00 bpw!
        let constraints = PlanConstraints {
            ceilings: vec![MemoryDomainCeiling {
                domain: MemoryDomainId("unified:0".to_string()),
                ceiling_bytes: 28_000,
                reserve_bytes: 0,
            }],
            fixed_allocations: Vec::new(),
            bit_ceiling: None,
            required_context_tokens: BASELINE_CONTEXT_TOKENS_1M,
            required_concurrency: 1,
            required_router_top_k: 8,
            excluded_choices: BTreeSet::new(),
            max_iterations: 64,
        };
        let policy = ProtectedLayerPolicy::default();
        let cancel = CancelToken::new();
        let res = build_family_mixed_precision_plan(
            ModelFamilyPlanProfile::Inkling2,
            items,
            &constraints,
            &policy,
            &cancel,
        )
        .unwrap();

        assert_eq!(res.protected_item_count, 6);
        assert_eq!(res.moe_expert_item_count, 2);
        for c in &res.plan.choices {
            let role = LayerRoleKind::classify_tensor_name(&c.item_id);
            if role.is_protected() {
                assert!(
                    c.bits_x100 >= 400,
                    "protected {} fell below 4.00 bpw: {}",
                    c.item_id,
                    c.bits_x100
                );
            } else {
                assert!(
                    (150..=225).contains(&c.bits_x100),
                    "MoE expert {} expected in 1.50..=2.25 bpw, got {}",
                    c.item_id,
                    c.bits_x100
                );
            }
        }
    }
}

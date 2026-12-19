//! Sidecar math-specification bindings for `OpRegistry` model operators and all 68
//! quantization `ALL_OP_IDS` (`B05`, Quant-68 alignment).
//!
//! Links every operator to its math specification ID, semantic version, responsible crate,
//! positive/negative test IDs (`Q01-P..Q68-P` / `Q01-N..Q68-N`), execution backends,
//! fallback policy, and state ports, while producing explicit diff manifests on any added
//! or missing entry.

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_quant_ir::{ALL_OP_IDS, AcceptanceKind, OpId};

use crate::op_registry::OpRegistry;

/// One sidecar binding linking a Tensvode operator to its versioned math specification (`B05`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpMathBinding {
    pub op_key: String,
    pub op_name: String,
    pub direction: String,
    pub owner_crate: String,
    pub acceptance: String,
    pub primary_ticket: String,
    pub positive_test_id: String,
    pub negative_test_id: String,
    pub math_spec_id: String,
    pub semantic_version: String,
    pub execution_backends: Vec<String>,
    pub fallback_policy: String,
    pub state_ports: Vec<String>,
}

/// Deterministic difference report between an expected operator catalog and an observed set (`B05`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpBindingDiff {
    pub added: Vec<String>,
    pub missing: Vec<String>,
    pub missing_owner: Vec<String>,
    pub missing_test_ids: Vec<String>,
}

impl OpBindingDiff {
    /// Returns `true` only when added, missing, missing_owner, and missing_test_ids are all empty.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.added.is_empty()
            && self.missing.is_empty()
            && self.missing_owner.is_empty()
            && self.missing_test_ids.is_empty()
    }
}

/// Authoritative sidecar registry binding all 68 `ALL_OP_IDS` and canonical `OpRegistry` ops (`B05`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpBindingSidecar {
    pub quant_bindings: BTreeMap<String, OpMathBinding>,
    pub model_bindings: BTreeMap<String, OpMathBinding>,
}

/// Returns `(direction, positive_test_id, negative_test_id, math_spec_id, fallback_policy, state_ports)`
/// for each of the 68 canonical `OpId` entries matching `Quant-68.csv`.
fn quant_op_math_meta(
    op: OpId,
) -> (
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'static [&'static str],
) {
    match op {
        OpId::FormatResolveV1 => (
            "D01",
            "Q01-P",
            "Q01-N",
            "shape.dense_view.validate@v1",
            "fail_closed_unknown_format",
            &[],
        ),
        OpId::BlockValidateV1 => (
            "D01",
            "Q02-P",
            "Q02-N",
            "shape.dense_view.validate@v1",
            "fail_closed_geometry_fault",
            &[],
        ),
        OpId::BitsPackV1 => (
            "D01",
            "Q03-P",
            "Q03-N",
            "shape.dense_view.validate@v1",
            "fail_closed_bit_range",
            &[],
        ),
        OpId::BitsUnpackV1 => (
            "D01",
            "Q04-P",
            "Q04-N",
            "shape.dense_view.validate@v1",
            "fail_closed_short_payload",
            &[],
        ),
        OpId::WeightQuantizeV1 => (
            "D05",
            "Q05-P",
            "Q05-N",
            "quant.gptq_fit_block@v1",
            "fail_closed_no_silent_rtn",
            &[],
        ),
        OpId::WeightDequantizeV1 => (
            "D05",
            "Q06-P",
            "Q06-N",
            "quant.gptq_fit_block@v1",
            "cpu_reference_declared",
            &[],
        ),
        OpId::WeightRequantizeV1 => (
            "D05",
            "Q07-P",
            "Q07-N",
            "quant.gptq_fit_block@v1",
            "fail_closed_unapproved_lossy",
            &[],
        ),
        OpId::LayoutRepackV1 => (
            "D01",
            "Q08-P",
            "Q08-N",
            "shape.dense_view.validate@v1",
            "fail_closed_non_bijective",
            &[],
        ),
        OpId::FloatCastV1 => (
            "D02",
            "Q09-P",
            "Q09-N",
            "dtype.float_cast@v1",
            "declare_ftz_branch_or_cpu_ref",
            &[],
        ),
        OpId::Nf4LookupV1 => (
            "D02",
            "Q10-P",
            "Q10-N",
            "dtype.float_cast@v1",
            "cpu_reference_declared",
            &[],
        ),
        OpId::ScaleNestedV1 => (
            "D02",
            "Q11-P",
            "Q11-N",
            "dtype.float_cast@v1",
            "fail_closed_group_mismatch",
            &[],
        ),
        OpId::Nvfp4MicroScaleV1 => (
            "D02",
            "Q12-P",
            "Q12-N",
            "dtype.float_cast@v1",
            "fail_closed_scale_layout",
            &[],
        ),
        OpId::AffineDecodeV1 => (
            "D02",
            "Q13-P",
            "Q13-N",
            "dtype.float_cast@v1",
            "cpu_reference_declared",
            &[],
        ),
        OpId::ActivationQuantizeV1 => (
            "D05",
            "Q14-P",
            "Q14-N",
            "quant.gptq_fit_block@v1",
            "fail_closed_non_finite",
            &[],
        ),
        OpId::ActivationDequantizeV1 => (
            "D05",
            "Q15-P",
            "Q15-N",
            "quant.gptq_fit_block@v1",
            "cpu_reference_declared",
            &[],
        ),
        OpId::ChannelScalePairV1 => (
            "D05",
            "Q16-P",
            "Q16-N",
            "quant.gptq_fit_block@v1",
            "fail_closed_zero_scale",
            &[],
        ),
        OpId::RotationForwardV1 => (
            "D03",
            "Q17-P",
            "Q17-N",
            "linalg.matmul_tiled@v1",
            "fail_closed_invalid_block",
            &[],
        ),
        OpId::RotationInverseV1 => (
            "D03",
            "Q18-P",
            "Q18-N",
            "linalg.matmul_tiled@v1",
            "fail_closed_sign_mismatch",
            &[],
        ),
        OpId::ResidualFitV1 => (
            "D06",
            "Q19-P",
            "Q19-N",
            "quant.low_rank_correction_fit@v1",
            "fail_closed_invalid_mask",
            &[],
        ),
        OpId::ResidualMergeV1 => (
            "D06",
            "Q20-P",
            "Q20-N",
            "quant.low_rank_correction_fit@v1",
            "fail_closed_non_contiguous_prefix",
            &[],
        ),
        OpId::VqTrainV1 => (
            "D05",
            "Q21-P",
            "Q21-N",
            "quant.gptq_fit_block@v1",
            "fail_closed_empty_cluster",
            &[],
        ),
        OpId::VqAssignV1 => (
            "D05",
            "Q22-P",
            "Q22-N",
            "quant.gptq_fit_block@v1",
            "deterministic_min_id_tie",
            &[],
        ),
        OpId::VqGatherV1 => (
            "D01",
            "Q23-P",
            "Q23-N",
            "shape.dense_view.validate@v1",
            "fail_closed_oob_index",
            &[],
        ),
        OpId::DotGroupedV1 => (
            "D03",
            "Q24-P",
            "Q24-N",
            "linalg.matmul_tiled@v1",
            "propagate_dot_error",
            &[],
        ),
        OpId::LinearGemvV1 => (
            "D03",
            "Q25-P",
            "Q25-N",
            "linalg.matmul_tiled@v1",
            "explicit_cpu_fallback_traced",
            &[],
        ),
        OpId::LinearGemmV1 => (
            "D03",
            "Q26-P",
            "Q26-N",
            "linalg.matmul_tiled@v1",
            "explicit_cpu_fallback_traced",
            &[],
        ),
        OpId::LinearFusedV1 => (
            "D03",
            "Q27-P",
            "Q27-N",
            "linalg.matmul_tiled@v1",
            "unfused_same_order_fallback",
            &[],
        ),
        OpId::AliasProjectV1 => (
            "D17",
            "Q28-P",
            "Q28-N",
            "model_ir.splice_manifest_verify@v1",
            "fail_closed_alias_violation",
            &["weight_alias"],
        ),
        OpId::TableGatherV1 => (
            "D01",
            "Q29-P",
            "Q29-N",
            "shape.dense_view.validate@v1",
            "fail_closed_oob_index",
            &[],
        ),
        OpId::MoeBucketV1 => (
            "D12",
            "Q30-P",
            "Q30-N",
            "moe.route_and_dispatch@v1",
            "fail_closed_invalid_route",
            &[],
        ),
        OpId::MoeGateUpV1 => (
            "D12",
            "Q31-P",
            "Q31-N",
            "moe.route_and_dispatch@v1",
            "explicit_cpu_fallback_traced",
            &[],
        ),
        OpId::MoeDownV1 => (
            "D12",
            "Q32-P",
            "Q32-N",
            "moe.route_and_dispatch@v1",
            "explicit_cpu_fallback_traced",
            &[],
        ),
        OpId::MoeReduceV1 => (
            "D12",
            "Q33-P",
            "Q33-N",
            "moe.route_and_dispatch@v1",
            "explicit_cpu_fallback_traced",
            &[],
        ),
        OpId::ChannelSelectV1 => (
            "D17",
            "Q34-P",
            "Q34-N",
            "model_ir.splice_manifest_verify@v1",
            "fail_closed_unaligned_cut",
            &[],
        ),
        OpId::KvEncodeV1 => (
            "D13",
            "Q35-P",
            "Q35-N",
            "kv.arena_page_transaction@v1",
            "fail_closed_page_bounds",
            &["kv_page"],
        ),
        OpId::KvDecodeV1 => (
            "D13",
            "Q36-P",
            "Q36-N",
            "kv.arena_page_transaction@v1",
            "fail_closed_role_mismatch",
            &["kv_page"],
        ),
        OpId::KvSlotRebindV1 => (
            "D13",
            "Q37-P",
            "Q37-N",
            "kv.arena_page_transaction@v1",
            "fail_closed_stale_generation",
            &["kv_lease", "kv_page"],
        ),
        OpId::StatsObserveV1 => (
            "D22",
            "Q38-P",
            "Q38-N",
            "bench.service_regression_and_holm@v1",
            "fail_closed_non_finite",
            &["stats_acc"],
        ),
        OpId::StatsScoreV1 => (
            "D22",
            "Q39-P",
            "Q39-N",
            "bench.service_regression_and_holm@v1",
            "fail_closed_empty_support",
            &[],
        ),
        OpId::PlanSelectV1 => (
            "D21",
            "Q40-P",
            "Q40-N",
            "runtime.continuous_scheduler_step@v1",
            "fail_closed_infeasible_budget",
            &[],
        ),
        OpId::PlanLowerV1 => (
            "D17",
            "Q41-P",
            "Q41-N",
            "model_ir.splice_manifest_verify@v1",
            "fail_closed_missing_bridge",
            &["sync_event"],
        ),
        OpId::PackageSealV1 => (
            "D17",
            "Q42-P",
            "Q42-N",
            "model_ir.splice_manifest_verify@v1",
            "fail_closed_duplicate_id",
            &[],
        ),
        OpId::PackageVerifyV1 => (
            "D17",
            "Q43-P",
            "Q43-N",
            "model_ir.splice_manifest_verify@v1",
            "fail_closed_corrupt_package",
            &[],
        ),
        OpId::PackageStreamVerifyV1 => (
            "D13",
            "Q44-P",
            "Q44-N",
            "kv.arena_page_transaction@v1",
            "fail_closed_short_read",
            &["stream_cursor"],
        ),
        OpId::QatFakeQuantV1 => (
            "D14",
            "Q45-P",
            "Q45-N",
            "autodiff.central_finite_diff_check@v1",
            "fail_closed_scale_mismatch",
            &[],
        ),
        OpId::QatSteV1 => (
            "D14",
            "Q46-P",
            "Q46-N",
            "autodiff.central_finite_diff_check@v1",
            "ste_rule_declared_separately",
            &[],
        ),
        OpId::RecoveryCompareV1 => (
            "D18",
            "Q47-P",
            "Q47-N",
            "trainer_eval.paired_generalization_gate@v1",
            "fail_closed_base_mismatch",
            &[],
        ),
        OpId::BenchReplayV1 => (
            "D22",
            "Q48-P",
            "Q48-N",
            "bench.service_regression_and_holm@v1",
            "replay_never_certifies_hw_speed",
            &[],
        ),
        OpId::VqPairPackV1 => (
            "D01",
            "Q49-P",
            "Q49-N",
            "shape.dense_view.validate@v1",
            "fail_closed_index_overflow",
            &[],
        ),
        OpId::GptqFitBlockV1 => (
            "D05",
            "Q50-P",
            "Q50-N",
            "quant.gptq_fit_block@v1",
            "fail_closed_no_silent_rtn",
            &[],
        ),
        OpId::CorrectionFitV1 => (
            "D06",
            "Q51-P",
            "Q51-N",
            "quant.low_rank_correction_fit@v1",
            "keep_uncorrected_on_non_converge",
            &[],
        ),
        OpId::CorrectionApplyV1 => (
            "D06",
            "Q52-P",
            "Q52-N",
            "quant.low_rank_correction_fit@v1",
            "fail_closed_coord_domain_mismatch",
            &[],
        ),
        OpId::ExpertResolveSlotsV1 => (
            "D12",
            "Q53-P",
            "Q53-N",
            "moe.route_and_dispatch@v1",
            "fail_closed_stale_slot_gen",
            &["expert_slot"],
        ),
        OpId::ExpertReplayTraceV1 => (
            "D12",
            "Q54-P",
            "Q54-N",
            "moe.route_and_dispatch@v1",
            "fail_closed_incomplete_trace",
            &["expert_slot"],
        ),
        OpId::DraftVerifyCommitV1 => (
            "D07",
            "Q55-P",
            "Q55-N",
            "decode.speculative_verify@v1",
            "fallback_standard_decode_pre_emit",
            &["kv_commit", "rng_cursor"],
        ),
        OpId::HeadReduceCandidatesV1 => (
            "D08",
            "Q56-P",
            "Q56-N",
            "decode.sample_filtered_distribution@v1",
            "fallback_full_dist_for_sampling",
            &[],
        ),
        OpId::DsDecodeSourceV1 => (
            "D17",
            "Q57-P",
            "Q57-N",
            "model_ir.splice_manifest_verify@v1",
            "fail_closed_codec_mismatch",
            &[],
        ),
        OpId::DsRouteV1 => (
            "D12",
            "Q58-P",
            "Q58-N",
            "moe.route_and_dispatch@v1",
            "preserve_shrink_policy_explicit",
            &[],
        ),
        OpId::DsAttendV1 => (
            "D09",
            "Q59-P",
            "Q59-N",
            "attn.online_softmax_sparse_merge@v1",
            "unsharded_same_support_fallback",
            &["kv_window", "index_k_cache"],
        ),
        OpId::DsHcMixV1 => (
            "D11",
            "Q60-P",
            "Q60-N",
            "recurrent.gated_deltanet_step@v1",
            "fail_closed_non_finite",
            &["hc_streams"],
        ),
        OpId::EngramLookupIdsV1 => (
            "D01",
            "Q61-P",
            "Q61-N",
            "shape.dense_view.validate@v1",
            "fail_closed_invalid_utf8",
            &[],
        ),
        OpId::EngramVerifyPagesV1 => (
            "D13",
            "Q62-P",
            "Q62-N",
            "kv.arena_page_transaction@v1",
            "fail_closed_missing_page",
            &["engram_page"],
        ),
        OpId::EngramInjectV1 => (
            "D17",
            "Q63-P",
            "Q63-N",
            "model_ir.splice_manifest_verify@v1",
            "fail_closed_stream_mismatch",
            &["hc_streams"],
        ),
        OpId::LdlqFitPairsV1 => (
            "D05",
            "Q64-P",
            "Q64-N",
            "quant.gptq_fit_block@v1",
            "fail_closed_non_spd",
            &[],
        ),
        OpId::ResidualOrthoProjectV1 => (
            "D06",
            "Q65-P",
            "Q65-N",
            "quant.low_rank_correction_fit@v1",
            "fail_closed_singular_basis",
            &[],
        ),
        OpId::AttnSinkCalibrateV1 => (
            "D09",
            "Q66-P",
            "Q66-N",
            "attn.online_softmax_sparse_merge@v1",
            "fail_closed_duplicate_fold",
            &["sink_state"],
        ),
        OpId::ResidualEvidenceSteerV1 => (
            "D18",
            "Q67-P",
            "Q67-N",
            "trainer_eval.paired_generalization_gate@v1",
            "bitwise_identity_above_threshold",
            &[],
        ),
        OpId::RotationCayleyFitV1 => (
            "D10",
            "Q68-P",
            "Q68-N",
            "rope.apply_rotary_embedding@v1",
            "fail_closed_non_skew_symmetric",
            &[],
        ),
    }
}

fn acceptance_str(a: AcceptanceKind) -> &'static str {
    match a {
        AcceptanceKind::Exact => "Exact",
        AcceptanceKind::Fp => "Fp",
        AcceptanceKind::Quality => "Quality",
    }
}

fn model_op_direction_and_spec(op: &str) -> (&'static str, &'static str, &'static [&'static str]) {
    match op {
        "Attention" => ("D09", "attn.online_softmax_sparse_merge@v1", &["kv_cache"]),
        "GdnRecurrent" | "Mamba2" => (
            "D11",
            "recurrent.gated_deltanet_step@v1",
            &["recurrent_state"],
        ),
        "MoeLayer" | "LatentMoeLayer" => ("D12", "moe.route_and_dispatch@v1", &["expert_slots"]),
        "MatMul" | "SwiGluFfn" | "LmHead" | "FinalNormLmHead" => {
            ("D03", "linalg.matmul_tiled@v1", &[])
        }
        "RmsNorm" | "ResidualAdd" => ("D04", "info.log_softmax_kl_ce@v1", &[]),
        "LowRankBridge" | "CrossModelBridge" | "WritebackGate" | "ZeroInitGatedWriteback" => (
            "D17",
            "model_ir.splice_manifest_verify@v1",
            &["writeback_pass"],
        ),
        "ActionHead" | "ReadOnlyHead" | "Head" => ("D16", "distill.repr_health_eval@v1", &[]),
        "Embedding" | "Embed" | "TapObserver" => ("D01", "shape.dense_view.validate@v1", &[]),
        _ => (
            "D17",
            "model_ir.splice_manifest_verify@v1",
            &["layer_state"],
        ),
    }
}

impl OpBindingSidecar {
    /// Builds and validates the complete sidecar binding table covering all 68 `ALL_OP_IDS`
    /// and every operator registered in `OpRegistry::default_catalog()`.
    pub fn build_default() -> CoreResult<Self> {
        let mut quant_bindings = BTreeMap::new();
        for op in ALL_OP_IDS {
            let meta = op.meta();
            let (dir, pos_id, neg_id, spec_id, fallback, ports) = quant_op_math_meta(op);
            let binding = OpMathBinding {
                op_key: format!("{op:?}"),
                op_name: meta.name.to_string(),
                direction: dir.to_string(),
                owner_crate: meta.owner_crate.to_string(),
                acceptance: acceptance_str(meta.acceptance).to_string(),
                primary_ticket: meta.primary_ticket.to_string(),
                positive_test_id: pos_id.to_string(),
                negative_test_id: neg_id.to_string(),
                math_spec_id: spec_id.to_string(),
                semantic_version: "v1".to_string(),
                execution_backends: vec![
                    "cpu".to_string(),
                    "cuda".to_string(),
                    "metal".to_string(),
                ],
                fallback_policy: fallback.to_string(),
                state_ports: ports.iter().map(|s| (*s).to_string()).collect(),
            };
            if quant_bindings
                .insert(binding.op_name.clone(), binding)
                .is_some()
            {
                return Err(CoreError::Config("duplicate quant op binding detected"));
            }
        }
        if quant_bindings.len() != 68 {
            return Err(CoreError::Config(
                "Quant-68 sidecar binding count must equal 68",
            ));
        }

        let reg = OpRegistry::default_catalog();
        let mut model_bindings = BTreeMap::new();
        for (idx, op_name) in reg.registered_names().into_iter().enumerate() {
            let spec = reg
                .lookup(op_name, 1)
                .ok_or(CoreError::Config("missing registered model op"))?;
            let (dir, math_spec, ports) = model_op_direction_and_spec(op_name);
            let binding = OpMathBinding {
                op_key: format!("ModelOp::{op_name}"),
                op_name: op_name.to_string(),
                direction: dir.to_string(),
                owner_crate: "tensvode-model-ir".to_string(),
                acceptance: if spec.stateful {
                    "Fp".to_string()
                } else {
                    "Exact".to_string()
                },
                primary_ticket: "B05".to_string(),
                positive_test_id: format!("M-OP-{:02}-P", idx + 1),
                negative_test_id: format!("M-OP-{:02}-N", idx + 1),
                math_spec_id: math_spec.to_string(),
                semantic_version: format!("v{}", spec.max_version),
                execution_backends: vec![
                    "cpu".to_string(),
                    "cuda".to_string(),
                    "metal".to_string(),
                ],
                fallback_policy: "fail_closed_backend_mismatch".to_string(),
                state_ports: ports.iter().map(|s| (*s).to_string()).collect(),
            };
            model_bindings.insert(op_name.to_string(), binding);
        }

        let sidecar = Self {
            quant_bindings,
            model_bindings,
        };
        let expected_quant: Vec<String> = ALL_OP_IDS
            .iter()
            .map(|id| id.meta().name.to_string())
            .collect();
        let diff = sidecar.diff_against_quant_names(&expected_quant);
        if !diff.is_clean() {
            return Err(CoreError::Config(
                "Quant-68 sidecar failed completeness/owner/test-id audit",
            ));
        }
        Ok(sidecar)
    }

    /// Computes a deterministic [`OpBindingDiff`] against an observed list of quant operator names.
    #[must_use]
    pub fn diff_against_quant_names(&self, observed_names: &[String]) -> OpBindingDiff {
        let bound: BTreeSet<&str> = self.quant_bindings.keys().map(String::as_str).collect();
        let observed: BTreeSet<&str> = observed_names.iter().map(String::as_str).collect();
        let added = observed
            .difference(&bound)
            .map(|s| (*s).to_string())
            .collect();
        let missing = bound
            .difference(&observed)
            .map(|s| (*s).to_string())
            .collect();
        let mut missing_owner = Vec::new();
        let mut missing_test_ids = Vec::new();
        for (name, b) in &self.quant_bindings {
            if b.owner_crate.trim().is_empty() {
                missing_owner.push(name.clone());
            }
            if b.positive_test_id.trim().is_empty() || b.negative_test_id.trim().is_empty() {
                missing_test_ids.push(name.clone());
            }
        }
        OpBindingDiff {
            added,
            missing,
            missing_owner,
            missing_test_ids,
        }
    }

    /// Renders the complete Quant-68 + Model-Op sidecar table as deterministic CSV.
    #[must_use]
    pub fn to_csv(&self) -> String {
        let mut out = String::from(
            "catalog,op_key,op_name,direction,owner_crate,acceptance,primary_ticket,positive_test_id,negative_test_id,math_spec_id,semantic_version,execution_backends,fallback_policy,state_ports\n",
        );
        for (catalog, map) in [
            ("quant68", &self.quant_bindings),
            ("model_ir", &self.model_bindings),
        ] {
            for b in map.values() {
                out.push_str(&format!(
                    "{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
                    catalog,
                    b.op_key,
                    b.op_name,
                    b.direction,
                    b.owner_crate,
                    b.acceptance,
                    b.primary_ticket,
                    b.positive_test_id,
                    b.negative_test_id,
                    b.math_spec_id,
                    b.semantic_version,
                    b.execution_backends.join("|"),
                    b.fallback_policy,
                    b.state_ports.join("|"),
                ));
            }
        }
        out
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn b05_binds_all_68_quant_ops_and_model_ops_and_detects_added_or_missing_entries() {
        let sidecar = OpBindingSidecar::build_default().unwrap();
        assert_eq!(sidecar.quant_bindings.len(), 68);
        assert!(sidecar.model_bindings.len() >= 28);

        let exact_names: Vec<String> = ALL_OP_IDS
            .iter()
            .map(|id| id.meta().name.to_string())
            .collect();
        let clean = sidecar.diff_against_quant_names(&exact_names);
        assert!(clean.is_clean());

        // Negative control 1: newly added unregistered op -> captured in `added`.
        let mut with_extra = exact_names.clone();
        with_extra.push("experimental.unregistered.v1".to_string());
        let diff_add = sidecar.diff_against_quant_names(&with_extra);
        assert!(!diff_add.is_clean());
        assert_eq!(diff_add.added, vec!["experimental.unregistered.v1"]);
        assert!(diff_add.missing.is_empty());

        // Negative control 2: disappeared op -> captured in `missing`.
        let mut with_drop = exact_names;
        let dropped = with_drop.pop().unwrap();
        let diff_drop = sidecar.diff_against_quant_names(&with_drop);
        assert!(!diff_drop.is_clean());
        assert_eq!(diff_drop.missing, vec![dropped]);
        assert!(diff_drop.added.is_empty());

        // CSV contains all 68 quant rows + header.
        let csv = sidecar.to_csv();
        assert!(csv.contains(
            "quant68,FormatResolveV1,format.resolve.v1,D01,quant-core,Exact,Q02,Q01-P,Q01-N"
        ));
        assert!(csv.contains("quant68,RotationCayleyFitV1,rotation.cayley_fit.v1,D10,quant-transform,Quality,T3.4,Q68-P,Q68-N"));
    }
}

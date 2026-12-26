//! Multi-head single-trunk composite graph assembly (`D03`, R2 `§2.2` row 2, `§3.1–§3.3`, `§4.3`).
//!
//! Compiles a single-trunk `GraphSpec` + `NativeRecipeV1` into a [`VerifiedGraph`] and
//! [`NativeCompiledGraphMeta`] that attaches all native composite heads in one atomic assembly
//! at their exact causal sites:
//! - `h_state` (`OBS_TOKEN_STATE_BOUNDARY`, before candidates) for state projection, value,
//!   completion, linear/JAM forecast, and optional `C0` semantic choice scoring.
//! - `h_choice` (`OBS_TOKEN_CHOICE_BOUNDARY`, after all `K` candidates) for `C1` packed choice scoring.
//! - `(h_state, h_choice)` dual causal sites for the in-graph compute router.
//! - `epilogue` (`epilogue.post_mix_norm`) for lazy language LM-head projection owned by the
//!   single `backbone_owner`.
//! - Optional `pass == 2 -> pass == 3` gated writeback edge at `recipe.writeback.layer`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tensvode_core_dtype::DType;
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_model_ir::{
    ComposeFamilyId, ComputeRoute, DEFAULT_CONTEXT_BASELINE_1M, DimExpr, GraphSpec,
    MAX_ACTION_CANDIDATES_WIRE, NativeRecipeV1, NodeSpec, NormStage, OBS_SITE_CAUSAL_LOOP1_GPU,
    OBS_SITE_EPILOGUE_POST_MIX_NORM, OBS_SITE_FUSED_CAUSAL_H1, OBS_TOKEN_CHOICE_BOUNDARY,
    OBS_TOKEN_STATE_BOUNDARY, PortSpec, PosEncodingSpec, RegionKind, RegionSpec, SemanticTag,
    TaskObjectiveKind, VerifiedGraph, WeightProvenance, WeightRef, is_valid_lower_sha256,
};

use crate::compiler::verify_graph;

/// Canonical graph value name carrying causal `h_state` extracted at `OBS_TOKEN_STATE_BOUNDARY`.
pub const NATIVE_PORT_H_STATE: &str = "native.readout.h_state";
/// Canonical graph value name carrying causal `h_choice` extracted at `OBS_TOKEN_CHOICE_BOUNDARY`.
pub const NATIVE_PORT_H_CHOICE: &str = "native.readout.h_choice";
/// Canonical graph input name carrying visible bound candidate semantic features `[K, A]`.
pub const NATIVE_INPUT_CANDIDATE_EMBEDDINGS: &str = "native.input.candidate_embeddings";
/// Canonical graph input name carrying candidate legality mask `[Kmax]`.
pub const NATIVE_INPUT_CANDIDATE_LEGAL_MASK: &str = "native.input.candidate_legal_mask";

/// Configuration options for [`compile_native_composite_graph_with_spec`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeGraphAssemblySpec {
    /// Permits `recipe.example_only == true` strictly in unit tests / dry-run fixtures.
    /// Production builds MUST keep this `false` (the default).
    pub allow_example_recipe: bool,
    /// Latent state projection width `Z` (`§3.2`, default `256` from `recipe.forecast.latent_dim`).
    pub latent_dim: usize,
    /// Action semantic feature width `A` (`§3.2`, default `256` from `recipe.direct.action_dim`).
    pub action_dim: usize,
    /// Packed `C1` choice head capacity `Kmax` (`1..=255`, from `recipe.direct.max_choices`).
    pub max_choices: usize,
    /// Bounded history window `W` (`§3.2`, from `recipe.forecast.history_steps`).
    pub history_steps: usize,
    /// Attaches `C0` dot-product semantic head at `h_state`.
    pub attach_c0_head: bool,
    /// Attaches `C1` joint causal position head at `h_choice`.
    pub attach_c1_head: bool,
}

impl NativeGraphAssemblySpec {
    /// Derives and validates a [`NativeGraphAssemblySpec`] from a [`NativeRecipeV1`].
    pub fn from_recipe(recipe: &NativeRecipeV1, allow_example_recipe: bool) -> CoreResult<Self> {
        recipe.validate_for_build(allow_example_recipe)?;
        if recipe.direct.action_dim == 0
            || recipe.forecast.latent_dim == 0
            || recipe.direct.max_choices == 0
            || recipe.direct.max_choices > MAX_ACTION_CANDIDATES_WIRE
        {
            return Err(CoreError::InvalidLayout(
                "NativeRecipeV1 requires positive action_dim, latent_dim, and max_choices in 1..=255",
            ));
        }
        let (attach_c0_head, attach_c1_head) = match recipe.direct.kind.as_str() {
            "C1" => (false, true),
            "C0" => (true, false),
            "C0+C1" | "C1+C0" => (true, true),
            _ => {
                return Err(CoreError::Config(
                    "NativeRecipeV1 direct.kind must be `C1`, `C0`, or `C0+C1`",
                ));
            }
        };
        Ok(Self {
            allow_example_recipe,
            latent_dim: recipe.forecast.latent_dim,
            action_dim: recipe.direct.action_dim,
            max_choices: recipe.direct.max_choices,
            history_steps: recipe.forecast.history_steps,
            attach_c0_head,
            attach_c1_head,
        })
    }
}

/// Binding of one named causal readout (`state`, `choice`, or `language`) inside the compiled graph.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeReadoutBinding {
    pub role: String,
    pub tap_site: String,
    pub token_selector: String,
    pub norm_stage: String,
    pub node_id: String,
    pub output_port: String,
    pub pass_index: usize,
    pub physical_layer: usize,
}

/// Causal branch visibility and lazy-materialization metadata for an attached head (`§3.1–§3.2`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeBranchVisibility {
    pub branch_id: String,
    pub causal_site: String,
    pub active_on_routes: Vec<ComputeRoute>,
    pub sees_candidates: bool,
    pub sees_future_or_teacher_tokens: bool,
    pub lazy_materialized: bool,
}

/// Side-effecting gated writeback edge verified during graph assembly (`§4.3`, `C07`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeWritableEdgeSpec {
    pub edge_id: String,
    pub source_port: String,
    pub target_bank_port: String,
    pub physical_layer: usize,
    pub from_pass: usize,
    pub to_pass: usize,
    pub gate_param_id: String,
    pub once_per_step_scope: String,
}

/// Adjoint injection port declaring where each task objective produces `dL/dh` (`§6.2`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeGradientProducerPort {
    pub head_node_id: String,
    pub objective: TaskObjectiveKind,
    pub target_activation_port: String,
    pub tap_site: String,
    pub token_selector: String,
    pub pass_index: usize,
}

/// Complete structural metadata emitted alongside [`VerifiedGraph`] by
/// [`compile_native_composite_graph`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeCompiledGraphMeta {
    pub graph_semantic_digest: String,
    pub backbone_owner: String,
    pub family: String,
    pub readout_sites: BTreeMap<String, NativeReadoutBinding>,
    pub branch_visibility: BTreeMap<String, NativeBranchVisibility>,
    pub writable_edges: Vec<NativeWritableEdgeSpec>,
    pub gradient_producers: Vec<NativeGradientProducerPort>,
    pub legal_routes: Vec<ComputeRoute>,
    pub allowed_depths: Vec<usize>,
    pub head_digests: BTreeMap<String, String>,
}

/// Assembles all native composite heads (`direct`, `forecast`, `value`, `router`, `language`, and
/// optional `pass=2 -> pass=3` `writeback`) onto `base` in a single verified pass (`D03`).
///
/// Production-strict: rejects `recipe.example_only == true` fail-closed.
pub fn compile_native_composite_graph(
    base: &GraphSpec,
    recipe: &NativeRecipeV1,
    head_digests: &BTreeMap<String, String>,
) -> CoreResult<(VerifiedGraph, NativeCompiledGraphMeta)> {
    let spec = NativeGraphAssemblySpec::from_recipe(recipe, false)?;
    compile_native_composite_graph_with_spec(base, recipe, head_digests, &spec)
}

/// Same as [`compile_native_composite_graph`] with explicit [`NativeGraphAssemblySpec`].
pub fn compile_native_composite_graph_with_spec(
    base: &GraphSpec,
    recipe: &NativeRecipeV1,
    head_digests: &BTreeMap<String, String>,
    assembly: &NativeGraphAssemblySpec,
) -> CoreResult<(VerifiedGraph, NativeCompiledGraphMeta)> {
    recipe.validate_for_build(assembly.allow_example_recipe)?;
    let base_digest = base.semantic_digest();

    if !assembly.attach_c0_head && !assembly.attach_c1_head {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::PortSemantics,
            &base_digest,
            Some("native.direct".to_string()),
            Some("direct.kind".to_string()),
            "at least one of C1 or C0 enabled",
            "neither C0 nor C1 enabled",
            "enable C1 or C0 direct policy head in NativeGraphAssemblySpec",
        )));
    }

    // 1. Family & 1M context baseline verification.
    let recipe_family = ComposeFamilyId::parse_label(&recipe.family);
    if recipe_family != base.family {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::FamilyUnsupported,
            &base_digest,
            None,
            Some("recipe.family".to_string()),
            base.family.as_str(),
            &recipe.family,
            "align recipe.family with the inspected base GraphSpec family",
        )));
    }
    if !matches!(
        base.family,
        ComposeFamilyId::Inkling2Fixed
            | ComposeFamilyId::Inkling2VarLoop
            | ComposeFamilyId::Qwen4Production
            | ComposeFamilyId::DenseHf
            | ComposeFamilyId::MicroSecHybrid
    ) {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::FamilyUnsupported,
            &base_digest,
            None,
            Some("family".to_string()),
            "Inkling2Fixed, Inkling2VarLoop, Qwen4Production, DenseHf, or MicroSecHybrid",
            base.family.as_str(),
            "native single-trunk composite assembly is unsupported on this family",
        )));
    }
    if base.max_context_len != 0 && base.max_context_len < DEFAULT_CONTEXT_BASELINE_1M {
        return Err(CoreError::Config(
            "base GraphSpec violates mandatory 1M (1,048,576) context baseline",
        ));
    }

    // 2. Trunk geometry & depth validation across families.
    validate_trunk_and_taps(base, recipe, &base_digest)?;

    // 3. Required head artifact SHA-256 bindings.
    let direct_sha = require_head_sha(head_digests, "direct", &base_digest)?;
    let forecast_sha = require_head_sha(head_digests, "forecast", &base_digest)?;
    let router_sha = require_head_sha(head_digests, "router", &base_digest)?;
    let c0_sha = if assembly.attach_c0_head && assembly.attach_c1_head {
        Some(require_head_sha(head_digests, "c0", &base_digest)?)
    } else if assembly.attach_c0_head {
        Some(direct_sha.clone())
    } else {
        None
    };
    let wb_sha = if recipe.writeback.enabled {
        Some(require_head_sha(head_digests, "writeback", &base_digest)?)
    } else {
        None
    };

    if recipe.routing.allow.is_empty() {
        return Err(CoreError::Config(
            "NativeRecipeV1 routing.allow must declare at least one ComputeRoute",
        ));
    }

    let mut g = base.clone();
    if g.max_context_len == 0 {
        g.max_context_len = DEFAULT_CONTEXT_BASELINE_1M;
    }
    g.source_digests
        .insert("backbone_owner".to_string(), recipe.backbone_owner.clone());

    let h = g.hidden_dim;
    let z_dim = assembly.latent_dim;
    let a_dim = assembly.action_dim;
    let k_max = assembly.max_choices;
    let route_count = recipe.routing.allow.len();

    // Ensure candidate inputs exist in GraphSpec.inputs.
    g.inputs.insert(
        NATIVE_INPUT_CANDIDATE_EMBEDDINGS.to_string(),
        PortSpec {
            dtype: DType::FP32,
            shape: vec![
                DimExpr::Symbolic {
                    symbol: "K".to_string(),
                    min: 0,
                    max: Some(k_max),
                },
                DimExpr::Static(a_dim),
            ],
            layout: "row_major".to_string(),
            device: "host_or_native".to_string(),
            semantic_tag: SemanticTag::Embedding,
            pos_encoding: PosEncodingSpec::None,
            norm_stage: NormStage::Unnormalized,
            quant_scale: None,
        },
    );
    g.inputs.insert(
        NATIVE_INPUT_CANDIDATE_LEGAL_MASK.to_string(),
        PortSpec {
            dtype: DType::INT8,
            shape: vec![DimExpr::Static(k_max)],
            layout: "row_major".to_string(),
            device: "host_or_native".to_string(),
            semantic_tag: SemanticTag::ActionScores,
            pos_encoding: PosEncodingSpec::None,
            norm_stage: NormStage::Unnormalized,
            quant_scale: None,
        },
    );

    // Resolve trunk anchor output feeding causal taps.
    let trunk_anchor = resolve_trunk_anchor_value(&g, &base_digest)?;

    let (state_norm, state_pass, state_layer) = resolve_tap_site_meta(&recipe.taps.state, recipe);
    let (choice_norm, choice_pass, choice_layer) =
        resolve_tap_site_meta(&recipe.taps.choice, recipe);
    let (lang_norm, lang_pass, lang_layer) = resolve_tap_site_meta(&recipe.taps.language, recipe);

    let h_state_port = hidden_port(h, state_norm);
    let h_choice_port = hidden_port(h, choice_norm);

    // 4. Causal Dual-Readout Tap Nodes (`h_state` before candidates, `h_choice` after candidates).
    let mut readout_node_ids = Vec::new();
    g.nodes.push(NodeSpec {
        stable_id: "native.tap.h_state".to_string(),
        op: "TapObserver".to_string(),
        op_version: 1,
        region_id: "native_readouts".to_string(),
        physical_layer: Some(state_layer),
        attrs: BTreeMap::from([
            (
                "native_role".to_string(),
                "CausalBoundaryReadout".to_string(),
            ),
            ("tap_site".to_string(), recipe.taps.state.clone()),
            (
                "token_selector".to_string(),
                OBS_TOKEN_STATE_BOUNDARY.to_string(),
            ),
            ("pass_index".to_string(), state_pass.to_string()),
        ]),
        inputs: vec![trunk_anchor.clone()],
        outputs: vec![NATIVE_PORT_H_STATE.to_string()],
        output_ports: BTreeMap::from([(NATIVE_PORT_H_STATE.to_string(), h_state_port.clone())]),
        input_ports: BTreeMap::new(),
        params: Vec::new(),
        effects: vec!["read_only".to_string()],
    });
    readout_node_ids.push("native.tap.h_state".to_string());

    g.nodes.push(NodeSpec {
        stable_id: "native.tap.h_choice".to_string(),
        op: "TapObserver".to_string(),
        op_version: 1,
        region_id: "native_readouts".to_string(),
        physical_layer: Some(choice_layer),
        attrs: BTreeMap::from([
            (
                "native_role".to_string(),
                "CausalBoundaryReadout".to_string(),
            ),
            ("tap_site".to_string(), recipe.taps.choice.clone()),
            (
                "token_selector".to_string(),
                OBS_TOKEN_CHOICE_BOUNDARY.to_string(),
            ),
            ("pass_index".to_string(), choice_pass.to_string()),
        ]),
        inputs: vec![trunk_anchor.clone()],
        outputs: vec![NATIVE_PORT_H_CHOICE.to_string()],
        output_ports: BTreeMap::from([(NATIVE_PORT_H_CHOICE.to_string(), h_choice_port.clone())]),
        input_ports: BTreeMap::new(),
        params: Vec::new(),
        effects: vec!["read_only".to_string()],
    });
    readout_node_ids.push("native.tap.h_choice".to_string());

    let mut head_node_ids = Vec::new();
    let mut branch_visibility = BTreeMap::new();
    let mut gradient_producers = Vec::new();

    // 5a. State projection + Value + Completion head strictly at `h_state` (blind to candidates!).
    let z_port = PortSpec {
        dtype: DType::FP32,
        shape: vec![DimExpr::Static(z_dim)],
        layout: "row_major".to_string(),
        device: "host_or_native".to_string(),
        semantic_tag: SemanticTag::Hidden,
        pos_encoding: PosEncodingSpec::None,
        norm_stage: NormStage::Unnormalized,
        quant_scale: None,
    };
    let scalar_conf_port = PortSpec {
        dtype: DType::FP32,
        shape: vec![DimExpr::Static(1)],
        layout: "row_major".to_string(),
        device: "host_or_native".to_string(),
        semantic_tag: SemanticTag::Confidence,
        pos_encoding: PosEncodingSpec::None,
        norm_stage: NormStage::Unnormalized,
        quant_scale: None,
    };
    g.nodes.push(NodeSpec {
        stable_id: "native.head.state_value".to_string(),
        op: "ActionHead".to_string(),
        op_version: 1,
        region_id: "native_heads".to_string(),
        physical_layer: None,
        attrs: BTreeMap::from([
            (
                "native_role".to_string(),
                "NativeStateValueHead".to_string(),
            ),
            ("head_bundle_sha256".to_string(), forecast_sha.clone()),
            ("latent_dim".to_string(), z_dim.to_string()),
        ]),
        inputs: vec![NATIVE_PORT_H_STATE.to_string()],
        outputs: vec![
            "native.state.z_t".to_string(),
            "native.value.pred".to_string(),
            "native.completion.prob".to_string(),
        ],
        output_ports: BTreeMap::from([
            ("native.state.z_t".to_string(), z_port.clone()),
            ("native.value.pred".to_string(), scalar_conf_port.clone()),
            (
                "native.completion.prob".to_string(),
                scalar_conf_port.clone(),
            ),
        ]),
        input_ports: BTreeMap::from([(NATIVE_PORT_H_STATE.to_string(), h_state_port.clone())]),
        params: vec![
            "forecast.state_proj".to_string(),
            "forecast.value.w".to_string(),
            "forecast.completion.w".to_string(),
        ],
        effects: vec!["read_only".to_string()],
    });
    head_node_ids.push("native.head.state_value".to_string());
    g.outputs
        .insert("native.value.pred".to_string(), scalar_conf_port.clone());
    g.outputs
        .insert("native.completion.prob".to_string(), scalar_conf_port);
    push_head_weights(
        &mut g.weights,
        &forecast_sha,
        &[
            "forecast.state_proj",
            "forecast.value.w",
            "forecast.completion.w",
        ],
    );
    branch_visibility.insert(
        "native.head.state_value".to_string(),
        NativeBranchVisibility {
            branch_id: "native.head.state_value".to_string(),
            causal_site: OBS_TOKEN_STATE_BOUNDARY.to_string(),
            active_on_routes: recipe.routing.allow.clone(),
            sees_candidates: false,
            sees_future_or_teacher_tokens: false,
            lazy_materialized: false,
        },
    );
    for obj in [TaskObjectiveKind::Value, TaskObjectiveKind::Completion] {
        gradient_producers.push(NativeGradientProducerPort {
            head_node_id: "native.head.state_value".to_string(),
            objective: obj,
            target_activation_port: NATIVE_PORT_H_STATE.to_string(),
            tap_site: recipe.taps.state.clone(),
            token_selector: OBS_TOKEN_STATE_BOUNDARY.to_string(),
            pass_index: state_pass,
        });
    }

    // 5b. Forecast / JAM successor head reading `z_t` (from `h_state`) + bound candidate embeddings `E`.
    let z_next_port = PortSpec {
        dtype: DType::FP32,
        shape: vec![
            DimExpr::Symbolic {
                symbol: "K".to_string(),
                min: 0,
                max: Some(k_max),
            },
            DimExpr::Static(z_dim),
        ],
        layout: "row_major".to_string(),
        device: "host_or_native".to_string(),
        semantic_tag: SemanticTag::Hidden,
        pos_encoding: PosEncodingSpec::None,
        norm_stage: NormStage::Unnormalized,
        quant_scale: None,
    };
    let sig_16d_port = PortSpec {
        dtype: DType::FP32,
        shape: vec![DimExpr::Static(16)],
        layout: "row_major".to_string(),
        device: "host_or_native".to_string(),
        semantic_tag: SemanticTag::LoopMessage {
            channel: "forecast_16d".to_string(),
        },
        pos_encoding: PosEncodingSpec::None,
        norm_stage: NormStage::Unnormalized,
        quant_scale: None,
    };
    g.nodes.push(NodeSpec {
        stable_id: "native.head.forecast".to_string(),
        op: "LowRankBridge".to_string(),
        op_version: 1,
        region_id: "native_heads".to_string(),
        physical_layer: None,
        attrs: BTreeMap::from([
            ("native_role".to_string(), "NativeForecastHead".to_string()),
            ("head_bundle_sha256".to_string(), forecast_sha.clone()),
            ("profile".to_string(), recipe.forecast.profile.clone()),
            ("jam_dim".to_string(), recipe.forecast.dim.to_string()),
            (
                "history_steps".to_string(),
                assembly.history_steps.to_string(),
            ),
        ]),
        inputs: vec![
            "native.state.z_t".to_string(),
            NATIVE_INPUT_CANDIDATE_EMBEDDINGS.to_string(),
        ],
        outputs: vec![
            "native.forecast.z_next".to_string(),
            "native.forecast.signal_16d".to_string(),
        ],
        output_ports: BTreeMap::from([
            ("native.forecast.z_next".to_string(), z_next_port.clone()),
            (
                "native.forecast.signal_16d".to_string(),
                sig_16d_port.clone(),
            ),
        ]),
        input_ports: BTreeMap::from([("native.state.z_t".to_string(), z_port)]),
        params: vec![
            "forecast.predictor.w_z".to_string(),
            "forecast.predictor.w_a".to_string(),
            "forecast.jam.bridge".to_string(),
        ],
        effects: vec!["read_only".to_string()],
    });
    head_node_ids.push("native.head.forecast".to_string());
    g.outputs
        .insert("native.forecast.z_next".to_string(), z_next_port);
    push_head_weights(
        &mut g.weights,
        &forecast_sha,
        &[
            "forecast.predictor.w_z",
            "forecast.predictor.w_a",
            "forecast.jam.bridge",
        ],
    );
    let forecast_routes: Vec<ComputeRoute> = recipe
        .routing
        .allow
        .iter()
        .copied()
        .filter(|r| matches!(r, ComputeRoute::Linear | ComputeRoute::Jam))
        .collect();
    branch_visibility.insert(
        "native.head.forecast".to_string(),
        NativeBranchVisibility {
            branch_id: "native.head.forecast".to_string(),
            causal_site: OBS_TOKEN_STATE_BOUNDARY.to_string(),
            active_on_routes: forecast_routes,
            sees_candidates: true,
            sees_future_or_teacher_tokens: false,
            lazy_materialized: true,
        },
    );
    gradient_producers.push(NativeGradientProducerPort {
        head_node_id: "native.head.forecast".to_string(),
        objective: TaskObjectiveKind::Successor,
        target_activation_port: NATIVE_PORT_H_STATE.to_string(),
        tap_site: recipe.taps.state.clone(),
        token_selector: OBS_TOKEN_STATE_BOUNDARY.to_string(),
        pass_index: state_pass,
    });

    // 5c. Direct C1 packed choice head strictly at `h_choice` (sees all K candidates).
    let choice_scores_port = PortSpec {
        dtype: DType::FP32,
        shape: vec![DimExpr::Static(k_max)],
        layout: "row_major".to_string(),
        device: "host_or_native".to_string(),
        semantic_tag: SemanticTag::ActionScores,
        pos_encoding: PosEncodingSpec::None,
        norm_stage: NormStage::Unnormalized,
        quant_scale: None,
    };
    if assembly.attach_c1_head {
        g.nodes.push(NodeSpec {
            stable_id: "native.head.direct_c1".to_string(),
            op: "ReadOnlyHead".to_string(),
            op_version: 1,
            region_id: "native_heads".to_string(),
            physical_layer: None,
            attrs: BTreeMap::from([
                ("native_role".to_string(), "NativeDirectC1Head".to_string()),
                ("head_bundle_sha256".to_string(), direct_sha.clone()),
                ("max_choices".to_string(), k_max.to_string()),
            ]),
            inputs: vec![
                NATIVE_PORT_H_CHOICE.to_string(),
                NATIVE_INPUT_CANDIDATE_LEGAL_MASK.to_string(),
            ],
            outputs: vec!["native.direct.c1_scores".to_string()],
            output_ports: BTreeMap::from([(
                "native.direct.c1_scores".to_string(),
                choice_scores_port.clone(),
            )]),
            input_ports: BTreeMap::from([(
                NATIVE_PORT_H_CHOICE.to_string(),
                h_choice_port.clone(),
            )]),
            params: vec!["direct.c1.w_choice".to_string()],
            effects: vec!["read_only".to_string()],
        });
        head_node_ids.push("native.head.direct_c1".to_string());
        g.outputs.insert(
            "native.direct.c1_scores".to_string(),
            choice_scores_port.clone(),
        );
        push_head_weights(&mut g.weights, &direct_sha, &["direct.c1.w_choice"]);
        branch_visibility.insert(
            "native.head.direct_c1".to_string(),
            NativeBranchVisibility {
                branch_id: "native.head.direct_c1".to_string(),
                causal_site: OBS_TOKEN_CHOICE_BOUNDARY.to_string(),
                active_on_routes: recipe.routing.allow.clone(),
                sees_candidates: true,
                sees_future_or_teacher_tokens: false,
                lazy_materialized: false,
            },
        );
        gradient_producers.push(NativeGradientProducerPort {
            head_node_id: "native.head.direct_c1".to_string(),
            objective: TaskObjectiveKind::Choice,
            target_activation_port: NATIVE_PORT_H_CHOICE.to_string(),
            tap_site: recipe.taps.choice.clone(),
            token_selector: OBS_TOKEN_CHOICE_BOUNDARY.to_string(),
            pass_index: choice_pass,
        });
    }

    // 5d. Optional Direct C0 semantic head at `h_state` + `E`.
    if let Some(ref c0_digest) = c0_sha {
        g.nodes.push(NodeSpec {
            stable_id: "native.head.direct_c0".to_string(),
            op: "ReadOnlyHead".to_string(),
            op_version: 1,
            region_id: "native_heads".to_string(),
            physical_layer: None,
            attrs: BTreeMap::from([
                ("native_role".to_string(), "NativeDirectC0Head".to_string()),
                ("head_bundle_sha256".to_string(), c0_digest.clone()),
                ("action_dim".to_string(), a_dim.to_string()),
            ]),
            inputs: vec![
                NATIVE_PORT_H_STATE.to_string(),
                NATIVE_INPUT_CANDIDATE_EMBEDDINGS.to_string(),
                NATIVE_INPUT_CANDIDATE_LEGAL_MASK.to_string(),
            ],
            outputs: vec!["native.direct.c0_scores".to_string()],
            output_ports: BTreeMap::from([(
                "native.direct.c0_scores".to_string(),
                choice_scores_port.clone(),
            )]),
            input_ports: BTreeMap::from([(NATIVE_PORT_H_STATE.to_string(), h_state_port.clone())]),
            params: vec!["direct.c0.u_proj".to_string()],
            effects: vec!["read_only".to_string()],
        });
        head_node_ids.push("native.head.direct_c0".to_string());
        g.outputs
            .insert("native.direct.c0_scores".to_string(), choice_scores_port);
        push_head_weights(&mut g.weights, c0_digest, &["direct.c0.u_proj"]);
        branch_visibility.insert(
            "native.head.direct_c0".to_string(),
            NativeBranchVisibility {
                branch_id: "native.head.direct_c0".to_string(),
                causal_site: OBS_TOKEN_STATE_BOUNDARY.to_string(),
                active_on_routes: recipe.routing.allow.clone(),
                sees_candidates: true,
                sees_future_or_teacher_tokens: false,
                lazy_materialized: false,
            },
        );
        gradient_producers.push(NativeGradientProducerPort {
            head_node_id: "native.head.direct_c0".to_string(),
            objective: TaskObjectiveKind::Choice,
            target_activation_port: NATIVE_PORT_H_STATE.to_string(),
            tap_site: recipe.taps.state.clone(),
            token_selector: OBS_TOKEN_STATE_BOUNDARY.to_string(),
            pass_index: state_pass,
        });
    }

    // 5e. In-graph compute router reading BOTH `(h_state, h_choice)` (`§5.2`).
    let router_port = PortSpec {
        dtype: DType::FP32,
        shape: vec![DimExpr::Static(route_count)],
        layout: "row_major".to_string(),
        device: "host_or_native".to_string(),
        semantic_tag: SemanticTag::ActionScores,
        pos_encoding: PosEncodingSpec::None,
        norm_stage: NormStage::Unnormalized,
        quant_scale: None,
    };
    g.nodes.push(NodeSpec {
        stable_id: "native.head.router".to_string(),
        op: "ActionHead".to_string(),
        op_version: 1,
        region_id: "native_heads".to_string(),
        physical_layer: None,
        attrs: BTreeMap::from([
            (
                "native_role".to_string(),
                "NativeComputeRouterHead".to_string(),
            ),
            ("head_bundle_sha256".to_string(), router_sha.clone()),
            ("route_count".to_string(), route_count.to_string()),
        ]),
        inputs: vec![
            NATIVE_PORT_H_STATE.to_string(),
            NATIVE_PORT_H_CHOICE.to_string(),
        ],
        outputs: vec!["native.router.route_gains".to_string()],
        output_ports: BTreeMap::from([(
            "native.router.route_gains".to_string(),
            router_port.clone(),
        )]),
        input_ports: BTreeMap::from([
            (NATIVE_PORT_H_STATE.to_string(), h_state_port),
            (NATIVE_PORT_H_CHOICE.to_string(), h_choice_port),
        ]),
        params: vec![
            "router.w_state".to_string(),
            "router.w_choice".to_string(),
            "router.bias".to_string(),
        ],
        effects: vec!["read_only".to_string()],
    });
    head_node_ids.push("native.head.router".to_string());
    g.outputs
        .insert("native.router.route_gains".to_string(), router_port);
    push_head_weights(
        &mut g.weights,
        &router_sha,
        &["router.w_state", "router.w_choice", "router.bias"],
    );
    branch_visibility.insert(
        "native.head.router".to_string(),
        NativeBranchVisibility {
            branch_id: "native.head.router".to_string(),
            causal_site: format!("{OBS_TOKEN_STATE_BOUNDARY}+{OBS_TOKEN_CHOICE_BOUNDARY}"),
            active_on_routes: recipe.routing.allow.clone(),
            sees_candidates: true,
            sees_future_or_teacher_tokens: false,
            lazy_materialized: false,
        },
    );
    for (port, site, sel, p_idx) in [
        (
            NATIVE_PORT_H_STATE,
            recipe.taps.state.as_str(),
            OBS_TOKEN_STATE_BOUNDARY,
            state_pass,
        ),
        (
            NATIVE_PORT_H_CHOICE,
            recipe.taps.choice.as_str(),
            OBS_TOKEN_CHOICE_BOUNDARY,
            choice_pass,
        ),
    ] {
        gradient_producers.push(NativeGradientProducerPort {
            head_node_id: "native.head.router".to_string(),
            objective: TaskObjectiveKind::Route,
            target_activation_port: port.to_string(),
            tap_site: site.to_string(),
            token_selector: sel.to_string(),
            pass_index: p_idx,
        });
    }

    // 5f. Language LM head owned by `backbone_owner` at `epilogue` (lazy on `Text` / `ContinueTrunk`).
    branch_visibility.insert(
        format!("{}#lm_head", recipe.backbone_owner),
        NativeBranchVisibility {
            branch_id: format!("{}#lm_head", recipe.backbone_owner),
            causal_site: recipe.taps.language.clone(),
            active_on_routes: recipe
                .routing
                .allow
                .iter()
                .copied()
                .filter(|r| matches!(r, ComputeRoute::Text | ComputeRoute::ContinueTrunk))
                .collect(),
            sees_candidates: true,
            sees_future_or_teacher_tokens: false,
            lazy_materialized: true,
        },
    );
    for obj in [TaskObjectiveKind::Lm, TaskObjectiveKind::Retention] {
        gradient_producers.push(NativeGradientProducerPort {
            head_node_id: format!("{}#lm_head", recipe.backbone_owner),
            objective: obj,
            target_activation_port: recipe.taps.language.clone(),
            tap_site: recipe.taps.language.clone(),
            token_selector: "post_choice_teacher_span".to_string(),
            pass_index: lang_pass,
        });
    }

    // 5g. Optional `pass == 2 -> pass == 3` gated writeback edge (`§4.3`, `C07`).
    let mut writable_edges = Vec::new();
    if let Some(ref wb_digest) = wb_sha {
        validate_writeback_edge(base, recipe, &base_digest)?;
        let wb_out_port = PortSpec {
            dtype: DType::FP32,
            shape: vec![DimExpr::Static(h)],
            layout: "row_major".to_string(),
            device: "host_or_native".to_string(),
            semantic_tag: SemanticTag::ResidualStream,
            pos_encoding: PosEncodingSpec::None,
            norm_stage: NormStage::Unnormalized,
            quant_scale: None,
        };
        g.nodes.push(NodeSpec {
            stable_id: "native.edge.writeback".to_string(),
            op: "ZeroInitGatedWriteback".to_string(),
            op_version: 1,
            region_id: "native_writeback".to_string(),
            physical_layer: Some(recipe.writeback.layer),
            attrs: BTreeMap::from([
                ("head_sha256".to_string(), wb_digest.clone()),
                (
                    "from_pass".to_string(),
                    recipe.writeback.from_pass.to_string(),
                ),
                ("to_pass".to_string(), recipe.writeback.to_pass.to_string()),
                (
                    "target_site".to_string(),
                    "loop.pass2_to_pass3.bank_out".to_string(),
                ),
                ("initial_gate_zero".to_string(), "true".to_string()),
            ]),
            inputs: vec!["native.forecast.signal_16d".to_string()],
            outputs: vec!["native.writeback.pass2_bank_delta".to_string()],
            output_ports: BTreeMap::from([(
                "native.writeback.pass2_bank_delta".to_string(),
                wb_out_port,
            )]),
            input_ports: BTreeMap::from([("native.forecast.signal_16d".to_string(), sig_16d_port)]),
            params: vec![
                "writeback.w_signal".to_string(),
                "writeback.gate_alpha".to_string(),
            ],
            effects: vec!["gated_writeback".to_string()],
        });
        push_head_weights(
            &mut g.weights,
            wb_digest,
            &["writeback.w_signal", "writeback.gate_alpha"],
        );
        g.regions.push(RegionSpec {
            region_id: "native_writeback".to_string(),
            kind: RegionKind::Sequence,
            node_ids: vec!["native.edge.writeback".to_string()],
            state_ids: Vec::new(),
        });
        writable_edges.push(NativeWritableEdgeSpec {
            edge_id: "native.edge.writeback".to_string(),
            source_port: "native.forecast.signal_16d".to_string(),
            target_bank_port: "loop.pass2_to_pass3.bank_out".to_string(),
            physical_layer: recipe.writeback.layer,
            from_pass: recipe.writeback.from_pass,
            to_pass: recipe.writeback.to_pass,
            gate_param_id: "writeback.gate_alpha".to_string(),
            once_per_step_scope: "generation/session/position/site/pass".to_string(),
        });
    }

    g.regions.push(RegionSpec {
        region_id: "native_readouts".to_string(),
        kind: RegionKind::Sequence,
        node_ids: readout_node_ids,
        state_ids: Vec::new(),
    });
    g.regions.push(RegionSpec {
        region_id: "native_heads".to_string(),
        kind: RegionKind::Sequence,
        node_ids: head_node_ids,
        state_ids: Vec::new(),
    });

    let verified = verify_graph(&g)?;
    let sem_digest = verified.semantic_digest().to_string();

    let readout_sites = BTreeMap::from([
        (
            "state".to_string(),
            NativeReadoutBinding {
                role: "state".to_string(),
                tap_site: recipe.taps.state.clone(),
                token_selector: OBS_TOKEN_STATE_BOUNDARY.to_string(),
                norm_stage: format!("{state_norm:?}"),
                node_id: "native.tap.h_state".to_string(),
                output_port: NATIVE_PORT_H_STATE.to_string(),
                pass_index: state_pass,
                physical_layer: state_layer,
            },
        ),
        (
            "choice".to_string(),
            NativeReadoutBinding {
                role: "choice".to_string(),
                tap_site: recipe.taps.choice.clone(),
                token_selector: OBS_TOKEN_CHOICE_BOUNDARY.to_string(),
                norm_stage: format!("{choice_norm:?}"),
                node_id: "native.tap.h_choice".to_string(),
                output_port: NATIVE_PORT_H_CHOICE.to_string(),
                pass_index: choice_pass,
                physical_layer: choice_layer,
            },
        ),
        (
            "language".to_string(),
            NativeReadoutBinding {
                role: "language".to_string(),
                tap_site: recipe.taps.language.clone(),
                token_selector: "decode_frontier_or_teacher_span".to_string(),
                norm_stage: format!("{lang_norm:?}"),
                node_id: format!("{}#lm_head", recipe.backbone_owner),
                output_port: "lm_logits".to_string(),
                pass_index: lang_pass,
                physical_layer: lang_layer,
            },
        ),
    ]);

    let meta = NativeCompiledGraphMeta {
        graph_semantic_digest: sem_digest,
        backbone_owner: recipe.backbone_owner.clone(),
        family: base.family.as_str(),
        readout_sites,
        branch_visibility,
        writable_edges,
        gradient_producers,
        legal_routes: recipe.routing.allow.clone(),
        allowed_depths: recipe.trunk.generation_passes.clone(),
        head_digests: head_digests.clone(),
    };

    Ok((verified, meta))
}

fn require_head_sha(
    head_digests: &BTreeMap<String, String>,
    key: &str,
    graph_digest: &str,
) -> CoreResult<String> {
    let Some(sha) = head_digests.get(key) else {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::WeightDigest,
            graph_digest,
            Some(format!("native.head.{key}")),
            Some(key.to_string()),
            "64-char lowercase SHA-256 digest",
            "<missing>",
            "bind every required native head digest before compiling composite graph",
        )));
    };
    if !is_valid_lower_sha256(sha) {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::WeightDigest,
            graph_digest,
            Some(format!("native.head.{key}")),
            Some(key.to_string()),
            "64-char lowercase SHA-256 hex",
            sha,
            "provide valid lowercase SHA-256 hex in head_digests",
        )));
    }
    Ok(sha.clone())
}

fn validate_trunk_and_taps(
    base: &GraphSpec,
    recipe: &NativeRecipeV1,
    graph_digest: &str,
) -> CoreResult<()> {
    if recipe.trunk.physical_layers == 0
        || recipe.trunk.core_end_exclusive > recipe.trunk.physical_layers
        || recipe.trunk.core_start > recipe.trunk.core_end_exclusive
    {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::DepthUnsupported,
            graph_digest,
            Some("recipe.trunk".to_string()),
            Some("core_bounds".to_string()),
            "0 <= core_start <= core_end_exclusive <= physical_layers",
            format!(
                "start={} end={} total={}",
                recipe.trunk.core_start,
                recipe.trunk.core_end_exclusive,
                recipe.trunk.physical_layers
            ),
            "declare valid physical layer bounds in recipe.trunk",
        )));
    }

    let mut seen_depths = BTreeSet::new();
    for &p in &recipe.trunk.generation_passes {
        if p == 0 || !seen_depths.insert(p) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                graph_digest,
                Some("recipe.trunk".to_string()),
                Some("generation_passes".to_string()),
                "unique positive pass counts",
                format!("{:?}", recipe.trunk.generation_passes),
                "remove zero or duplicate entries from generation_passes",
            )));
        }
    }

    match base.family {
        ComposeFamilyId::Inkling2Fixed => {
            if recipe.trunk.core_start == recipe.trunk.core_end_exclusive
                || recipe.trunk.generation_passes != [3]
            {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::DepthUnsupported,
                    graph_digest,
                    Some("recipe.trunk".to_string()),
                    Some("generation_passes".to_string()),
                    "[3] with non-empty looped core on Inkling2Fixed",
                    format!("{:?}", recipe.trunk.generation_passes),
                    "Inkling-2 Mini fixed trunk permits generation_passes=[3] only; use inkling2_varloop for 1..=5",
                )));
            }
        }
        ComposeFamilyId::Inkling2VarLoop => {
            if recipe.trunk.core_start == recipe.trunk.core_end_exclusive
                || recipe.trunk.generation_passes.iter().any(|&p| p > 5)
            {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::DepthUnsupported,
                    graph_digest,
                    Some("recipe.trunk".to_string()),
                    Some("generation_passes".to_string()),
                    "depths within 1..=5 with non-empty looped core on Inkling2VarLoop",
                    format!("{:?}", recipe.trunk.generation_passes),
                    "restrict TML VarLoop generation_passes to 1..=5",
                )));
            }
        }
        ComposeFamilyId::Qwen4Production => {
            if recipe.trunk.generation_passes != [1] {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::DepthUnsupported,
                    graph_digest,
                    Some("recipe.trunk".to_string()),
                    Some("generation_passes".to_string()),
                    "[1] for fixed-layer Qwen4Production",
                    format!("{:?}", recipe.trunk.generation_passes),
                    "Qwen4Production has no Repeat loop; declare generation_passes=[1]",
                )));
            }
            for tap in [
                &recipe.taps.state,
                &recipe.taps.choice,
                &recipe.taps.language,
            ] {
                if tap != OBS_SITE_EPILOGUE_POST_MIX_NORM && tap != "qwen4_post_mix_norm" {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::BackendCap,
                        graph_digest,
                        Some("recipe.taps".to_string()),
                        Some(tap.clone()),
                        OBS_SITE_EPILOGUE_POST_MIX_NORM,
                        tap,
                        "Qwen4 v1 supports final-state post_mix_norm readout splitting only (§4.1)",
                    )));
                }
            }
        }
        ComposeFamilyId::DenseHf if recipe.trunk.generation_passes != [1] => {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                graph_digest,
                Some("recipe.trunk".to_string()),
                Some("generation_passes".to_string()),
                "[1] for DenseHf",
                format!("{:?}", recipe.trunk.generation_passes),
                "DenseHf has no Repeat loop; declare generation_passes=[1]",
            )));
        }
        _ => {}
    }

    for tap in [
        &recipe.taps.state,
        &recipe.taps.choice,
        &recipe.taps.language,
    ] {
        let valid = matches!(
            tap.as_str(),
            OBS_SITE_FUSED_CAUSAL_H1
                | OBS_SITE_CAUSAL_LOOP1_GPU
                | OBS_SITE_EPILOGUE_POST_MIX_NORM
                | "qwen4_post_mix_norm"
        );
        if !valid {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                graph_digest,
                Some("recipe.taps".to_string()),
                Some(tap.clone()),
                "loop1.raw_h1, loop1.output_norm, or epilogue.post_mix_norm",
                tap,
                "bind recipe taps to verified causal observation site identifiers",
            )));
        }
    }
    Ok(())
}

fn validate_writeback_edge(
    base: &GraphSpec,
    recipe: &NativeRecipeV1,
    graph_digest: &str,
) -> CoreResult<()> {
    if !matches!(
        base.family,
        ComposeFamilyId::Inkling2Fixed
            | ComposeFamilyId::Inkling2VarLoop
            | ComposeFamilyId::MicroSecHybrid
    ) {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            graph_digest,
            Some("native.edge.writeback".to_string()),
            Some("family".to_string()),
            "Inkling2Fixed, Inkling2VarLoop, or MicroSecHybrid",
            base.family.as_str(),
            "pass-2 -> pass-3 loop bank writeback requires a multi-pass looped trunk",
        )));
    }
    let has_pass3 = recipe.trunk.generation_passes.iter().any(|&p| p >= 3);
    if recipe.writeback.from_pass != 2
        || recipe.writeback.to_pass != 3
        || !has_pass3
        || recipe.writeback.layer < recipe.trunk.core_start
        || recipe.writeback.layer >= recipe.trunk.core_end_exclusive
    {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::DepthUnsupported,
            graph_digest,
            Some("native.edge.writeback".to_string()),
            Some("writeback_site".to_string()),
            format!(
                "from_pass=2, to_pass=3, max_passes>=3, layer in [{}..{})",
                recipe.trunk.core_start, recipe.trunk.core_end_exclusive
            ),
            format!(
                "from_pass={} to_pass={} layer={} passes={:?}",
                recipe.writeback.from_pass,
                recipe.writeback.to_pass,
                recipe.writeback.layer,
                recipe.trunk.generation_passes
            ),
            "configure writeback at the looped core pass-2 -> pass-3 boundary (§4.3)",
        )));
    }
    Ok(())
}

fn resolve_trunk_anchor_value(spec: &GraphSpec, graph_digest: &str) -> CoreResult<String> {
    for candidate in [
        OBS_SITE_EPILOGUE_POST_MIX_NORM,
        OBS_SITE_FUSED_CAUSAL_H1,
        "loop.pass_end",
    ] {
        if spec.outputs.contains_key(candidate)
            || spec
                .nodes
                .iter()
                .any(|n| n.outputs.iter().any(|o| o == candidate))
        {
            return Ok(candidate.to_string());
        }
    }
    if let Some(last_out) = spec.nodes.last().and_then(|n| n.outputs.first()).cloned() {
        return Ok(last_out);
    }
    Err(CoreError::compose(ComposeDiagnostic::new(
        ComposeErrorCode::ValueUnknown,
        graph_digest,
        Some("backbone".to_string()),
        Some("trunk_anchor".to_string()),
        "backbone node producing epilogue.post_mix_norm or hidden activation",
        "<no trunk outputs>",
        "provide a non-empty base GraphSpec with a causal trunk node",
    )))
}

fn resolve_tap_site_meta(tap: &str, recipe: &NativeRecipeV1) -> (NormStage, usize, usize) {
    match tap {
        OBS_SITE_FUSED_CAUSAL_H1 => (
            NormStage::Unnormalized,
            1,
            recipe.trunk.core_end_exclusive.saturating_sub(1),
        ),
        OBS_SITE_CAUSAL_LOOP1_GPU => (
            NormStage::PostNorm,
            1,
            recipe.trunk.core_end_exclusive.saturating_sub(1),
        ),
        _ => (
            NormStage::PostMixNorm,
            recipe
                .trunk
                .generation_passes
                .iter()
                .copied()
                .max()
                .unwrap_or(1),
            recipe.trunk.physical_layers.saturating_sub(1),
        ),
    }
}

fn hidden_port(hidden_dim: usize, norm_stage: NormStage) -> PortSpec {
    PortSpec {
        dtype: DType::FP32,
        shape: vec![DimExpr::Static(hidden_dim)],
        layout: "row_major".to_string(),
        device: "host_or_native".to_string(),
        semantic_tag: SemanticTag::Hidden,
        pos_encoding: PosEncodingSpec::None,
        norm_stage,
        quant_scale: None,
    }
}

fn push_head_weights(weights: &mut Vec<WeightRef>, sha: &str, param_ids: &[&str]) {
    for &pid in param_ids {
        if weights.iter().any(|w| w.param_id == pid) {
            continue;
        }
        weights.push(WeightRef {
            param_id: pid.to_string(),
            artifact_sha256: sha.to_string(),
            tensor_key: pid.to_string(),
            slice_bounds: None,
            shard_axis: None,
            transpose: false,
            ggml_or_nf4_layout: "row_major".to_string(),
            block_elems: 1,
            alias_group: None,
            provenance: WeightProvenance::Artifact,
            trainable: true,
        });
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_model_ir::TV_COMPOSE_SCHEMA_V1;

    fn sample_base_graph(family: ComposeFamilyId) -> GraphSpec {
        let hidden = 64;
        let vocab = 256;
        GraphSpec {
            schema: TV_COMPOSE_SCHEMA_V1.to_string(),
            opset: 1,
            family,
            model_name: "inkling2-mini-fixture".to_string(),
            hidden_dim: hidden,
            vocab_size: vocab,
            max_context_len: DEFAULT_CONTEXT_BASELINE_1M,
            inputs: BTreeMap::from([(
                "token_ids".to_string(),
                PortSpec {
                    dtype: DType::INT32,
                    shape: vec![DimExpr::Symbolic {
                        symbol: "T".to_string(),
                        min: 1,
                        max: Some(DEFAULT_CONTEXT_BASELINE_1M),
                    }],
                    layout: "row_major".to_string(),
                    device: "cpu".to_string(),
                    semantic_tag: SemanticTag::TokenIds,
                    pos_encoding: PosEncodingSpec::None,
                    norm_stage: NormStage::Unnormalized,
                    quant_scale: None,
                },
            )]),
            outputs: BTreeMap::from([
                (
                    OBS_SITE_EPILOGUE_POST_MIX_NORM.to_string(),
                    hidden_port(hidden, NormStage::PostMixNorm),
                ),
                (
                    "lm_logits".to_string(),
                    PortSpec {
                        dtype: DType::FP32,
                        shape: vec![DimExpr::Static(vocab)],
                        layout: "row_major".to_string(),
                        device: "cpu".to_string(),
                        semantic_tag: SemanticTag::Logits,
                        pos_encoding: PosEncodingSpec::None,
                        norm_stage: NormStage::Unnormalized,
                        quant_scale: None,
                    },
                ),
            ]),
            nodes: vec![NodeSpec {
                stable_id: "core0.trunk".to_string(),
                op: "HybridBackbone".to_string(),
                op_version: 1,
                region_id: "trunk".to_string(),
                physical_layer: Some(23),
                attrs: BTreeMap::new(),
                inputs: vec!["token_ids".to_string()],
                outputs: vec![
                    OBS_SITE_EPILOGUE_POST_MIX_NORM.to_string(),
                    "lm_logits".to_string(),
                ],
                output_ports: BTreeMap::new(),
                input_ports: BTreeMap::new(),
                params: vec!["core0.wq".to_string()],
                effects: Vec::new(),
            }],
            regions: vec![RegionSpec {
                region_id: "trunk".to_string(),
                kind: RegionKind::Sequence,
                node_ids: vec!["core0.trunk".to_string()],
                state_ids: Vec::new(),
            }],
            states: Vec::new(),
            weights: vec![WeightRef {
                param_id: "core0.wq".to_string(),
                artifact_sha256: "a".repeat(64),
                tensor_key: "blk.6.attn_q.weight".to_string(),
                slice_bounds: None,
                shard_axis: None,
                transpose: false,
                ggml_or_nf4_layout: "tvqpack_v5".to_string(),
                block_elems: 32,
                alias_group: None,
                provenance: WeightProvenance::Artifact,
                trainable: false,
            }],
            observers: Vec::new(),
            source_digests: BTreeMap::from([("base_content_sha256".to_string(), "a".repeat(64))]),
        }
    }

    fn sample_head_digests(with_wb: bool) -> BTreeMap<String, String> {
        let mut m = BTreeMap::from([
            ("direct".to_string(), "1".repeat(64)),
            ("forecast".to_string(), "2".repeat(64)),
            ("router".to_string(), "3".repeat(64)),
        ]);
        if with_wb {
            m.insert("writeback".to_string(), "4".repeat(64));
        }
        m
    }

    #[test]
    fn assembles_multi_head_single_trunk_graph_with_causal_dual_readouts_and_writeback() {
        let raw_recipe =
            include_str!("../../../../../handoff/tv26/kit/native_examples/recipe.json");
        let mut recipe: NativeRecipeV1 = serde_json::from_str(raw_recipe).unwrap();

        let base = sample_base_graph(ComposeFamilyId::Inkling2Fixed);
        let digests = sample_head_digests(false);

        // Production compiler MUST reject `example_only: true`!
        assert!(compile_native_composite_graph(&base, &recipe, &digests).is_err());

        recipe.example_only = false;
        let (verified, meta) = compile_native_composite_graph(&base, &recipe, &digests).unwrap();
        assert_eq!(meta.backbone_owner, "core0");
        assert_eq!(
            meta.readout_sites["state"].token_selector,
            OBS_TOKEN_STATE_BOUNDARY
        );
        assert_eq!(
            meta.readout_sites["choice"].token_selector,
            OBS_TOKEN_CHOICE_BOUNDARY
        );
        assert!(!meta.branch_visibility["native.head.state_value"].sees_candidates);
        assert!(meta.branch_visibility["native.head.direct_c1"].sees_candidates);
        assert!(
            meta.branch_visibility
                .values()
                .all(|b| !b.sees_future_or_teacher_tokens)
        );
        assert!(meta.writable_edges.is_empty());

        // Enabling pass-2 -> pass-3 writeback requires writeback digest and records writable edge.
        recipe.writeback.enabled = true;
        assert_eq!(
            compile_native_composite_graph(&base, &recipe, &digests)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::WeightDigest)
        );
        let digests_wb = sample_head_digests(true);
        let (verified_wb, meta_wb) =
            compile_native_composite_graph(&base, &recipe, &digests_wb).unwrap();
        assert_ne!(verified.semantic_digest(), verified_wb.semantic_digest());
        assert_eq!(meta_wb.writable_edges.len(), 1);
        assert_eq!(meta_wb.writable_edges[0].from_pass, 2);
        assert_eq!(meta_wb.writable_edges[0].to_pass, 3);
        assert_eq!(meta_wb.writable_edges[0].physical_layer, 17);
    }

    #[test]
    fn negative_controls_reject_fixed_mini_depth_tampering_qwen4_midlayer_tap_and_bad_writeback() {
        let raw_recipe =
            include_str!("../../../../../handoff/tv26/kit/native_examples/recipe.json");
        let mut recipe: NativeRecipeV1 = serde_json::from_str(raw_recipe).unwrap();
        recipe.example_only = false;
        let base = sample_base_graph(ComposeFamilyId::Inkling2Fixed);
        let digests = sample_head_digests(true);

        // 1. Inkling2Fixed rejects variable pass list `[1, 3]`.
        let mut bad_depth = recipe.clone();
        bad_depth.trunk.generation_passes = vec![1, 3];
        assert_eq!(
            compile_native_composite_graph(&base, &bad_depth, &digests)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::DepthUnsupported)
        );

        // 2. Writeback outside looped core (`layer = 22`) or wrong pass (`1 -> 2`) rejected.
        let mut bad_wb = recipe.clone();
        bad_wb.writeback.enabled = true;
        bad_wb.writeback.layer = 22;
        assert_eq!(
            compile_native_composite_graph(&base, &bad_wb, &digests)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::DepthUnsupported)
        );

        // 3. Qwen4Production rejects mid-layer `loop1.raw_h1` tap and rejects writeback.
        let qwen_base = sample_base_graph(ComposeFamilyId::Qwen4Production);
        let mut qwen_recipe = recipe;
        qwen_recipe.family = "qwen4_production".to_string();
        qwen_recipe.trunk.generation_passes = vec![1];
        assert_eq!(
            compile_native_composite_graph(&qwen_base, &qwen_recipe, &digests)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );
    }
}

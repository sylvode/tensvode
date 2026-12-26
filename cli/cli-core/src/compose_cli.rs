// Modified for the Tensvode 0.4 audit draft, 2026-12-15. Unreleased. See the accompanying patches.
//! `tv compose {inspect,validate,diff,compile,compare,verify}` inference-side CLI (`C14`, `F23`).
//!
//! Strictly lives in `cli-core` (`entry_tool`) with ZERO dependency on `trainer-*` or `export-*`.
//! Accepts both `.json` and `.toml` manifests, writes canonical JSON outputs, and surfaces
//! structured `ComposeErrorCode` exit codes (`10..=23`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use tensvode_core_config::{DocValue, parse_json_doc, parse_manifest_doc};
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_engine_builder::{
    ArtifactReadiness, PortableScalarBackend, Qwen4ExpGgufEngine, Qwen4MemoryMode,
    StrictArtifactBinder, auto_adapt_model_path, inspect_model_path, is_inkling2_loop_gguf,
    is_qwen4exp_gguf, preflight_qwen4_gguf_strict, supported_families_to_canonical_json,
    validate_qwen4_trace_counts,
};
use tensvode_engine_plan::{
    CompileOptions, CpuGraphPlanExecutor, ZeroInitWritebackRuntime, apply_patch_set,
    compile_inference, verify_graph, verify_runtime_bundle,
};
use tensvode_engine_sdk::{DiyActionEngine, DiyActionKind, DiyActionRequest};
use tensvode_model_core::HybridSecurityModel;
use tensvode_model_head::load_head_bundle_dir;
use tensvode_model_ir::{
    BackendSelection, BackendTarget, ComposeApprovalManifest, ComposeOverlayBundle, EnvSnapshot,
    GraphDiffReport, GraphSpec, MissingPolicy, ObserverSpec, PatchOp, PatchSet, PlanExecutor,
    StepInputs, TV_COMPOSE_SCHEMA_V1, TokenSelector,
};

use crate::component_cli::{
    is_materialized_component_bundle, run_compose_apply, run_compose_undo,
    verify_materialized_component_bundle,
};
use crate::component_safety::{OutputAliasGuard, write_bytes_synced};

/// Dispatches `tv compose <inspect|validate|diff|compile|compare|apply|undo|verify|families|adapt|native> ...`.
pub fn execute_tv_compose(args: &[String]) -> CoreResult<String> {
    let sub = args.get(2).map(String::as_str).unwrap_or("help");
    match sub {
        "native" => crate::compose_native_cli::execute_tv_compose_native(args),
        "inspect" => run_inspect(args),
        "validate" => run_validate(args),
        "diff" => run_diff(args),
        "compile" => run_compile(args),
        "compare" => run_compare(args),
        "apply" => run_compose_apply(args),
        "undo" => run_compose_undo(args),
        "verify" => run_verify(args),
        "families" => run_families(args),
        "adapt" => run_adapt(args),
        _ => Err(CoreError::Config(
            "tv compose requires subcommand: inspect | validate | diff | compile | compare | apply | undo | verify | families | adapt | native",
        )),
    }
}

fn flag_val<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let eq = format!("{flag}=");
    for i in 0..args.len() {
        if args[i] == flag {
            return args.get(i + 1).map(String::as_str);
        }
        if let Some(v) = args[i].strip_prefix(&eq) {
            return Some(v);
        }
    }
    None
}

fn run_families(args: &[String]) -> CoreResult<String> {
    let out = flag_val(args, "--out");
    let json = supported_families_to_canonical_json();
    write_optional_out(out, &json)?;
    Ok(json)
}

fn run_adapt(args: &[String]) -> CoreResult<String> {
    let input = flag_val(args, "--input")
        .or_else(|| flag_val(args, "--model"))
        .ok_or(CoreError::Config(
            "tv compose adapt requires --input <path>",
        ))?;
    let out = flag_val(args, "--out");
    guard_optional_output_file(out, &[Path::new(input)])?;
    let report = auto_adapt_model_path(Path::new(input))?;
    let json = report.to_canonical_json();
    write_optional_out(out, &json)?;
    Ok(json)
}

fn guard_optional_output_file(out_path: Option<&str>, inputs: &[&Path]) -> CoreResult<()> {
    let Some(p) = out_path else {
        return Ok(());
    };
    let mut guard = OutputAliasGuard::new();
    for inp in inputs {
        guard.add_input_path(inp)?;
    }
    guard.guard_output_file(Path::new(p))
}

fn write_optional_out(out_path: Option<&str>, content: &str) -> CoreResult<()> {
    if let Some(p) = out_path {
        write_bytes_synced(Path::new(p), content.as_bytes())?;
    }
    Ok(())
}

fn run_inspect(args: &[String]) -> CoreResult<String> {
    let model = flag_val(args, "--model").unwrap_or("tier0");
    let out = flag_val(args, "--out");
    guard_optional_output_file(out, &[Path::new(model)])?;
    let env = EnvSnapshot::capture_from_process();
    let (idx, graph) = inspect_model_path(model, &env)?;

    let mut report = BTreeMap::new();
    report.insert(
        "base_content_sha256".to_string(),
        DocValue::Str(idx.content_sha256),
    );
    if let Some(cr) = idx.metadata.get("cache_ready") {
        let mut r4 = BTreeMap::new();
        r4.insert("cache_ready".to_string(), DocValue::Bool(cr == "true"));
        r4.insert(
            "parseable".to_string(),
            DocValue::Bool(idx.metadata.get("parseable").is_some_and(|v| v == "true")),
        );
        r4.insert(
            "bindable".to_string(),
            DocValue::Bool(idx.metadata.get("bindable").is_some_and(|v| v == "true")),
        );
        r4.insert(
            "executable".to_string(),
            DocValue::Bool(idx.metadata.get("executable").is_some_and(|v| v == "true")),
        );
        report.insert("readiness_4state".to_string(), DocValue::Table(r4));
    }
    report.insert("env_snapshot_digest".to_string(), DocValue::Str(env.digest));
    report.insert("family".to_string(), DocValue::Str(graph.family.as_str()));
    report.insert("graph".to_string(), graph.to_canonical_doc());
    report.insert(
        "semantic_digest".to_string(),
        DocValue::Str(graph.semantic_digest()),
    );
    report.insert(
        "tokenizer_sha256".to_string(),
        DocValue::Str(idx.tokenizer_sha256),
    );
    let json = DocValue::Table(report).to_canonical_json();
    write_optional_out(out, &json)?;
    Ok(json)
}

// Deliberately accept only the fields this adapter actually interprets.
fn validate_manifest_fields(doc: &DocValue) -> CoreResult<&str> {
    let map = doc
        .as_table()
        .ok_or(CoreError::Config("expected compose manifest"))?;
    for (key, val) in map {
        let valid = match key.as_str() {
            "model" | "schema" | "patch_id" => val.as_str().is_some_and(|x| !x.trim().is_empty()),
            "loop_passes" => val.as_usize().is_some_and(|x| x > 0),
            "need_logits" => val.as_bool().is_some(),
            "need_final_hidden" => val.as_bool() == Some(true),
            "observers" => val
                .as_array()
                .is_some_and(|a| a.iter().all(valid_observer_fields)),
            _ => false,
        };
        if !valid {
            return Err(CoreError::Config(
                "unknown, invalid or unsupported compose manifest field",
            ));
        }
    }
    doc.get("model")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::Config("manifest requires explicit model"))
}

fn valid_observer_fields(item: &DocValue) -> bool {
    let Some(map) = item.as_table() else {
        return false;
    };
    map.contains_key("site") != map.contains_key("site_selector")
        && !(map.contains_key("max_bytes") && map.contains_key("max_single_bytes"))
        && map.iter().all(|(k, v)| match k.as_str() {
            "site" | "site_selector" | "id" => v.as_str().is_some_and(|x| !x.trim().is_empty()),
            "port" => v.as_str() == Some("hidden"),
            "max_single_bytes" | "max_total_bytes" | "max_bytes" => {
                v.as_usize().is_some_and(|x| x > 0)
            }
            _ => false,
        })
}

fn load_spec_from_manifest(
    spec_path: &str,
    env: &EnvSnapshot,
) -> CoreResult<(GraphSpec, PatchSet)> {
    let raw = fs::read_to_string(spec_path)
        .map_err(|e| CoreError::IoError(format!("read spec {spec_path}: {e}")))?;
    let doc = parse_manifest_doc(&raw)?;
    let schema = doc
        .get("schema")
        .and_then(DocValue::as_str)
        .unwrap_or(TV_COMPOSE_SCHEMA_V1);
    if schema != TV_COMPOSE_SCHEMA_V1 {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::PortSemantics,
            "",
            None,
            Some("schema".to_string()),
            TV_COMPOSE_SCHEMA_V1,
            schema,
            "set manifest schema = \"tv-compose/v1\"",
        )));
    }
    let model = validate_manifest_fields(&doc)?;
    let (idx, base_graph) = inspect_model_path(model, env)?;
    if idx.format != "builtin_tier0" && !is_inkling2_loop_gguf(Path::new(model)) {
        return Err(CoreError::Config(
            "external models are inspect-only until weight binding is supported",
        ));
    }

    let mut ops = Vec::new();
    if let Some(obs_arr) = doc.get("observers").and_then(DocValue::as_array) {
        for (i, ov) in obs_arr.iter().enumerate() {
            let id = ov
                .get("id")
                .and_then(DocValue::as_str)
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| format!("obs_{i}"));
            let site = ov
                .get("site")
                .or_else(|| ov.get("site_selector"))
                .and_then(DocValue::as_str)
                .ok_or(CoreError::Config("observer entry missing `site`"))?
                .to_string();
            let max_single = ov
                .get("max_single_bytes")
                .or_else(|| ov.get("max_bytes"))
                .and_then(DocValue::as_usize)
                .unwrap_or(65_536);
            let max_total = ov
                .get("max_total_bytes")
                .and_then(DocValue::as_usize)
                .unwrap_or(max_single.max(1_048_576));
            ops.push(PatchOp::AttachObserver(ObserverSpec {
                id,
                site_selector: site,
                port: ov
                    .get("port")
                    .and_then(DocValue::as_str)
                    .unwrap_or("hidden")
                    .to_string(),
                channels: Vec::new(),
                token_selector: TokenSelector::LastValid,
                dtype: tensvode_core_dtype::DType::FP32,
                retention: "step".to_string(),
                max_single_bytes: max_single,
                max_total_bytes: max_total,
                on_missing: MissingPolicy::Error,
            }));
        }
    }
    if let Some(depth) = doc.get("loop_passes").and_then(DocValue::as_usize) {
        ops.push(PatchOp::SetLoopPasses {
            region_id: "loop_region".to_string(),
            passes: depth,
        });
    }
    let need_logits = doc
        .get("need_logits")
        .and_then(DocValue::as_bool)
        .unwrap_or(true);
    let need_final_hidden = doc
        .get("need_final_hidden")
        .and_then(DocValue::as_bool)
        .unwrap_or(true);
    if !need_logits {
        ops.push(PatchOp::SetActiveOutputs {
            outputs: vec!["epilogue.post_mix_norm".to_string()],
            need_final_hidden,
            need_logits: false,
        });
    }
    let patch_set = PatchSet {
        schema: TV_COMPOSE_SCHEMA_V1.to_string(),
        patch_id: doc
            .get("patch_id")
            .and_then(DocValue::as_str)
            .unwrap_or("cli-manifest")
            .to_string(),
        ops,
    };
    let patched = apply_patch_set(&base_graph, &patch_set)?;
    Ok((patched, patch_set))
}

fn run_validate(args: &[String]) -> CoreResult<String> {
    let spec_path = flag_val(args, "--spec").ok_or(CoreError::Config(
        "tv compose validate requires --spec <json|toml>",
    ))?;
    let report_path = flag_val(args, "--report");
    guard_optional_output_file(report_path, &[Path::new(spec_path)])?;
    let env = EnvSnapshot::capture_from_process();
    let (graph, _) = load_spec_from_manifest(spec_path, &env)?;
    let verified = verify_graph(&graph)?;

    let mut m = BTreeMap::new();
    m.insert(
        "family".to_string(),
        DocValue::Str(verified.spec().family.as_str()),
    );
    m.insert(
        "node_count".to_string(),
        DocValue::Int(verified.spec().nodes.len() as i64),
    );
    m.insert(
        "observer_count".to_string(),
        DocValue::Int(verified.spec().observers.len() as i64),
    );
    m.insert(
        "semantic_digest".to_string(),
        DocValue::Str(verified.semantic_digest().to_string()),
    );
    m.insert("status".to_string(), DocValue::Str("valid".to_string()));
    let json = DocValue::Table(m).to_canonical_json();
    write_optional_out(report_path, &json)?;
    Ok(json)
}

fn run_diff(args: &[String]) -> CoreResult<String> {
    let base_path = flag_val(args, "--base")
        .ok_or(CoreError::Config("tv compose diff requires --base <spec>"))?;
    let cand_path = flag_val(args, "--candidate").ok_or(CoreError::Config(
        "tv compose diff requires --candidate <spec>",
    ))?;
    let out = flag_val(args, "--out");
    guard_optional_output_file(out, &[Path::new(base_path), Path::new(cand_path)])?;
    let env = EnvSnapshot::capture_from_process();
    let (base_g, _) = load_spec_from_manifest(base_path, &env)?;
    let (cand_g, _) = load_spec_from_manifest(cand_path, &env)?;
    let diff = GraphDiffReport::diff(&base_g, &cand_g);

    let mut m = BTreeMap::new();
    m.insert(
        "added_nodes".to_string(),
        DocValue::Array(diff.added_nodes.into_iter().map(DocValue::Str).collect()),
    );
    m.insert(
        "added_observers".to_string(),
        DocValue::Array(
            diff.added_observers
                .into_iter()
                .map(DocValue::Str)
                .collect(),
        ),
    );
    m.insert("base_digest".to_string(), DocValue::Str(diff.base_digest));
    m.insert(
        "candidate_digest".to_string(),
        DocValue::Str(diff.candidate_digest),
    );
    m.insert(
        "modified_nodes".to_string(),
        DocValue::Array(diff.modified_nodes.into_iter().map(DocValue::Str).collect()),
    );
    m.insert(
        "region_changes".to_string(),
        DocValue::Array(diff.region_changes.into_iter().map(DocValue::Str).collect()),
    );
    m.insert(
        "removed_nodes".to_string(),
        DocValue::Array(diff.removed_nodes.into_iter().map(DocValue::Str).collect()),
    );
    m.insert(
        "removed_observers".to_string(),
        DocValue::Array(
            diff.removed_observers
                .into_iter()
                .map(DocValue::Str)
                .collect(),
        ),
    );
    let json = DocValue::Table(m).to_canonical_json();
    write_optional_out(out, &json)?;
    Ok(json)
}

fn run_compile(args: &[String]) -> CoreResult<String> {
    let spec_path = flag_val(args, "--spec").ok_or(CoreError::Config(
        "tv compose compile requires --spec <json|toml>",
    ))?;
    let backend_arg = flag_val(args, "--backend").unwrap_or("cpu");
    let out_dir = flag_val(args, "--out");
    let allow_fallback = args.iter().any(|a| a == "--allow-fallback");
    if let Some(dir) = out_dir {
        let p = Path::new(dir).join("plan_receipt.json");
        let mut guard = OutputAliasGuard::new();
        guard.add_input_path(Path::new(spec_path))?;
        guard.guard_output_file(&p)?;
    }

    let env = EnvSnapshot::capture_from_process();
    let (graph, _) = load_spec_from_manifest(spec_path, &env)?;
    let verified = verify_graph(&graph)?;
    let target = match backend_arg.to_ascii_lowercase().as_str() {
        "auto" => BackendTarget::Auto,
        "cpu" => BackendTarget::Cpu,
        "metal" => BackendTarget::Metal,
        "cuda" => BackendTarget::Cuda { tp: 1 },
        s if s.starts_with("cuda-tp") => {
            let tp = s
                .strip_prefix("cuda-tp")
                .ok_or(CoreError::Config("missing TP"))?
                .parse::<u16>()
                .ok()
                .filter(|&n| n > 0)
                .ok_or(CoreError::Config("invalid TP"))?;
            BackendTarget::Cuda { tp }
        }
        _ => return Err(CoreError::Config("unsupported --backend value")),
    };
    #[allow(unused_mut)]
    let mut available = vec!["cpu".to_string()];
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    available.push("metal".to_string());
    #[cfg(feature = "cuda")]
    available.push("cuda".to_string());

    let opts = CompileOptions {
        env_snapshot: env,
        backend_selection: BackendSelection {
            target,
            allow_fallback,
        },
        available_backends: available,
        need_logits: verified.spec().outputs.contains_key("lm_logits"),
        need_final_hidden: true,
        ..CompileOptions::default()
    };
    let (_plan, receipt) = compile_inference(&verified, &opts)?;
    let json = receipt.to_canonical_json();
    if let Some(dir) = out_dir {
        let p = Path::new(dir).join("plan_receipt.json");
        write_optional_out(p.to_str(), &json)?;
    }
    Ok(json)
}

fn is_real_model_artifact_path(spec: &str) -> bool {
    let p = Path::new(spec);
    if p.is_file() {
        return p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    }
    if p.is_dir() {
        if p.join("config.json").is_file() {
            return true;
        }
        if let Ok(rd) = fs::read_dir(p) {
            for ent in rd.flatten() {
                let ep = ent.path();
                if ep.is_file()
                    && ep
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                {
                    return true;
                }
            }
        }
    }
    false
}

struct CompareProtocol {
    require_logits: bool,
    require_final_hidden: bool,
    compare_routing_ids: bool,
    compare_routing_weights: bool,
    max_abs_tol: f32,
    candidate_perturbation_gate: f32,
    cases_override: Option<Vec<Vec<u32>>>,
}

impl Default for CompareProtocol {
    fn default() -> Self {
        Self {
            require_logits: true,
            require_final_hidden: true,
            compare_routing_ids: true,
            compare_routing_weights: true,
            max_abs_tol: 1e-5,
            candidate_perturbation_gate: 0.0,
            cases_override: None,
        }
    }
}

fn read_protocol_bool_pair(doc: &DocValue, key_a: &str, key_b: &str) -> CoreResult<Option<bool>> {
    let va = match doc.get(key_a) {
        None => None,
        Some(v) => Some(
            v.as_bool()
                .ok_or(CoreError::Config("protocol toggle field must be boolean"))?,
        ),
    };
    let vb = match doc.get(key_b) {
        None => None,
        Some(v) => Some(
            v.as_bool()
                .ok_or(CoreError::Config("protocol toggle field must be boolean"))?,
        ),
    };
    match (va, vb) {
        (Some(a), Some(b)) if a != b => Err(CoreError::Config(
            "conflicting boolean protocol flags in compare protocol",
        )),
        (Some(a), _) => Ok(Some(a)),
        (None, Some(b)) => Ok(Some(b)),
        (None, None) => Ok(None),
    }
}

struct FirstDivergence {
    sample_idx: usize,
    token_pos: usize,
    layer_idx: Option<usize>,
    site: String,
    max_abs_diff: f32,
}

impl FirstDivergence {
    fn to_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        m.insert(
            "layer_idx".to_string(),
            self.layer_idx
                .map_or(DocValue::Null, |l| DocValue::Int(l as i64)),
        );
        m.insert(
            "max_abs_diff".to_string(),
            DocValue::Float(f64::from(self.max_abs_diff)),
        );
        m.insert(
            "sample_idx".to_string(),
            DocValue::Int(self.sample_idx as i64),
        );
        m.insert("site".to_string(), DocValue::Str(self.site.clone()));
        m.insert(
            "token_pos".to_string(),
            DocValue::Int(self.token_pos as i64),
        );
        DocValue::Table(m)
    }
}

fn load_compare_protocol(path: Option<&str>) -> CoreResult<CompareProtocol> {
    let Some(p) = path else {
        return Ok(CompareProtocol::default());
    };
    let raw =
        fs::read_to_string(p).map_err(|e| CoreError::IoError(format!("read protocol {p}: {e}")))?;
    let doc = parse_json_doc(&raw)?;
    let mut proto = CompareProtocol::default();
    let has_compare_outputs = doc
        .get("compare_outputs")
        .and_then(DocValue::as_array)
        .is_some();
    if let Some(arr) = doc.get("compare_outputs").and_then(DocValue::as_array) {
        if arr.is_empty() {
            return Err(CoreError::Config(
                "protocol compare_outputs cannot be empty",
            ));
        }
        proto.require_logits = false;
        proto.require_final_hidden = false;
        proto.compare_routing_ids = false;
        proto.compare_routing_weights = false;
        for item in arr {
            match item.as_str() {
                Some("lm_logits") | Some("logits") => proto.require_logits = true,
                Some("final_hidden") => proto.require_final_hidden = true,
                Some("routing_ids") | Some("layer_routing_ids") => {
                    proto.compare_routing_ids = true;
                }
                Some("routing_weights") | Some("layer_routing_weights") => {
                    proto.compare_routing_weights = true;
                }
                Some("routing") | Some("layer_routes") => {
                    proto.compare_routing_ids = true;
                    proto.compare_routing_weights = true;
                }
                _ => {
                    return Err(CoreError::Config(
                        "unknown output key in protocol compare_outputs",
                    ));
                }
            }
        }
    }
    if let Some(v) = read_protocol_bool_pair(&doc, "require_logits", "compare_logits")? {
        proto.require_logits = v;
    }
    if let Some(v) = read_protocol_bool_pair(&doc, "require_final_hidden", "compare_final_hidden")?
    {
        proto.require_final_hidden = v;
    }
    // Legacy combined routing toggle applies to both unless overridden by specific flags below.
    let legacy_routing = read_protocol_bool_pair(&doc, "require_routing", "compare_routing")?;
    let explicit_ids = read_protocol_bool_pair(&doc, "compare_routing_ids", "require_routing_ids")?;
    let explicit_weights =
        read_protocol_bool_pair(&doc, "compare_routing_weights", "require_routing_weights")?;
    if let Some(v) = legacy_routing {
        proto.compare_routing_ids = explicit_ids.unwrap_or(v);
        proto.compare_routing_weights = explicit_weights.unwrap_or(v);
    } else if has_compare_outputs {
        if let Some(v) = explicit_ids {
            proto.compare_routing_ids = v;
        }
        if let Some(v) = explicit_weights {
            proto.compare_routing_weights = v;
        }
    } else {
        match (explicit_ids, explicit_weights) {
            (Some(a), Some(b)) => {
                proto.compare_routing_ids = a;
                proto.compare_routing_weights = b;
            }
            (Some(true), None) => {
                proto.compare_routing_ids = true;
                proto.compare_routing_weights = false;
            }
            (None, Some(true)) => {
                proto.compare_routing_ids = false;
                proto.compare_routing_weights = true;
            }
            (Some(false), None) => {
                proto.compare_routing_ids = false;
                proto.compare_routing_weights = true;
            }
            (None, Some(false)) => {
                proto.compare_routing_ids = true;
                proto.compare_routing_weights = false;
            }
            (None, None) => {}
        }
    }
    if !proto.require_logits
        && !proto.require_final_hidden
        && !proto.compare_routing_ids
        && !proto.compare_routing_weights
    {
        return Err(CoreError::Config(
            "compare protocol must request at least one comparison output (final_hidden, lm_logits, routing_ids, or routing_weights)",
        ));
    }
    if let Some(v) = doc.get("max_abs_tol").and_then(DocValue::as_f64) {
        if !v.is_finite() || v < 0.0 {
            return Err(CoreError::Config(
                "protocol max_abs_tol must be finite >= 0",
            ));
        }
        proto.max_abs_tol = v as f32;
    }
    if let Some(v) = doc
        .get("candidate_perturbation_gate")
        .and_then(DocValue::as_f64)
    {
        if !v.is_finite() {
            return Err(CoreError::Config(
                "protocol candidate_perturbation_gate must be finite",
            ));
        }
        proto.candidate_perturbation_gate = v as f32;
    }
    if let Some(cases_arr) = doc.get("cases").and_then(DocValue::as_array) {
        if cases_arr.is_empty() {
            return Err(CoreError::Config("protocol cases array cannot be empty"));
        }
        let mut parsed = Vec::with_capacity(cases_arr.len());
        for c in cases_arr {
            let arr = c
                .get("tokens")
                .and_then(DocValue::as_array)
                .filter(|a| !a.is_empty())
                .ok_or(CoreError::Config(
                    "protocol case has empty or missing tokens",
                ))?;
            let toks = arr
                .iter()
                .map(|x| {
                    x.as_usize()
                        .and_then(|u| u32::try_from(u).ok())
                        .ok_or(CoreError::Config("invalid token id in protocol"))
                })
                .collect::<CoreResult<Vec<_>>>()?;
            parsed.push(toks);
        }
        proto.cases_override = Some(parsed);
    }
    Ok(proto)
}

fn load_compare_cases(
    cases_path: Option<&str>,
    proto: &CompareProtocol,
) -> CoreResult<Vec<Vec<u32>>> {
    if let Some(cp) = cases_path {
        let raw = fs::read_to_string(cp)
            .map_err(|e| CoreError::IoError(format!("read cases {cp}: {e}")))?;
        let mut parsed_cases = Vec::new();
        for line in raw.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            let d = parse_json_doc(t)?;
            let arr = d
                .get("tokens")
                .and_then(DocValue::as_array)
                .filter(|a| !a.is_empty())
                .ok_or(CoreError::Config("empty or missing tokens"))?;
            let toks = arr
                .iter()
                .map(|x| {
                    x.as_usize()
                        .and_then(|u| u32::try_from(u).ok())
                        .ok_or(CoreError::Config("invalid token id"))
                })
                .collect::<CoreResult<Vec<_>>>()?;
            parsed_cases.push(toks);
        }
        if parsed_cases.is_empty() {
            return Err(CoreError::Config("explicit cases file is empty"));
        }
        return Ok(parsed_cases);
    }
    if let Some(ref proto_cases) = proto.cases_override {
        return Ok(proto_cases.clone());
    }
    Ok(vec![vec![1, 2, 3], vec![4, 5, 6, 7]])
}

fn run_compare(args: &[String]) -> CoreResult<String> {
    let ref_path = flag_val(args, "--reference")
        .or_else(|| flag_val(args, "--native"))
        .ok_or(CoreError::Config(
            "tv compose compare requires --reference <path> (or --native <spec>)",
        ))?;
    let cand_path = flag_val(args, "--candidate").ok_or(CoreError::Config(
        "tv compose compare requires --candidate <path>",
    ))?;
    let cases_path = flag_val(args, "--cases");
    let protocol_path = flag_val(args, "--protocol");
    let out = flag_val(args, "--out");
    let fixture_mode_flag = args.iter().any(|a| a == "--fixture-mode");

    // TV-01: Guard --out against overwriting reference, candidate, cases, protocol, or aliases.
    if let Some(out_p) = out {
        let mut guard = OutputAliasGuard::new();
        guard.add_input_path(Path::new(ref_path))?;
        guard.add_input_path(Path::new(cand_path))?;
        if let Some(cp) = cases_path {
            guard.add_input_path(Path::new(cp))?;
        }
        if let Some(pp) = protocol_path {
            guard.add_input_path(Path::new(pp))?;
        }
        guard.guard_output_file(Path::new(out_p))?;
    }

    let proto = load_compare_protocol(protocol_path)?;
    let token_cases = load_compare_cases(cases_path, &proto)?;
    if token_cases.is_empty() || token_cases.iter().any(Vec::is_empty) {
        return Err(CoreError::Config("compare requires non-empty token cases"));
    }

    let ref_is_real = is_real_model_artifact_path(ref_path);
    let cand_is_real = is_real_model_artifact_path(cand_path);
    if ref_is_real != cand_is_real {
        return Err(CoreError::ArtifactVerify(
            "refusing cross-model fixture comparison: cannot compare real artifact against fixture manifest",
        ));
    }

    if ref_is_real && cand_is_real {
        if fixture_mode_flag {
            return Err(CoreError::Config(
                "--fixture-mode cannot be used with real model artifacts",
            ));
        }
        return run_compare_real_independent(
            Path::new(ref_path),
            Path::new(cand_path),
            &token_cases,
            &proto,
            out,
        );
    }

    // Fixture mode path (explicitly tagged `fixture_only`, NEVER sharing a single model Arc!).
    let env = EnvSnapshot::capture_from_process();
    let (g_nat, _) = load_spec_from_manifest(ref_path, &env)?;
    let (g_cand, _) = load_spec_from_manifest(cand_path, &env)?;
    if g_nat.family != g_cand.family || g_nat.model_name != g_cand.model_name {
        return Err(CoreError::ArtifactVerify(
            "refusing cross-model fixture comparison across different model families/names",
        ));
    }
    if proto.require_logits
        && (!g_nat.outputs.contains_key("lm_logits") || !g_cand.outputs.contains_key("lm_logits"))
    {
        return Err(CoreError::Config(
            "missing lm_logits output when logits equivalence is requested",
        ));
    }
    if !g_nat.observers.is_empty() || !g_cand.observers.is_empty() {
        return Err(CoreError::Config(
            "fixture compare expects unobserved graphs with matching output contracts",
        ));
    }
    if g_nat.outputs.keys().collect::<Vec<_>>() != g_cand.outputs.keys().collect::<Vec<_>>() {
        return Err(CoreError::Config(
            "reference and candidate declare mismatched output keys",
        ));
    }

    let diy_plan = DiyActionEngine::plan(DiyActionRequest {
        request_id: "cli-compose-compare-fixture".to_string(),
        actor: "tv-cli".to_string(),
        tenant: "default".to_string(),
        parent_path: ref_path.to_string(),
        parent_digest: g_nat.semantic_digest(),
        readiness: ArtifactReadiness::Executable,
        unbound_ops: Vec::new(),
        missing_artifacts: Vec::new(),
        parent_bytes: 4096,
        device_target: BackendTarget::Cpu,
        data_domain: "dev".to_string(),
        cost_cap_millis: 0,
        expected_generation: None,
        kind: DiyActionKind::Compare {
            reference_path: ref_path.to_string(),
            candidate_path: cand_path.to_string(),
            fixture_mode: true,
        },
    });
    DiyActionEngine::validate(&diy_plan).map_err(|e| e.to_core_error())?;

    let v_nat = verify_graph(&g_nat)?;
    let v_cand = verify_graph(&g_cand)?;
    let opts_nat = CompileOptions {
        env_snapshot: env.clone(),
        need_logits: v_nat.spec().outputs.contains_key("lm_logits"),
        ..CompileOptions::default()
    };
    let opts_cand = CompileOptions {
        env_snapshot: env,
        need_logits: v_cand.spec().outputs.contains_key("lm_logits"),
        ..CompileOptions::default()
    };
    let (p_nat, r_nat) = compile_inference(&v_nat, &opts_nat)?;
    let (p_cand, r_cand) = compile_inference(&v_cand, &opts_cand)?;

    // Strictly instantiate TWO INDEPENDENT model & backend instances (never shared Arc!).
    let model_ref = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
    let model_cand = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
    let backend_ref = Arc::new(PortableScalarBackend::default());
    let backend_cand = Arc::new(PortableScalarBackend::default());
    let mut exec_nat = CpuGraphPlanExecutor::new(v_nat, p_nat, r_nat, model_ref, backend_ref);
    let mut exec_cand = CpuGraphPlanExecutor::new(
        v_cand,
        p_cand,
        r_cand,
        Arc::clone(&model_cand),
        backend_cand,
    );
    if proto.candidate_perturbation_gate != 0.0 {
        exec_cand.attach_writeback(ZeroInitWritebackRuntime {
            writeback_id: "compare_probe".to_string(),
            target_site: "epilogue.post_mix_norm".to_string(),
            gate_scalar: proto.candidate_perturbation_gate,
            delta_projection: vec![0.25_f32; model_cand.config.hidden_dim],
        });
    }

    let mut max_hidden_diff = 0.0_f32;
    let mut max_logit_diff = 0.0_f32;
    let mut cases_run = 0_usize;
    let mut compared_keys = Vec::new();
    if proto.require_final_hidden {
        compared_keys.push("final_hidden".to_string());
    }
    if proto.require_logits {
        compared_keys.push("lm_logits".to_string());
    }
    if compared_keys.is_empty() {
        return Err(CoreError::Config(
            "fixture compare requires require_final_hidden or require_logits",
        ));
    }
    let mut first_diverged_key: Option<String> = None;
    let mut first_divergence: Option<FirstDivergence> = None;

    for (sample_idx, toks) in token_cases.iter().enumerate() {
        exec_nat.reset_session(None)?;
        exec_cand.reset_session(None)?;
        let inp = StepInputs {
            token_ids: toks.clone(),
            position_offset: 0,
            control: None,
            isolation_domain: None,
        };
        let o_nat = exec_nat
            .stage_step(&inp)
            .and_then(|p| exec_nat.commit_step(p))?;
        let o_cand = exec_cand
            .stage_step(&inp)
            .and_then(|p| exec_cand.commit_step(p))?;
        let last_pos = toks.len().saturating_sub(1);
        if proto.require_final_hidden {
            let dh = checked_diff(
                o_nat.final_hidden.as_deref(),
                o_cand.final_hidden.as_deref(),
            )?;
            if dh > proto.max_abs_tol && first_diverged_key.is_none() {
                first_diverged_key = Some("final_hidden".to_string());
                first_divergence = Some(FirstDivergence {
                    sample_idx,
                    token_pos: last_pos,
                    layer_idx: None,
                    site: "final_hidden".to_string(),
                    max_abs_diff: dh,
                });
            }
            max_hidden_diff = max_hidden_diff.max(dh);
        }
        if proto.require_logits {
            let dl = checked_diff(o_nat.logits.as_deref(), o_cand.logits.as_deref())?;
            if dl > proto.max_abs_tol && first_diverged_key.is_none() {
                first_diverged_key = Some("lm_logits".to_string());
                first_divergence = Some(FirstDivergence {
                    sample_idx,
                    token_pos: last_pos,
                    layer_idx: None,
                    site: "lm_logits".to_string(),
                    max_abs_diff: dl,
                });
            }
            max_logit_diff = max_logit_diff.max(dl);
        }
        cases_run += 1;
    }

    let hidden_ok = !proto.require_final_hidden || max_hidden_diff <= proto.max_abs_tol;
    let logits_ok = !proto.require_logits || max_logit_diff <= proto.max_abs_tol;
    let matched = hidden_ok && logits_ok;
    let max_abs_diff = match (proto.require_final_hidden, proto.require_logits) {
        (true, true) => max_hidden_diff.max(max_logit_diff),
        (true, false) => max_hidden_diff,
        (false, true) => max_logit_diff,
        (false, false) => 0.0,
    };
    let compared_arr: Vec<DocValue> = compared_keys.into_iter().map(DocValue::Str).collect();
    let mut m = BTreeMap::new();
    m.insert(
        "action_plan_digest".to_string(),
        DocValue::Str(diy_plan.semantic_digest),
    );
    m.insert("cases_run".to_string(), DocValue::Int(cases_run as i64));
    m.insert(
        "compared_keys".to_string(),
        DocValue::Array(compared_arr.clone()),
    );
    m.insert(
        "compared_output_keys".to_string(),
        DocValue::Array(compared_arr),
    );
    m.insert(
        "first_divergence".to_string(),
        first_divergence
            .as_ref()
            .map_or(DocValue::Null, FirstDivergence::to_doc),
    );
    m.insert(
        "first_diverged_key".to_string(),
        first_diverged_key.map_or(DocValue::Null, DocValue::Str),
    );
    m.insert("fixture_only".to_string(), DocValue::Bool(true));
    m.insert("independent_instances".to_string(), DocValue::Bool(true));
    m.insert(
        "max_abs_diff".to_string(),
        DocValue::Float(f64::from(max_abs_diff)),
    );
    m.insert(
        "max_hidden_abs_diff".to_string(),
        if proto.require_final_hidden {
            DocValue::Float(f64::from(max_hidden_diff))
        } else {
            DocValue::Null
        },
    );
    m.insert(
        "max_logit_abs_diff".to_string(),
        if proto.require_logits {
            DocValue::Float(f64::from(max_logit_diff))
        } else {
            DocValue::Null
        },
    );
    m.insert(
        "scope".to_string(),
        DocValue::Str("tier0_self_check_only".to_string()),
    );
    m.insert(
        "status".to_string(),
        DocValue::Str(
            if matched {
                "reference_match"
            } else {
                "diverged"
            }
            .to_string(),
        ),
    );
    let json = DocValue::Table(m).to_canonical_json();
    write_optional_out(out, &json)?;
    Ok(json)
}

fn run_compare_real_independent(
    ref_path: &Path,
    cand_path: &Path,
    token_cases: &[Vec<u32>],
    proto: &CompareProtocol,
    out: Option<&str>,
) -> CoreResult<String> {
    // Strictly bind BOTH reference and candidate independently (rejects MetadataOnly or corrupt shards).
    let binder = StrictArtifactBinder::new();
    let ref_bound = binder.bind_artifact_strict(ref_path)?;
    let cand_bound = binder.bind_artifact_strict(cand_path)?;

    let diy_plan = DiyActionEngine::plan(DiyActionRequest {
        request_id: "cli-compose-compare-real".to_string(),
        actor: "tv-cli".to_string(),
        tenant: "default".to_string(),
        parent_path: ref_path.to_string_lossy().into_owned(),
        parent_digest: ref_bound.aggregate_content_sha256.clone(),
        readiness: ref_bound.readiness,
        unbound_ops: Vec::new(),
        missing_artifacts: Vec::new(),
        parent_bytes: ref_bound.shards.iter().map(|s| s.byte_len).sum(),
        device_target: BackendTarget::Cpu,
        data_domain: "dev".to_string(),
        cost_cap_millis: 0,
        expected_generation: None,
        kind: DiyActionKind::Compare {
            reference_path: ref_path.to_string_lossy().into_owned(),
            candidate_path: cand_path.to_string_lossy().into_owned(),
            fixture_mode: false,
        },
    });
    DiyActionEngine::validate(&diy_plan).map_err(|e| e.to_core_error())?;

    if !is_qwen4exp_gguf(ref_path) || !is_qwen4exp_gguf(cand_path) {
        return Err(CoreError::Unsupported(
            "independent real model compare currently supports strict Qwen4 GGUF artifacts",
        ));
    }

    let ref_pre = preflight_qwen4_gguf_strict(ref_path)?;
    let cand_pre = preflight_qwen4_gguf_strict(cand_path)?;
    if ref_pre.vocab_size != cand_pre.vocab_size || ref_pre.hidden_dim != cand_pre.hidden_dim {
        return Err(CoreError::InvalidLayout(
            "reference and candidate vocab_size or hidden_dim mismatch",
        ));
    }

    if ref_pre.main_layers != cand_pre.main_layers || ref_pre.main_layers == 0 {
        return Err(CoreError::InvalidLayout(
            "reference vs candidate main_layers count mismatch or zero layers",
        ));
    }

    // TV-04: Load TWO COMPLETELY INDEPENDENT strict CPU engines and run a FRESH stateful CPU
    // session (`new_stateful_cpu_session`) per sample preserving KV + DeltaNet + PLE state!
    let ref_engine =
        Qwen4ExpGgufEngine::open_with_mode_strict_cpu(ref_path, Qwen4MemoryMode::FullResident)?;
    let cand_engine =
        Qwen4ExpGgufEngine::open_with_mode_strict_cpu(cand_path, Qwen4MemoryMode::FullResident)?;

    let mut max_hidden_diff = 0.0_f32;
    let mut max_logit_diff = 0.0_f32;
    let mut max_routing_weight_diff = 0.0_f32;
    let mut routing_id_mismatches = 0_usize;
    let mut first_diverged_key: Option<String> = None;
    let mut first_divergence: Option<FirstDivergence> = None;
    let mut cases_run = 0_usize;
    let mut tokens_compared = 0_usize;

    for (sample_idx, toks) in token_cases.iter().enumerate() {
        let mut ref_session = ref_engine.new_stateful_cpu_session()?;
        let mut cand_session = cand_engine.new_stateful_cpu_session()?;
        for (pos, &tid) in toks.iter().enumerate() {
            if (tid as usize) >= ref_pre.vocab_size {
                return Err(CoreError::Config(
                    "compare token id exceeds model vocab_size",
                ));
            }
            let tok = TokenId(tid);
            let r_step = ref_session.step_token_observed(tok, pos, proto.require_logits)?;
            let c_step = cand_session.step_token_observed(tok, pos, proto.require_logits)?;
            validate_qwen4_trace_counts(
                ref_pre.main_layers,
                r_step.layer_routes.len(),
                c_step.layer_routes.len(),
            )?;

            if proto.compare_routing_ids || proto.compare_routing_weights {
                for (r_route, c_route) in r_step.layer_routes.iter().zip(c_step.layer_routes.iter())
                {
                    if r_route.layer_idx != c_route.layer_idx {
                        return Err(CoreError::InvalidLayout(
                            "reference vs candidate layer_idx ordering mismatch",
                        ));
                    }
                    let layer = r_route.layer_idx;
                    if proto.compare_routing_ids {
                        if r_route.expert_ids.is_empty()
                            || r_route.expert_ids.len() != c_route.expert_ids.len()
                        {
                            return Err(CoreError::InvalidLayout(
                                "reference vs candidate selected_expert_ids length mismatch",
                            ));
                        }
                        if r_route.expert_ids != c_route.expert_ids {
                            routing_id_mismatches += 1;
                            if first_divergence.is_none() {
                                let key = format!("blk.{layer}.selected_expert_ids");
                                first_diverged_key = Some(key.clone());
                                first_divergence = Some(FirstDivergence {
                                    sample_idx,
                                    token_pos: pos,
                                    layer_idx: Some(layer),
                                    site: key,
                                    max_abs_diff: 1.0,
                                });
                            }
                        }
                    }
                    if proto.compare_routing_weights {
                        let dw = checked_diff(
                            Some(&r_route.router_weights),
                            Some(&c_route.router_weights),
                        )?;
                        if dw > proto.max_abs_tol && first_divergence.is_none() {
                            let key = format!("blk.{layer}.selected_expert_weights");
                            first_diverged_key = Some(key.clone());
                            first_divergence = Some(FirstDivergence {
                                sample_idx,
                                token_pos: pos,
                                layer_idx: Some(layer),
                                site: key,
                                max_abs_diff: dw,
                            });
                        }
                        max_routing_weight_diff = max_routing_weight_diff.max(dw);
                    }
                }
            }

            if proto.require_final_hidden {
                if r_step.final_hidden.is_empty() || c_step.final_hidden.is_empty() {
                    return Err(CoreError::ArtifactCorrupted(
                        "requested final_hidden missing or empty during compare",
                    ));
                }
                let dh = checked_diff(Some(&r_step.final_hidden), Some(&c_step.final_hidden))?;
                if dh > proto.max_abs_tol && first_divergence.is_none() {
                    first_diverged_key = Some("final_hidden".to_string());
                    first_divergence = Some(FirstDivergence {
                        sample_idx,
                        token_pos: pos,
                        layer_idx: None,
                        site: "final_hidden".to_string(),
                        max_abs_diff: dh,
                    });
                }
                max_hidden_diff = max_hidden_diff.max(dh);
            }

            if proto.require_logits {
                let dlog = checked_diff(r_step.lm_logits.as_deref(), c_step.lm_logits.as_deref())?;
                if dlog > proto.max_abs_tol && first_divergence.is_none() {
                    first_diverged_key = Some("lm_logits".to_string());
                    first_divergence = Some(FirstDivergence {
                        sample_idx,
                        token_pos: pos,
                        layer_idx: None,
                        site: "lm_logits".to_string(),
                        max_abs_diff: dlog,
                    });
                }
                max_logit_diff = max_logit_diff.max(dlog);
            }

            tokens_compared += 1;
        }
        cases_run += 1;
    }

    // Build compared_keys strictly from protocol-requested targets (NEVER listing disabled targets!).
    let mut compared_keys: Vec<DocValue> = Vec::new();
    if proto.compare_routing_ids {
        compared_keys.push(DocValue::Str("layer_routing_ids".to_string()));
    }
    if proto.compare_routing_weights {
        compared_keys.push(DocValue::Str("layer_routing_weights".to_string()));
    }
    if proto.require_final_hidden {
        compared_keys.push(DocValue::Str("final_hidden".to_string()));
    }
    if proto.require_logits {
        compared_keys.push(DocValue::Str("lm_logits".to_string()));
    }

    let routing_ids_ok = !proto.compare_routing_ids || routing_id_mismatches == 0;
    let routing_weights_ok =
        !proto.compare_routing_weights || max_routing_weight_diff <= proto.max_abs_tol;
    let hidden_ok = !proto.require_final_hidden || max_hidden_diff <= proto.max_abs_tol;
    let logits_ok = !proto.require_logits || max_logit_diff <= proto.max_abs_tol;
    let matched = routing_ids_ok && routing_weights_ok && hidden_ok && logits_ok;

    let mut max_abs_diff = 0.0_f32;
    if proto.compare_routing_ids && routing_id_mismatches > 0 {
        max_abs_diff = max_abs_diff.max(1.0);
    }
    if proto.compare_routing_weights {
        max_abs_diff = max_abs_diff.max(max_routing_weight_diff);
    }
    if proto.require_final_hidden {
        max_abs_diff = max_abs_diff.max(max_hidden_diff);
    }
    if proto.require_logits {
        max_abs_diff = max_abs_diff.max(max_logit_diff);
    }

    let mut m = BTreeMap::new();
    m.insert(
        "action_plan_digest".to_string(),
        DocValue::Str(diy_plan.semantic_digest),
    );
    m.insert(
        "candidate_sha256".to_string(),
        DocValue::Str(cand_bound.aggregate_content_sha256),
    );
    m.insert("cases_run".to_string(), DocValue::Int(cases_run as i64));
    m.insert(
        "compared_keys".to_string(),
        DocValue::Array(compared_keys.clone()),
    );
    m.insert(
        "compared_output_keys".to_string(),
        DocValue::Array(compared_keys),
    );
    m.insert(
        "first_divergence".to_string(),
        first_divergence
            .as_ref()
            .map_or(DocValue::Null, FirstDivergence::to_doc),
    );
    m.insert(
        "first_diverged_key".to_string(),
        first_diverged_key.map_or(DocValue::Null, DocValue::Str),
    );
    m.insert("fixture_only".to_string(), DocValue::Bool(false));
    m.insert("independent_instances".to_string(), DocValue::Bool(true));
    m.insert(
        "max_abs_diff".to_string(),
        DocValue::Float(f64::from(max_abs_diff)),
    );
    m.insert(
        "max_hidden_abs_diff".to_string(),
        if proto.require_final_hidden {
            DocValue::Float(f64::from(max_hidden_diff))
        } else {
            DocValue::Null
        },
    );
    m.insert(
        "max_logit_abs_diff".to_string(),
        if proto.require_logits {
            DocValue::Float(f64::from(max_logit_diff))
        } else {
            DocValue::Null
        },
    );
    m.insert(
        "max_routing_weight_abs_diff".to_string(),
        if proto.compare_routing_weights {
            DocValue::Float(f64::from(max_routing_weight_diff))
        } else {
            DocValue::Null
        },
    );
    m.insert(
        "reference_sha256".to_string(),
        DocValue::Str(ref_bound.aggregate_content_sha256),
    );
    m.insert(
        "routing_id_mismatches".to_string(),
        if proto.compare_routing_ids {
            DocValue::Int(routing_id_mismatches as i64)
        } else {
            DocValue::Null
        },
    );
    m.insert(
        "scope".to_string(),
        DocValue::Str("real_independent".to_string()),
    );
    m.insert(
        "status".to_string(),
        DocValue::Str(
            if matched {
                "reference_match"
            } else {
                "diverged"
            }
            .to_string(),
        ),
    );
    m.insert(
        "tokens_compared".to_string(),
        DocValue::Int(tokens_compared as i64),
    );
    let json = DocValue::Table(m).to_canonical_json();
    write_optional_out(out, &json)?;
    Ok(json)
}

fn run_verify(args: &[String]) -> CoreResult<String> {
    if let Some(res) = crate::jam_component_cli::try_run_jam_or_composite_compose_verify(args) {
        return res;
    }
    let bundle_dir = flag_val(args, "--bundle").ok_or(CoreError::Config(
        "tv compose verify requires --bundle <dir> (or --model <composite_or_jam_dir>)",
    ))?;
    let dir = Path::new(bundle_dir);
    let isolate_parent = args.iter().any(|a| a == "--isolate-parent");
    let receipt_path = flag_val(args, "--receipt");
    let out = flag_val(args, "--out");

    if is_materialized_component_bundle(dir) {
        return verify_materialized_component_bundle(dir, isolate_parent, receipt_path, out);
    }

    let model = flag_val(args, "--model").unwrap_or("tier0");
    guard_optional_output_file(receipt_path, &[dir, Path::new(model)])?;
    guard_optional_output_file(out, &[dir, Path::new(model)])?;
    let env = EnvSnapshot::capture_from_process();
    let (idx, graph) = inspect_model_path(model, &env)?;
    let verified = verify_graph(&graph)?;

    let head = load_head_bundle_dir(dir)?;
    let overlay_sha = head.content_sha256();
    let overlay = ComposeOverlayBundle {
        overlay_id: head.bundle_id.clone(),
        overlay_sha256: overlay_sha.clone(),
        base_content_sha256: head.base_content_sha256.clone(),
        graph_semantic_digest: head.graph_semantic_digest.clone(),
        plan_digest: head.graph_semantic_digest.clone(),
        whitelisted_outputs: vec![head.bundle_id.clone()],
        heads: vec![head],
        estimated_memory_bytes: 0,
    };

    let approval_path = dir.join("approval.json");
    let approval = if approval_path.is_file() {
        let raw = fs::read_to_string(&approval_path)
            .map_err(|e| CoreError::IoError(format!("read approval.json: {e}")))?;
        Some(ComposeApprovalManifest::from_json_str(&raw)?)
    } else {
        None
    };
    let secret = std::env::var("TV_RELEASE_APPROVAL_SECRET").ok();
    let now_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    verify_runtime_bundle(
        &overlay,
        &idx.content_sha256,
        verified.semantic_digest(),
        if secret.is_some() {
            approval.as_ref()
        } else {
            None
        },
        now_unix,
        secret.as_deref().map(str::as_bytes),
        None,
    )?;

    let mut m = BTreeMap::new();
    m.insert(
        "base_content_sha256".to_string(),
        DocValue::Str(idx.content_sha256),
    );
    m.insert("bundle_sha256".to_string(), DocValue::Str(overlay_sha));
    m.insert("isolate_parent".to_string(), DocValue::Bool(isolate_parent));
    m.insert(
        "semantic_digest".to_string(),
        DocValue::Str(verified.semantic_digest().to_string()),
    );
    m.insert("status".to_string(), DocValue::Str("verified".to_string()));
    let json = DocValue::Table(m).to_canonical_json();
    write_optional_out(receipt_path, &json)?;
    write_optional_out(out, &json)?;
    Ok(json)
}

fn checked_diff(left: Option<&[f32]>, right: Option<&[f32]>) -> CoreResult<f32> {
    let (Some(a), Some(b)) = (left, right) else {
        return Err(CoreError::Config("missing output"));
    };
    if a.is_empty() || a.len() != b.len() {
        return Err(CoreError::Config("empty or mismatched output"));
    }
    let mut peak = 0.0_f32;
    for (l, r) in a.iter().zip(b) {
        let d = (l - r).abs();
        if !d.is_finite() {
            return Err(CoreError::Config("nonfinite comparison"));
        }
        peak = peak.max(d);
    }
    Ok(peak)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
#[path = "compose_cli_tests.rs"]
mod fail_closed_tests;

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
use tensvode_engine_builder::{PortableScalarBackend, inspect_model_path};
use tensvode_engine_plan::{
    CompileOptions, CpuGraphPlanExecutor, apply_patch_set, compile_inference, verify_graph,
    verify_runtime_bundle,
};
use tensvode_model_core::HybridSecurityModel;
use tensvode_model_head::load_head_bundle_dir;
use tensvode_model_ir::{
    BackendSelection, BackendTarget, ComposeApprovalManifest, ComposeOverlayBundle, EnvSnapshot,
    GraphDiffReport, GraphSpec, MissingPolicy, ObserverSpec, PatchOp, PatchSet, PlanExecutor,
    StepInputs, TV_COMPOSE_SCHEMA_V1, TokenSelector,
};

/// Dispatches `tv compose <inspect|validate|diff|compile|compare|verify> ...`.
pub fn execute_tv_compose(args: &[String]) -> CoreResult<String> {
    let sub = args.get(2).map(String::as_str).unwrap_or("help");
    match sub {
        "inspect" => run_inspect(args),
        "validate" => run_validate(args),
        "diff" => run_diff(args),
        "compile" => run_compile(args),
        "compare" => run_compare(args),
        "verify" => run_verify(args),
        _ => Err(CoreError::Config(
            "tv compose requires subcommand: inspect | validate | diff | compile | compare | verify",
        )),
    }
}

fn flag_val<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].as_str())
}

fn write_optional_out(out_path: Option<&str>, content: &str) -> CoreResult<()> {
    if let Some(p) = out_path {
        let path = Path::new(p);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", parent.display())))?;
            }
        }
        fs::write(path, content)
            .map_err(|e| CoreError::IoError(format!("write {}: {e}", path.display())))?;
    }
    Ok(())
}

fn run_inspect(args: &[String]) -> CoreResult<String> {
    let model = flag_val(args, "--model").unwrap_or("tier0");
    let out = flag_val(args, "--out");
    let env = EnvSnapshot::capture_from_process();
    let (idx, graph) = inspect_model_path(model, &env)?;

    let mut report = BTreeMap::new();
    report.insert(
        "base_content_sha256".to_string(),
        DocValue::Str(idx.content_sha256),
    );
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
    if idx.format != "builtin_tier0" {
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

fn run_compare(args: &[String]) -> CoreResult<String> {
    let native_path = flag_val(args, "--native").ok_or(CoreError::Config(
        "tv compose compare requires --native <spec>",
    ))?;
    let cand_path = flag_val(args, "--candidate").ok_or(CoreError::Config(
        "tv compose compare requires --candidate <spec>",
    ))?;
    let cases_path = flag_val(args, "--cases");
    let out = flag_val(args, "--out");

    let env = EnvSnapshot::capture_from_process();
    let (g_nat, _) = load_spec_from_manifest(native_path, &env)?;
    let (g_cand, _) = load_spec_from_manifest(cand_path, &env)?;
    if !g_nat.outputs.contains_key("lm_logits")
        || !g_cand.outputs.contains_key("lm_logits")
        || !g_nat.observers.is_empty()
        || !g_cand.observers.is_empty()
        || g_nat != g_cand
    {
        return Err(CoreError::Config(
            "reference compare only supports identical unobserved Tier0 graphs with full outputs",
        ));
    }
    let v_nat = verify_graph(&g_nat)?;
    let v_cand = verify_graph(&g_cand)?;
    let opts_nat = CompileOptions {
        env_snapshot: env.clone(),
        ..CompileOptions::default()
    };
    let opts_cand = CompileOptions {
        env_snapshot: env,
        need_logits: v_cand.spec().outputs.contains_key("lm_logits"),
        ..CompileOptions::default()
    };
    let (p_nat, r_nat) = compile_inference(&v_nat, &opts_nat)?;
    let (p_cand, r_cand) = compile_inference(&v_cand, &opts_cand)?;

    let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
    let backend = Arc::new(PortableScalarBackend::default());
    let mut exec_nat =
        CpuGraphPlanExecutor::new(v_nat, p_nat, r_nat, Arc::clone(&model), backend.clone());
    let mut exec_cand = CpuGraphPlanExecutor::new(v_cand, p_cand, r_cand, model, backend);

    let mut token_cases: Vec<Vec<u32>> = vec![vec![1, 2, 3], vec![4, 5, 6, 7]];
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
        token_cases = parsed_cases;
    }

    let mut max_hidden_diff = 0.0_f32;
    let mut max_logit_diff = 0.0_f32;
    let mut cases_run = 0_usize;
    for toks in &token_cases {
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
        max_hidden_diff = max_hidden_diff.max(checked_diff(
            o_nat.final_hidden.as_deref(),
            o_cand.final_hidden.as_deref(),
        )?);
        max_logit_diff = max_logit_diff.max(checked_diff(
            o_nat.logits.as_deref(),
            o_cand.logits.as_deref(),
        )?);
        cases_run += 1;
    }

    let mut m = BTreeMap::new();
    m.insert(
        "scope".to_string(),
        DocValue::Str("tier0_self_check_only".to_string()),
    );
    m.insert("cases_run".to_string(), DocValue::Int(cases_run as i64));
    m.insert(
        "max_hidden_abs_diff".to_string(),
        DocValue::Float(f64::from(max_hidden_diff)),
    );
    m.insert(
        "max_logit_abs_diff".to_string(),
        DocValue::Float(f64::from(max_logit_diff)),
    );
    m.insert(
        "status".to_string(),
        DocValue::Str(
            if max_hidden_diff <= 1e-5 && max_logit_diff <= 1e-5 {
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

fn run_verify(args: &[String]) -> CoreResult<String> {
    let bundle_dir = flag_val(args, "--bundle").ok_or(CoreError::Config(
        "tv compose verify requires --bundle <dir>",
    ))?;
    let model = flag_val(args, "--model").unwrap_or("tier0");
    let out = flag_val(args, "--out");
    let env = EnvSnapshot::capture_from_process();
    let (idx, graph) = inspect_model_path(model, &env)?;
    let verified = verify_graph(&graph)?;

    let dir = Path::new(bundle_dir);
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
    m.insert(
        "semantic_digest".to_string(),
        DocValue::Str(verified.semantic_digest().to_string()),
    );
    m.insert("status".to_string(), DocValue::Str("verified".to_string()));
    let json = DocValue::Table(m).to_canonical_json();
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
mod fail_closed_tests {
    use super::*;
    #[test]
    fn reject_incomplete_or_nonfinite_pairs() {
        let a = Some([1.0_f32].as_slice());
        assert_eq!(checked_diff(a, a).unwrap(), 0.0);
        assert!(checked_diff(None, None).is_err());
        assert!(checked_diff(a, None).is_err());
        assert!(checked_diff(Some(&[]), Some(&[])).is_err());
        assert!(checked_diff(a, Some(&[1.0, 2.0])).is_err());
        assert!(checked_diff(a, Some(&[f32::NAN])).is_err());
        assert!(checked_diff(a, Some(&[f32::INFINITY])).is_err());
    }
    #[test]
    fn reject_unknown_or_mistyped_fields() {
        for raw in [
            r#"{}"#,
            r#"{"model":"tier0","edit":[]}"#,
            r#"{"model":"tier0","need_logits":0}"#,
            r#"{"model":"tier0","observers":[{"site":"bad","max_bytes":-1}]}"#,
        ] {
            assert!(validate_manifest_fields(&parse_json_doc(raw).unwrap()).is_err());
        }
    }
}

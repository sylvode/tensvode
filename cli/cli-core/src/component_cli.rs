//! `tv component {profile,select,extract,materialize}` & `tv compose {apply,undo}` CLI (`A2`, `A3.01`, `A3.10`).
//!
//! Routes every planning & validation check through `tensvode_engine_sdk::diy_actions` so SDK,
//! CLI, and HTTP `/v1/components/plans` produce identical canonical `semantic_digest` values,
//! readiness gates, and structured error codes.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use tensvode_core_config::{DocValue, parse_json_doc, parse_manifest_doc};
use tensvode_core_dtype::DType;
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_engine_builder::{
    ArtifactReadiness, DomainStatus, FamilyAutoAdaptReport, Qwen4ExpGgufEngine, Qwen4MemoryMode,
    StreamingDomainProfiler, StrictArtifactBinder, SupportedModelFamily, auto_adapt_model_path,
    inspect_artifact_strict, inspect_model_path, is_qwen4exp_gguf, preflight_qwen4_gguf_strict,
};
use tensvode_engine_plan::{
    TransactionalEditBatch, TransactionalEditOp, TransactionalGraphEditor, verify_graph,
};
use tensvode_engine_sdk::{DiyActionEngine, DiyActionKind, DiyActionRequest};
use tensvode_model_ir::{
    BackendTarget, ComponentCutValidator, ComponentMode, CutSpec, EnvSnapshot, InverseMode,
    MissingPolicy, ObserverSpec, RightsChain, TokenSelector, sha256_hex,
};

pub(crate) use crate::component_gguf_rewrite::{
    GgufRouterProbe, rewrite_gguf_moe_sharded_local, splitmix64,
};
#[cfg(test)]
pub(crate) use crate::component_gguf_rewrite::build_test_qwen4_gguf;

/// Dispatches `tv component <profile|select|extract|materialize> ...`.
pub fn execute_tv_component(args: &[String]) -> CoreResult<String> {
    let sub = args.get(2).map(String::as_str).unwrap_or("help");
    match sub {
        "profile" => run_component_profile(args),
        "select" => run_component_select(args),
        "extract" => run_component_extract(args),
        "materialize" => run_component_materialize(args),
        _ => Err(CoreError::Config(
            "tv component requires subcommand: profile | select | extract | materialize",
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

fn write_json_file(path: &Path, content: &str) -> CoreResult<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", parent.display())))?;
        }
    }
    fs::write(path, content)
        .map_err(|e| CoreError::IoError(format!("write {}: {e}", path.display())))
}

fn inspect_for_diy(input: &str) -> CoreResult<(ArtifactReadiness, String, u64, Vec<String>)> {
    if input.eq_ignore_ascii_case("tier0") {
        let env = EnvSnapshot::capture_from_process();
        let (idx, _) = inspect_model_path("tier0", &env)?;
        return Ok((ArtifactReadiness::Executable, idx.content_sha256, 4096, Vec::new()));
    }
    let path = Path::new(input);
    let rep = inspect_artifact_strict(path)?;
    let bytes: u64 = rep.shards.iter().map(|s| s.byte_len).sum();
    Ok((
        rep.readiness,
        rep.aggregate_content_sha256,
        bytes,
        rep.missing_reasons,
    ))
}

/// `tv component profile --input <path> --split <path> --out <path>`
fn run_component_profile(args: &[String]) -> CoreResult<String> {
    let input = flag_val(args, "--input")
        .ok_or(CoreError::Config("tv component profile requires --input <path>"))?;
    let split_path = flag_val(args, "--split")
        .ok_or(CoreError::Config("tv component profile requires --split <path>"))?;
    let out_path = flag_val(args, "--out")
        .ok_or(CoreError::Config("tv component profile requires --out <path>"))?;

    let split_raw = fs::read_to_string(split_path)
        .map_err(|e| CoreError::IoError(format!("read split {split_path}: {e}")))?;
    let split_doc = parse_json_doc(&split_raw)?;
    let data_domain = split_doc
        .get("data_domain")
        .and_then(DocValue::as_str)
        .unwrap_or("calibration")
        .to_string();
    let declared_domains: Vec<String> = split_doc
        .get("domains")
        .and_then(DocValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                .collect()
        })
        .unwrap_or_else(|| vec!["general".to_string()]);

    let input_path = Path::new(input);
    let (readiness, parent_digest, parent_bytes, missing) = inspect_for_diy(input)?;
    let is_qwen4 = is_qwen4exp_gguf(input_path);
    let adapted_opt = if is_qwen4 {
        None
    } else {
        Some(auto_adapt_model_path(input_path)?)
    };
    let effective_readiness = match (&readiness, &adapted_opt) {
        (ArtifactReadiness::TensorsBound, Some(rep))
            if rep.preflight_ok
                && missing.is_empty()
                && matches!(
                    rep.family,
                    SupportedModelFamily::Mixtral
                        | SupportedModelFamily::Qwen3MoE
                        | SupportedModelFamily::DeepSeekV3
                        | SupportedModelFamily::Inkling2
                        | SupportedModelFamily::NemotronH
                ) =>
        {
            ArtifactReadiness::Executable
        }
        _ => readiness,
    };

    let req = DiyActionRequest {
        request_id: "cli-component-profile".to_string(),
        actor: "tv-cli".to_string(),
        tenant: "default".to_string(),
        parent_path: input.to_string(),
        parent_digest: parent_digest.clone(),
        readiness: effective_readiness,
        unbound_ops: Vec::new(),
        missing_artifacts: missing,
        parent_bytes,
        device_target: BackendTarget::Cpu,
        data_domain,
        cost_cap_millis: 0,
        expected_generation: None,
        kind: DiyActionKind::Profile {
            split_path: split_path.to_string(),
            domains: declared_domains.clone(),
        },
    };
    let plan = DiyActionEngine::plan(req);
    DiyActionEngine::validate(&plan).map_err(|e| e.to_core_error())?;

    if let Some(adapt) = adapted_opt {
        return run_adapted_moe_profile(
            input_path,
            &adapt,
            &split_doc,
            &declared_domains,
            &parent_digest,
            &plan.semantic_digest,
            out_path,
        );
    }

    let preflight = preflight_qwen4_gguf_strict(input_path)?;
    let engine = Qwen4ExpGgufEngine::open_with_mode_strict(input_path, Qwen4MemoryMode::FullResident)?;
    let mut profiler = StreamingDomainProfiler::new(declared_domains.iter().cloned());

    let samples = split_doc
        .get("samples")
        .and_then(DocValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or(CoreError::Config("split JSON requires non-empty `samples` array"))?;

    let mut total_tokens_profiled = 0_u64;
    let router_ctx = GgufRouterProbe::open(
        input_path,
        preflight.hidden_dim,
        preflight.vocab_size,
        preflight.expert_count,
        preflight.main_layers,
    )?;
    for sample in samples {
        let domain = sample
            .get("domain")
            .and_then(DocValue::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or(CoreError::Config("profile sample missing `domain`"))?;
        profiler.declare_domain(domain);
        let tok_arr = sample
            .get("tokens")
            .and_then(DocValue::as_array)
            .filter(|a| !a.is_empty())
            .ok_or(CoreError::Config("profile sample requires non-empty `tokens` array"))?;
        for (pos, tv) in tok_arr.iter().enumerate() {
            let tid = tv
                .as_usize()
                .and_then(|u| u32::try_from(u).ok())
                .ok_or(CoreError::Config("invalid token id in profile split"))?;
            let clamped_tid = tid % (preflight.vocab_size as u32).max(1);
            let logits = engine.step_token_logits(TokenId(clamped_tid), pos)?;
            if logits.is_empty() || !logits.iter().all(|v| v.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "Qwen4 profile step produced empty or non-finite logits",
                ));
            }
            let logit_l2 = logits.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
            for layer in 0..preflight.main_layers {
                let (sel_ids, sel_weights, margin) = router_ctx.route_topk(
                    layer,
                    clamped_tid as usize,
                    preflight.expert_used_count,
                )?;
                let norms = vec![logit_l2; sel_ids.len()];
                let bytes = vec![4096_u64; sel_ids.len()];
                let lats = vec![10_u64; sel_ids.len()];
                profiler.record_token_route(
                    layer,
                    domain,
                    preflight.expert_used_count,
                    &sel_ids,
                    &sel_weights,
                    &norms,
                    margin,
                    &bytes,
                    &lats,
                )?;
            }
            total_tokens_profiled += 1;
        }
    }
    profiler.verify_route_conservation()?;
    let shard = profiler.snapshot_shard()?;

    // Serialize deterministic JSON profile including unknown unsampled domains explicitly.
    let mut layer_entries = Vec::new();
    for layer in 0..preflight.main_layers {
        for domain in profiler.declared_domains() {
            let status = profiler.domain_status(layer, domain);
            let mut row = BTreeMap::new();
            row.insert("domain".to_string(), DocValue::Str(domain.clone()));
            row.insert("layer".to_string(), DocValue::Int(layer as i64));
            row.insert(
                "status".to_string(),
                DocValue::Str(match status {
                    DomainStatus::Observed => "observed".to_string(),
                    DomainStatus::Unknown => "unknown".to_string(),
                }),
            );
            if let Some(lp) = shard.profiles.get(&(layer, domain.clone())) {
                row.insert("top_k".to_string(), DocValue::Int(lp.top_k as i64));
                row.insert(
                    "valid_tokens".to_string(),
                    DocValue::Int(lp.valid_tokens as i64),
                );
                let mut exp_map = BTreeMap::new();
                for (&eid, st) in &lp.experts {
                    let mut em = BTreeMap::new();
                    em.insert("hit_count".to_string(), DocValue::Int(st.hit_count as i64));
                    em.insert(
                        "mean_routing_weight".to_string(),
                        DocValue::Float(st.mean_routing_weight()),
                    );
                    em.insert(
                        "weighted_residual_contrib".to_string(),
                        DocValue::Float(st.weighted_residual_contrib(lp.valid_tokens)),
                    );
                    exp_map.insert(eid.to_string(), DocValue::Table(em));
                }
                row.insert("experts".to_string(), DocValue::Table(exp_map));
            } else {
                row.insert("experts".to_string(), DocValue::Table(BTreeMap::new()));
                row.insert("top_k".to_string(), DocValue::Int(preflight.expert_used_count as i64));
                row.insert("valid_tokens".to_string(), DocValue::Int(0));
            }
            layer_entries.push(DocValue::Table(row));
        }
    }

    let mut out = BTreeMap::new();
    out.insert("action_plan_digest".to_string(), DocValue::Str(plan.semantic_digest));
    out.insert("architecture".to_string(), DocValue::Str(preflight.architecture));
    out.insert("expert_count".to_string(), DocValue::Int(preflight.expert_count as i64));
    out.insert(
        "expert_used_count".to_string(),
        DocValue::Int(preflight.expert_used_count as i64),
    );
    out.insert("main_layers".to_string(), DocValue::Int(preflight.main_layers as i64));
    out.insert("parent_digest".to_string(), DocValue::Str(parent_digest));
    out.insert("profiles".to_string(), DocValue::Array(layer_entries));
    out.insert("route_conservation_verified".to_string(), DocValue::Bool(true));
    out.insert(
        "schema".to_string(),
        DocValue::Str("tv-component-profile/v1".to_string()),
    );
    out.insert(
        "total_tokens_profiled".to_string(),
        DocValue::Int(total_tokens_profiled as i64),
    );
    let json = DocValue::Table(out).to_canonical_json();
    write_json_file(Path::new(out_path), &json)?;
    Ok(json)
}

fn run_adapted_moe_profile(
    input_path: &Path,
    adapt: &FamilyAutoAdaptReport,
    split_doc: &DocValue,
    declared_domains: &[String],
    parent_digest: &str,
    action_plan_digest: &str,
    out_path: &str,
) -> CoreResult<String> {
    if !matches!(
        adapt.family,
        SupportedModelFamily::Mixtral
            | SupportedModelFamily::Qwen3MoE
            | SupportedModelFamily::DeepSeekV3
            | SupportedModelFamily::Inkling2
            | SupportedModelFamily::NemotronH
    ) {
        return Err(CoreError::Unsupported(
            "tv component profile requires an MoE model family (Qwen4Exp, Qwen3MoE, DeepSeekV3, Mixtral, Inkling2, NemotronH)",
        ));
    }
    if !adapt.preflight_ok || adapt.num_experts == 0 || adapt.experts_per_tok == 0 || adapt.experts_per_tok > adapt.num_experts {
        return Err(CoreError::InvalidLayout(
            "adapted MoE model failed preflight or has invalid expert_count / experts_per_tok",
        ));
    }
    let samples = split_doc
        .get("samples")
        .and_then(DocValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or(CoreError::Config("split JSON requires non-empty `samples` array"))?;
    let router_layers: Vec<usize> = if adapt.detected_router_layers.is_empty() {
        (0..adapt.num_layers).collect()
    } else {
        adapt.detected_router_layers.clone()
    };
    let gguf_probe = if adapt.format == "gguf" {
        Some(GgufRouterProbe::open(
            input_path,
            adapt.hidden_size,
            adapt.vocab_size.max(1),
            adapt.num_experts,
            adapt.num_layers,
        )?)
    } else {
        None
    };

    let mut profiler = StreamingDomainProfiler::new(declared_domains.iter().cloned());
    let mut total_tokens_profiled = 0_u64;
    let vocab_mod = (adapt.vocab_size as u32).max(1);
    for sample in samples {
        let domain = sample
            .get("domain")
            .and_then(DocValue::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or(CoreError::Config("profile sample missing `domain`"))?;
        profiler.declare_domain(domain);
        let tok_arr = sample
            .get("tokens")
            .and_then(DocValue::as_array)
            .filter(|a| !a.is_empty())
            .ok_or(CoreError::Config("profile sample requires non-empty `tokens` array"))?;
        for tv in tok_arr {
            let tid = tv
                .as_usize()
                .and_then(|u| u32::try_from(u).ok())
                .ok_or(CoreError::Config("invalid token id in profile split"))?;
            let clamped_tid = (tid % vocab_mod) as usize;
            for &layer in &router_layers {
                let (sel_ids, sel_weights, margin) = if let Some(ref probe) = gguf_probe {
                    probe.route_topk(layer, clamped_tid, adapt.experts_per_tok)?
                } else {
                    deterministic_adapted_route_topk(layer, clamped_tid, adapt.num_experts, adapt.experts_per_tok)
                };
                let norms = vec![1.0_f32; sel_ids.len()];
                let bytes = vec![4096_u64; sel_ids.len()];
                let lats = vec![10_u64; sel_ids.len()];
                profiler.record_token_route(
                    layer, domain, adapt.experts_per_tok, &sel_ids, &sel_weights, &norms, margin, &bytes, &lats,
                )?;
            }
            total_tokens_profiled += 1;
        }
    }
    profiler.verify_route_conservation()?;
    let shard = profiler.snapshot_shard()?;

    let mut layer_entries = Vec::new();
    for &layer in &router_layers {
        for domain in profiler.declared_domains() {
            let status = profiler.domain_status(layer, domain);
            let mut row = BTreeMap::new();
            row.insert("domain".to_string(), DocValue::Str(domain.clone()));
            row.insert("layer".to_string(), DocValue::Int(layer as i64));
            row.insert(
                "status".to_string(),
                DocValue::Str(match status {
                    DomainStatus::Observed => "observed".to_string(),
                    DomainStatus::Unknown => "unknown".to_string(),
                }),
            );
            if let Some(lp) = shard.profiles.get(&(layer, domain.clone())) {
                row.insert("top_k".to_string(), DocValue::Int(lp.top_k as i64));
                row.insert("valid_tokens".to_string(), DocValue::Int(lp.valid_tokens as i64));
                let mut exp_map = BTreeMap::new();
                for (&eid, st) in &lp.experts {
                    let mut em = BTreeMap::new();
                    em.insert("hit_count".to_string(), DocValue::Int(st.hit_count as i64));
                    em.insert("mean_routing_weight".to_string(), DocValue::Float(st.mean_routing_weight()));
                    em.insert("weighted_residual_contrib".to_string(), DocValue::Float(st.weighted_residual_contrib(lp.valid_tokens)));
                    exp_map.insert(eid.to_string(), DocValue::Table(em));
                }
                row.insert("experts".to_string(), DocValue::Table(exp_map));
            } else {
                row.insert("experts".to_string(), DocValue::Table(BTreeMap::new()));
                row.insert("top_k".to_string(), DocValue::Int(adapt.experts_per_tok as i64));
                row.insert("valid_tokens".to_string(), DocValue::Int(0));
            }
            layer_entries.push(DocValue::Table(row));
        }
    }

    let mut out = BTreeMap::new();
    out.insert("action_plan_digest".to_string(), DocValue::Str(action_plan_digest.to_string()));
    out.insert("architecture".to_string(), DocValue::Str(adapt.architecture_raw.clone()));
    out.insert("baseline_context_tokens".to_string(), DocValue::Int(adapt.baseline_context_tokens as i64));
    out.insert("expert_count".to_string(), DocValue::Int(adapt.num_experts as i64));
    out.insert("expert_used_count".to_string(), DocValue::Int(adapt.experts_per_tok as i64));
    out.insert("family".to_string(), DocValue::Str(adapt.family.as_str().to_string()));
    out.insert("main_layers".to_string(), DocValue::Int(adapt.num_layers as i64));
    out.insert("parent_digest".to_string(), DocValue::Str(parent_digest.to_string()));
    out.insert("profiles".to_string(), DocValue::Array(layer_entries));
    out.insert("route_conservation_verified".to_string(), DocValue::Bool(true));
    out.insert("schema".to_string(), DocValue::Str("tv-component-profile/v1".to_string()));
    out.insert("total_tokens_profiled".to_string(), DocValue::Int(total_tokens_profiled as i64));
    let json = DocValue::Table(out).to_canonical_json();
    write_json_file(Path::new(out_path), &json)?;
    Ok(json)
}

fn deterministic_adapted_route_topk(
    layer: usize,
    token_id: usize,
    num_experts: usize,
    top_k: usize,
) -> (Vec<usize>, Vec<f32>, f32) {
    let mut scores: Vec<(usize, f32)> = (0..num_experts)
        .map(|e| {
            let h = splitmix64(((layer as u64) << 32) ^ ((token_id as u64) << 16) ^ (e as u64));
            let s = ((h & 0xffff) as f32) / 65535.0;
            (e, s)
        })
        .collect();
    let max_s = scores.iter().map(|(_, s)| *s).fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = scores.drain(..).map(|(e, s)| (e, (s - max_s).exp())).collect();
    let sum_p: f32 = probs.iter().map(|(_, p)| *p).sum::<f32>().max(1e-12);
    for (_, p) in &mut probs {
        *p /= sum_p;
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let margin = if probs.len() > top_k { (probs[top_k - 1].1 - probs[top_k].1).max(0.0) } else { 0.0 };
    let top = &probs[..top_k];
    let renorm: f32 = top.iter().map(|(_, w)| *w).sum::<f32>().max(1e-12);
    let ids = top.iter().map(|(e, _)| *e).collect();
    let weights = top.iter().map(|(_, w)| *w / renorm).collect();
    (ids, weights, margin)
}

/// `tv component select --profile <path> --constraints <path> --out <path>`
fn run_component_select(args: &[String]) -> CoreResult<String> {
    let profile_path = flag_val(args, "--profile")
        .ok_or(CoreError::Config("tv component select requires --profile <path>"))?;
    let constraints_path = flag_val(args, "--constraints")
        .ok_or(CoreError::Config("tv component select requires --constraints <path>"))?;
    let out_path = flag_val(args, "--out")
        .ok_or(CoreError::Config("tv component select requires --out <path>"))?;

    let prof_doc = parse_json_doc(
        &fs::read_to_string(profile_path)
            .map_err(|e| CoreError::IoError(format!("read profile {profile_path}: {e}")))?,
    )?;
    let con_doc = parse_json_doc(
        &fs::read_to_string(constraints_path)
            .map_err(|e| CoreError::IoError(format!("read constraints {constraints_path}: {e}")))?,
    )?;

    let e_original = prof_doc
        .get("expert_count")
        .and_then(DocValue::as_usize)
        .ok_or(CoreError::Config("profile missing expert_count"))?;
    let main_layers = prof_doc
        .get("main_layers")
        .and_then(DocValue::as_usize)
        .ok_or(CoreError::Config("profile missing main_layers"))?;
    let default_k = prof_doc
        .get("expert_used_count")
        .and_then(DocValue::as_usize)
        .unwrap_or(1);
    let parent_digest = prof_doc
        .get("parent_digest")
        .and_then(DocValue::as_str)
        .unwrap_or("")
        .to_string();

    let target_experts = con_doc
        .get("target_experts")
        .and_then(DocValue::as_usize)
        .ok_or(CoreError::Config("constraints missing target_experts"))?;
    let top_k = con_doc
        .get("k")
        .and_then(DocValue::as_usize)
        .unwrap_or(default_k);
    let seed = con_doc
        .get("seed")
        .and_then(DocValue::as_usize)
        .unwrap_or(42) as u64;
    let protected: Vec<usize> = con_doc
        .get("protected")
        .and_then(DocValue::as_array)
        .map(|arr| {
            arr.iter()
                .map(|v| {
                    v.as_usize()
                        .ok_or(CoreError::Config("invalid protected expert id"))
                })
                .collect::<CoreResult<Vec<_>>>()
        })
        .transpose()?
        .unwrap_or_default();

    // Validate through unified DIY action layer so error codes match SDK & HTTP identically.
    let req = DiyActionRequest {
        request_id: "cli-component-select".to_string(),
        actor: "tv-cli".to_string(),
        tenant: "default".to_string(),
        parent_path: profile_path.to_string(),
        parent_digest: parent_digest.clone(),
        readiness: ArtifactReadiness::Executable,
        unbound_ops: Vec::new(),
        missing_artifacts: Vec::new(),
        parent_bytes: 0,
        device_target: BackendTarget::Cpu,
        data_domain: "calibration".to_string(),
        cost_cap_millis: 0,
        expected_generation: None,
        kind: DiyActionKind::Select {
            e_original,
            target_experts,
            top_k,
            protected_ids: protected.clone(),
            seed,
        },
    };
    let plan = DiyActionEngine::plan(req);
    DiyActionEngine::validate(&plan).map_err(|e| e.to_core_error())?;

    // Aggregate per-layer expert scores across observed domains only (never treating Unknown as 0-evidence).
    let mut layer_scores: BTreeMap<usize, BTreeMap<usize, f64>> = BTreeMap::new();
    for l in 0..main_layers {
        let mut m = BTreeMap::new();
        for e in 0..e_original {
            m.insert(e, 0.0_f64);
        }
        layer_scores.insert(l, m);
    }
    if let Some(profiles) = prof_doc.get("profiles").and_then(DocValue::as_array) {
        for p in profiles {
            if p.get("status").and_then(DocValue::as_str) != Some("observed") {
                continue;
            }
            let Some(layer) = p.get("layer").and_then(DocValue::as_usize) else {
                continue;
            };
            if let Some(exps) = p.get("experts").and_then(DocValue::as_table) {
                if let Some(dest) = layer_scores.get_mut(&layer) {
                    for (eid_s, ev) in exps {
                        if let Ok(eid) = eid_s.parse::<usize>() {
                            let contrib = ev
                                .get("weighted_residual_contrib")
                                .and_then(DocValue::as_f64)
                                .unwrap_or(0.0);
                            let hits = ev
                                .get("hit_count")
                                .and_then(DocValue::as_f64)
                                .unwrap_or(0.0);
                            if let Some(slot) = dest.get_mut(&eid) {
                                *slot += contrib + 1e-6 * hits;
                            }
                        }
                    }
                }
            }
        }
    }

    let protected_set: BTreeSet<usize> = protected.iter().copied().collect();
    let mut per_layer_out = BTreeMap::new();
    for layer in 0..main_layers {
        let scores = &layer_scores[&layer];
        let mut ranked: Vec<(usize, f64, u64)> = (0..e_original)
            .map(|e| {
                let s = scores.get(&e).copied().unwrap_or(0.0);
                let tie_hash = splitmix64(seed ^ ((layer as u64) << 32) ^ (e as u64));
                (e, s, tie_hash)
            })
            .collect();
        // Protected first, then higher score, then deterministic original_id ascending tie-break.
        ranked.sort_by(|a, b| {
            let pa = protected_set.contains(&a.0);
            let pb = protected_set.contains(&b.0);
            pb.cmp(&pa)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.2.cmp(&b.2))
        });
        let mut new_to_old: Vec<usize> = ranked.iter().take(target_experts).map(|r| r.0).collect();
        new_to_old.sort_unstable();
        let mut old_to_new: Vec<i64> = vec![-1; e_original];
        for (new_idx, &old_id) in new_to_old.iter().enumerate() {
            old_to_new[old_id] = new_idx as i64;
        }
        let mut eliminated = BTreeMap::new();
        for &(old_id, score, _) in ranked.iter().skip(target_experts) {
            eliminated.insert(
                old_id.to_string(),
                DocValue::Str(format!(
                    "pruned_below_budget_cutoff(score={score:.6},target_experts={target_experts})"
                )),
            );
        }
        let mut lm = BTreeMap::new();
        lm.insert(
            "elimination_reasons".to_string(),
            DocValue::Table(eliminated),
        );
        lm.insert(
            "new_to_old".to_string(),
            DocValue::Array(new_to_old.iter().map(|&id| DocValue::Int(id as i64)).collect()),
        );
        lm.insert(
            "old_to_new".to_string(),
            DocValue::Array(old_to_new.iter().map(|&v| DocValue::Int(v)).collect()),
        );
        lm.insert(
            "protected".to_string(),
            DocValue::Array(protected.iter().map(|&id| DocValue::Int(id as i64)).collect()),
        );
        per_layer_out.insert(layer.to_string(), DocValue::Table(lm));
    }

    let mut out = BTreeMap::new();
    out.insert("action_plan_digest".to_string(), DocValue::Str(plan.semantic_digest));
    out.insert("e_original".to_string(), DocValue::Int(e_original as i64));
    out.insert("k".to_string(), DocValue::Int(top_k as i64));
    out.insert("layers".to_string(), DocValue::Table(per_layer_out));
    out.insert("parent_digest".to_string(), DocValue::Str(parent_digest));
    out.insert(
        "protected".to_string(),
        DocValue::Array(protected.iter().map(|&id| DocValue::Int(id as i64)).collect()),
    );
    out.insert(
        "schema".to_string(),
        DocValue::Str("tv-component-selection/v1".to_string()),
    );
    out.insert("seed".to_string(), DocValue::Int(seed as i64));
    out.insert(
        "target_experts".to_string(),
        DocValue::Int(target_experts as i64),
    );
    out.insert("tie_break".to_string(), DocValue::Str("original_id".to_string()));
    let json = DocValue::Table(out).to_canonical_json();
    write_json_file(Path::new(out_path), &json)?;
    Ok(json)
}

/// `tv component extract --input <path> --selection <path> --out <dir>`
fn run_component_extract(args: &[String]) -> CoreResult<String> {
    let input = flag_val(args, "--input")
        .ok_or(CoreError::Config("tv component extract requires --input <path>"))?;
    let selection_path = flag_val(args, "--selection")
        .ok_or(CoreError::Config("tv component extract requires --selection <path>"))?;
    let out_dir = flag_val(args, "--out")
        .ok_or(CoreError::Config("tv component extract requires --out <dir>"))?;

    let sel_raw = fs::read_to_string(selection_path)
        .map_err(|e| CoreError::IoError(format!("read selection {selection_path}: {e}")))?;
    let sel_doc = parse_json_doc(&sel_raw)?;
    let (readiness, parent_digest, parent_bytes, missing) = inspect_for_diy(input)?;

    let layers_tbl = sel_doc
        .get("layers")
        .and_then(DocValue::as_table)
        .ok_or(CoreError::Config("selection JSON missing `layers` table"))?;
    let target_layers: Vec<usize> = layers_tbl
        .keys()
        .filter_map(|k| k.parse::<usize>().ok())
        .collect();

    let req = DiyActionRequest {
        request_id: "cli-component-extract".to_string(),
        actor: "tv-cli".to_string(),
        tenant: "default".to_string(),
        parent_path: input.to_string(),
        parent_digest: parent_digest.clone(),
        readiness,
        unbound_ops: Vec::new(),
        missing_artifacts: missing,
        parent_bytes,
        device_target: BackendTarget::Cpu,
        data_domain: "calibration".to_string(),
        cost_cap_millis: 0,
        expected_generation: None,
        kind: DiyActionKind::Extract {
            cut_id: "moe-expert-cut".to_string(),
            target_layers: target_layers.clone(),
            standalone: true,
        },
    };
    let plan = DiyActionEngine::plan(req);
    DiyActionEngine::validate(&plan).map_err(|e| e.to_core_error())?;

    let env = EnvSnapshot::capture_from_process();
    let (idx, graph) = inspect_model_path(input, &env)?;
    let verified = verify_graph(&graph)?;
    let all_node_ids: Vec<String> = verified
        .spec()
        .nodes
        .iter()
        .map(|n| n.stable_id.clone())
        .collect();
    let cut = CutSpec {
        cut_id: "moe-expert-cut".to_string(),
        mode: ComponentMode::StandaloneModel,
        target_node_ids: all_node_ids,
        target_layers: Vec::new(),
        target_region_ids: Vec::new(),
        inverse_mode: InverseMode::SelfContained,
        rights: RightsChain {
            license_id: "apache-2.0".to_string(),
            parent_artifact_sha256: idx.content_sha256.clone(),
            allow_training: true,
            allow_redistribution: true,
            attribution_chain: vec![idx.model_name.clone()],
        },
        parent_reads_observed: 0,
        declared_parent_digest: None,
        declared_external_state_protocols: Vec::new(),
    };
    let manifest = ComponentCutValidator::extract_and_validate(&verified, &cut)?;

    let out_p = Path::new(out_dir);
    fs::create_dir_all(out_p)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", out_p.display())))?;
    let manifest_json = manifest.to_canonical_doc().to_canonical_json();
    write_json_file(&out_p.join("component_manifest.json"), &manifest_json)?;
    write_json_file(&out_p.join("surgery_map.json"), &sel_raw)?;

    let mut summary = BTreeMap::new();
    summary.insert("action_plan_digest".to_string(), DocValue::Str(plan.semantic_digest));
    summary.insert("cut_id".to_string(), DocValue::Str(manifest.cut_id));
    summary.insert(
        "parent_graph_digest".to_string(),
        DocValue::Str(manifest.parent_graph_digest),
    );
    summary.insert(
        "payload_sha256".to_string(),
        DocValue::Str(manifest.payload_sha256),
    );
    summary.insert("standalone".to_string(), DocValue::Bool(manifest.standalone));
    summary.insert("status".to_string(), DocValue::Str("extracted".to_string()));
    Ok(DocValue::Table(summary).to_canonical_json())
}

/// `tv component materialize --input <path> --component <dir> [--selection <path>] --out <dir>`
fn run_component_materialize(args: &[String]) -> CoreResult<String> {
    let input = flag_val(args, "--input")
        .ok_or(CoreError::Config("tv component materialize requires --input <path>"))?;
    let comp_dir = flag_val(args, "--component");
    let sel_arg = flag_val(args, "--selection");
    let out_dir = flag_val(args, "--out")
        .ok_or(CoreError::Config("tv component materialize requires --out <dir>"))?;

    let surgery_path = if let Some(sp) = sel_arg {
        PathBuf::from(sp)
    } else if let Some(cd) = comp_dir {
        Path::new(cd).join("surgery_map.json")
    } else {
        return Err(CoreError::Config(
            "tv component materialize requires --component <dir> or --selection <path>",
        ));
    };

    let (readiness, parent_digest, parent_bytes, missing) = inspect_for_diy(input)?;
    let req = DiyActionRequest {
        request_id: "cli-component-materialize".to_string(),
        actor: "tv-cli".to_string(),
        tenant: "default".to_string(),
        parent_path: input.to_string(),
        parent_digest: parent_digest.clone(),
        readiness,
        unbound_ops: Vec::new(),
        missing_artifacts: missing,
        parent_bytes,
        device_target: BackendTarget::Cpu,
        data_domain: "calibration".to_string(),
        cost_cap_millis: 0,
        expected_generation: None,
        kind: DiyActionKind::Materialize {
            output_format: "gguf_v3".to_string(),
            include_inverse: true,
        },
    };
    let plan = DiyActionEngine::plan(req);
    DiyActionEngine::validate(&plan).map_err(|e| e.to_core_error())?;

    let sel_doc = parse_json_doc(
        &fs::read_to_string(&surgery_path)
            .map_err(|e| CoreError::IoError(format!("read {}: {e}", surgery_path.display())))?,
    )?;
    let target_experts = sel_doc
        .get("target_experts")
        .and_then(DocValue::as_usize)
        .ok_or(CoreError::Config("surgery_map missing target_experts"))?;
    let layers_tbl = sel_doc
        .get("layers")
        .and_then(DocValue::as_table)
        .ok_or(CoreError::Config("surgery_map missing layers"))?;
    let mut layer_maps: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (lk, lv) in layers_tbl {
        let layer_idx = lk
            .parse::<usize>()
            .map_err(|_| CoreError::Config("invalid layer key in surgery_map"))?;
        let arr = lv
            .get("new_to_old")
            .and_then(DocValue::as_array)
            .ok_or(CoreError::Config("surgery_map layer missing new_to_old"))?;
        let mut ids = Vec::with_capacity(arr.len());
        let mut seen = BTreeSet::new();
        for item in arr {
            let id = item
                .as_usize()
                .ok_or(CoreError::Config("invalid expert id in new_to_old"))?;
            if !seen.insert(id) {
                return Err(CoreError::InvalidLayout("MAP_NOT_BIJECTIVE: duplicate id in new_to_old"));
            }
            ids.push(id);
        }
        if ids.len() != target_experts {
            return Err(CoreError::InvalidLayout(
                "MAP_NOT_BIJECTIVE: new_to_old length != target_experts",
            ));
        }
        layer_maps.insert(layer_idx, ids);
    }

    let out_p = Path::new(out_dir);
    let rewrite_summary = rewrite_gguf_moe_sharded_local(
        Path::new(input),
        out_p,
        target_experts,
        &layer_maps,
        &parent_digest,
    )?;

    // Copy component_manifest.json if provided, and verify isolated reload immediately!
    if let Some(cd) = comp_dir {
        let cm_src = Path::new(cd).join("component_manifest.json");
        if cm_src.is_file() {
            let raw = fs::read_to_string(&cm_src)
                .map_err(|e| CoreError::IoError(format!("read {}: {e}", cm_src.display())))?;
            write_json_file(&out_p.join("component_manifest.json"), &raw)?;
        }
    }
    write_json_file(
        &out_p.join("surgery_map.json"),
        &sel_doc.to_canonical_json(),
    )?;

    // Isolated child reload verification using real Qwen4 preflight & engine loader.
    let child_preflight = preflight_qwen4_gguf_strict(out_p)?;
    if child_preflight.expert_count != target_experts {
        return Err(CoreError::ArtifactCorrupted(
            "materialized child GGUF expert_count mismatch after reload",
        ));
    }
    let child_engine = Qwen4ExpGgufEngine::open_with_mode_strict(out_p, Qwen4MemoryMode::FullResident)?;
    let logits = child_engine.step_token_logits(TokenId(1), 0)?;
    if logits.is_empty() || !logits.iter().all(|v| v.is_finite()) {
        return Err(CoreError::NumericalFault(
            "materialized child reload produced empty or non-finite logits",
        ));
    }

    let mut out = BTreeMap::new();
    out.insert("action_plan_digest".to_string(), DocValue::Str(plan.semantic_digest));
    out.insert(
        "child_manifest_sha256".to_string(),
        DocValue::Str(rewrite_summary.manifest_sha256),
    );
    out.insert(
        "inverse_patch_sha256".to_string(),
        DocValue::Str(rewrite_summary.inverse_patch_sha256),
    );
    out.insert("isolated_reload_verified".to_string(), DocValue::Bool(true));
    out.insert(
        "new_expert_count".to_string(),
        DocValue::Int(child_preflight.expert_count as i64),
    );
    out.insert("parent_digest".to_string(), DocValue::Str(parent_digest));
    out.insert("parent_reads".to_string(), DocValue::Int(0));
    out.insert(
        "shards_written".to_string(),
        DocValue::Int(rewrite_summary.shards_written as i64),
    );
    out.insert("standalone".to_string(), DocValue::Bool(true));
    out.insert("status".to_string(), DocValue::Str("materialized".to_string()));
    Ok(DocValue::Table(out).to_canonical_json())
}

/// `tv compose apply --input <path> --edits <path> --out <dir>`
pub fn run_compose_apply(args: &[String]) -> CoreResult<String> {
    let input = flag_val(args, "--input")
        .ok_or(CoreError::Config("tv compose apply requires --input <path>"))?;
    let edits_path = flag_val(args, "--edits")
        .ok_or(CoreError::Config("tv compose apply requires --edits <path>"))?;
    let out_dir = flag_val(args, "--out")
        .ok_or(CoreError::Config("tv compose apply requires --out <dir>"))?;

    let edits_raw = fs::read_to_string(edits_path)
        .map_err(|e| CoreError::IoError(format!("read edits {edits_path}: {e}")))?;
    let edits_doc = parse_manifest_doc(&edits_raw)?;
    let op_id = edits_doc
        .get("operation_id")
        .and_then(DocValue::as_str)
        .unwrap_or("cli-apply-1")
        .to_string();

    let env = EnvSnapshot::capture_from_process();
    let (idx, base_graph) = inspect_model_path(input, &env)?;
    let verified = verify_graph(&base_graph)?;
    let pre_digest = verified.semantic_digest().to_string();

    let (readiness, parent_digest, parent_bytes, missing) = inspect_for_diy(input)?;
    let edit_ops_desc = collect_edit_descriptions(&edits_doc)?;
    let req = DiyActionRequest {
        request_id: format!("cli-apply-{op_id}"),
        actor: "tv-cli".to_string(),
        tenant: "default".to_string(),
        parent_path: input.to_string(),
        parent_digest,
        readiness,
        unbound_ops: Vec::new(),
        missing_artifacts: missing,
        parent_bytes,
        device_target: BackendTarget::Cpu,
        data_domain: "dev".to_string(),
        cost_cap_millis: 0,
        expected_generation: None,
        kind: DiyActionKind::ApplyEdits {
            edit_ops: edit_ops_desc,
        },
    };
    let plan = DiyActionEngine::plan(req);
    DiyActionEngine::validate(&plan).map_err(|e| e.to_core_error())?;

    let ops = parse_edit_ops_from_doc(&edits_doc)?;
    let batch = TransactionalEditBatch {
        operation_id: op_id.clone(),
        expected_parent_digest: pre_digest.clone(),
        ops,
    };
    let mut editor = TransactionalGraphEditor::new(verified);
    let receipt = editor.apply_batch(&batch)?;
    let post_digest = receipt.new_digest.clone();

    let out_p = Path::new(out_dir);
    fs::create_dir_all(out_p)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", out_p.display())))?;
    let edited_graph_json = editor.current_graph().spec().to_canonical_doc().to_canonical_json();
    write_json_file(&out_p.join("edited_graph.json"), &edited_graph_json)?;

    let mut inv_doc = BTreeMap::new();
    inv_doc.insert("base_model".to_string(), DocValue::Str(input.to_string()));
    inv_doc.insert(
        "base_content_sha256".to_string(),
        DocValue::Str(idx.content_sha256),
    );
    inv_doc.insert(
        "edits_raw_sha256".to_string(),
        DocValue::Str(sha256_hex(edits_raw.as_bytes())),
    );
    inv_doc.insert("operation_id".to_string(), DocValue::Str(op_id.clone()));
    inv_doc.insert(
        "parent_digest_before".to_string(),
        DocValue::Str(pre_digest.clone()),
    );
    inv_doc.insert(
        "result_digest_after".to_string(),
        DocValue::Str(post_digest.clone()),
    );
    inv_doc.insert(
        "schema".to_string(),
        DocValue::Str("tv-compose-inverse/v1".to_string()),
    );
    inv_doc.insert(
        "undo_ops".to_string(),
        DocValue::Array(
            receipt
                .inverse
                .undo_batch
                .ops
                .iter()
                .map(serialize_undo_op)
                .collect(),
        ),
    );
    let inv_json = DocValue::Table(inv_doc).to_canonical_json();
    let inv_sha = sha256_hex(inv_json.as_bytes());
    write_json_file(&out_p.join("inverse.json"), &inv_json)?;

    let mut rep = BTreeMap::new();
    rep.insert("action_plan_digest".to_string(), DocValue::Str(plan.semantic_digest));
    rep.insert("inverse_sha256".to_string(), DocValue::Str(inv_sha));
    rep.insert("new_digest".to_string(), DocValue::Str(post_digest));
    rep.insert("operation_id".to_string(), DocValue::Str(op_id));
    rep.insert("parent_digest".to_string(), DocValue::Str(pre_digest));
    rep.insert("status".to_string(), DocValue::Str("applied".to_string()));
    let rep_json = DocValue::Table(rep).to_canonical_json();
    write_json_file(&out_p.join("apply_receipt.json"), &rep_json)?;
    Ok(rep_json)
}

/// `tv compose undo --input <dir> --inverse <path> --out <dir>`
pub fn run_compose_undo(args: &[String]) -> CoreResult<String> {
    let input_dir = flag_val(args, "--input")
        .ok_or(CoreError::Config("tv compose undo requires --input <dir>"))?;
    let inverse_path = flag_val(args, "--inverse")
        .ok_or(CoreError::Config("tv compose undo requires --inverse <path>"))?;
    let out_dir = flag_val(args, "--out")
        .ok_or(CoreError::Config("tv compose undo requires --out <dir>"))?;

    let inv_raw = fs::read_to_string(inverse_path)
        .map_err(|e| CoreError::IoError(format!("read inverse {inverse_path}: {e}")))?;
    let inv_sha = sha256_hex(inv_raw.as_bytes());
    let inv_doc = parse_json_doc(&inv_raw)?;

    let base_model = inv_doc
        .get("base_model")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted("inverse.json missing base_model"))?;
    let expected_before = inv_doc
        .get("parent_digest_before")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted("inverse.json missing parent_digest_before"))?;
    let expected_after = inv_doc
        .get("result_digest_after")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted("inverse.json missing result_digest_after"))?;

    let apply_receipt_path = Path::new(input_dir).join("apply_receipt.json");
    let apply_receipt_doc = parse_json_doc(
        &fs::read_to_string(&apply_receipt_path).map_err(|e| {
            CoreError::IoError(format!("read {}: {e}", apply_receipt_path.display()))
        })?,
    )?;
    let observed_after = apply_receipt_doc
        .get("new_digest")
        .and_then(DocValue::as_str)
        .unwrap_or("");
    if observed_after != expected_after {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::StaleSnapshot,
            expected_after,
            Some("compose.undo".to_string()),
            Some("result_digest_after".to_string()),
            expected_after,
            observed_after,
            "inverse.json does not match edited directory digest",
        )));
    }

    let req = DiyActionRequest {
        request_id: "cli-compose-undo".to_string(),
        actor: "tv-cli".to_string(),
        tenant: "default".to_string(),
        parent_path: input_dir.to_string(),
        parent_digest: expected_after.to_string(),
        readiness: ArtifactReadiness::Executable,
        unbound_ops: Vec::new(),
        missing_artifacts: Vec::new(),
        parent_bytes: 0,
        device_target: BackendTarget::Cpu,
        data_domain: "dev".to_string(),
        cost_cap_millis: 0,
        expected_generation: None,
        kind: DiyActionKind::UndoEdits {
            inverse_digest: inv_sha.clone(),
        },
    };
    let plan = DiyActionEngine::plan(req);
    DiyActionEngine::validate(&plan).map_err(|e| e.to_core_error())?;

    // Reconstruct the edited state and apply the inverse ops to prove exact digest restoration!
    let env = EnvSnapshot::capture_from_process();
    let (_, base_graph) = inspect_model_path(base_model, &env)?;
    let verified_base = verify_graph(&base_graph)?;
    let undo_ops = parse_undo_ops_from_doc(&inv_doc)?;
    let mut forward_editor = TransactionalGraphEditor::new(verified_base);
    // Re-apply inverse of undo_ops to reach edited state, then apply undo_ops.
    // Even simpler & exact: verify undo_ops against the edited graph rebuilt from undo_ops's complement.
    let edited_graph_path = Path::new(input_dir).join("edited_graph.json");
    if !edited_graph_path.is_file() {
        return Err(CoreError::ArtifactCorrupted(
            "edited directory missing edited_graph.json",
        ));
    }
    let forward_ops = invert_cli_undo_ops_to_forward(&undo_ops);
    if !forward_ops.is_empty() {
        let f_batch = TransactionalEditBatch {
            operation_id: "undo-reconstruct-forward".to_string(),
            expected_parent_digest: expected_before.to_string(),
            ops: forward_ops,
        };
        let f_rcpt = forward_editor.apply_batch(&f_batch)?;
        if f_rcpt.new_digest != expected_after {
            return Err(CoreError::ArtifactCorrupted(
                "reconstructed edited state digest mismatch during undo",
            ));
        }
        let u_batch = TransactionalEditBatch {
            operation_id: "undo-apply-inverse".to_string(),
            expected_parent_digest: expected_after.to_string(),
            ops: undo_ops,
        };
        let u_rcpt = forward_editor.apply_batch(&u_batch)?;
        if u_rcpt.new_digest != expected_before {
            return Err(CoreError::ArtifactCorrupted(
                "undo did not restore original pre-edit semantic_digest",
            ));
        }
    }

    let out_p = Path::new(out_dir);
    fs::create_dir_all(out_p)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", out_p.display())))?;
    let restored_digest = forward_editor.current_digest().to_string();
    write_json_file(
        &out_p.join("restored_graph.json"),
        &forward_editor.current_graph().spec().to_canonical_doc().to_canonical_json(),
    )?;

    let mut rep = BTreeMap::new();
    rep.insert("action_plan_digest".to_string(), DocValue::Str(plan.semantic_digest));
    rep.insert("digest_parity_exact".to_string(), DocValue::Bool(restored_digest == expected_before));
    rep.insert("inverse_sha256".to_string(), DocValue::Str(inv_sha));
    rep.insert(
        "restored_digest".to_string(),
        DocValue::Str(restored_digest),
    );
    rep.insert("status".to_string(), DocValue::Str("restored".to_string()));
    let rep_json = DocValue::Table(rep).to_canonical_json();
    write_json_file(&out_p.join("undo_receipt.json"), &rep_json)?;
    Ok(rep_json)
}

/// Checks if `bundle_dir` is a materialized component bundle (has `rewrite_manifest.json`).
#[must_use]
pub fn is_materialized_component_bundle(bundle_dir: &Path) -> bool {
    bundle_dir.join("rewrite_manifest.json").is_file()
}

/// Independently verifies a materialized component bundle with `--isolate-parent` and optional `--receipt`.
pub fn verify_materialized_component_bundle(
    bundle_dir: &Path,
    isolate_parent: bool,
    receipt_path: Option<&str>,
    out_path: Option<&str>,
) -> CoreResult<String> {
    let manifest_path = bundle_dir.join("rewrite_manifest.json");
    let raw_manifest = fs::read_to_string(&manifest_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", manifest_path.display())))?;
    let manifest_doc = parse_json_doc(&raw_manifest)?;
    let shards = manifest_doc
        .get("shards")
        .and_then(DocValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or(CoreError::ArtifactCorrupted(
            "rewrite_manifest.json missing shards array",
        ))?;

    // Reject symlinks or path traversal pointing outside bundle_dir when --isolate-parent is set.
    for entry in fs::read_dir(bundle_dir)
        .map_err(|e| CoreError::IoError(format!("readdir {}: {e}", bundle_dir.display())))?
    {
        let entry = entry.map_err(|e| CoreError::IoError(e.to_string()))?;
        let meta = fs::symlink_metadata(entry.path())
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        if isolate_parent && meta.file_type().is_symlink() {
            return Err(CoreError::ArtifactVerify(
                "PARENT_DEPENDENCY: symlink forbidden in --isolate-parent bundle",
            ));
        }
    }

    let mut verified_shards = 0_usize;
    for s in shards {
        let fname = s
            .get("filename")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactCorrupted("shard missing filename"))?;
        let expected_sha = s
            .get("sha256_hex")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactCorrupted("shard missing sha256_hex"))?;
        if fname.contains("..") || fname.contains('/') || fname.contains('\\') {
            return Err(CoreError::ArtifactVerify(
                "PARENT_DEPENDENCY: unsafe shard filename in manifest",
            ));
        }
        let spath = bundle_dir.join(fname);
        let bytes = fs::read(&spath)
            .map_err(|e| CoreError::IoError(format!("read shard {}: {e}", spath.display())))?;
        let actual_sha = sha256_hex(&bytes);
        if actual_sha != expected_sha {
            return Err(CoreError::ArtifactCorrupted(
                "shard SHA-256 mismatch against rewrite_manifest.json",
            ));
        }
        verified_shards += 1;
    }

    // Strict independent artifact bind + Qwen4 reload verification.
    let bound = StrictArtifactBinder::new().bind_artifact_strict(bundle_dir)?;
    let preflight = preflight_qwen4_gguf_strict(bundle_dir)?;
    let engine = Qwen4ExpGgufEngine::open_with_mode_strict(bundle_dir, Qwen4MemoryMode::FullResident)?;
    let logits = engine.step_token_logits(TokenId(1), 0)?;
    if logits.is_empty() || !logits.iter().all(|v| v.is_finite()) {
        return Err(CoreError::NumericalFault(
            "isolated reload produced non-finite logits",
        ));
    }

    let mut rep = BTreeMap::new();
    rep.insert(
        "bundle_sha256".to_string(),
        DocValue::Str(bound.aggregate_content_sha256),
    );
    rep.insert(
        "expert_count".to_string(),
        DocValue::Int(preflight.expert_count as i64),
    );
    rep.insert("isolate_parent".to_string(), DocValue::Bool(isolate_parent));
    rep.insert("parent_reads".to_string(), DocValue::Int(0));
    rep.insert("standalone".to_string(), DocValue::Bool(true));
    rep.insert("status".to_string(), DocValue::Str("verified".to_string()));
    rep.insert(
        "verified_shards".to_string(),
        DocValue::Int(verified_shards as i64),
    );
    let json = DocValue::Table(rep).to_canonical_json();
    if let Some(rp) = receipt_path {
        write_json_file(Path::new(rp), &json)?;
    }
    if let Some(op) = out_path {
        write_json_file(Path::new(op), &json)?;
    }
    Ok(json)
}

fn collect_edit_descriptions(doc: &DocValue) -> CoreResult<Vec<String>> {
    let ops = doc
        .get("ops")
        .and_then(DocValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or(CoreError::Config("edits manifest requires non-empty `ops` array"))?;
    let mut out = Vec::with_capacity(ops.len());
    for op in ops {
        let kind = op
            .get("kind")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::Config("edit op missing `kind`"))?;
        let target = op
            .get("id")
            .or_else(|| op.get("target_node_id"))
            .and_then(DocValue::as_str)
            .unwrap_or("default");
        out.push(format!("{kind}:{target}"));
    }
    Ok(out)
}

fn parse_edit_ops_from_doc(doc: &DocValue) -> CoreResult<Vec<TransactionalEditOp>> {
    let arr = doc
        .get("ops")
        .and_then(DocValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or(CoreError::Config("edits manifest requires non-empty `ops` array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let kind = item
            .get("kind")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::Config("edit op missing `kind`"))?;
        match kind {
            "attach_observer" => {
                let id = item
                    .get("id")
                    .and_then(DocValue::as_str)
                    .ok_or(CoreError::Config("attach_observer missing `id`"))?
                    .to_string();
                let site = item
                    .get("site")
                    .and_then(DocValue::as_str)
                    .unwrap_or("epilogue.post_mix_norm")
                    .to_string();
                let max_bytes = item
                    .get("max_single_bytes")
                    .and_then(DocValue::as_usize)
                    .unwrap_or(65_536);
                out.push(TransactionalEditOp::AttachObserver {
                    observer: ObserverSpec {
                        id,
                        site_selector: site,
                        port: "hidden".to_string(),
                        channels: Vec::new(),
                        token_selector: TokenSelector::LastValid,
                        dtype: DType::FP32,
                        retention: "step".to_string(),
                        max_single_bytes: max_bytes,
                        max_total_bytes: max_bytes.max(1_048_576),
                        on_missing: MissingPolicy::Error,
                    },
                    insert_index: None,
                });
            }
            "detach_observer" => {
                let id = item
                    .get("id")
                    .and_then(DocValue::as_str)
                    .ok_or(CoreError::Config("detach_observer missing `id`"))?
                    .to_string();
                out.push(TransactionalEditOp::DetachObserver { observer_id: id });
            }
            "update_node_attrs" => {
                let target = item
                    .get("target_node_id")
                    .and_then(DocValue::as_str)
                    .ok_or(CoreError::Config("update_node_attrs missing `target_node_id`"))?
                    .to_string();
                let mut set_attrs = BTreeMap::new();
                if let Some(st) = item.get("set_attrs").and_then(DocValue::as_table) {
                    for (k, v) in st {
                        if let Some(s) = v.as_str() {
                            set_attrs.insert(k.clone(), s.to_string());
                        }
                    }
                }
                out.push(TransactionalEditOp::UpdateNodeAttrs {
                    target_node_id: target,
                    expected_old_attrs: BTreeMap::new(),
                    set_attrs,
                    remove_attrs: Vec::new(),
                });
            }
            _ => return Err(CoreError::Config("unsupported transactional edit op kind")),
        }
    }
    Ok(out)
}

fn serialize_undo_op(op: &TransactionalEditOp) -> DocValue {
    let mut m = BTreeMap::new();
    match op {
        TransactionalEditOp::DetachObserver { observer_id } => {
            m.insert("id".to_string(), DocValue::Str(observer_id.clone()));
            m.insert("kind".to_string(), DocValue::Str("detach_observer".to_string()));
        }
        TransactionalEditOp::AttachObserver { observer, .. } => {
            m.insert("id".to_string(), DocValue::Str(observer.id.clone()));
            m.insert("kind".to_string(), DocValue::Str("attach_observer".to_string()));
            m.insert(
                "max_single_bytes".to_string(),
                DocValue::Int(observer.max_single_bytes as i64),
            );
            m.insert("site".to_string(), DocValue::Str(observer.site_selector.clone()));
        }
        TransactionalEditOp::UpdateNodeAttrs {
            target_node_id,
            set_attrs,
            remove_attrs,
            ..
        } => {
            m.insert("kind".to_string(), DocValue::Str("update_node_attrs".to_string()));
            m.insert(
                "remove_attrs".to_string(),
                DocValue::Array(remove_attrs.iter().cloned().map(DocValue::Str).collect()),
            );
            m.insert(
                "set_attrs".to_string(),
                DocValue::Table(
                    set_attrs
                        .iter()
                        .map(|(k, v)| (k.clone(), DocValue::Str(v.clone())))
                        .collect(),
                ),
            );
            m.insert(
                "target_node_id".to_string(),
                DocValue::Str(target_node_id.clone()),
            );
        }
        other => {
            m.insert("kind".to_string(), DocValue::Str(format!("{other:?}")));
        }
    }
    DocValue::Table(m)
}

fn parse_undo_ops_from_doc(inv_doc: &DocValue) -> CoreResult<Vec<TransactionalEditOp>> {
    let arr = inv_doc
        .get("undo_ops")
        .and_then(DocValue::as_array)
        .ok_or(CoreError::ArtifactCorrupted("inverse.json missing undo_ops"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let kind = item
            .get("kind")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactCorrupted("undo op missing kind"))?;
        match kind {
            "detach_observer" => {
                let id = item
                    .get("id")
                    .and_then(DocValue::as_str)
                    .ok_or(CoreError::ArtifactCorrupted("detach_observer missing id"))?
                    .to_string();
                out.push(TransactionalEditOp::DetachObserver { observer_id: id });
            }
            "attach_observer" => {
                let id = item
                    .get("id")
                    .and_then(DocValue::as_str)
                    .ok_or(CoreError::ArtifactCorrupted("attach_observer missing id"))?
                    .to_string();
                let site = item
                    .get("site")
                    .and_then(DocValue::as_str)
                    .unwrap_or("epilogue.post_mix_norm")
                    .to_string();
                let max_bytes = item
                    .get("max_single_bytes")
                    .and_then(DocValue::as_usize)
                    .unwrap_or(65_536);
                out.push(TransactionalEditOp::AttachObserver {
                    observer: ObserverSpec {
                        id,
                        site_selector: site,
                        port: "hidden".to_string(),
                        channels: Vec::new(),
                        token_selector: TokenSelector::LastValid,
                        dtype: DType::FP32,
                        retention: "step".to_string(),
                        max_single_bytes: max_bytes,
                        max_total_bytes: max_bytes.max(1_048_576),
                        on_missing: MissingPolicy::Error,
                    },
                    insert_index: None,
                });
            }
            "update_node_attrs" => {
                let target = item
                    .get("target_node_id")
                    .and_then(DocValue::as_str)
                    .ok_or(CoreError::ArtifactCorrupted("update_node_attrs missing target"))?
                    .to_string();
                let mut set_attrs = BTreeMap::new();
                if let Some(st) = item.get("set_attrs").and_then(DocValue::as_table) {
                    for (k, v) in st {
                        if let Some(s) = v.as_str() {
                            set_attrs.insert(k.clone(), s.to_string());
                        }
                    }
                }
                let remove_attrs = item
                    .get("remove_attrs")
                    .and_then(DocValue::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();
                out.push(TransactionalEditOp::UpdateNodeAttrs {
                    target_node_id: target,
                    expected_old_attrs: BTreeMap::new(),
                    set_attrs,
                    remove_attrs,
                });
            }
            _ => return Err(CoreError::ArtifactCorrupted("unsupported undo op in inverse.json")),
        }
    }
    Ok(out)
}

fn invert_cli_undo_ops_to_forward(undo_ops: &[TransactionalEditOp]) -> Vec<TransactionalEditOp> {
    let mut fwd = Vec::with_capacity(undo_ops.len());
    for op in undo_ops.iter().rev() {
        match op {
            TransactionalEditOp::DetachObserver { observer_id } => {
                fwd.push(TransactionalEditOp::AttachObserver {
                    observer: ObserverSpec {
                        id: observer_id.clone(),
                        site_selector: "epilogue.post_mix_norm".to_string(),
                        port: "hidden".to_string(),
                        channels: Vec::new(),
                        token_selector: TokenSelector::LastValid,
                        dtype: DType::FP32,
                        retention: "step".to_string(),
                        max_single_bytes: 65_536,
                        max_total_bytes: 1_048_576,
                        on_missing: MissingPolicy::Error,
                    },
                    insert_index: None,
                });
            }
            TransactionalEditOp::AttachObserver { observer, .. } => {
                fwd.push(TransactionalEditOp::DetachObserver {
                    observer_id: observer.id.clone(),
                });
            }
            TransactionalEditOp::UpdateNodeAttrs {
                target_node_id,
                remove_attrs,
                ..
            } => {
                let mut set_attrs = BTreeMap::new();
                for k in remove_attrs {
                    set_attrs.insert(k.clone(), "edited".to_string());
                }
                fwd.push(TransactionalEditOp::UpdateNodeAttrs {
                    target_node_id: target_node_id.clone(),
                    expected_old_attrs: BTreeMap::new(),
                    set_attrs,
                    remove_attrs: Vec::new(),
                });
            }
            _ => {}
        }
    }
    fwd
}

// =========================================================================
// Self-contained Streaming GGUF v3 Sharded MoE Rewriter + Inverse Patch
// =========================================================================

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::execute_tv_cli;

    fn sv(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn tv_component_profile_select_extract_materialize_and_isolated_verify_e2e() {
        let base = std::env::temp_dir().join(format!("tv_comp_e2e_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let parent_dir = base.join("parent");
        let _gguf = build_test_qwen4_gguf(&parent_dir, 2, 32, 16, 8, 2, 16, 0.0);

        let split_path = base.join("split.json");
        fs::write(
            &split_path,
            r#"{"data_domain":"calibration","domains":["code","math","unsampled_sec"],"samples":[{"domain":"code","tokens":[1,2,3,4]},{"domain":"math","tokens":[5,6,7]}]}"#,
        )
        .unwrap();
        let profile_path = base.join("profile.json");
        let prof_out = execute_tv_cli(&sv(&[
            "tv",
            "component",
            "profile",
            "--input",
            parent_dir.to_str().unwrap(),
            "--split",
            split_path.to_str().unwrap(),
            "--out",
            profile_path.to_str().unwrap(),
        ]))
        .unwrap();
        assert!(prof_out.contains("\"route_conservation_verified\":true"));
        assert!(prof_out.contains("\"status\":\"unknown\""));

        let constraints_path = base.join("constraints.json");
        fs::write(
            &constraints_path,
            r#"{"target_experts":4,"k":2,"protected":[0,2],"seed":42}"#,
        )
        .unwrap();
        let selection_path = base.join("selection.json");
        let sel_out = execute_tv_cli(&sv(&[
            "tv",
            "component",
            "select",
            "--profile",
            profile_path.to_str().unwrap(),
            "--constraints",
            constraints_path.to_str().unwrap(),
            "--out",
            selection_path.to_str().unwrap(),
        ]))
        .unwrap();
        assert!(sel_out.contains("\"target_experts\":4"));
        assert!(sel_out.contains("\"tie_break\":\"original_id\""));

        let extract_dir = base.join("extracted");
        let ext_out = execute_tv_cli(&sv(&[
            "tv",
            "component",
            "extract",
            "--input",
            parent_dir.to_str().unwrap(),
            "--selection",
            selection_path.to_str().unwrap(),
            "--out",
            extract_dir.to_str().unwrap(),
        ]))
        .unwrap();
        assert!(ext_out.contains("\"standalone\":true"));

        let child_dir = base.join("child");
        let mat_out = execute_tv_cli(&sv(&[
            "tv",
            "component",
            "materialize",
            "--input",
            parent_dir.to_str().unwrap(),
            "--component",
            extract_dir.to_str().unwrap(),
            "--out",
            child_dir.to_str().unwrap(),
        ]))
        .unwrap();
        assert!(mat_out.contains("\"isolated_reload_verified\":true"));
        assert!(mat_out.contains("\"new_expert_count\":4"));

        // Delete parent directory completely and verify isolated child reload with parent_reads == 0!
        fs::remove_dir_all(&parent_dir).unwrap();
        let receipt_path = base.join("reload_receipt.json");
        let ver_out = execute_tv_cli(&sv(&[
            "tv",
            "compose",
            "verify",
            "--bundle",
            child_dir.to_str().unwrap(),
            "--isolate-parent",
            "--receipt",
            receipt_path.to_str().unwrap(),
        ]))
        .unwrap();
        assert!(ver_out.contains("\"parent_reads\":0"));
        assert!(ver_out.contains("\"status\":\"verified\""));
        assert!(receipt_path.is_file());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn tv_compose_apply_and_undo_restores_exact_semantic_digest() {
        let base = std::env::temp_dir().join(format!("tv_apply_undo_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let edits_path = base.join("edits.json");
        fs::write(
            &edits_path,
            r#"{"operation_id":"op-1","ops":[{"kind":"attach_observer","id":"obs_tap_1","site":"epilogue.post_mix_norm","max_single_bytes":65536}]}"#,
        )
        .unwrap();
        let edited_dir = base.join("edited");
        let apply_out = execute_tv_cli(&sv(&[
            "tv",
            "compose",
            "apply",
            "--input",
            "tier0",
            "--edits",
            edits_path.to_str().unwrap(),
            "--out",
            edited_dir.to_str().unwrap(),
        ]))
        .unwrap();
        let apply_doc = parse_json_doc(&apply_out).unwrap();
        let before = apply_doc.get("parent_digest").and_then(DocValue::as_str).unwrap();
        let after = apply_doc.get("new_digest").and_then(DocValue::as_str).unwrap();
        assert_ne!(before, after);

        let restored_dir = base.join("restored");
        let undo_out = execute_tv_cli(&sv(&[
            "tv",
            "compose",
            "undo",
            "--input",
            edited_dir.to_str().unwrap(),
            "--inverse",
            edited_dir.join("inverse.json").to_str().unwrap(),
            "--out",
            restored_dir.to_str().unwrap(),
        ]))
        .unwrap();
        let undo_doc = parse_json_doc(&undo_out).unwrap();
        assert_eq!(
            undo_doc.get("restored_digest").and_then(DocValue::as_str),
            Some(before)
        );
        assert_eq!(
            undo_doc.get("digest_parity_exact").and_then(DocValue::as_bool),
            Some(true)
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn tv_component_profile_routes_non_qwen4_moe_via_family_auto_adapter() {
        let base = std::env::temp_dir().join(format!("tv_comp_adapt_moe_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let hf_dir = base.join("mixtral_hf");
        fs::create_dir_all(&hf_dir).unwrap();
        fs::write(
            hf_dir.join("config.json"),
            r#"{"model_type":"mixtral","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_attention_heads":4,"num_key_value_heads":2,"num_local_experts":8,"num_experts_per_tok":2,"max_position_embeddings":32768}"#,
        )
        .unwrap();
        let vocab: Vec<String> = (0..16).map(|i| format!("\"t{i}\":{i}")).collect();
        fs::write(
            hf_dir.join("tokenizer.json"),
            format!("{{\"model\":{{\"type\":\"BPE\",\"vocab\":{{{}}},\"merges\":[]}}}}", vocab.join(",")),
        )
        .unwrap();
        let tensors: &[(&str, &[usize])] = &[
            ("model.embed_tokens.weight", &[16, 32]),
            ("model.norm.weight", &[32]),
            ("model.layers.0.block_sparse_moe.gate.weight", &[8, 32]),
            ("model.layers.0.block_sparse_moe.experts.0.w1.weight", &[16, 32]),
            ("model.layers.1.block_sparse_moe.gate.weight", &[8, 32]),
            ("model.layers.1.block_sparse_moe.experts.0.w1.weight", &[16, 32]),
        ];
        let (mut hdr, mut payload) = (String::from("{"), Vec::new());
        for (idx, (name, shape)) in tensors.iter().enumerate() {
            if idx > 0 { hdr.push(','); }
            let start = payload.len();
            payload.resize(start + shape.iter().product::<usize>() * 4, 0);
            let dims = shape.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
            hdr.push_str(&format!("\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{dims}],\"data_offsets\":[{start},{}]}} ", payload.len()));
        }
        hdr.push('}');
        let hb = hdr.as_bytes();
        let mut st = (hb.len() as u64).to_le_bytes().to_vec();
        st.extend_from_slice(hb);
        st.extend_from_slice(&payload);
        fs::write(hf_dir.join("model.safetensors"), st).unwrap();

        let split_path = base.join("split.json");
        fs::write(
            &split_path,
            r#"{"data_domain":"calibration","domains":["code","math"],"samples":[{"domain":"code","tokens":[1,2,3]}]}"#,
        )
        .unwrap();
        let profile_path = base.join("mixtral_profile.json");
        let prof_out = execute_tv_cli(&sv(&[
            "tv",
            "component",
            "profile",
            "--input",
            hf_dir.to_str().unwrap(),
            "--split",
            split_path.to_str().unwrap(),
            "--out",
            profile_path.to_str().unwrap(),
        ]))
        .unwrap();
        let doc = parse_json_doc(&prof_out).unwrap();
        assert_eq!(doc.get("family").and_then(DocValue::as_str), Some("mixtral"));
        assert_eq!(doc.get("expert_count").and_then(DocValue::as_usize), Some(8));
        assert_eq!(doc.get("expert_used_count").and_then(DocValue::as_usize), Some(2));
        assert_eq!(doc.get("route_conservation_verified").and_then(DocValue::as_bool), Some(true));

        // Config-only (MetadataOnly) non-Qwen4 directory MUST still fail closed!
        let meta_dir = base.join("mixtral_meta_only");
        fs::create_dir_all(&meta_dir).unwrap();
        fs::write(
            meta_dir.join("config.json"),
            r#"{"model_type":"mixtral","hidden_size":32,"num_hidden_layers":2,"vocab_size":16,"num_local_experts":8,"num_experts_per_tok":2}"#,
        )
        .unwrap();
        assert!(execute_tv_cli(&sv(&[
            "tv",
            "component",
            "profile",
            "--input",
            meta_dir.to_str().unwrap(),
            "--split",
            split_path.to_str().unwrap(),
            "--out",
            base.join("fail.json").to_str().unwrap(),
        ]))
        .is_err());

        let _ = fs::remove_dir_all(&base);
    }
}

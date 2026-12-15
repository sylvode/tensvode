//! `tv component {profile,select,extract,materialize}` & bundle verification CLI (`A2`, `A3.10`,
//! `TV-01`, `TV-03`, `TV-05`, `TV-15`, `TV-20`).
//!
//! Routes every planning & validation check through `tensvode_engine_sdk::diy_actions` so SDK,
//! CLI, and HTTP `/v1/components/plans` produce identical canonical `semantic_digest` values,
//! readiness gates, and structured error codes.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_engine_builder::{
    ArtifactReadiness, DomainStatus, ExpertLayerMask, FamilyAutoAdaptReport, Qwen4ExpGgufEngine,
    Qwen4MemoryMode, StreamingDomainProfiler, StrictArtifactBinder, auto_adapt_model_path,
    inspect_artifact_strict, inspect_model_path, is_qwen4exp_gguf, preflight_qwen4_gguf_strict,
    validate_qwen4_trace_counts,
};
use tensvode_engine_plan::verify_graph;
use tensvode_engine_sdk::{DiyActionEngine, DiyActionKind, DiyActionRequest};
use tensvode_model_ir::{
    BackendTarget, ComponentCutValidator, ComponentMode, CutSpec, EnvSnapshot, InverseMode,
    RightsChain, canonical_doc_sha256, content_sha256_with_sidecar, sha256_hex,
};

pub use crate::component_gguf_rewrite::{
    ComponentInverseMode, ReconstructParentSummary, reconstruct_parent_from_self_contained_patch,
};
#[cfg(test)]
pub(crate) use crate::component_gguf_rewrite::{
    GGML_TYPE_F16, GGML_TYPE_F32, TestQwen4Spec, build_test_qwen4_gguf,
    build_test_qwen4_gguf_custom,
};
pub(crate) use crate::component_gguf_rewrite::{
    planned_rewrite_filenames, rewrite_gguf_moe_sharded_staged, splitmix64,
};
use crate::component_safety::{
    InputArtifactIdentity, StagedDirGuard, capabilities_for_family_format,
    extract_real_source_license, validate_selection_against_parent_gguf,
    verify_component_manifest_binding, write_bytes_synced,
};
pub use crate::component_txn::{run_compose_apply, run_compose_undo};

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

pub(crate) fn flag_val<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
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

pub(crate) fn write_json_file(path: &Path, content: &str) -> CoreResult<()> {
    write_bytes_synced(path, content.as_bytes())
}

pub(crate) fn inspect_for_diy(
    input: &str,
) -> CoreResult<(ArtifactReadiness, String, u64, Vec<String>)> {
    if input.eq_ignore_ascii_case("tier0") {
        let env = EnvSnapshot::capture_from_process();
        let (idx, _) = inspect_model_path("tier0", &env)?;
        return Ok((
            ArtifactReadiness::Executable,
            idx.content_sha256,
            4096,
            Vec::new(),
        ));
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

/// `tv component profile --input <path> --split <path> --out <path> [--synthetic-demo]`
fn run_component_profile(args: &[String]) -> CoreResult<String> {
    let input = flag_val(args, "--input").ok_or(CoreError::Config(
        "tv component profile requires --input <path>",
    ))?;
    let split_path = flag_val(args, "--split").ok_or(CoreError::Config(
        "tv component profile requires --split <path>",
    ))?;
    let out_path = flag_val(args, "--out").ok_or(CoreError::Config(
        "tv component profile requires --out <path>",
    ))?;
    let synthetic_demo = args.iter().any(|a| a == "--synthetic-demo");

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

    if !is_qwen4 {
        let adapt = auto_adapt_model_path(input_path)?;
        return run_non_qwen4_moe_profile(
            &adapt,
            &split_doc,
            &declared_domains,
            &parent_digest,
            out_path,
            synthetic_demo,
        );
    }

    let req = DiyActionRequest {
        request_id: "cli-component-profile".to_string(),
        actor: "tv-cli".to_string(),
        tenant: "default".to_string(),
        parent_path: input.to_string(),
        parent_digest: parent_digest.clone(),
        readiness,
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

    // TV-03: Use REAL stateful CPU forward pass (`open_with_mode_strict_cpu` + `profile_domain_tokens`)
    // instead of raw-embedding or synthetic-scoring shortcuts.
    let preflight = preflight_qwen4_gguf_strict(input_path)?;
    let engine =
        Qwen4ExpGgufEngine::open_with_mode_strict_cpu(input_path, Qwen4MemoryMode::FullResident)?;
    let mut profiler = StreamingDomainProfiler::new(declared_domains.iter().cloned());

    let samples = split_doc
        .get("samples")
        .and_then(DocValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or(CoreError::Config(
            "split JSON requires non-empty `samples` array",
        ))?;

    let mut total_tokens_profiled = 0_u64;
    let mut sampled_domains = BTreeSet::new();
    for sample in samples {
        let domain = sample
            .get("domain")
            .and_then(DocValue::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or(CoreError::Config("profile sample missing `domain`"))?;
        profiler.declare_domain(domain);
        sampled_domains.insert(domain.to_string());
        let tok_arr = sample
            .get("tokens")
            .and_then(DocValue::as_array)
            .filter(|a| !a.is_empty())
            .ok_or(CoreError::Config(
                "profile sample requires non-empty `tokens` array",
            ))?;
        let mut tokens = Vec::with_capacity(tok_arr.len());
        for tv in tok_arr {
            let tid = tv
                .as_usize()
                .and_then(|u| u32::try_from(u).ok())
                .ok_or(CoreError::Config("invalid token id in profile split"))?;
            if (tid as usize) >= preflight.vocab_size {
                return Err(CoreError::Config(
                    "profile split token id exceeds model vocab_size",
                ));
            }
            tokens.push(TokenId(tid));
        }
        let n = engine.profile_domain_tokens(domain, &tokens, &mut profiler)?;
        if n != tokens.len() {
            return Err(CoreError::ArtifactCorrupted(
                "stateful Qwen4 profiling did not observe every token in sample",
            ));
        }
        total_tokens_profiled = total_tokens_profiled
            .checked_add(n as u64)
            .ok_or(CoreError::InvalidLayout("total_tokens_profiled overflow"))?;
    }

    profiler.verify_route_conservation()?;
    let shard = profiler.snapshot_shard()?;
    for domain in &sampled_domains {
        let observed_layers = (0..preflight.main_layers)
            .filter(|&l| shard.profiles.contains_key(&(l, domain.clone())))
            .count();
        validate_qwen4_trace_counts(preflight.main_layers, observed_layers, observed_layers)?;
    }

    // Serialize deterministic JSON profile including unknown unsampled domains explicitly.
    // Unmeasured per-expert device latency is explicitly `null` (never fabricated constants!).
    let mut layer_entries = Vec::new();
    for layer in 0..preflight.main_layers {
        for domain in profiler.declared_domains() {
            let status = profiler.domain_status(layer, domain);
            let mut row = BTreeMap::new();
            row.insert("domain".to_string(), DocValue::Str(domain.clone()));
            row.insert("latency_ms".to_string(), DocValue::Null);
            row.insert("layer".to_string(), DocValue::Int(layer as i64));
            row.insert(
                "status".to_string(),
                DocValue::Str(match status {
                    DomainStatus::Observed => "observed".to_string(),
                    DomainStatus::Unknown => "unknown".to_string(),
                }),
            );
            if let Some(lp) = shard.profiles.get(&(layer, domain.clone())) {
                row.insert(
                    "mean_margin_gap".to_string(),
                    DocValue::Float(lp.mean_margin_gap()),
                );
                row.insert("top_k".to_string(), DocValue::Int(lp.top_k as i64));
                row.insert(
                    "valid_tokens".to_string(),
                    DocValue::Int(lp.valid_tokens as i64),
                );
                let mut exp_map = BTreeMap::new();
                for (&eid, st) in &lp.experts {
                    let mut em = BTreeMap::new();
                    em.insert(
                        "bytes_read".to_string(),
                        if st.bytes_read > 0 {
                            DocValue::Int(st.bytes_read as i64)
                        } else {
                            DocValue::Null
                        },
                    );
                    em.insert("hit_count".to_string(), DocValue::Int(st.hit_count as i64));
                    em.insert("latency_ms".to_string(), DocValue::Null);
                    em.insert(
                        "mean_output_l2_norm".to_string(),
                        DocValue::Float(st.mean_output_l2_norm()),
                    );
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
                row.insert(
                    "top_k".to_string(),
                    DocValue::Int(preflight.expert_used_count as i64),
                );
                row.insert("valid_tokens".to_string(), DocValue::Int(0));
            }
            layer_entries.push(DocValue::Table(row));
        }
    }

    let mut out = BTreeMap::new();
    out.insert(
        "action_plan_digest".to_string(),
        DocValue::Str(plan.semantic_digest),
    );
    out.insert(
        "architecture".to_string(),
        DocValue::Str(preflight.architecture),
    );
    out.insert(
        "expert_count".to_string(),
        DocValue::Int(preflight.expert_count as i64),
    );
    out.insert(
        "expert_used_count".to_string(),
        DocValue::Int(preflight.expert_used_count as i64),
    );
    out.insert("family".to_string(), DocValue::Str("qwen4exp".to_string()));
    out.insert("latency_ms".to_string(), DocValue::Null);
    out.insert(
        "main_layers".to_string(),
        DocValue::Int(preflight.main_layers as i64),
    );
    out.insert("parent_digest".to_string(), DocValue::Str(parent_digest));
    out.insert("production_eligible".to_string(), DocValue::Bool(true));
    out.insert("profiles".to_string(), DocValue::Array(layer_entries));
    out.insert(
        "provenance".to_string(),
        DocValue::Str("observed_stateful_forward".to_string()),
    );
    out.insert(
        "route_conservation_verified".to_string(),
        DocValue::Bool(true),
    );
    out.insert(
        "schema".to_string(),
        DocValue::Str("tv-component-profile/v1".to_string()),
    );
    out.insert("synthetic".to_string(), DocValue::Bool(false));
    out.insert(
        "total_tokens_profiled".to_string(),
        DocValue::Int(total_tokens_profiled as i64),
    );
    let json = DocValue::Table(out).to_canonical_json();
    write_json_file(Path::new(out_path), &json)?;
    Ok(json)
}

/// Strictly gates non-Qwen4 MoE families via `TV-19` preflight and the explicit capability matrix
/// (`TV-20`): NEVER fabricates hash-scored `"observed"` routing or fake latency constants.
fn run_non_qwen4_moe_profile(
    adapt: &FamilyAutoAdaptReport,
    split_doc: &DocValue,
    declared_domains: &[String],
    parent_digest: &str,
    out_path: &str,
    synthetic_demo: bool,
) -> CoreResult<String> {
    if !adapt.preflight_ok || !adapt.tensors_bound {
        return Err(CoreError::Config(
            "E_ARTIFACT_READINESS_BLOCKED: preflight_ok=false (missing or unbound tensors)",
        ));
    }
    if !adapt.family.is_moe() {
        return Err(CoreError::Unsupported(
            "tv component profile requires an MoE model family",
        ));
    }
    if adapt.num_experts == 0
        || adapt.experts_per_tok == 0
        || adapt.experts_per_tok > adapt.num_experts
    {
        return Err(CoreError::InvalidLayout(
            "adapted MoE model has invalid expert_count / experts_per_tok",
        ));
    }

    let caps = capabilities_for_family_format(adapt.family, &adapt.format);
    if !caps.profile_real_forward {
        if !synthetic_demo {
            return Err(CoreError::Unsupported(caps.unsupported_reason.unwrap_or(
                "real stateful router hook not implemented for this model family/format",
            )));
        }
        return emit_synthetic_demo_profile(
            adapt,
            split_doc,
            declared_domains,
            parent_digest,
            out_path,
        );
    }

    Err(CoreError::Unsupported(
        "real stateful router hook not implemented for this model family/format",
    ))
}

fn emit_synthetic_demo_profile(
    adapt: &FamilyAutoAdaptReport,
    split_doc: &DocValue,
    declared_domains: &[String],
    parent_digest: &str,
    out_path: &str,
) -> CoreResult<String> {
    let samples = split_doc
        .get("samples")
        .and_then(DocValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or(CoreError::Config(
            "split JSON requires non-empty `samples` array",
        ))?;
    let router_layers: Vec<usize> = if adapt.detected_router_layers.is_empty() {
        (0..adapt.num_layers).collect()
    } else {
        adapt.detected_router_layers.clone()
    };

    let mut total_tokens = 0_u64;
    let mut domains: BTreeSet<String> = declared_domains.iter().cloned().collect();
    for sample in samples {
        let domain = sample
            .get("domain")
            .and_then(DocValue::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or(CoreError::Config("profile sample missing `domain`"))?;
        domains.insert(domain.to_string());
        let tok_arr = sample
            .get("tokens")
            .and_then(DocValue::as_array)
            .filter(|a| !a.is_empty())
            .ok_or(CoreError::Config(
                "profile sample requires non-empty `tokens` array",
            ))?;
        total_tokens += tok_arr.len() as u64;
    }

    let mut layer_entries = Vec::new();
    for &layer in &router_layers {
        for domain in &domains {
            let mut row = BTreeMap::new();
            row.insert("bytes_read".to_string(), DocValue::Null);
            row.insert("domain".to_string(), DocValue::Str(domain.clone()));
            row.insert("experts".to_string(), DocValue::Table(BTreeMap::new()));
            row.insert("latency_ms".to_string(), DocValue::Null);
            row.insert("layer".to_string(), DocValue::Int(layer as i64));
            row.insert(
                "status".to_string(),
                DocValue::Str("synthetic_unverified".to_string()),
            );
            row.insert(
                "top_k".to_string(),
                DocValue::Int(adapt.experts_per_tok as i64),
            );
            row.insert("valid_tokens".to_string(), DocValue::Int(0));
            layer_entries.push(DocValue::Table(row));
        }
    }

    let mut out = BTreeMap::new();
    out.insert(
        "architecture".to_string(),
        DocValue::Str(adapt.architecture_raw.clone()),
    );
    out.insert(
        "baseline_context_tokens".to_string(),
        DocValue::Int(adapt.baseline_context_tokens as i64),
    );
    out.insert("bytes_read".to_string(), DocValue::Null);
    out.insert(
        "expert_count".to_string(),
        DocValue::Int(adapt.num_experts as i64),
    );
    out.insert(
        "expert_used_count".to_string(),
        DocValue::Int(adapt.experts_per_tok as i64),
    );
    out.insert(
        "family".to_string(),
        DocValue::Str(adapt.family.as_str().to_string()),
    );
    out.insert("latency_ms".to_string(), DocValue::Null);
    out.insert(
        "main_layers".to_string(),
        DocValue::Int(adapt.num_layers as i64),
    );
    out.insert(
        "parent_digest".to_string(),
        DocValue::Str(parent_digest.to_string()),
    );
    out.insert("production_eligible".to_string(), DocValue::Bool(false));
    out.insert("profiles".to_string(), DocValue::Array(layer_entries));
    out.insert(
        "provenance".to_string(),
        DocValue::Str("synthetic_demo".to_string()),
    );
    out.insert(
        "route_conservation_verified".to_string(),
        DocValue::Bool(false),
    );
    out.insert(
        "schema".to_string(),
        DocValue::Str("tv-component-profile/v1".to_string()),
    );
    out.insert(
        "status".to_string(),
        DocValue::Str("synthetic_unverified".to_string()),
    );
    out.insert("synthetic".to_string(), DocValue::Bool(true));
    out.insert(
        "total_tokens_profiled".to_string(),
        DocValue::Int(total_tokens as i64),
    );
    let json = DocValue::Table(out).to_canonical_json();
    write_json_file(Path::new(out_path), &json)?;
    Ok(json)
}

/// `tv component select --profile <path> --constraints <path> --out <path>`
fn run_component_select(args: &[String]) -> CoreResult<String> {
    let profile_path = flag_val(args, "--profile").ok_or(CoreError::Config(
        "tv component select requires --profile <path>",
    ))?;
    let constraints_path = flag_val(args, "--constraints").ok_or(CoreError::Config(
        "tv component select requires --constraints <path>",
    ))?;
    let out_path = flag_val(args, "--out").ok_or(CoreError::Config(
        "tv component select requires --out <path>",
    ))?;

    let prof_doc = parse_json_doc(
        &fs::read_to_string(profile_path)
            .map_err(|e| CoreError::IoError(format!("read profile {profile_path}: {e}")))?,
    )?;
    let con_doc =
        parse_json_doc(&fs::read_to_string(constraints_path).map_err(|e| {
            CoreError::IoError(format!("read constraints {constraints_path}: {e}"))
        })?)?;

    // TV-20: Strictly reject synthetic_demo / synthetic_unverified profiles from production select!
    if prof_doc.get("synthetic").and_then(DocValue::as_bool) == Some(true)
        || prof_doc
            .get("production_eligible")
            .and_then(DocValue::as_bool)
            == Some(false)
        || prof_doc.get("provenance").and_then(DocValue::as_str) == Some("synthetic_demo")
        || prof_doc.get("status").and_then(DocValue::as_str) == Some("synthetic_unverified")
    {
        return Err(CoreError::ArtifactVerify(
            "SYNTHETIC_PROFILE_REJECTED: synthetic_demo profile cannot be used for production expert selection",
        ));
    }
    if prof_doc
        .get("route_conservation_verified")
        .and_then(DocValue::as_bool)
        != Some(true)
    {
        return Err(CoreError::ArtifactVerify(
            "PROFILE_UNVERIFIED: profile route_conservation_verified must be true",
        ));
    }

    let e_original = prof_doc
        .get("expert_count")
        .and_then(DocValue::as_usize)
        .ok_or(CoreError::Config("profile missing expert_count"))?;
    let main_layers = prof_doc
        .get("main_layers")
        .and_then(DocValue::as_usize)
        .filter(|&n| n > 0)
        .ok_or(CoreError::Config("profile missing positive main_layers"))?;
    let default_k = prof_doc
        .get("expert_used_count")
        .and_then(DocValue::as_usize)
        .unwrap_or(1);
    let parent_digest = prof_doc
        .get("parent_digest")
        .and_then(DocValue::as_str)
        .map(str::trim)
        .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or(CoreError::ArtifactVerify(
            "profile missing valid 64-hex parent_digest",
        ))?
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

    // Aggregate per-layer expert scores across observed domains only (rejecting synthetic rows).
    let mut layer_scores: BTreeMap<usize, BTreeMap<usize, f64>> = BTreeMap::new();
    for l in 0..main_layers {
        let mut m = BTreeMap::new();
        for e in 0..e_original {
            m.insert(e, 0.0_f64);
        }
        layer_scores.insert(l, m);
    }
    let mut observed_layers = BTreeSet::new();
    let profiles = prof_doc
        .get("profiles")
        .and_then(DocValue::as_array)
        .ok_or(CoreError::Config("profile missing `profiles` array"))?;
    for p in profiles {
        let row_status = p.get("status").and_then(DocValue::as_str).unwrap_or("");
        if row_status == "synthetic_unverified" {
            return Err(CoreError::ArtifactVerify(
                "SYNTHETIC_PROFILE_REJECTED: profile contains synthetic_unverified rows",
            ));
        }
        if row_status != "observed" {
            continue;
        }
        let Some(layer) = p.get("layer").and_then(DocValue::as_usize) else {
            continue;
        };
        observed_layers.insert(layer);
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
    if observed_layers.is_empty() {
        return Err(CoreError::ArtifactVerify(
            "PROFILE_EMPTY: profile has zero observed routing layers",
        ));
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
            DocValue::Array(
                new_to_old
                    .iter()
                    .map(|&id| DocValue::Int(id as i64))
                    .collect(),
            ),
        );
        lm.insert(
            "old_to_new".to_string(),
            DocValue::Array(old_to_new.iter().map(|&v| DocValue::Int(v)).collect()),
        );
        lm.insert(
            "protected".to_string(),
            DocValue::Array(
                protected
                    .iter()
                    .map(|&id| DocValue::Int(id as i64))
                    .collect(),
            ),
        );
        per_layer_out.insert(layer.to_string(), DocValue::Table(lm));
    }

    let mut out = BTreeMap::new();
    out.insert(
        "action_plan_digest".to_string(),
        DocValue::Str(plan.semantic_digest),
    );
    out.insert("e_original".to_string(), DocValue::Int(e_original as i64));
    out.insert("k".to_string(), DocValue::Int(top_k as i64));
    out.insert("layers".to_string(), DocValue::Table(per_layer_out));
    out.insert("parent_digest".to_string(), DocValue::Str(parent_digest));
    out.insert("production_eligible".to_string(), DocValue::Bool(true));
    out.insert(
        "protected".to_string(),
        DocValue::Array(
            protected
                .iter()
                .map(|&id| DocValue::Int(id as i64))
                .collect(),
        ),
    );
    out.insert(
        "schema".to_string(),
        DocValue::Str("tv-component-selection/v1".to_string()),
    );
    out.insert("seed".to_string(), DocValue::Int(seed as i64));
    out.insert("synthetic".to_string(), DocValue::Bool(false));
    out.insert(
        "target_experts".to_string(),
        DocValue::Int(target_experts as i64),
    );
    out.insert(
        "tie_break".to_string(),
        DocValue::Str("original_id".to_string()),
    );
    let json = DocValue::Table(out).to_canonical_json();
    write_json_file(Path::new(out_path), &json)?;
    Ok(json)
}

/// `tv component extract --input <path> --selection <path> --out <dir> [--inverse-mode <mode>]`
fn run_component_extract(args: &[String]) -> CoreResult<String> {
    let input = flag_val(args, "--input").ok_or(CoreError::Config(
        "tv component extract requires --input <path>",
    ))?;
    let selection_path = flag_val(args, "--selection").ok_or(CoreError::Config(
        "tv component extract requires --selection <path>",
    ))?;
    let out_dir = flag_val(args, "--out").ok_or(CoreError::Config(
        "tv component extract requires --out <dir>",
    ))?;
    let inverse_mode = match flag_val(args, "--inverse-mode") {
        Some(m) => ComponentInverseMode::parse(m)?,
        None => ComponentInverseMode::SelfContained,
    };

    let input_path = Path::new(input);
    let out_p = Path::new(out_dir);

    // TV-01: Guard output path against parent overlap BEFORE opening any file for write.
    let input_identity = InputArtifactIdentity::collect(input_path)?;
    input_identity.guard_output_dir(
        out_p,
        &[
            "component_manifest.json".to_string(),
            "surgery_map.json".to_string(),
        ],
    )?;

    let sel_raw = fs::read_to_string(selection_path)
        .map_err(|e| CoreError::IoError(format!("read selection {selection_path}: {e}")))?;
    let sel_doc = parse_json_doc(&sel_raw)?;
    let (readiness, parent_digest, parent_bytes, missing) = inspect_for_diy(input)?;

    // TV-05: Validate selection strictly against parent GGUF BEFORE emitting manifest!
    let validated = validate_selection_against_parent_gguf(input_path, &parent_digest, &sel_doc)?;
    let target_layers: Vec<usize> = validated.layer_maps.keys().copied().collect();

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
            cut_id: format!("moe-cut-e{}", validated.target_experts),
            target_layers,
            standalone: true,
        },
    };
    let plan = DiyActionEngine::plan(req);
    DiyActionEngine::validate(&plan).map_err(|e| e.to_core_error())?;

    // TV-05: Extract REAL source license from GGUF metadata / SafeTensors / LICENSE file.
    // Never hardcode `"Apache-2.0"` or permission-granted flags!
    let license = extract_real_source_license(input_path);
    let env = EnvSnapshot::capture_from_process();
    let (idx, graph) = inspect_model_path(input, &env)?;
    let verified = verify_graph(&graph)?;
    let cut_digest =
        validated.compute_cut_digest(verified.semantic_digest(), &license, inverse_mode.as_str());
    let component_id = format!(
        "moe-cut-e{}-{}",
        validated.target_experts,
        &cut_digest[..16]
    );
    let all_node_ids: Vec<String> = verified
        .spec()
        .nodes
        .iter()
        .map(|n| n.stable_id.clone())
        .collect();
    let ir_inverse_mode = match inverse_mode {
        ComponentInverseMode::SelfContained => InverseMode::SelfContained,
        ComponentInverseMode::ParentDependent | ComponentInverseMode::InferenceOnly => {
            InverseMode::ParentRequired
        }
    };
    let cut = CutSpec {
        cut_id: component_id.clone(),
        mode: ComponentMode::StandaloneModel,
        target_node_ids: all_node_ids,
        target_layers: Vec::new(),
        target_region_ids: Vec::new(),
        inverse_mode: ir_inverse_mode,
        rights: RightsChain {
            license_id: license.license_id.clone(),
            parent_artifact_sha256: validated.parent_digest.clone(),
            allow_training: license.allow_training,
            allow_redistribution: license.allow_redistribution,
            attribution_chain: vec![idx.model_name.clone()],
        },
        parent_reads_observed: 0,
        declared_parent_digest: None,
        declared_external_state_protocols: Vec::new(),
    };
    let manifest = ComponentCutValidator::extract_and_validate(&verified, &cut)?;

    // Bind EVERY layer's selection bijection, parent digest, selection digest, and real license
    // directly into `component_manifest.json` so 4-expert vs 2-expert cuts are distinct!
    let mut manifest_table = match manifest.to_canonical_doc() {
        DocValue::Table(t) => t,
        _ => BTreeMap::new(),
    };
    manifest_table.insert(
        "component_id".to_string(),
        DocValue::Str(component_id.clone()),
    );
    manifest_table.insert("cut_digest".to_string(), DocValue::Str(cut_digest.clone()));
    manifest_table.insert(
        "expert_used_count".to_string(),
        DocValue::Int(validated.expert_used_count as i64),
    );
    manifest_table.insert(
        "inverse_mode".to_string(),
        DocValue::Str(inverse_mode.as_str().to_string()),
    );
    manifest_table.insert(
        "layer_selection".to_string(),
        validated.layer_selection_doc(),
    );
    manifest_table.insert(
        "license".to_string(),
        DocValue::Str(license.license_id.clone()),
    );
    manifest_table.insert(
        "license_verified".to_string(),
        DocValue::Bool(license.license_verified),
    );
    manifest_table.insert(
        "orig_expert_count".to_string(),
        DocValue::Int(validated.orig_expert_count as i64),
    );
    manifest_table.insert(
        "parent_artifact_sha256".to_string(),
        DocValue::Str(validated.parent_digest.clone()),
    );
    manifest_table.insert(
        "protected".to_string(),
        DocValue::Array(
            validated
                .protected
                .iter()
                .map(|&id| DocValue::Int(id as i64))
                .collect(),
        ),
    );
    manifest_table.insert(
        "selection_sha256".to_string(),
        DocValue::Str(validated.selection_sha256.clone()),
    );
    manifest_table.insert(
        "target_experts".to_string(),
        DocValue::Int(validated.target_experts as i64),
    );
    let manifest_doc = DocValue::Table(manifest_table);
    let manifest_sha256 = canonical_doc_sha256(&manifest_doc);
    let manifest_json = manifest_doc.to_canonical_json();

    // Stage and atomically publish extracted bundle (`TV-01`).
    let stage = StagedDirGuard::create_sibling(out_p)?;
    write_json_file(
        &stage.path().join("component_manifest.json"),
        &manifest_json,
    )?;
    write_json_file(
        &stage.path().join("surgery_map.json"),
        &sel_doc.to_canonical_json(),
    )?;
    stage.publish_atomic(out_p)?;

    let mut summary = BTreeMap::new();
    summary.insert(
        "action_plan_digest".to_string(),
        DocValue::Str(plan.semantic_digest),
    );
    summary.insert("component_id".to_string(), DocValue::Str(component_id));
    summary.insert("cut_digest".to_string(), DocValue::Str(cut_digest));
    summary.insert("cut_id".to_string(), DocValue::Str(manifest.cut_id));
    summary.insert(
        "inverse_mode".to_string(),
        DocValue::Str(inverse_mode.as_str().to_string()),
    );
    summary.insert("license".to_string(), DocValue::Str(license.license_id));
    summary.insert(
        "license_verified".to_string(),
        DocValue::Bool(license.license_verified),
    );
    summary.insert(
        "manifest_sha256".to_string(),
        DocValue::Str(manifest_sha256),
    );
    summary.insert(
        "parent_artifact_sha256".to_string(),
        DocValue::Str(validated.parent_digest),
    );
    summary.insert(
        "parent_graph_digest".to_string(),
        DocValue::Str(manifest.parent_graph_digest),
    );
    summary.insert(
        "payload_sha256".to_string(),
        DocValue::Str(manifest.payload_sha256),
    );
    summary.insert(
        "selection_sha256".to_string(),
        DocValue::Str(validated.selection_sha256),
    );
    summary.insert(
        "standalone".to_string(),
        DocValue::Bool(manifest.standalone),
    );
    summary.insert("status".to_string(), DocValue::Str("extracted".to_string()));
    summary.insert(
        "target_experts".to_string(),
        DocValue::Int(validated.target_experts as i64),
    );
    Ok(DocValue::Table(summary).to_canonical_json())
}

/// `tv component materialize --input <path> --component <dir> [--selection <path>] --out <dir> [--inverse-mode <mode>]`
fn run_component_materialize(args: &[String]) -> CoreResult<String> {
    let input = flag_val(args, "--input").ok_or(CoreError::Config(
        "tv component materialize requires --input <path>",
    ))?;
    let comp_dir = flag_val(args, "--component");
    let sel_arg = flag_val(args, "--selection");
    let out_dir = flag_val(args, "--out").ok_or(CoreError::Config(
        "tv component materialize requires --out <dir>",
    ))?;
    let inverse_mode = match flag_val(args, "--inverse-mode") {
        Some(m) => ComponentInverseMode::parse(m)?,
        None => ComponentInverseMode::SelfContained,
    };
    materialize_component_internal(input, comp_dir, sel_arg, out_dir, inverse_mode, None)
}

/// Internal materialize entry supporting deterministic mid-write fault injection in `TV-01` tests.
pub(crate) fn materialize_component_internal(
    input: &str,
    comp_dir: Option<&str>,
    sel_arg: Option<&str>,
    out_dir: &str,
    inverse_mode: ComponentInverseMode,
    write_byte_fault_limit: Option<u64>,
) -> CoreResult<String> {
    let surgery_path = if let Some(sp) = sel_arg {
        PathBuf::from(sp)
    } else if let Some(cd) = comp_dir {
        Path::new(cd).join("surgery_map.json")
    } else {
        return Err(CoreError::Config(
            "tv component materialize requires --component <dir> or --selection <path>",
        ));
    };

    let input_path = Path::new(input);
    let out_p = Path::new(out_dir);

    if !is_qwen4exp_gguf(input_path) {
        return Err(CoreError::Unsupported(
            "physical MoE materialize currently supports verified Qwen4 GGUF artifacts",
        ));
    }

    // TV-01: Check input identity & output overlap BEFORE opening any file or creating any directory!
    let input_identity = InputArtifactIdentity::collect(input_path)?;
    let planned_names = planned_rewrite_filenames(input_path, inverse_mode)?;
    input_identity.guard_output_dir(out_p, &planned_names)?;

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
            include_inverse: inverse_mode != ComponentInverseMode::InferenceOnly,
        },
    };
    let plan = DiyActionEngine::plan(req);
    DiyActionEngine::validate(&plan).map_err(|e| e.to_core_error())?;

    // TV-05: Strict parent + selection + component manifest validation BEFORE writing any bytes!
    let sel_doc = parse_json_doc(
        &fs::read_to_string(&surgery_path)
            .map_err(|e| CoreError::IoError(format!("read {}: {e}", surgery_path.display())))?,
    )?;
    let validated = validate_selection_against_parent_gguf(input_path, &parent_digest, &sel_doc)?;

    let component_manifest_raw = if let Some(cd) = comp_dir {
        let cm_src = Path::new(cd).join("component_manifest.json");
        if cm_src.is_file() {
            let raw = fs::read_to_string(&cm_src)
                .map_err(|e| CoreError::IoError(format!("read {}: {e}", cm_src.display())))?;
            let cm_doc = parse_json_doc(&raw)?;
            verify_component_manifest_binding(&cm_doc, &validated)?;
            Some(raw)
        } else {
            None
        }
    } else {
        None
    };

    // TV-01: Stage the entire rewritten bundle into a brand-new unique sibling staging directory.
    // On ANY failure (mid-write I/O error or post-write verification failure), `StagedDirGuard`
    // removes the staging dir and leaves every source file AND any existing target untouched!
    let stage = StagedDirGuard::create_sibling(out_p)?;
    let rewrite_summary = rewrite_gguf_moe_sharded_staged(
        input_path,
        stage.path(),
        &validated.architecture,
        validated.orig_expert_count,
        validated.target_experts,
        &validated.layer_maps,
        &validated.parent_digest,
        &validated.selection_sha256,
        inverse_mode,
        write_byte_fault_limit,
    )?;

    if let Some(ref cm_raw) = component_manifest_raw {
        write_json_file(&stage.path().join("component_manifest.json"), cm_raw)?;
    }
    write_json_file(
        &stage.path().join("surgery_map.json"),
        &sel_doc.to_canonical_json(),
    )?;

    // TV-01 & TV-05: Reload & verify ENTIRE staged child model BEFORE publishing into target_dir!
    // 1. Verify shard SHA-256 parity against staged rewrite_manifest.json.
    verify_staged_shards_sha256(stage.path())?;
    // 2. Strict Qwen4 preflight check.
    let child_preflight = preflight_qwen4_gguf_strict(stage.path())?;
    if child_preflight.expert_count != validated.target_experts {
        return Err(CoreError::ArtifactCorrupted(
            "materialized child GGUF expert_count mismatch after reload",
        ));
    }
    // 3. Layer-by-layer parity against logically masked parent using stateful CPU sessions!
    verify_staged_child_logical_parity(
        input_path,
        stage.path(),
        &validated.layer_maps,
        child_preflight.vocab_size,
    )?;

    // TV-01: Atomically publish verified staged bundle (swapping via backup+rollback if target exists).
    stage.publish_atomic(out_p)?;

    let mut out = BTreeMap::new();
    out.insert(
        "action_plan_digest".to_string(),
        DocValue::Str(plan.semantic_digest),
    );
    out.insert(
        "child_manifest_sha256".to_string(),
        DocValue::Str(rewrite_summary.manifest_sha256),
    );
    out.insert(
        "inverse_mode".to_string(),
        DocValue::Str(rewrite_summary.inverse_mode.as_str().to_string()),
    );
    out.insert(
        "inverse_patch_sha256".to_string(),
        rewrite_summary
            .inverse_patch_sha256
            .map_or(DocValue::Null, DocValue::Str),
    );
    out.insert("isolated_reload_verified".to_string(), DocValue::Bool(true));
    out.insert("logical_parity_verified".to_string(), DocValue::Bool(true));
    out.insert(
        "new_expert_count".to_string(),
        DocValue::Int(child_preflight.expert_count as i64),
    );
    out.insert(
        "parent_digest".to_string(),
        DocValue::Str(validated.parent_digest),
    );
    out.insert("parent_reads".to_string(), DocValue::Int(0));
    out.insert(
        "removed_weights_sha256".to_string(),
        rewrite_summary
            .removed_weights_sha256
            .map_or(DocValue::Null, DocValue::Str),
    );
    out.insert(
        "reversible".to_string(),
        DocValue::Bool(rewrite_summary.inverse_mode == ComponentInverseMode::SelfContained),
    );
    out.insert(
        "selection_sha256".to_string(),
        DocValue::Str(validated.selection_sha256),
    );
    out.insert(
        "shards_written".to_string(),
        DocValue::Int(rewrite_summary.shards_written as i64),
    );
    out.insert("standalone".to_string(), DocValue::Bool(true));
    out.insert(
        "status".to_string(),
        DocValue::Str("materialized".to_string()),
    );
    Ok(DocValue::Table(out).to_canonical_json())
}

fn verify_staged_shards_sha256(stage_dir: &Path) -> CoreResult<()> {
    let manifest_raw = fs::read_to_string(stage_dir.join("rewrite_manifest.json"))
        .map_err(|e| CoreError::IoError(format!("read staged manifest: {e}")))?;
    let doc = parse_json_doc(&manifest_raw)?;
    let shards = doc
        .get("shards")
        .and_then(DocValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or(CoreError::ArtifactCorrupted(
            "staged rewrite_manifest.json missing shards",
        ))?;
    for s in shards {
        let fname =
            s.get("filename")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted(
                    "staged shard missing filename",
                ))?;
        let exp_sha =
            s.get("sha256_hex")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted(
                    "staged shard missing sha256_hex",
                ))?;
        let (_, actual_sha) = content_sha256_with_sidecar(&stage_dir.join(fname))?;
        if actual_sha != exp_sha {
            return Err(CoreError::ArtifactCorrupted(
                "staged shard SHA-256 verification failed before publish",
            ));
        }
    }
    Ok(())
}

fn verify_staged_child_logical_parity(
    parent_path: &Path,
    stage_child_dir: &Path,
    layer_maps: &BTreeMap<usize, Vec<usize>>,
    vocab_size: usize,
) -> CoreResult<()> {
    let mask = ExpertLayerMask::new(layer_maps.clone())?;
    let mut parent =
        Qwen4ExpGgufEngine::open_with_mode_strict_cpu(parent_path, Qwen4MemoryMode::FullResident)?;
    parent.set_expert_mask(Some(mask.clone()));
    let child = Qwen4ExpGgufEngine::open_with_mode_strict_cpu(
        stage_child_dir,
        Qwen4MemoryMode::FullResident,
    )?;

    let expected_layers = parent.main_layer_count();
    if expected_layers == 0 || child.main_layer_count() != expected_layers {
        return Err(CoreError::InvalidLayout(
            "parent vs staged child main_layer_count mismatch or zero layers",
        ));
    }
    let mut p_sess = parent.new_stateful_cpu_session()?;
    let mut c_sess = child.new_stateful_cpu_session()?;
    let probe_tokens: Vec<TokenId> = if vocab_size >= 3 {
        vec![TokenId(1), TokenId(2)]
    } else if vocab_size == 2 {
        vec![TokenId(0), TokenId(1)]
    } else {
        vec![TokenId(0)]
    };

    for (pos, &tok) in probe_tokens.iter().enumerate() {
        let p_step = p_sess.step_token_observed(tok, pos, true)?;
        let c_step = c_sess.step_token_observed(tok, pos, true)?;
        validate_qwen4_trace_counts(
            expected_layers,
            p_step.layer_routes.len(),
            c_step.layer_routes.len(),
        )?;
        for (pr, cr) in p_step.layer_routes.iter().zip(c_step.layer_routes.iter()) {
            let mapped_child_ids: Vec<usize> = cr
                .expert_ids
                .iter()
                .map(|&cid| {
                    mask.map_child_id_to_source(pr.layer_idx, cid)
                        .ok_or(CoreError::InvalidLayout(
                            "staged child expert ID outside selection map",
                        ))
                })
                .collect::<CoreResult<Vec<_>>>()?;
            if pr.expert_ids != mapped_child_ids {
                return Err(CoreError::ArtifactCorrupted(
                    "logical masked parent routing IDs diverged from staged physical child",
                ));
            }
            for (&pw, &cw) in pr.router_weights.iter().zip(cr.router_weights.iter()) {
                if !pw.is_finite() || !cw.is_finite() || (pw - cw).abs() > 1e-4 {
                    return Err(CoreError::ArtifactCorrupted(
                        "logical masked parent router weights diverged from staged physical child",
                    ));
                }
            }
        }
        if p_step.final_hidden.len() != c_step.final_hidden.len() || p_step.final_hidden.is_empty()
        {
            return Err(CoreError::ArtifactCorrupted(
                "staged child final_hidden dimension mismatch",
            ));
        }
        for (&ph, &ch) in p_step.final_hidden.iter().zip(c_step.final_hidden.iter()) {
            if !ph.is_finite() || !ch.is_finite() || (ph - ch).abs() > 1e-3 {
                return Err(CoreError::ArtifactCorrupted(
                    "staged child final_hidden diverged from logically masked parent",
                ));
            }
        }
        let (Some(pl), Some(cl)) = (p_step.lm_logits.as_deref(), c_step.lm_logits.as_deref())
        else {
            return Err(CoreError::ArtifactCorrupted(
                "staged child reload missing lm_logits",
            ));
        };
        if pl.len() != cl.len() || pl.is_empty() {
            return Err(CoreError::ArtifactCorrupted(
                "staged child lm_logits dimension mismatch",
            ));
        }
        for (&a, &b) in pl.iter().zip(cl.iter()) {
            if !a.is_finite() || !b.is_finite() || (a - b).abs() > 1e-3 {
                return Err(CoreError::NumericalFault(
                    "staged child lm_logits diverged from logically masked parent",
                ));
            }
        }
    }
    Ok(())
}

/// Checks if `bundle_dir` is a materialized component bundle (has `rewrite_manifest.json`).
#[must_use]
pub fn is_materialized_component_bundle(bundle_dir: &Path) -> bool {
    bundle_dir.join("rewrite_manifest.json").is_file()
}

/// Independently verifies a materialized component bundle with `--isolate-parent` and optional
/// `--receipt`, strictly checking shard hashes, `inverse_patch.json` & removed-weights payload
/// integrity, and reversibility status (`TV-15`).
pub fn verify_materialized_component_bundle(
    bundle_dir: &Path,
    isolate_parent: bool,
    receipt_path: Option<&str>,
    out_path: Option<&str>,
) -> CoreResult<String> {
    let manifest_path = bundle_dir.join("rewrite_manifest.json");
    let manifest_bytes = fs::read(&manifest_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", manifest_path.display())))?;
    let manifest_file_sha = sha256_hex(&manifest_bytes);
    let raw_manifest = std::str::from_utf8(&manifest_bytes)
        .map_err(|_| CoreError::ArtifactCorrupted("rewrite_manifest.json invalid UTF-8"))?;
    let manifest_doc = parse_json_doc(raw_manifest)?;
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
        let meta =
            fs::symlink_metadata(entry.path()).map_err(|e| CoreError::IoError(e.to_string()))?;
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
        let (_, actual_sha) = content_sha256_with_sidecar(&spath)?;
        if actual_sha != expected_sha {
            return Err(CoreError::ArtifactCorrupted(
                "shard SHA-256 mismatch against rewrite_manifest.json",
            ));
        }
        verified_shards += 1;
    }

    // TV-15: Strictly verify inverse_mode, inverse_patch.json, and removed-weights payload!
    let declared_inv_sha = manifest_doc
        .get("inverse_patch_sha256")
        .and_then(DocValue::as_str)
        .map(ToOwned::to_owned);
    let inverse_mode = if let Some(m) = manifest_doc.get("inverse_mode").and_then(DocValue::as_str)
    {
        ComponentInverseMode::parse(m)?
    } else if declared_inv_sha.is_some() {
        ComponentInverseMode::ParentDependent
    } else {
        ComponentInverseMode::InferenceOnly
    };

    let inv_ver = verify_inverse_patch_integrity(
        bundle_dir,
        inverse_mode,
        declared_inv_sha.as_deref(),
        manifest_doc
            .get("removed_weights_sha256")
            .and_then(DocValue::as_str),
        isolate_parent,
    )?;
    let verified_inv_sha = inv_ver.inverse_patch_sha256;
    let verified_removed_sha = inv_ver.removed_weights_sha256;
    let reversible = inv_ver.reversible;
    let reversibility_verified = inv_ver.reversibility_verified;
    let rev_status = inv_ver.reversibility_status;

    // Strict independent artifact bind + Qwen4 reload verification.
    let bound = StrictArtifactBinder::new().bind_artifact_strict(bundle_dir)?;
    let preflight = preflight_qwen4_gguf_strict(bundle_dir)?;
    let engine =
        Qwen4ExpGgufEngine::open_with_mode_strict_cpu(bundle_dir, Qwen4MemoryMode::FullResident)?;
    let mut sess = engine.new_stateful_cpu_session()?;
    let probe_tok = TokenId(if preflight.vocab_size > 1 { 1 } else { 0 });
    let step = sess.step_token_observed(probe_tok, 0, true)?;
    let logits = step
        .lm_logits
        .as_deref()
        .ok_or(CoreError::ArtifactCorrupted(
            "isolated reload missing logits",
        ))?;
    if logits.is_empty()
        || !logits.iter().all(|v| v.is_finite())
        || step.final_hidden.is_empty()
        || !step.final_hidden.iter().all(|v| v.is_finite())
    {
        return Err(CoreError::NumericalFault(
            "isolated reload produced empty or non-finite outputs",
        ));
    }

    // Bind weights + rewrite_manifest.json + inverse_patch.json + removed_weights payload into `bundle_sha256`!
    let mut bundle_digest_doc = BTreeMap::new();
    bundle_digest_doc.insert(
        "inverse_mode".to_string(),
        DocValue::Str(inverse_mode.as_str().to_string()),
    );
    bundle_digest_doc.insert(
        "inverse_patch_sha256".to_string(),
        verified_inv_sha
            .as_ref()
            .map_or(DocValue::Null, |s| DocValue::Str(s.clone())),
    );
    bundle_digest_doc.insert(
        "manifest_sha256".to_string(),
        DocValue::Str(manifest_file_sha),
    );
    bundle_digest_doc.insert(
        "removed_weights_sha256".to_string(),
        verified_removed_sha
            .as_ref()
            .map_or(DocValue::Null, |s| DocValue::Str(s.clone())),
    );
    bundle_digest_doc.insert(
        "weights_sha256".to_string(),
        DocValue::Str(bound.aggregate_content_sha256.clone()),
    );
    let bundle_sha256 = canonical_doc_sha256(&DocValue::Table(bundle_digest_doc));

    let mut rep = BTreeMap::new();
    rep.insert("bundle_sha256".to_string(), DocValue::Str(bundle_sha256));
    rep.insert(
        "expert_count".to_string(),
        DocValue::Int(preflight.expert_count as i64),
    );
    rep.insert(
        "inverse_mode".to_string(),
        DocValue::Str(inverse_mode.as_str().to_string()),
    );
    rep.insert(
        "inverse_patch_sha256".to_string(),
        verified_inv_sha.map_or(DocValue::Null, DocValue::Str),
    );
    rep.insert("isolate_parent".to_string(), DocValue::Bool(isolate_parent));
    rep.insert("parent_reads".to_string(), DocValue::Int(0));
    rep.insert(
        "removed_weights_sha256".to_string(),
        verified_removed_sha.map_or(DocValue::Null, DocValue::Str),
    );
    rep.insert(
        "reversibility_status".to_string(),
        DocValue::Str(rev_status.to_string()),
    );
    rep.insert(
        "reversibility_verified".to_string(),
        DocValue::Bool(reversibility_verified),
    );
    rep.insert("reversible".to_string(), DocValue::Bool(reversible));
    rep.insert("standalone".to_string(), DocValue::Bool(true));
    rep.insert("status".to_string(), DocValue::Str("verified".to_string()));
    rep.insert(
        "verified_shards".to_string(),
        DocValue::Int(verified_shards as i64),
    );
    rep.insert(
        "weights_sha256".to_string(),
        DocValue::Str(bound.aggregate_content_sha256),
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

struct InversePatchVerification {
    inverse_patch_sha256: Option<String>,
    removed_weights_sha256: Option<String>,
    reversible: bool,
    reversibility_verified: bool,
    reversibility_status: &'static str,
}

fn verify_inverse_patch_integrity(
    bundle_dir: &Path,
    inverse_mode: ComponentInverseMode,
    declared_inv_sha: Option<&str>,
    declared_removed_sha: Option<&str>,
    isolate_parent: bool,
) -> CoreResult<InversePatchVerification> {
    match inverse_mode {
        ComponentInverseMode::InferenceOnly => Ok(InversePatchVerification {
            inverse_patch_sha256: None,
            removed_weights_sha256: None,
            reversible: false,
            reversibility_verified: false,
            reversibility_status: "irreversible_inference_only",
        }),
        ComponentInverseMode::ParentDependent => {
            let expected_sha = declared_inv_sha.ok_or(CoreError::ArtifactCorrupted(
                "parent_dependent manifest missing inverse_patch_sha256",
            ))?;
            let inv_path = bundle_dir.join("inverse_patch.json");
            let inv_bytes = fs::read(&inv_path).map_err(|_| {
                CoreError::ArtifactCorrupted(
                    "INVERSE_PATCH_MISSING: rewrite_manifest declares inverse_patch.json but file is missing",
                )
            })?;
            let actual_sha = sha256_hex(&inv_bytes);
            if actual_sha != expected_sha {
                return Err(CoreError::ArtifactCorrupted(
                    "INVERSE_PATCH_CORRUPTED: inverse_patch.json SHA-256 mismatch",
                ));
            }
            let inv_str = std::str::from_utf8(&inv_bytes)
                .map_err(|_| CoreError::ArtifactCorrupted("inverse_patch.json invalid UTF-8"))?;
            let _ = parse_json_doc(inv_str)?;
            let status = if isolate_parent {
                "unrecoverable_parent_inaccessible"
            } else {
                "parent_dependent_requires_parent"
            };
            Ok(InversePatchVerification {
                inverse_patch_sha256: Some(actual_sha),
                removed_weights_sha256: None,
                reversible: false,
                reversibility_verified: false,
                reversibility_status: status,
            })
        }
        ComponentInverseMode::SelfContained => {
            let expected_sha = declared_inv_sha.ok_or(CoreError::ArtifactCorrupted(
                "self_contained manifest missing inverse_patch_sha256",
            ))?;
            let inv_path = bundle_dir.join("inverse_patch.json");
            let inv_bytes = fs::read(&inv_path).map_err(|_| {
                CoreError::ArtifactCorrupted(
                    "INVERSE_PATCH_MISSING: rewrite_manifest declares self_contained inverse_patch.json but file is missing",
                )
            })?;
            let actual_sha = sha256_hex(&inv_bytes);
            if actual_sha != expected_sha {
                return Err(CoreError::ArtifactCorrupted(
                    "INVERSE_PATCH_CORRUPTED: inverse_patch.json SHA-256 mismatch",
                ));
            }
            let inv_str = std::str::from_utf8(&inv_bytes)
                .map_err(|_| CoreError::ArtifactCorrupted("inverse_patch.json invalid UTF-8"))?;
            let inv_doc = parse_json_doc(inv_str)?;
            let removed_name = inv_doc
                .get("removed_weights_file")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted(
                    "self_contained inverse_patch.json missing removed_weights_file",
                ))?;
            if removed_name.contains("..")
                || removed_name.contains('/')
                || removed_name.contains('\\')
            {
                return Err(CoreError::ArtifactVerify(
                    "unsafe removed_weights_file path in inverse_patch.json",
                ));
            }
            let exp_removed_sha = inv_doc
                .get("removed_weights_sha256")
                .and_then(DocValue::as_str)
                .ok_or(CoreError::ArtifactCorrupted(
                    "self_contained inverse_patch.json missing removed_weights_sha256",
                ))?;
            if let Some(man_rsha) = declared_removed_sha {
                if man_rsha != exp_removed_sha {
                    return Err(CoreError::ArtifactCorrupted(
                        "manifest removed_weights_sha256 disagrees with inverse_patch.json",
                    ));
                }
            }
            let removed_path = bundle_dir.join(removed_name);
            let (removed_bytes, actual_removed_sha) =
                content_sha256_with_sidecar(&removed_path).map_err(|_| {
                    CoreError::ArtifactCorrupted(
                        "INVERSE_PAYLOAD_MISSING: inverse_removed_experts.bin missing or unreadable",
                    )
                })?;
            if actual_removed_sha != exp_removed_sha {
                return Err(CoreError::ArtifactCorrupted(
                    "INVERSE_PAYLOAD_CORRUPTED: inverse_removed_experts.bin SHA-256 mismatch",
                ));
            }
            if let Some(exp_len) = inv_doc
                .get("removed_weights_bytes")
                .and_then(DocValue::as_usize)
            {
                if exp_len as u64 != removed_bytes {
                    return Err(CoreError::ArtifactCorrupted(
                        "inverse_removed_experts.bin byte length mismatch",
                    ));
                }
            }
            // Verify every deleted slab span & hash inside `inverse_removed_experts.bin`.
            let del_slabs = inv_doc
                .get("deleted_slabs")
                .and_then(DocValue::as_array)
                .ok_or(CoreError::ArtifactCorrupted(
                    "self_contained inverse_patch.json missing deleted_slabs",
                ))?;
            let mut rf = File::open(&removed_path)
                .map_err(|e| CoreError::IoError(format!("open {}: {e}", removed_path.display())))?;
            for rec in del_slabs {
                let slab_bytes = rec.get("slab_bytes").and_then(DocValue::as_usize).ok_or(
                    CoreError::ArtifactCorrupted("deleted_slabs missing slab_bytes"),
                )?;
                let entries = rec
                    .get("deleted_experts")
                    .and_then(DocValue::as_array)
                    .ok_or(CoreError::ArtifactCorrupted(
                        "deleted_slabs missing deleted_experts",
                    ))?;
                let mut buf = vec![0_u8; slab_bytes];
                for de in entries {
                    let off = de
                        .get("payload_offset")
                        .and_then(DocValue::as_usize)
                        .ok_or(CoreError::ArtifactCorrupted(
                            "deleted_experts missing payload_offset",
                        ))? as u64;
                    let sha = de.get("sha256_hex").and_then(DocValue::as_str).ok_or(
                        CoreError::ArtifactCorrupted("deleted_experts missing sha256_hex"),
                    )?;
                    let end = off
                        .checked_add(slab_bytes as u64)
                        .ok_or(CoreError::InvalidLayout("deleted slab offset overflow"))?;
                    if end > removed_bytes {
                        return Err(CoreError::ArtifactCorrupted(
                            "deleted slab extends past inverse_removed_experts.bin",
                        ));
                    }
                    rf.seek(SeekFrom::Start(off))
                        .map_err(|e| CoreError::IoError(e.to_string()))?;
                    rf.read_exact(&mut buf)
                        .map_err(|e| CoreError::IoError(e.to_string()))?;
                    if sha256_hex(&buf) != sha {
                        return Err(CoreError::ArtifactCorrupted(
                            "deleted slab payload SHA-256 mismatch in inverse_removed_experts.bin",
                        ));
                    }
                }
            }
            Ok(InversePatchVerification {
                inverse_patch_sha256: Some(actual_sha),
                removed_weights_sha256: Some(actual_removed_sha),
                reversible: true,
                reversibility_verified: true,
                reversibility_status: "verified_self_contained",
            })
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
#[path = "component_cli_tests.rs"]
mod tests;

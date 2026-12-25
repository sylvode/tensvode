//! `tv component {profile,select,extract,materialize}` & bundle verification CLI (`A2`, `A3.10`,
//! `TV-01`, `TV-03`, `TV-05`, `TV-15`, `TV-20`).
//!
//! Routes every planning & validation check through `tensvode_engine_sdk::diy_actions` so SDK,
//! CLI, and HTTP `/v1/components/plans` produce identical canonical `semantic_digest` values,
//! readiness gates, and structured error codes.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_engine_builder::{
    ArtifactReadiness, DomainStatus, ExpertLayerMask, FamilyAutoAdaptReport, Qwen4ExpGgufEngine,
    Qwen4MemoryMode, StreamingDomainProfiler, auto_adapt_model_path, inspect_artifact_strict,
    inspect_model_path, is_inkling2_loop_gguf, is_qwen4exp_gguf, preflight_qwen4_gguf_strict,
    validate_qwen4_trace_counts,
};
use tensvode_engine_plan::verify_graph;
use tensvode_engine_sdk::{DiyActionEngine, DiyActionKind, DiyActionRequest};
use tensvode_model_ir::{
    BackendTarget, ComponentCutValidator, ComponentMode, CutSpec, EnvSnapshot, InverseMode,
    RightsChain, canonical_doc_sha256, content_sha256_with_sidecar, sha256_hex,
};

#[path = "component_bundle_verify.rs"]
pub(crate) mod bundle_verify;
pub use bundle_verify::verify_materialized_component_bundle;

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
    InputArtifactIdentity, OutputAliasGuard, SourceLicenseInfo, StagedDirGuard,
    ValidatedParentSelection, capabilities_for_family_format, discover_routed_moe_layers,
    extract_real_source_license, parse_expected_routed_layers_array,
    require_production_observed_provenance, validate_selection_against_parent_gguf,
    verify_component_manifest_binding, write_bytes_synced,
};
pub use crate::component_txn::{run_compose_apply, run_compose_undo};

/// Dispatches `tv component <profile|select|extract|materialize|verify|run|reconstruct> ...`.
pub fn execute_tv_component(args: &[String]) -> CoreResult<String> {
    let sub = args.get(2).map(String::as_str).unwrap_or("help");
    match sub {
        "profile" => run_component_profile(args),
        "select" => run_component_select(args),
        "extract" => run_component_extract(args),
        "materialize" => run_component_materialize(args),
        "verify" => crate::jam_component_cli::run_component_verify(args),
        "run" => crate::jam_component_cli::run_component_run(args),
        "reconstruct" => run_component_reconstruct(args),
        _ => Err(CoreError::Config(
            "tv component requires subcommand: profile | select | extract | materialize | verify | run | reconstruct",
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

    // TV-01: Guard output path against input model, split file, symlinks, hardlinks, and
    // writing inside an input model directory BEFORE reading/opening any output file!
    let input_path = Path::new(input);
    let mut alias_guard = OutputAliasGuard::new();
    alias_guard.add_input_path(input_path)?;
    alias_guard.add_input_path(Path::new(split_path))?;
    alias_guard.guard_output_file(Path::new(out_path))?;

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

    let (readiness, parent_digest, parent_bytes, missing) = inspect_for_diy(input)?;
    let is_qwen4 = is_qwen4exp_gguf(input_path);
    let is_inkling2 = is_inkling2_loop_gguf(input_path);

    if is_inkling2 {
        return crate::component_inkling2::run_inkling2_moe_profile(
            input,
            split_path,
            &split_doc,
            &data_domain,
            &declared_domains,
            readiness,
            parent_digest,
            parent_bytes,
            missing,
            out_path,
        );
    }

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
    let expected_routed_layers = discover_routed_moe_layers(input_path)?;
    for domain in &sampled_domains {
        let observed_layers = expected_routed_layers
            .iter()
            .filter(|&&l| shard.profiles.contains_key(&(l, domain.clone())))
            .count();
        validate_qwen4_trace_counts(
            expected_routed_layers.len(),
            observed_layers,
            observed_layers,
        )?;
    }

    // Serialize deterministic JSON profile including unknown unsampled domains explicitly.
    // Unmeasured per-expert device latency is explicitly `null` (never fabricated constants!).
    let mut layer_entries = Vec::new();
    for &layer in &expected_routed_layers {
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
        "expected_routed_layers".to_string(),
        DocValue::Array(
            expected_routed_layers
                .iter()
                .map(|&l| DocValue::Int(l as i64))
                .collect(),
        ),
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
    let mut router_layers: Vec<usize> = if adapt.detected_router_layers.is_empty() {
        (0..adapt.num_layers).collect()
    } else {
        adapt.detected_router_layers.clone()
    };
    router_layers.sort_unstable();
    router_layers.dedup();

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
        "expected_routed_layers".to_string(),
        DocValue::Array(
            router_layers
                .iter()
                .map(|&l| DocValue::Int(l as i64))
                .collect(),
        ),
    );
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

    // TV-01: Guard output path against profile/constraints inputs and symlink/hardlink aliases.
    let mut alias_guard = OutputAliasGuard::new();
    alias_guard.add_input_path(Path::new(profile_path))?;
    alias_guard.add_input_path(Path::new(constraints_path))?;
    alias_guard.guard_output_file(Path::new(out_path))?;

    let prof_doc = parse_json_doc(
        &fs::read_to_string(profile_path)
            .map_err(|e| CoreError::IoError(format!("read profile {profile_path}: {e}")))?,
    )?;
    let con_doc =
        parse_json_doc(&fs::read_to_string(constraints_path).map_err(|e| {
            CoreError::IoError(format!("read constraints {constraints_path}: {e}"))
        })?)?;

    // TV-20: Strictly reject synthetic_demo AND legacy/unverified profiles (missing provenance or
    // production_eligible != true default to read-only and cannot enter production select!).
    require_production_observed_provenance(&prof_doc, "profile")?;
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

    // TV-20: Determine the complete expected routed layer set and verify EVERY expected layer
    // appears EXACTLY ONCE per observed domain (NEVER silently synthesizing [0,1,2,3]!).
    let expected_routed_layers: Vec<usize> = if let Some(erl_val) =
        prof_doc.get("expected_routed_layers")
    {
        let parsed_erl = parse_expected_routed_layers_array(erl_val)?;
        let is_qwen4_prof = prof_doc
            .get("family")
            .or_else(|| prof_doc.get("architecture"))
            .and_then(DocValue::as_str)
            .is_some_and(|s| s.eq_ignore_ascii_case("qwen4exp"));
        if is_qwen4_prof {
            let erl_set: BTreeSet<usize> = parsed_erl.iter().copied().collect();
            for l in 0..main_layers {
                if !erl_set.contains(&l) {
                    return Err(CoreError::ArtifactVerify(
                        "PROFILE_LAYER_MISSING: expected_routed_layers omits a main layer declared by main_layers",
                    ));
                }
            }
        }
        parsed_erl
    } else {
        (0..main_layers).collect()
    };
    let expected_layer_set: BTreeSet<usize> = expected_routed_layers.iter().copied().collect();

    // Aggregate per-layer expert scores across observed domains only (rejecting synthetic,
    // missing, unknown, or duplicate layer rows).
    let mut layer_scores: BTreeMap<usize, BTreeMap<usize, f64>> = BTreeMap::new();
    for &l in &expected_routed_layers {
        let mut m = BTreeMap::new();
        for e in 0..e_original {
            m.insert(e, 0.0_f64);
        }
        layer_scores.insert(l, m);
    }
    let mut observed_layers = BTreeSet::new();
    let mut seen_domain_layers: BTreeSet<(String, usize)> = BTreeSet::new();
    let mut observed_layers_by_domain: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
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
        let layer =
            p.get("layer")
                .and_then(DocValue::as_usize)
                .ok_or(CoreError::ArtifactVerify(
                    "PROFILE_LAYER_INVALID: profile row missing valid layer",
                ))?;
        if !expected_layer_set.contains(&layer) {
            return Err(CoreError::ArtifactVerify(
                "PROFILE_LAYER_UNKNOWN: profile row references unexpected layer outside expected_routed_layers",
            ));
        }
        let domain = p
            .get("domain")
            .and_then(DocValue::as_str)
            .unwrap_or("default")
            .to_string();
        if !seen_domain_layers.insert((domain.clone(), layer)) {
            return Err(CoreError::ArtifactVerify(
                "PROFILE_LAYER_DUPLICATE: duplicate profile row for the same (domain, layer)",
            ));
        }
        if row_status != "observed" {
            continue;
        }
        let valid_tokens = p
            .get("valid_tokens")
            .and_then(DocValue::as_usize)
            .unwrap_or(0);
        if valid_tokens == 0 {
            return Err(CoreError::ArtifactVerify(
                "PROFILE_LAYER_EMPTY: observed profile row has valid_tokens == 0",
            ));
        }
        let exps = p
            .get("experts")
            .and_then(DocValue::as_table)
            .filter(|t| !t.is_empty())
            .ok_or(CoreError::ArtifactVerify(
                "PROFILE_LAYER_EMPTY: observed profile row has empty experts table",
            ))?;
        observed_layers.insert(layer);
        observed_layers_by_domain
            .entry(domain)
            .or_default()
            .insert(layer);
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
    if observed_layers.is_empty() {
        return Err(CoreError::ArtifactVerify(
            "PROFILE_EMPTY: profile has zero observed routing layers",
        ));
    }
    if observed_layers != expected_layer_set {
        return Err(CoreError::ArtifactVerify(
            "PROFILE_LAYER_MISSING: observed profile is missing one or more expected routed layers",
        ));
    }
    for dom_layers in observed_layers_by_domain.values() {
        if *dom_layers != expected_layer_set {
            return Err(CoreError::ArtifactVerify(
                "PROFILE_LAYER_MISSING: observed domain profile does not cover every expected routed layer",
            ));
        }
    }

    let protected_set: BTreeSet<usize> = protected.iter().copied().collect();
    let mut per_layer_out = BTreeMap::new();
    for &layer in &expected_routed_layers {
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
    out.insert(
        "expected_routed_layers".to_string(),
        DocValue::Array(
            expected_routed_layers
                .iter()
                .map(|&l| DocValue::Int(l as i64))
                .collect(),
        ),
    );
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
        "provenance".to_string(),
        DocValue::Str("observed_stateful_forward".to_string()),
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

struct BuiltComponentManifest {
    component_id: String,
    cut_digest: String,
    cut_id: String,
    license: SourceLicenseInfo,
    manifest_sha256: String,
    manifest_json: String,
    parent_graph_digest: String,
    payload_sha256: String,
    standalone: bool,
}

fn build_component_manifest_for_selection(
    input: &str,
    validated: &ValidatedParentSelection,
    inverse_mode: ComponentInverseMode,
) -> CoreResult<BuiltComponentManifest> {
    let input_path = Path::new(input);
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
    Ok(BuiltComponentManifest {
        component_id,
        cut_digest,
        cut_id: manifest.cut_id,
        license,
        manifest_sha256,
        manifest_json,
        parent_graph_digest: manifest.parent_graph_digest,
        payload_sha256: manifest.payload_sha256,
        standalone: manifest.standalone,
    })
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

    // TV-01: Guard output path against parent & selection overlap AND non-empty dir BEFORE writes.
    let mut input_identity = InputArtifactIdentity::collect(input_path)?;
    input_identity.add_input_path(Path::new(selection_path))?;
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

    // TV-05: Build real source-license-bound component manifest.
    let built = build_component_manifest_for_selection(input, &validated, inverse_mode)?;

    // Stage and atomically publish extracted bundle (`TV-01`).
    let stage = StagedDirGuard::create_sibling(out_p)?;
    write_json_file(
        &stage.path().join("component_manifest.json"),
        &built.manifest_json,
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
    summary.insert(
        "component_id".to_string(),
        DocValue::Str(built.component_id),
    );
    summary.insert("cut_digest".to_string(), DocValue::Str(built.cut_digest));
    summary.insert("cut_id".to_string(), DocValue::Str(built.cut_id));
    summary.insert(
        "inverse_mode".to_string(),
        DocValue::Str(inverse_mode.as_str().to_string()),
    );
    summary.insert(
        "license".to_string(),
        DocValue::Str(built.license.license_id),
    );
    summary.insert(
        "license_verified".to_string(),
        DocValue::Bool(built.license.license_verified),
    );
    summary.insert(
        "manifest_sha256".to_string(),
        DocValue::Str(built.manifest_sha256),
    );
    summary.insert(
        "parent_artifact_sha256".to_string(),
        DocValue::Str(validated.parent_digest),
    );
    summary.insert(
        "parent_graph_digest".to_string(),
        DocValue::Str(built.parent_graph_digest),
    );
    summary.insert(
        "payload_sha256".to_string(),
        DocValue::Str(built.payload_sha256),
    );
    summary.insert(
        "selection_sha256".to_string(),
        DocValue::Str(validated.selection_sha256),
    );
    summary.insert("standalone".to_string(), DocValue::Bool(built.standalone));
    summary.insert("status".to_string(), DocValue::Str("extracted".to_string()));
    summary.insert(
        "target_experts".to_string(),
        DocValue::Int(validated.target_experts as i64),
    );
    Ok(DocValue::Table(summary).to_canonical_json())
}

/// `tv component reconstruct --bundle <dir> --out <path>`
fn run_component_reconstruct(args: &[String]) -> CoreResult<String> {
    let bundle_dir = flag_val(args, "--bundle")
        .or_else(|| flag_val(args, "--input"))
        .ok_or(CoreError::Config(
            "tv component reconstruct requires --bundle <dir> (or --input <dir>)",
        ))?;
    if Path::new(bundle_dir).join("predictor.json").is_file() {
        return crate::jam_component_cli::run_jam_component_reconstruct(
            args,
            Path::new(bundle_dir),
        );
    }
    let out_path = flag_val(args, "--out").ok_or(CoreError::Config(
        "tv component reconstruct requires --out <path>",
    ))?;
    let summary =
        reconstruct_parent_from_self_contained_patch(Path::new(bundle_dir), Path::new(out_path))?;
    let mut shard_tbl = BTreeMap::new();
    for (k, v) in summary.shard_sha256s {
        shard_tbl.insert(k, DocValue::Str(v));
    }
    let mut out = BTreeMap::new();
    out.insert(
        "file_bytes_exact_match".to_string(),
        DocValue::Bool(summary.file_bytes_exact_match),
    );
    out.insert(
        "orig_expert_count".to_string(),
        DocValue::Int(summary.orig_expert_count as i64),
    );
    out.insert(
        "output_path".to_string(),
        DocValue::Str(summary.output_path.to_string_lossy().into_owned()),
    );
    out.insert(
        "reconstructed_parent_digest".to_string(),
        DocValue::Str(summary.reconstructed_parent_digest),
    );
    out.insert(
        "reconstructed_tensor_payload_sha256".to_string(),
        DocValue::Str(summary.reconstructed_tensor_payload_sha256),
    );
    out.insert("shard_sha256s".to_string(), DocValue::Table(shard_tbl));
    out.insert(
        "shards_reconstructed".to_string(),
        DocValue::Int(summary.shards_reconstructed as i64),
    );
    out.insert(
        "status".to_string(),
        DocValue::Str("reconstructed".to_string()),
    );
    out.insert(
        "strict_reload_verified".to_string(),
        DocValue::Bool(summary.strict_reload_verified),
    );
    out.insert(
        "tensor_payload_exact_match".to_string(),
        DocValue::Bool(summary.tensor_payload_exact_match),
    );
    Ok(DocValue::Table(out).to_canonical_json())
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
    if crate::jam_component_cli::is_jam_component_selector(comp_dir) {
        return crate::jam_component_cli::run_jam_component_materialize(args, input, out_dir);
    }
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

    let is_qwen4 = is_qwen4exp_gguf(input_path);
    let is_inkling2 = is_inkling2_loop_gguf(input_path);
    if !is_qwen4 && !is_inkling2 {
        return Err(CoreError::Unsupported(
            "physical MoE materialize currently supports verified Qwen4 and Inkling2 GGUF artifacts",
        ));
    }

    // TV-01: Check input identity, output overlap, AND non-empty dir BEFORE opening any file!
    let mut input_identity = InputArtifactIdentity::collect(input_path)?;
    input_identity.add_input_path(&surgery_path)?;
    if let Some(cd) = comp_dir {
        input_identity.add_input_path(Path::new(cd))?;
    }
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

    let surgery_map_json = sel_doc.to_canonical_json();
    let surgery_map_sha256 = sha256_hex(surgery_map_json.as_bytes());

    let component_manifest_json = if let Some(cd) = comp_dir {
        let cm_src = Path::new(cd).join("component_manifest.json");
        if !cm_src.is_file() {
            return Err(CoreError::ArtifactCorrupted(
                "COMPONENT_MANIFEST_MISSING: --component directory is missing component_manifest.json",
            ));
        }
        let raw = fs::read_to_string(&cm_src)
            .map_err(|e| CoreError::IoError(format!("read {}: {e}", cm_src.display())))?;
        let cm_doc = parse_json_doc(&raw)?;
        verify_component_manifest_binding(&cm_doc, &validated, Some(inverse_mode))?;
        raw
    } else {
        let built = build_component_manifest_for_selection(input, &validated, inverse_mode)?;
        built.manifest_json
    };
    let component_manifest_sha256 = sha256_hex(component_manifest_json.as_bytes());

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
        &surgery_map_sha256,
        &component_manifest_sha256,
        inverse_mode,
        write_byte_fault_limit,
    )?;

    write_json_file(
        &stage.path().join("component_manifest.json"),
        &component_manifest_json,
    )?;
    write_json_file(&stage.path().join("surgery_map.json"), &surgery_map_json)?;

    // TV-01, TV-05 & TV-15: Reload & verify ENTIRE staged child bundle BEFORE publishing!
    // 1. Verify shard SHA-256 parity + companion manifests + inverse completeness.
    verify_staged_shards_sha256(stage.path())?;
    let staged_manifest_raw = fs::read_to_string(stage.path().join("rewrite_manifest.json"))
        .map_err(|e| CoreError::IoError(format!("read staged rewrite_manifest.json: {e}")))?;
    let staged_manifest_doc = parse_json_doc(&staged_manifest_raw)?;
    let staged_companions = bundle_verify::verify_bundle_companions(
        stage.path(),
        &staged_manifest_doc,
        inverse_mode,
        true,
    )?;
    if inverse_mode != ComponentInverseMode::InferenceOnly {
        let staged_inv_raw = fs::read_to_string(stage.path().join("inverse_patch.json"))
            .map_err(|e| CoreError::IoError(format!("read staged inverse_patch.json: {e}")))?;
        let staged_inv_doc = parse_json_doc(&staged_inv_raw)?;
        let _ = bundle_verify::verify_inverse_patch_completeness(
            stage.path(),
            inverse_mode,
            &staged_companions,
            &staged_inv_doc,
            rewrite_summary.removed_weights_sha256.as_deref(),
        )?;
    }
    // 2. Strict family preflight + logical-mask vs physical-child parity check!
    let new_expert_count = if is_inkling2 {
        crate::component_inkling2::verify_inkling2_staged_child_logical_parity(
            input_path,
            stage.path(),
            &validated.layer_maps,
            validated.target_experts,
        )?;
        validated.target_experts
    } else {
        let child_preflight = preflight_qwen4_gguf_strict(stage.path())?;
        if child_preflight.expert_count != validated.target_experts {
            return Err(CoreError::ArtifactCorrupted(
                "materialized child GGUF expert_count mismatch after reload",
            ));
        }
        verify_staged_child_logical_parity(
            input_path,
            stage.path(),
            &validated.layer_maps,
            child_preflight.vocab_size,
        )?;
        child_preflight.expert_count
    };

    // TV-01: Atomically publish verified staged bundle (rejects non-empty target directories!).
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
        DocValue::Int(new_expert_count as i64),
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

#[cfg(test)]
#[allow(clippy::unwrap_used)]
#[path = "component_cli_tests.rs"]
mod tests;

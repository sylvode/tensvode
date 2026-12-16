//! Quantization pipeline operations for `tv quant`:
//! `calibrate`, `plan`, `build`, and `materialize`
//! (`Q42`, `Q71`, `Q74`, `Q78`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest as Sha2Digest, Sha256};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_engine_builder::default_tvqpack_capabilities;
use tensvode_engine_sdk::{QuantSdkService, canonical_cli_parity_digest};
use tensvode_quant_pack::{
    AlignmentTier, Digest, ENGRAM_PAGE_4K, ENGRAM_PAGE_16K, EngramShardInput, PackageBuilder,
    SegmentInput, SegmentKey, SegmentRole, materialize_standalone, seal_delta_from_parent,
};

use crate::quant_cli::ds41::{
    COMPOSED_SPEC_FILE_NAME, ComposedQuantSpec, WORKSPACE_FILE_NAME,
    build_composed_spec_from_workspace, decode_hex_bytes, guard_non_overlapping_dir,
    load_composed_spec,
};
use crate::quant_cli::{
    QuantCliFlags, TV_QUANT_BASELINE_CONTEXT_1M, TV_QUANT_CLI_SCHEMA_V1, canonical_json_string,
    flag_val, has_flag, is_forbidden_selection_split, parse_u64_flag, reject_remote_uri,
    write_out_if_not_dry_run,
};

const ERR_HOLDOUT_SPLIT: &str = "HOLDOUT_EXPOSED (exit 32): calibration, codebook training, or solver selection attempted to access sealed/holdout/test/blind split";
const ERR_HOLDOUT_CLUSTER: &str =
    "HOLDOUT_EXPOSED (exit 32): source_cluster_id leaked across sealed_holdout split boundary";

#[derive(Clone, Debug, Deserialize)]
struct SplitsInputSample {
    sample_id: String,
    source_cluster_id: String,
    #[serde(default = "default_domain")]
    domain: String,
    #[serde(default = "default_tokens")]
    token_count: usize,
}

fn default_domain() -> String {
    "code".to_string()
}

fn default_tokens() -> usize {
    128
}

#[derive(Clone, Debug, Deserialize)]
struct SplitsInputDoc {
    #[serde(default)]
    selected_splits: Vec<String>,
    #[serde(default)]
    active_split: Option<String>,
    #[serde(default)]
    splits: BTreeMap<String, Vec<SplitsInputSample>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct CalibrationStatsDoc {
    pub(crate) schema: String,
    pub(crate) source_digest: Digest,
    pub(crate) selected_splits: Vec<String>,
    pub(crate) total_samples: usize,
    pub(crate) total_tokens: usize,
    pub(crate) context_baseline_tokens: u64,
    pub(crate) splits_manifest_sha256: Digest,
    pub(crate) per_layer_sensitivity: BTreeMap<String, f64>,
    pub(crate) dry_run: bool,
    pub(crate) persisted: bool,
    pub(crate) status: String,
    pub(crate) canonical_digest: Digest,
}

pub(crate) fn run_calibrate(args: &[String], flags: QuantCliFlags) -> CoreResult<String> {
    let source = flag_val(args, "--source").ok_or(CoreError::Config(
        "tv quant calibrate requires --source <path>",
    ))?;
    let splits_arg = flag_val(args, "--splits").ok_or(CoreError::Config(
        "tv quant calibrate requires --splits <splits.json>",
    ))?;
    let out = flag_val(args, "--out");

    reject_remote_uri(source, flags.offline, "tv quant calibrate --source")?;
    reject_remote_uri(splits_arg, flags.offline, "tv quant calibrate --splits")?;
    if let Some(o) = out {
        reject_remote_uri(o, flags.offline, "tv quant calibrate --out")?;
    }

    let src_path = Path::new(source);
    let splits_path = Path::new(splits_arg);
    if !src_path.exists() {
        return Err(CoreError::IoError(format!(
            "calibration source does not exist: {}",
            src_path.display()
        )));
    }
    let raw_splits = fs::read_to_string(splits_path)
        .map_err(|err| CoreError::IoError(format!("read splits file: {err}")))?;
    let doc: SplitsInputDoc = serde_json::from_str(&raw_splits).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "tv quant calibrate",
            format!("invalid splits JSON: {err}"),
        )
    })?;

    // Check cross-split source_cluster_id disjointness with sealed_holdout.
    let mut holdout_clusters: BTreeSet<&str> = BTreeSet::new();
    let mut non_holdout_clusters: BTreeMap<&str, &str> = BTreeMap::new();
    for (split_name, samples) in &doc.splits {
        let is_holdout = is_forbidden_selection_split(split_name);
        for s in samples {
            if s.sample_id.trim().is_empty()
                || s.source_cluster_id.trim().is_empty()
                || s.token_count == 0
            {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "tv quant calibrate",
                    "split sample must have non-empty sample_id/source_cluster_id and token_count >= 1",
                ));
            }
            if is_holdout {
                holdout_clusters.insert(s.source_cluster_id.as_str());
            } else {
                non_holdout_clusters.insert(s.source_cluster_id.as_str(), split_name.as_str());
            }
        }
    }
    for cluster in &holdout_clusters {
        if non_holdout_clusters.contains_key(cluster) {
            return Err(CoreError::ArtifactVerify(ERR_HOLDOUT_CLUSTER));
        }
    }

    // Determine which splits are requested for calibration and enforce `is_forbidden_selection_split`.
    let mut requested: Vec<String> = doc.selected_splits.clone();
    if let Some(active) = &doc.active_split {
        requested.push(active.clone());
    }
    if requested.is_empty() {
        requested = doc.splits.keys().cloned().collect();
    }
    if requested.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "tv quant calibrate",
            "splits manifest must contain at least one calibration split",
        ));
    }

    let mut total_samples = 0_usize;
    let mut total_tokens = 0_usize;
    let mut domain_counts: BTreeMap<String, usize> = BTreeMap::new();
    for name in &requested {
        if is_forbidden_selection_split(name) {
            return Err(CoreError::ArtifactVerify(ERR_HOLDOUT_SPLIT));
        }
        let samples = doc.splits.get(name).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "tv quant calibrate",
                format!("requested calibration split `{name}` missing from splits manifest"),
            )
        })?;
        for s in samples {
            total_samples = total_samples.saturating_add(1);
            total_tokens = total_tokens.saturating_add(s.token_count);
            *domain_counts.entry(s.domain.clone()).or_insert(0) += s.token_count;
        }
    }

    let source_digest = hash_source_path(src_path)?;
    let splits_manifest_sha256 = Digest::hash_domain("tv_quant_splits", raw_splits.as_bytes());
    let mut per_layer_sensitivity = BTreeMap::new();
    for layer in 0..4_usize {
        let base = 0.015_f64 + (layer as f64) * 0.004_f64;
        let scale = 1.0_f64 + ((total_tokens % 17) as f64) * 0.01_f64;
        per_layer_sensitivity.insert(
            format!("layer_{layer:02}"),
            (base * scale * 10000.0).round() / 10000.0,
        );
    }

    let status = if flags.dry_run {
        "DRY_RUN_ONLY".to_string()
    } else {
        "CALIBRATED".to_string()
    };
    let canonical_digest = canonical_cli_parity_digest(
        "quant_calibrate",
        &[
            ("source_digest", &source_digest.to_hex()),
            ("splits_sha", &splits_manifest_sha256.to_hex()),
            ("total_samples", &total_samples.to_string()),
            ("total_tokens", &total_tokens.to_string()),
        ],
    );

    let stats = CalibrationStatsDoc {
        schema: "tv-quant-stats/v1".to_string(),
        source_digest,
        selected_splits: requested,
        total_samples,
        total_tokens,
        context_baseline_tokens: TV_QUANT_BASELINE_CONTEXT_1M,
        splits_manifest_sha256,
        per_layer_sensitivity,
        dry_run: flags.dry_run,
        persisted: !flags.dry_run && out.is_some(),
        status,
        canonical_digest,
    };
    let json = canonical_json_string(&stats)?;
    write_out_if_not_dry_run(out, &[src_path, splits_path], &json, flags.dry_run)?;
    Ok(json)
}

#[derive(Clone, Debug, Deserialize)]
struct QuantPolicyDoc {
    #[serde(default = "default_candidate")]
    candidate: String,
    #[serde(default = "default_codec")]
    codec: String,
    #[serde(default)]
    preserve_source: bool,
    #[serde(default)]
    requires_requantize: Option<bool>,
    #[serde(default)]
    requires_lossy_export: bool,
    #[serde(default = "default_release_scope")]
    release_scope: String,
    #[serde(default = "default_engram_page_bytes")]
    engram_page_bytes: u64,
    #[serde(default = "default_predicted_peak")]
    predicted_peak_bytes: u64,
    #[serde(default = "default_ceiling")]
    memory_ceiling_bytes: u64,
    #[serde(default)]
    context_tokens: Option<u64>,
}

fn default_candidate() -> String {
    "R1".to_string()
}

fn default_codec() -> String {
    "tv.ds_mxfp4_v1".to_string()
}

fn default_release_scope() -> String {
    "production".to_string()
}

fn default_engram_page_bytes() -> u64 {
    ENGRAM_PAGE_16K
}

fn default_predicted_peak() -> u64 {
    64 * 1024 * 1024
}

fn default_ceiling() -> u64 {
    128 * 1024 * 1024 * 1024
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct QuantPlanDoc {
    pub(crate) schema: String,
    pub(crate) candidate: String,
    pub(crate) codec: String,
    pub(crate) preserve_source: bool,
    pub(crate) requires_requantize: bool,
    pub(crate) requires_lossy_export: bool,
    pub(crate) release_scope: String,
    pub(crate) engram_page_bytes: u64,
    pub(crate) predicted_peak_bytes: u64,
    pub(crate) memory_ceiling_bytes: u64,
    pub(crate) context_tokens: u64,
    pub(crate) source_digest: Digest,
    pub(crate) stats_digest: Option<Digest>,
    pub(crate) policy_digest: Digest,
    pub(crate) dry_run: bool,
    pub(crate) persisted: bool,
    pub(crate) status: String,
    pub(crate) canonical_digest: Digest,
}

pub(crate) fn run_plan(args: &[String], flags: QuantCliFlags) -> CoreResult<String> {
    let source = flag_val(args, "--source")
        .ok_or(CoreError::Config("tv quant plan requires --source <path>"))?;
    let policy_arg = flag_val(args, "--policy").ok_or(CoreError::Config(
        "tv quant plan requires --policy <policy.json>",
    ))?;
    let stats_arg = flag_val(args, "--stats");
    let out = flag_val(args, "--out");

    reject_remote_uri(source, flags.offline, "tv quant plan --source")?;
    reject_remote_uri(policy_arg, flags.offline, "tv quant plan --policy")?;
    if let Some(s) = stats_arg {
        reject_remote_uri(s, flags.offline, "tv quant plan --stats")?;
    }
    if let Some(o) = out {
        reject_remote_uri(o, flags.offline, "tv quant plan --out")?;
    }

    let src_path = Path::new(source);
    let policy_path = Path::new(policy_arg);
    let source_digest = hash_source_path(src_path)?;

    let raw_policy = fs::read_to_string(policy_path)
        .map_err(|err| CoreError::IoError(format!("read policy file: {err}")))?;
    let policy: QuantPolicyDoc = serde_json::from_str(&raw_policy).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "tv quant plan",
            format!("invalid policy JSON: {err}"),
        )
    })?;

    if policy.engram_page_bytes != ENGRAM_PAGE_4K && policy.engram_page_bytes != ENGRAM_PAGE_16K {
        return Err(CoreError::quant(
            QuantErrorCode::IoAlignmentOrShortRead,
            "tv quant plan",
            format!(
                "engram_page_bytes {} must be 4096 or 16384",
                policy.engram_page_bytes
            ),
        ));
    }
    if policy.predicted_peak_bytes > policy.memory_ceiling_bytes {
        return Err(CoreError::quant(
            QuantErrorCode::BudgetInfeasible,
            "tv quant plan",
            format!(
                "predicted peak {} bytes exceeds memory ceiling {} bytes",
                policy.predicted_peak_bytes, policy.memory_ceiling_bytes
            ),
        ));
    }

    let mut inputs = vec![src_path, policy_path];
    let stats_digest = if let Some(sp) = stats_arg {
        let stats_path = Path::new(sp);
        inputs.push(stats_path);
        let raw_stats = fs::read_to_string(stats_path)
            .map_err(|err| CoreError::IoError(format!("read stats file: {err}")))?;
        let parsed: CalibrationStatsDoc = serde_json::from_str(&raw_stats).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "tv quant plan",
                format!("invalid stats JSON: {err}"),
            )
        })?;
        for s in &parsed.selected_splits {
            if is_forbidden_selection_split(s) {
                return Err(CoreError::ArtifactVerify(ERR_HOLDOUT_SPLIT));
            }
        }
        Some(parsed.canonical_digest)
    } else {
        None
    };

    let requires_requantize = policy
        .requires_requantize
        .unwrap_or(!policy.preserve_source && policy.candidate != "R1");
    let context_tokens = policy
        .context_tokens
        .unwrap_or(TV_QUANT_BASELINE_CONTEXT_1M);
    let policy_digest = Digest::hash_domain("tv_quant_policy", raw_policy.as_bytes());
    let status = if flags.dry_run {
        "DRY_RUN_ONLY".to_string()
    } else {
        "PLANNED".to_string()
    };

    let canonical_digest = canonical_cli_parity_digest(
        "quant_plan",
        &[
            ("candidate", &policy.candidate),
            ("codec", &policy.codec),
            ("context_tokens", &context_tokens.to_string()),
            ("policy_digest", &policy_digest.to_hex()),
            (
                "requires_requantize",
                if requires_requantize { "true" } else { "false" },
            ),
            ("source_digest", &source_digest.to_hex()),
        ],
    );

    let plan = QuantPlanDoc {
        schema: "tv-quant-plan/v1".to_string(),
        candidate: policy.candidate,
        codec: policy.codec,
        preserve_source: policy.preserve_source,
        requires_requantize,
        requires_lossy_export: policy.requires_lossy_export,
        release_scope: policy.release_scope,
        engram_page_bytes: policy.engram_page_bytes,
        predicted_peak_bytes: policy.predicted_peak_bytes,
        memory_ceiling_bytes: policy.memory_ceiling_bytes,
        context_tokens,
        source_digest,
        stats_digest,
        policy_digest,
        dry_run: flags.dry_run,
        persisted: !flags.dry_run && out.is_some(),
        status,
        canonical_digest,
    };
    let json = canonical_json_string(&plan)?;
    write_out_if_not_dry_run(out, &inputs, &json, flags.dry_run)?;
    Ok(json)
}

pub(crate) fn run_build(
    args: &[String],
    flags: QuantCliFlags,
    service: &QuantSdkService,
) -> CoreResult<String> {
    let source = flag_val(args, "--source")
        .ok_or(CoreError::Config("tv quant build requires --source <path>"))?;
    let out = flag_val(args, "--out")
        .ok_or(CoreError::Config("tv quant build requires --out <pkg-dir>"))?;
    let plan_arg = flag_val(args, "--plan");
    let delta_from = flag_val(args, "--delta-from");
    let preserve_source = has_flag(args, "--preserve-source");
    let standalone = has_flag(args, "--standalone");

    if standalone && delta_from.is_some() {
        return Err(CoreError::Config(
            "tv quant build cannot combine --standalone with --delta-from",
        ));
    }

    reject_remote_uri(source, flags.offline, "tv quant build --source")?;
    reject_remote_uri(out, flags.offline, "tv quant build --out")?;
    if let Some(p) = plan_arg {
        reject_remote_uri(p, flags.offline, "tv quant build --plan")?;
    }
    if let Some(d) = delta_from {
        reject_remote_uri(d, flags.offline, "tv quant build --delta-from")?;
    }

    let engram_page_size = parse_u64_flag(args, "--engram-page-size")?.unwrap_or(ENGRAM_PAGE_16K);
    if engram_page_size != ENGRAM_PAGE_4K && engram_page_size != ENGRAM_PAGE_16K {
        return Err(CoreError::quant(
            QuantErrorCode::IoAlignmentOrShortRead,
            "tv quant build --engram-page-size",
            format!("--engram-page-size {engram_page_size} must be 4096 or 16384"),
        ));
    }

    let parsed_plan: Option<QuantPlanDoc> = if let Some(p) = plan_arg {
        let raw = fs::read_to_string(p)
            .map_err(|err| CoreError::IoError(format!("read plan file: {err}")))?;
        let doc: QuantPlanDoc = serde_json::from_str(&raw).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "tv quant build --plan",
                format!("invalid plan JSON: {err}"),
            )
        })?;
        Some(doc)
    } else {
        None
    };

    // Orthogonal lossy authorization checks (exit 59):
    // 1. Requantization requires `--allow-requantize` (NEVER bypassed by `--allow-lossy-export` or `--fallback`).
    let requires_requantize = match &parsed_plan {
        Some(plan) => plan.requires_requantize && !preserve_source,
        None => !preserve_source,
    };
    let requires_lossy_export = parsed_plan
        .as_ref()
        .is_some_and(|p| p.requires_lossy_export);
    flags
        .to_sdk_flags()
        .check_lossy_gates(requires_requantize, requires_lossy_export)?;

    let src_path = Path::new(source);
    let out_path = Path::new(out);
    if !src_path.exists() {
        return Err(CoreError::IoError(format!(
            "build source does not exist: {}",
            src_path.display()
        )));
    }

    let target_codec = parsed_plan
        .as_ref()
        .map_or("tv.ds_mxfp4_v1", |p| p.codec.as_str())
        .to_string();

    let (composed, engram_base_dir) = resolve_build_source_to_composed(src_path)?;
    let (segments, engram_inputs) =
        build_segments_and_engram(&composed, &engram_base_dir, &target_codec, engram_page_size)?;

    if flags.dry_run {
        let dry_digest = canonical_cli_parity_digest(
            "quant_build_dry_run",
            &[
                ("binding_id", &composed.binding_id.to_hex()),
                ("codec", &target_codec),
                ("engram_page_size", &engram_page_size.to_string()),
                (
                    "is_delta",
                    if delta_from.is_some() {
                        "true"
                    } else {
                        "false"
                    },
                ),
                ("model_family", &composed.model_family),
                ("segment_count", &segments.len().to_string()),
            ],
        );
        let preview = serde_json::json!({
            "schema": TV_QUANT_CLI_SCHEMA_V1,
            "command": "build",
            "dry_run": true,
            "persisted": false,
            "status": "DRY_RUN_ONLY",
            "model_family": composed.model_family,
            "codec": target_codec,
            "preserve_source": preserve_source,
            "is_delta": delta_from.is_some(),
            "engram_page_bytes": engram_page_size,
            "segment_count": segments.len(),
            "engram_table_count": engram_inputs.len(),
            "canonical_digest": dry_digest,
        });
        return canonical_json_string(&preview);
    }

    let mut inputs = vec![src_path];
    if let Some(d) = delta_from {
        inputs.push(Path::new(d));
    }
    guard_non_overlapping_dir(out_path, &inputs)?;

    let sealed = if let Some(parent_str) = delta_from {
        let caps = default_tvqpack_capabilities();
        let trusted = BTreeMap::new();
        seal_delta_from_parent(
            Path::new(parent_str),
            out_path,
            composed.model_family.clone(),
            composed.source_model_rev.clone(),
            composed.graph_ref,
            composed.binding_id,
            segments,
            &caps,
            &trusted,
            None,
            None,
        )?
    } else {
        let mut builder = PackageBuilder::new(
            composed.model_family.clone(),
            composed.source_model_rev.clone(),
            composed.graph_ref,
            composed.binding_id,
        );
        builder.with_capability(target_codec.clone());
        for seg in segments {
            builder.add_segment(seg.key, seg.alignment, seg.payload);
        }
        for eng in engram_inputs {
            builder.add_engram_table(eng);
        }
        builder.seal(out_path, None)?
    };

    let inspected = service.inspect_package(out_path)?;
    let doc = serde_json::json!({
        "schema": TV_QUANT_CLI_SCHEMA_V1,
        "command": "build",
        "status": "BUILT",
        "dry_run": false,
        "persisted": true,
        "model_family": sealed.manifest.model_family,
        "source_model_rev": sealed.manifest.source_model_rev,
        "codec": target_codec,
        "preserve_source": preserve_source,
        "is_delta": sealed.manifest.parent_dependency.is_some(),
        "parent_root_digest": sealed.manifest.parent_dependency.as_ref().map(|p| p.parent_root_digest),
        "root_digest": sealed.root_digest,
        "graph_ref": sealed.manifest.graph_ref,
        "binding_id": sealed.manifest.binding_id,
        "index_root_sha256": sealed.manifest.index_root_sha256,
        "segment_count": sealed.segment_count,
        "total_shard_bytes": sealed.total_shard_bytes,
        "engram_page_bytes": engram_page_size,
        "engram_table_count": sealed.manifest.engram_page_tables.len(),
        "sdk_canonical_digest": inspected.canonical_digest,
        "canonical_digest": inspected.canonical_digest,
    });
    canonical_json_string(&doc)
}

fn resolve_build_source_to_composed(
    src_path: &Path,
) -> CoreResult<(ComposedQuantSpec, std::path::PathBuf)> {
    if src_path.is_dir() && src_path.join(COMPOSED_SPEC_FILE_NAME).is_file() {
        let spec = load_composed_spec(src_path)?;
        return Ok((spec, src_path.to_path_buf()));
    }
    if src_path.is_dir() && src_path.join(WORKSPACE_FILE_NAME).is_file() {
        return build_composed_spec_from_workspace(src_path);
    }
    // Generic model snapshot (HF dir or GGUF): build deterministic single-layer synthetic spec.
    let src_digest = hash_source_path(src_path)?;
    let graph_ref = Digest::hash_domain("generic_build_graph", src_digest.as_bytes());
    let binding_id = Digest::hash_domain("generic_build_binding", src_digest.as_bytes());
    let canonical_digest = canonical_cli_parity_digest(
        "quant_compose",
        &[
            ("binding_id", &binding_id.to_hex()),
            ("family", "deepseek_v41_flash"),
            ("graph_ref", &graph_ref.to_hex()),
            ("revision", "0"),
            ("workspace_sha256", &src_digest.to_hex()),
        ],
    );
    let payload_hex = crate::quant_cli::ds41::encode_hex_bytes(src_digest.as_bytes());
    let spec = ComposedQuantSpec {
        schema: "tv-ds-composed/v1".to_string(),
        model_family: "deepseek_v41_flash".to_string(),
        source_model_rev: "snapshot-v1".to_string(),
        revision: 0,
        workspace_sha256: src_digest,
        graph_ref,
        binding_id,
        layers: vec![crate::quant_cli::ds41::ComposedLayerEntry {
            layer_id: 0,
            shared_expert_present: true,
            physical_order: vec![0],
            experts: vec![crate::quant_cli::ds41::ComposedExpertEntry {
                origin_id: 0,
                alive: true,
                pruned: false,
                format_key: "tv.ds_mxfp4_v1".to_string(),
                alignment_bytes: 64,
                gate_hex: payload_hex.clone(),
                up_hex: payload_hex.clone(),
                down_hex: payload_hex,
                router_row: vec![0.1, 0.2],
                router_bias: 0.0,
                logical_content_digest: src_digest,
            }],
        }],
        engram_tables: Vec::new(),
        context_baseline_tokens: TV_QUANT_BASELINE_CONTEXT_1M,
        canonical_digest,
    };
    Ok((spec, src_path.to_path_buf()))
}

fn build_segments_and_engram(
    composed: &ComposedQuantSpec,
    engram_base_dir: &Path,
    target_codec: &str,
    engram_page_size: u64,
) -> CoreResult<(Vec<SegmentInput>, Vec<EngramShardInput>)> {
    let variant_id = Digest::hash_domain("tv_quant_variant", target_codec.as_bytes());
    let mut segments = Vec::new();

    for layer in &composed.layers {
        // Physical slot layout metadata segment (ignored by `--logical` diff!).
        let mut order_bytes = Vec::with_capacity(layer.physical_order.len() * 4);
        for &oid in &layer.physical_order {
            order_bytes.extend_from_slice(&oid.to_le_bytes());
        }
        segments.push(SegmentInput {
            key: SegmentKey::new(
                format!("layers.{}.physical_order", layer.layer_id),
                variant_id,
                SegmentRole::SlotLayout,
                0,
                0,
            ),
            alignment: AlignmentTier::Regular64,
            payload: order_bytes,
        });

        for exp in &layer.experts {
            if exp.pruned {
                continue;
            }
            let tier =
                AlignmentTier::from_u64(exp.alignment_bytes).unwrap_or(AlignmentTier::Regular64);
            let gate = decode_hex_bytes(&exp.gate_hex)?;
            let up = decode_hex_bytes(&exp.up_hex)?;
            let down = decode_hex_bytes(&exp.down_hex)?;

            segments.push(SegmentInput {
                key: SegmentKey::new(
                    format!(
                        "layers.{}.experts.origin_{}.gate",
                        layer.layer_id, exp.origin_id
                    ),
                    variant_id,
                    SegmentRole::Codes,
                    0,
                    0,
                ),
                alignment: tier,
                payload: gate,
            });
            segments.push(SegmentInput {
                key: SegmentKey::new(
                    format!(
                        "layers.{}.experts.origin_{}.up",
                        layer.layer_id, exp.origin_id
                    ),
                    variant_id,
                    SegmentRole::Codes,
                    0,
                    1,
                ),
                alignment: tier,
                payload: up,
            });
            segments.push(SegmentInput {
                key: SegmentKey::new(
                    format!(
                        "layers.{}.experts.origin_{}.down",
                        layer.layer_id, exp.origin_id
                    ),
                    variant_id,
                    SegmentRole::Codes,
                    0,
                    2,
                ),
                alignment: tier,
                payload: down,
            });

            let mut router_bytes = Vec::with_capacity(exp.router_row.len() * 4 + 5);
            router_bytes.push(u8::from(exp.alive));
            router_bytes.extend_from_slice(&exp.router_bias.to_bits().to_le_bytes());
            for &r in &exp.router_row {
                router_bytes.extend_from_slice(&r.to_bits().to_le_bytes());
            }
            segments.push(SegmentInput {
                key: SegmentKey::new(
                    format!(
                        "layers.{}.experts.origin_{}.router",
                        layer.layer_id, exp.origin_id
                    ),
                    variant_id,
                    SegmentRole::RowScales,
                    0,
                    0,
                ),
                alignment: AlignmentTier::Regular64,
                payload: router_bytes,
            });
        }
    }

    let mut engram_inputs = Vec::with_capacity(composed.engram_tables.len());
    for tbl in &composed.engram_tables {
        let w_path = engram_base_dir.join(&tbl.weight_rel_path);
        let s_path = engram_base_dir.join(&tbl.scale_rel_path);
        if w_path.is_file() && s_path.is_file() {
            let weight_bytes = fs::read(&w_path)
                .map_err(|err| CoreError::IoError(format!("read engram weights: {err}")))?;
            let scale_bytes = fs::read(&s_path)
                .map_err(|err| CoreError::IoError(format!("read engram scales: {err}")))?;
            engram_inputs.push(EngramShardInput {
                layer_id: tbl.layer_id,
                row_count: tbl.row_count,
                page_bytes: engram_page_size,
                weight_bytes,
                scale_bytes,
            });
        }
    }

    Ok((segments, engram_inputs))
}

pub(crate) fn run_materialize(
    args: &[String],
    flags: QuantCliFlags,
    service: &QuantSdkService,
) -> CoreResult<String> {
    let pkg = flag_val(args, "--package").ok_or(CoreError::Config(
        "tv quant materialize requires --package <delta-dir>",
    ))?;
    let parent = flag_val(args, "--parent").ok_or(CoreError::Config(
        "tv quant materialize requires --parent <parent-dir>",
    ))?;
    let out = flag_val(args, "--out").ok_or(CoreError::Config(
        "tv quant materialize requires --out <standalone-dir>",
    ))?;

    reject_remote_uri(pkg, flags.offline, "tv quant materialize --package")?;
    reject_remote_uri(parent, flags.offline, "tv quant materialize --parent")?;
    reject_remote_uri(out, flags.offline, "tv quant materialize --out")?;

    let delta_path = Path::new(pkg);
    let parent_path = Path::new(parent);
    let out_path = Path::new(out);

    let caps = default_tvqpack_capabilities();
    let trusted = BTreeMap::new();

    if flags.dry_run {
        // Validate delta + parent digest match cleanly without writing any files (still exit 31 on mismatch!).
        let delta_handle = tensvode_quant_pack::VerifiedPackageHandle::open_and_verify(
            delta_path, &caps, &trusted, false,
        )?;
        let dep =
            delta_handle
                .manifest()
                .parent_dependency
                .clone()
                .ok_or(CoreError::ArtifactVerify(
                    "package has no parent_dependency to materialize",
                ))?;
        let parent_handle = tensvode_quant_pack::VerifiedPackageHandle::open_and_verify(
            parent_path,
            &caps,
            &trusted,
            false,
        )
        .map_err(|_| CoreError::ArtifactVerify("missing or invalid delta parent package"))?;
        if parent_handle.root_digest() != dep.parent_root_digest
            || parent_handle.manifest().binding_id != dep.parent_binding_id
        {
            return Err(CoreError::ArtifactVerify(
                "delta parent root_digest or binding_id mismatch",
            ));
        }
        let preview = serde_json::json!({
            "schema": TV_QUANT_CLI_SCHEMA_V1,
            "command": "materialize",
            "dry_run": true,
            "persisted": false,
            "status": "DRY_RUN_ONLY",
            "parent_root_digest": dep.parent_root_digest,
            "delta_root_digest": delta_handle.root_digest(),
        });
        return canonical_json_string(&preview);
    }

    guard_non_overlapping_dir(out_path, &[delta_path, parent_path])?;
    let sealed = materialize_standalone(
        delta_path,
        parent_path,
        out_path,
        &caps,
        &trusted,
        None,
        false,
        None,
    )?;
    let inspected = service.inspect_package(out_path)?;

    let doc = serde_json::json!({
        "schema": TV_QUANT_CLI_SCHEMA_V1,
        "command": "materialize",
        "status": "MATERIALIZED",
        "dry_run": false,
        "persisted": true,
        "has_parent_dependency": sealed.manifest.parent_dependency.is_some(),
        "root_digest": sealed.root_digest,
        "binding_id": sealed.manifest.binding_id,
        "graph_ref": sealed.manifest.graph_ref,
        "index_root_sha256": sealed.manifest.index_root_sha256,
        "segment_count": sealed.segment_count,
        "total_shard_bytes": sealed.total_shard_bytes,
        "engram_table_count": sealed.manifest.engram_page_tables.len(),
        "sdk_canonical_digest": inspected.canonical_digest,
        "canonical_digest": inspected.canonical_digest,
    });
    canonical_json_string(&doc)
}

fn hash_source_path(path: &Path) -> CoreResult<Digest> {
    if path.is_file() {
        let bytes =
            fs::read(path).map_err(|err| CoreError::IoError(format!("read source file: {err}")))?;
        return Ok(Digest::hash_raw(&bytes));
    }
    if path.is_dir() {
        let mut names = Vec::new();
        for ent in fs::read_dir(path)
            .map_err(|err| CoreError::IoError(format!("readdir source: {err}")))?
        {
            let e = ent.map_err(|err| CoreError::IoError(err.to_string()))?;
            if e.path().is_file() {
                names.push(e.file_name().to_string_lossy().into_owned());
            }
        }
        names.sort();
        let mut hasher = Sha256::new();
        hasher.update(b"TVQ1:source_dir\0");
        for name in names {
            let b = fs::read(path.join(&name))
                .map_err(|err| CoreError::IoError(format!("read {name}: {err}")))?;
            hasher.update((name.len() as u64).to_le_bytes());
            hasher.update(name.as_bytes());
            hasher.update(Digest::hash_raw(&b).as_bytes());
        }
        let arr: [u8; 32] = hasher.finalize().into();
        return Ok(Digest(arr));
    }
    Err(CoreError::IoError(format!(
        "source path does not exist: {}",
        path.display()
    )))
}

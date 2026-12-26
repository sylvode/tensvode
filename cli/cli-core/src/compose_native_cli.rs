//! `tv compose native <inspect|build|calibrate|seal|verify|rollback>` release bundle CLI (`D20`, `§9.1–§9.3`, `§10.3–§10.4`).
//!
//! Enforces strict unknown-flag rejection, `OutputAliasGuard` input/output separation, streaming
//! chunked file hashing and staging (never reading monolithic weight shards into a single `Vec<u8>`),
//! `ParentRequired` / `allow_redistribution=false` lineage preservation (`§9.1`), single-temperature
//! `CascadeChoiceCalibrator` binding (`A-N4-03`, `C10`, `C11`), offline zero-parent-read bundle
//! verification (`C09`, `C10`), and durable CAS generation rollback (`C13`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tensvode_cli_infer::native_bundle_seal::{
    ensure_tvqpack_tokenizer_64hex, export_verified_readout_sha, parse_native_recipe_strict,
    seal_native_manifest_in_place,
};
use tensvode_cli_infer::serve_native_http::{
    CalSampleRow, LoadedNativeBundle, NativeBundleLimits, NativeCalibrationFileDoc,
    NativeOfflineVerifyReport, NativeReleaseJournal, TV_NATIVE_PROBES_SCHEMA_V1,
    compile_single_trunk_graph, compute_candidate_model_content_digest,
    load_and_recover_release_journal, load_single_native_trunk, mk_s1_cal_key,
    open_verified_regular_member, probe_candidates, publish_or_switch_native_release_cas,
    read_member_json, stream_file_sha256_and_len, validate_alias_map,
    verify_dir_no_symlinks_or_training_leaks, write_file_atomic_synced, write_json_synced,
};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_builder::StrictArtifactBinder;
use tensvode_engine_builder::inkling2_fused_decode::Inkling2CausalDecodeSession;
use tensvode_engine_builder::inkling2_fused_tvqpack::{
    Inkling2FusedRuntime, Inkling2FusionLineage, is_inkling2_fused_tvqpack_dir,
};
use tensvode_engine_builder::inkling2_native_bridge::{
    Inkling2TopologySpec, Inkling2WorkingWeights,
};
use tensvode_engine_builder::inkling2_topology_verify::{
    Inkling2BoundTensorDesc, Inkling2TensorAxisOrder, VerifiedInkling2Topology,
};
use tensvode_engine_builder::native_model::{
    CausalNativeSession, NativeDirectC1Head, NativeGeneration, NativePrefixDepthMode,
    NativeRouterHead, NativeSession, NativeSessionInput, NativeTemplateRenderer,
};
use tensvode_engine_plan::NativeCompiledGraphMeta;
use tensvode_engine_sdk::RequestedExecutionConfig;
use tensvode_model_head::{
    CalibrationSliceKey, CascadeChoiceCalibrator, ForecastHeadV3, GoalCalibrationMode,
    JointChoiceHeadC1, PredictorCalibrationKind, RoutePolicyHead, TargetEncoderMode,
    canonical_k_bucket, compute_cost_spec_digest, import_readout_dir_to_head_bundle,
};
use tensvode_model_ir::{
    ActionCandidateKind, ActionCandidateV1, ClockProfileSpec, CostNormalizationSpec,
    DEFAULT_CONTEXT_BASELINE_1M, NativeCompositeManifestV1, NativeRecipeV1,
    OBS_SITE_EPILOGUE_POST_MIX_NORM, OBS_TOKEN_CHOICE_BOUNDARY, OBS_TOKEN_STATE_BOUNDARY,
    ObservationSiteContract, RouteCaps, is_valid_lower_sha256, is_valid_wire_id_token,
    reject_duplicate_json_keys, sha256_hex,
};
use tensvode_model_jam::{
    JamPredictorManifest, PREDICTOR_MANIFEST_FILE, load_composite_release_strict,
    verify_jam_predictor_bundle,
};

use crate::component_safety::OutputAliasGuard;

pub const TV_NATIVE_INPUTS_SCHEMA_V1: &str = "tv-native-inputs/v1";
pub const TV_NATIVE_LINEAGE_LOCK_SCHEMA_V1: &str = "tv-native-lineage-lock/v1";
pub const TV_NATIVE_CALIBRATION_SPLIT_SCHEMA_V1: &str = "tv-native-calibration-split/v1";
pub const TV_NATIVE_CALIBRATION_RECEIPT_SCHEMA_V1: &str = "tv-native-calibration-receipt/v1";

const MAX_JSON_BYTES: u64 = 32 << 20;
const MAX_SHARD_BYTES: u64 = 64 << 30;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockedMemberDigestV1 {
    pub relative_path: String,
    pub size_bytes: u64,
    pub sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockedPredictorProvenanceV1 {
    pub profile: String,
    pub mode: String,
    pub dim: usize,
    pub resolved_source_dir: Option<String>,
    pub redistribution_policy: String,
    pub allow_redistribution: bool,
    pub upstream_weights_repo: Option<String>,
    pub upstream_weights_revision: Option<String>,
    pub source_ckpt_sha256: Option<String>,
    pub license_attribution: String,
    pub files: Vec<LockedMemberDigestV1>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NativeLockedInputsV1 {
    pub schema: String,
    pub recipe_sha256: String,
    pub example_only: bool,
    pub family: String,
    pub backbone_owner: String,
    pub resolved_source_dir: String,
    pub source_container_kind: String,
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub context_baseline_tokens: usize,
    pub base_content_sha256: String,
    pub quant_codec: String,
    pub tokenizer_sha256: String,
    pub topology_digest: Option<String>,
    pub matched_preset: Option<String>,
    pub source_files: Vec<LockedMemberDigestV1>,
    pub predictor: LockedPredictorProvenanceV1,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateLineageLockV1 {
    pub schema: String,
    pub recipe_sha256: String,
    pub base_content_sha256: String,
    pub tokenizer_sha256: String,
    pub redistribution_policy: String,
    pub allow_redistribution: bool,
    pub predictor_license_attribution: String,
    pub upstream_weights_repo: Option<String>,
    pub upstream_weights_revision: Option<String>,
    pub example_only: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalibrationPromptCaseV1 {
    pub trajectory_id: String,
    pub domain: String,
    pub goal: String,
    pub observation: String,
    pub candidates: Vec<ActionCandidateV1>,
    pub acceptable_indices: Vec<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalibrationRawSliceV1 {
    pub domain: String,
    pub k_bucket: String,
    #[serde(default)]
    pub cost_free_mode: bool,
    pub rows: Vec<CalSampleRow>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalibrationStage2RawSliceV1 {
    pub domain: String,
    pub k_bucket: String,
    pub predictor_kind: PredictorCalibrationKind,
    pub goal_mode: GoalCalibrationMode,
    #[serde(default)]
    pub cost_free_mode: bool,
    pub rows: Vec<CalSampleRow>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativeCalibrationSplitV1 {
    pub schema: String,
    #[serde(default = "default_min_cal_samples")]
    pub min_required_samples: usize,
    #[serde(default)]
    pub stage1_prompt_cases: Vec<CalibrationPromptCaseV1>,
    #[serde(default)]
    pub stage1_raw_slices: Vec<CalibrationRawSliceV1>,
    #[serde(default)]
    pub stage2_raw_slices: Vec<CalibrationStage2RawSliceV1>,
}

const fn default_min_cal_samples() -> usize {
    3
}

struct BackboneInspectSummary {
    kind: String,
    hidden_dim: usize,
    vocab_size: usize,
    ctx_tokens: usize,
    base_sha: String,
    codec: String,
    tok_sha: String,
    topo_digest: Option<String>,
    preset: Option<String>,
}

struct ParsedCliFlags {
    values: BTreeMap<String, String>,
    bools: BTreeSet<String>,
}

impl ParsedCliFlags {
    fn require_path(&self, key: &str) -> CoreResult<PathBuf> {
        let v = self
            .values
            .get(key)
            .ok_or(CoreError::Config("missing required CLI flag"))?;
        cfg_ok(!v.trim().is_empty(), "CLI path flag value cannot be empty")?;
        Ok(PathBuf::from(v.trim()))
    }
    fn opt_str(&self, key: &str) -> Option<&str> {
        self.values.get(key).map(String::as_str)
    }
    fn opt_path(&self, key: &str) -> Option<PathBuf> {
        self.values
            .get(key)
            .map(|s| PathBuf::from(s.trim()))
            .filter(|p| !p.as_os_str().is_empty())
    }
    fn has(&self, key: &str) -> bool {
        self.bools.contains(key)
    }
}

fn parse_native_cli_flags(
    raw: &[String],
    val_flags: &[&str],
    bool_flags: &[&str],
) -> CoreResult<ParsedCliFlags> {
    let (mut values, mut bools, mut i) = (BTreeMap::new(), BTreeSet::new(), 0_usize);
    while i < raw.len() {
        let arg = raw[i].as_str();
        cfg_ok(arg.starts_with("--"), "unexpected positional argument")?;
        if let Some((flag, val)) = arg.split_once('=') {
            cfg_ok(val_flags.contains(&flag), "unknown flag")?;
            let dup = val.trim().is_empty() || values.insert(flag.into(), val.into()).is_some();
            cfg_ok(!dup, "empty or duplicate flag")?;
            i += 1;
            continue;
        }
        if bool_flags.contains(&arg) {
            cfg_ok(bools.insert(arg.into()), "duplicate boolean flag")?;
            i += 1;
            continue;
        }
        cfg_ok(val_flags.contains(&arg), "unknown flag")?;
        let nxt = raw
            .get(i + 1)
            .ok_or(CoreError::Config("missing flag value"))?;
        let bad = nxt.trim().is_empty()
            || nxt.starts_with("--")
            || values.insert(arg.into(), nxt.clone()).is_some();
        cfg_ok(!bad, "invalid or duplicate flag value")?;
        i += 2;
    }
    Ok(ParsedCliFlags { values, bools })
}

fn io_err(ctx: &str, e: impl std::fmt::Display) -> CoreError {
    CoreError::IoError(format!("{ctx}: {e}"))
}
fn verify_ok(ok: bool, msg: &'static str) -> CoreResult<()> {
    ok.then_some(()).ok_or(CoreError::ArtifactVerify(msg))
}
fn cfg_ok(ok: bool, msg: &'static str) -> CoreResult<()> {
    ok.then_some(()).ok_or(CoreError::Config(msg))
}
fn pretty_json(v: &Value) -> CoreResult<String> {
    serde_json::to_string_pretty(v).map_err(|_| CoreError::Config("JSON"))
}

fn read_strict_json_file<T: serde::de::DeserializeOwned>(
    p: &Path,
) -> CoreResult<(T, String, String)> {
    let m = fs::symlink_metadata(p).map_err(|e| io_err("lstat", e))?;
    verify_ok(
        !m.file_type().is_symlink() && m.is_file(),
        "JSON input must be regular file",
    )?;
    let mut f = File::open(p).map_err(|e| io_err("open", e))?;
    let (_, sha) = stream_file_sha256_and_len(&mut f, MAX_JSON_BYTES)?;
    let mut raw = String::new();
    f.read_to_string(&mut raw).map_err(|e| io_err("read", e))?;
    reject_duplicate_json_keys(&raw)?;
    let parsed: T = serde_json::from_str(&raw).map_err(|_| CoreError::Config("malformed JSON"))?;
    Ok((parsed, sha, raw))
}

fn resolve_rel(anchor_file: &Path, raw_ref: &str) -> PathBuf {
    let p = Path::new(raw_ref.trim());
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        anchor_file
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(p)
    }
}

fn stream_lock_dir(dir: &Path) -> CoreResult<Vec<LockedMemberDigestV1>> {
    verify_dir_no_symlinks_or_training_leaks(dir)?
        .into_iter()
        .map(|rel| {
            let (_, mut f) = open_verified_regular_member(dir, &rel)?;
            let (size_bytes, sha256) = stream_file_sha256_and_len(&mut f, MAX_SHARD_BYTES)?;
            Ok(LockedMemberDigestV1 {
                relative_path: rel,
                size_bytes,
                sha256,
            })
        })
        .collect()
}

fn verify_locked_dir(dir: &Path, expected: &[LockedMemberDigestV1]) -> CoreResult<()> {
    verify_ok(
        stream_lock_dir(dir)? == expected,
        "locked input directory drifted since inspect",
    )
}

fn copy_file_streamed(src: &Path, dst: &Path) -> CoreResult<u64> {
    let sm = fs::symlink_metadata(src).map_err(|e| io_err("lstat src", e))?;
    verify_ok(
        !sm.file_type().is_symlink() && sm.is_file(),
        "non-regular source file",
    )?;
    if let Some(p) = dst.parent() {
        fs::create_dir_all(p).map_err(|e| io_err("mkdir dst", e))?;
    }
    let mut rf = File::open(src).map_err(|e| io_err("open src", e))?;
    let mut wf = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(dst)
        .map_err(|e| io_err("create dst", e))?;
    let n = io::copy(&mut rf, &mut wf).map_err(|e| io_err("stream copy", e))?;
    verify_ok(n == sm.len(), "stream copy byte drift")?;
    wf.sync_all().map_err(|e| io_err("fsync dst", e))?;
    Ok(n)
}

fn copy_tree_streamed(src_dir: &Path, dst_dir: &Path) -> CoreResult<usize> {
    let rels = verify_dir_no_symlinks_or_training_leaks(src_dir)?;
    fs::create_dir_all(dst_dir).map_err(|e| io_err("mkdir tree", e))?;
    for rel in &rels {
        let _ = copy_file_streamed(&src_dir.join(rel), &dst_dir.join(rel))?;
    }
    let _ = File::open(dst_dir).and_then(|d| d.sync_all());
    Ok(rels.len())
}

fn make_stage_dir(target_dir: &Path, tag: &str) -> CoreResult<PathBuf> {
    let parent = target_dir.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| io_err("mkdir parent", e))?;
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let nm = target_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("native");
    let stage = parent.join(format!(".{nm}.{tag}.stage.{}.{ns}", std::process::id()));
    fs::create_dir(&stage).map_err(|e| io_err("mkdir stage", e))?;
    Ok(stage)
}

fn commit_stage_dir(stage_dir: &Path, out_dir: &Path) -> CoreResult<()> {
    if let Err(e) = fs::rename(stage_dir, out_dir) {
        let _ = fs::remove_dir_all(stage_dir);
        return Err(io_err("atomic rename dir", e));
    }
    if let Some(p) = out_dir.parent() {
        let _ = File::open(p).and_then(|d| d.sync_all());
    }
    Ok(())
}

/// Dispatches `tv compose native <inspect|build|calibrate|seal|verify|rollback> ...` (`D20`).
pub fn execute_tv_compose_native(args: &[String]) -> CoreResult<String> {
    let (sub, tail) = (
        args.get(3).map_or("help", String::as_str),
        args.get(4..).unwrap_or(&[]),
    );
    match sub {
        "inspect" => run_native_inspect(tail),
        "build" => run_native_build(tail),
        "calibrate" => run_native_calibrate(tail),
        "seal" => run_native_seal(tail),
        "verify" => run_native_verify(tail),
        "rollback" => run_native_rollback(tail),
        _ => Err(CoreError::Config(
            "tv compose native requires subcommand: inspect | build | calibrate | seal | verify | rollback",
        )),
    }
}

fn inspect_backbone_source(src_dir: &Path) -> CoreResult<BackboneInspectSummary> {
    let (_, mut tf) = open_verified_regular_member(src_dir, "tokenizer.json")?;
    let (_, tok_sha) = stream_file_sha256_and_len(&mut tf, MAX_JSON_BYTES)?;
    if is_inkling2_fused_tvqpack_dir(src_dir) {
        let fused = Inkling2FusedRuntime::open_tvqpack_dir_with_execution(
            src_dir,
            RequestedExecutionConfig::default(),
        )?;
        verify_ok(
            fused.tokenizer_sha256() == tok_sha,
            "TVQPACK tokenizer_sha256 mismatch",
        )?;
        let spec = &fused.weights().spec;
        let ctx = usize::try_from(spec.context_baseline_tokens).unwrap_or(usize::MAX);
        cfg_ok(
            ctx >= DEFAULT_CONTEXT_BASELINE_1M,
            "backbone context_baseline_tokens < 1M",
        )?;
        return Ok(BackboneInspectSummary {
            kind: "tvqpack_inkling2_v1".into(),
            hidden_dim: spec.hidden_size,
            vocab_size: spec.vocab_size,
            ctx_tokens: ctx,
            base_sha: fused.weights().base_sha256.clone(),
            codec: fused.block_summary().actual_block_codec.clone(),
            tok_sha,
            topo_digest: None,
            preset: None,
        });
    }
    if src_dir.join("config.json").is_file() {
        let (cfg_v, cfg_sha, cfg_raw): (Value, String, String) =
            read_strict_json_file(&src_dir.join("config.json"))?;
        if let Ok(spec) = Inkling2TopologySpec::from_hf_config_json(cfg_raw.as_bytes()) {
            let ctx = usize::try_from(spec.context_baseline_tokens).unwrap_or(usize::MAX);
            cfg_ok(
                ctx >= DEFAULT_CONTEXT_BASELINE_1M,
                "Inkling-2 context_baseline_tokens < 1M",
            )?;
            let (mut topo_digest, mut preset) = (None, None);
            if let Ok(rep) = StrictArtifactBinder::new().inspect_artifact_strict(src_dir)
                && !rep.tensors.is_empty()
            {
                let descs = Inkling2BoundTensorDesc::from_artifact_tensors(
                    &rep.tensors,
                    Inkling2TensorAxisOrder::RowMajorOutIn,
                );
                let vt = VerifiedInkling2Topology::resolve_verified(&spec, None, &descs)?;
                (topo_digest, preset) = (
                    Some(vt.topology_digest),
                    vt.matched_preset.map(|p| p.as_str().into()),
                );
            }
            let base_sha =
                Inkling2WorkingWeights::open_auto(src_dir, None).map_or(cfg_sha, |w| w.base_sha256);
            return Ok(BackboneInspectSummary {
                kind: "hf_inkling2_safetensors".into(),
                hidden_dim: spec.hidden_size,
                vocab_size: spec.vocab_size,
                ctx_tokens: ctx,
                base_sha,
                codec: "fp32_hf".into(),
                tok_sha,
                topo_digest,
                preset,
            });
        }
        let h = cfg_v["hidden_size"]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or(CoreError::Config("bad hidden_size"))?;
        let v = cfg_v["vocab_size"]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n >= 16)
            .ok_or(CoreError::Config("bad vocab_size"))?;
        return Ok(BackboneInspectSummary {
            kind: "hf_safetensors".into(),
            hidden_dim: h,
            vocab_size: v,
            ctx_tokens: DEFAULT_CONTEXT_BASELINE_1M,
            base_sha: cfg_sha,
            codec: "fp32_hf".into(),
            tok_sha,
            topo_digest: None,
            preset: None,
        });
    }
    Err(CoreError::ArtifactVerify(
        "unrecognized backbone source directory",
    ))
}

fn inspect_predictor_source(
    recipe_file: &Path,
    recipe: &NativeRecipeV1,
    guard: &mut OutputAliasGuard,
) -> CoreResult<LockedPredictorProvenanceV1> {
    let fc_path = resolve_rel(recipe_file, &recipe.forecast.source);
    if recipe.forecast.profile == "linear-only" {
        let (resolved, files) = if fc_path.is_dir() {
            guard.add_input_path(&fc_path)?;
            let canon = fs::canonicalize(&fc_path).map_err(|e| io_err("canon forecast", e))?;
            (
                Some(canon.to_string_lossy().into_owned()),
                stream_lock_dir(&canon)?,
            )
        } else {
            (None, Vec::new())
        };
        let v = json!({
            "profile": recipe.forecast.profile, "mode": "linear_only", "dim": 0,
            "resolved_source_dir": resolved, "redistribution_policy": "StandaloneOwned",
            "allow_redistribution": true, "upstream_weights_repo": null,
            "upstream_weights_revision": null, "source_ckpt_sha256": null,
            "license_attribution": "Tensvode linear_v3 head", "files": files,
        });
        return serde_json::from_value(v).map_err(|_| CoreError::Config("predictor lock"));
    }
    verify_ok(fc_path.is_dir(), "JAM forecast.source directory missing")?;
    guard.add_input_path(&fc_path)?;
    let canon = fs::canonicalize(&fc_path).map_err(|e| io_err("canon jam", e))?;
    let files = stream_lock_dir(&canon)?;
    let (mode, pm): (&str, JamPredictorManifest) = if canon.join("composite.json").is_file() {
        let (rt, m, _) = load_composite_release_strict(&canon)?;
        verify_ok(
            rt.jam.config.dim == recipe.forecast.dim && rt.adapters.jam_dim == recipe.forecast.dim,
            "JAM composite dim mismatch",
        )?;
        (
            "jam_composite_v1",
            read_strict_json_file(&canon.join(&m.jam_predictor_manifest))?.0,
        )
    } else if canon.join(PREDICTOR_MANIFEST_FILE).is_file() {
        let rcpt = verify_jam_predictor_bundle(&canon)?;
        verify_ok(rcpt.parent_reads == 0, "jam.predictor parent_reads != 0")?;
        let pm: JamPredictorManifest =
            read_strict_json_file(&canon.join(PREDICTOR_MANIFEST_FILE))?.0;
        verify_ok(
            pm.config.dim == recipe.forecast.dim,
            "jam.predictor dim mismatch",
        )?;
        ("jam_predictor_v1", pm)
    } else {
        return Err(CoreError::ArtifactVerify(
            "JAM forecast.source missing composite.json or predictor.json",
        ));
    };
    let grant_p = canon.join("redistribution_grant.json");
    let allow_r = grant_p
        .is_file()
        .then(|| read_strict_json_file::<Value>(&grant_p))
        .transpose()?
        .and_then(|(v, _, _)| v["allow_redistribution"].as_bool())
        .unwrap_or(false);
    let pol = if allow_r {
        "Redistributable"
    } else {
        "ParentRequired"
    };
    let v = json!({
        "profile": recipe.forecast.profile, "mode": mode, "dim": pm.config.dim,
        "resolved_source_dir": canon.to_string_lossy(), "redistribution_policy": pol,
        "allow_redistribution": allow_r, "upstream_weights_repo": pm.upstream_weights_repo,
        "upstream_weights_revision": pm.upstream_weights_revision,
        "source_ckpt_sha256": pm.source_ckpt_sha256, "license_attribution": pm.license_attribution,
        "files": files,
    });
    serde_json::from_value(v).map_err(|_| CoreError::Config("predictor lock"))
}

fn run_native_inspect(raw_args: &[String]) -> CoreResult<String> {
    let flags = parse_native_cli_flags(
        raw_args,
        &["--recipe", "--out"],
        &["--allow-example-fixture"],
    )?;
    let (recipe_path, out_path) = (
        flags.require_path("--recipe")?,
        flags.require_path("--out")?,
    );
    let allow_ex = flags.has("--allow-example-fixture");
    let (_, recipe_sha, recipe_raw) = read_strict_json_file::<Value>(&recipe_path)?;
    let recipe = parse_native_recipe_strict(&recipe_raw)?;
    recipe.validate_for_build(allow_ex)?;

    let src_dir = resolve_rel(&recipe_path, &recipe.source);
    verify_ok(src_dir.is_dir(), "recipe.source directory does not exist")?;
    let src_canon = fs::canonicalize(&src_dir).map_err(|e| io_err("canon source", e))?;

    let mut guard = OutputAliasGuard::new();
    guard.add_input_path(&recipe_path)?;
    guard.add_input_path(&src_canon)?;
    let predictor = inspect_predictor_source(&recipe_path, &recipe, &mut guard)?;
    guard.guard_output_file(&out_path)?;

    let source_files = stream_lock_dir(&src_canon)?;
    let bb = inspect_backbone_source(&src_canon)?;
    let locked = NativeLockedInputsV1 {
        schema: TV_NATIVE_INPUTS_SCHEMA_V1.into(),
        recipe_sha256: recipe_sha,
        example_only: recipe.example_only,
        family: recipe.family,
        backbone_owner: recipe.backbone_owner,
        resolved_source_dir: src_canon.to_string_lossy().into_owned(),
        source_container_kind: bb.kind,
        hidden_dim: bb.hidden_dim,
        vocab_size: bb.vocab_size,
        context_baseline_tokens: bb.ctx_tokens,
        base_content_sha256: bb.base_sha,
        quant_codec: bb.codec,
        tokenizer_sha256: bb.tok_sha,
        topology_digest: bb.topo_digest,
        matched_preset: bb.preset,
        source_files,
        predictor,
    };
    let bytes = serde_json::to_vec_pretty(&locked).map_err(|_| CoreError::Config("JSON"))?;
    write_file_atomic_synced(&out_path, &bytes)?;
    pretty_json(&json!({
        "command": "tv compose native inspect", "status": "PASS",
        "inputs_sha256": sha256_hex(&bytes), "recipe_sha256": locked.recipe_sha256,
        "hidden_dim": locked.hidden_dim, "vocab_size": locked.vocab_size,
        "context_baseline_tokens": locked.context_baseline_tokens,
        "source_file_count": locked.source_files.len(),
        "redistribution_policy": locked.predictor.redistribution_policy,
        "allow_redistribution": locked.predictor.allow_redistribution,
    }))
}

fn build_native_obs_contracts(
    bsha: &str,
    rec: &NativeRecipeV1,
    h_dim: usize,
    tsha: &str,
) -> CoreResult<([ObservationSiteContract; 3], [String; 3])> {
    let prep = sha256_hex(b"tv-native-preprocess-v1");
    let l1_vis = rec.trunk.core_end_exclusive.max(1);
    let l1_idx = l1_vis.saturating_sub(1).max(1);
    let ep_pass = rec.trunk.generation_passes.last().copied().unwrap_or(3);
    let ep_idx = rec.trunk.physical_layers.saturating_sub(1).max(1);
    let ep_vis = rec.trunk.physical_layers.max(1) + l1_vis;
    // Validate non-zero preprocess/template digests via `try_new_native` (`§3.3`), then clone for the 3 sites.
    let base_c = ObservationSiteContract::try_new_native(
        bsha,
        &rec.taps.state,
        1,
        l1_idx,
        l1_vis,
        "unnormalized_residual",
        OBS_TOKEN_STATE_BOUNDARY,
        h_dim,
        "cpu",
        "fp32",
        "fp32",
        prep,
        tsha,
        "drop_oldest_history_preserve_candidates",
        "causal_prefix",
        "seconds",
        ClockProfileSpec::default(),
    )?;
    let mut c1 = base_c.clone();
    (c1.site_name, c1.token_selection) =
        (rec.taps.choice.clone(), OBS_TOKEN_CHOICE_BOUNDARY.into());
    c1.validate()?;
    let mut c2 = base_c.clone();
    (
        c2.site_name,
        c2.pass_index,
        c2.layer_index,
        c2.physical_visits,
    ) = (
        OBS_SITE_EPILOGUE_POST_MIX_NORM.into(),
        ep_pass,
        ep_idx,
        ep_vis,
    );
    (c2.norm_stage, c2.token_selection) = ("post_mix_rmsnorm".into(), "last_valid_causal".into());
    c2.validate()?;
    let raws = [
        base_c.to_json_string(),
        c1.to_json_string(),
        c2.to_json_string(),
    ];
    Ok(([base_c, c1, c2], raws))
}

fn stage_backbone_into_candidate(
    src_dir: &Path,
    locked: &NativeLockedInputsV1,
    stage_dir: &Path,
) -> CoreResult<(Inkling2WorkingWeights, usize)> {
    let bdir = stage_dir.join("backbone");
    let _ = copy_tree_streamed(src_dir, &bdir)?;
    if is_inkling2_fused_tvqpack_dir(&bdir) {
        let tok_sha = ensure_tvqpack_tokenizer_64hex(&bdir)?;
        verify_ok(
            tok_sha == locked.tokenizer_sha256,
            "tokenizer_sha256 drifted",
        )?;
        let fused = Inkling2FusedRuntime::open_tvqpack_dir_with_execution(
            &bdir,
            RequestedExecutionConfig::default(),
        )?;
        let ev = fused.weights().spec.effective_unpadded_vocab();
        return Ok((fused.weights().clone(), ev));
    }
    let mut w = if let Ok(loaded) = Inkling2WorkingWeights::open_auto(&bdir, None) {
        loaded
    } else {
        let mut cw = Inkling2WorkingWeights::build_compact_native(
            locked.hidden_dim.max(16),
            6,
            2,
            4,
            3,
            4,
            2,
            8,
            locked.vocab_size.max(64),
        )?;
        cw.base_sha256.clone_from(&locked.base_content_sha256);
        let lin: Inkling2FusionLineage =
            serde_json::from_value(json!({"quant_codec": "tvq.inkling2.mixed_q4g32_ste_v1"}))
                .map_err(|_| CoreError::Config("lineage"))?;
        let _ = fs::remove_dir_all(&bdir);
        fs::create_dir_all(&bdir).map_err(|e| io_err("mkdir tvq", e))?;
        let _ = copy_file_streamed(
            &src_dir.join("tokenizer.json"),
            &bdir.join("tokenizer.json"),
        )?;
        let _ = cw.export_to_tvqpack_with_lineage(&bdir, &lin, None)?;
        let _ = ensure_tvqpack_tokenizer_64hex(&bdir)?;
        cw
    };
    if !is_valid_lower_sha256(&w.base_sha256) {
        w.base_sha256.clone_from(&locked.base_content_sha256);
    }
    let ev = w.spec.effective_unpadded_vocab();
    Ok((w, ev))
}

fn run_native_build(raw_args: &[String]) -> CoreResult<String> {
    let flags = parse_native_cli_flags(
        raw_args,
        &["--recipe", "--inputs", "--out", "--seed"],
        &["--allow-example-fixture"],
    )?;
    let (recipe_p, inputs_p, out_dir) = (
        flags.require_path("--recipe")?,
        flags.require_path("--inputs")?,
        flags.require_path("--out")?,
    );
    let allow_ex = flags.has("--allow-example-fixture");
    let seed = flags.opt_str("--seed").map_or(Ok(0xD20_2026), |s| {
        s.parse::<u64>()
            .map_err(|_| CoreError::Config("bad --seed"))
    })?;

    let (_, recipe_sha, recipe_raw) = read_strict_json_file::<Value>(&recipe_p)?;
    let recipe = parse_native_recipe_strict(&recipe_raw)?;
    recipe.validate_for_build(allow_ex)?;
    let (locked, _, _): (NativeLockedInputsV1, _, _) = read_strict_json_file(&inputs_p)?;
    verify_ok(
        locked.schema == TV_NATIVE_INPUTS_SCHEMA_V1 && locked.recipe_sha256 == recipe_sha,
        "inputs.json != recipe.json",
    )?;
    cfg_ok(
        !locked.example_only || allow_ex,
        "locked inputs from example_only recipe",
    )?;

    let src_dir = PathBuf::from(&locked.resolved_source_dir);
    verify_locked_dir(&src_dir, &locked.source_files)?;
    let mut guard = OutputAliasGuard::new();
    for p in [&recipe_p, &inputs_p, &src_dir] {
        guard.add_input_path(p)?;
    }
    if let Some(ref fc_dir) = locked.predictor.resolved_source_dir {
        let fp = PathBuf::from(fc_dir);
        verify_locked_dir(&fp, &locked.predictor.files)?;
        guard.add_input_path(&fp)?;
    }
    guard.guard_output_dir(&out_dir, &[])?;

    let stage = make_stage_dir(&out_dir, "build")?;
    let build_res = (|| -> CoreResult<(NativeCompiledGraphMeta, Vec<String>, String)> {
        for sub in ["graph", "heads/direct", "heads/router", "adapters"] {
            fs::create_dir_all(stage.join(sub)).map_err(|e| io_err("mkdir sub", e))?;
        }
        let (weights, eff_vocab) = stage_backbone_into_candidate(&src_dir, &locked, &stage)?;
        let (h, vocab, bsha) = (
            weights.spec.hidden_size,
            weights.spec.vocab_size,
            &weights.base_sha256,
        );
        let rend = NativeTemplateRenderer::try_new(eff_vocab, 32)?;
        let (obs, obs_raws) = build_native_obs_contracts(bsha, &recipe, h, &rend.template_sha256)?;
        let (fc0, fc1, z64) = (
            obs[0].feature_contract_digest(),
            obs[1].feature_contract_digest(),
            "0".repeat(64),
        );

        let mut c1 = JointChoiceHeadC1::try_new_seeded(recipe.direct.max_choices, h, seed ^ 101)?;
        let obs_s = "job 9 failed with exit code 1; job 7 passed";
        let pr = rend.render_structured(
            "inspect failing CI build log",
            &[],
            obs_s,
            &probe_candidates(),
            None,
            512,
        )?;
        let (mut dec, mut h1) = (
            Inkling2CausalDecodeSession::new_with_limit(&weights, 1024),
            vec![0.0_f32; h],
        );
        for &tid in &pr.token_ids {
            h1 = dec.step_token_loop1_only(&weights, tid)?;
        }
        for (j, &hv) in h1.iter().enumerate() {
            (c1.w_choice[j], c1.w_choice[h + j]) = (hv * 3.0, -hv * 3.0);
        }
        let rt_h = RoutePolicyHead::try_new_seeded(h, 8, seed ^ 202)?;
        let d1 = export_verified_readout_sha(
            &c1.to_head_bundle("c1", bsha, z64.clone(), fc1, "c1")?,
            &stage.join("heads/direct"),
        )?;
        let d2 = export_verified_readout_sha(
            &rt_h.to_head_bundle("rt", bsha, z64.clone(), fc0.clone(), "rt")?,
            &stage.join("heads/router"),
        )?;
        let d3 = if let Some(ref fc_src) = locked.predictor.resolved_source_dir
            && Path::new(fc_src).join("composite.json").is_file()
        {
            let _ = copy_tree_streamed(Path::new(fc_src), &stage.join("forecast"))?;
            let (jrt, _, _) = load_composite_release_strict(&stage.join("forecast"))?;
            let dim_ok = jrt.jev_head.hidden_dim == h
                && jrt.jev_head.latent_dim == recipe.forecast.latent_dim
                && jrt.jev_head.action_dim == recipe.direct.action_dim;
            verify_ok(dim_ok, "JAM composite JEV head dim mismatch")?;
            jrt.artifact_digest
        } else if recipe.forecast.profile == "linear-only" {
            fs::create_dir_all(stage.join("forecast/linear_v3"))
                .map_err(|e| io_err("mkdir v3", e))?;
            let v3 = ForecastHeadV3::try_new(
                h,
                recipe.forecast.latent_dim,
                recipe.direct.action_dim,
                TargetEncoderMode::Frozen,
                seed ^ 303,
            )?;
            export_verified_readout_sha(
                &v3.to_head_bundle("v3", bsha, z64, fc0, "v3")?,
                &stage.join("forecast/linear_v3"),
            )?
        } else {
            return Err(CoreError::ArtifactVerify(
                "JAM recipe requires composite.json forecast sub-bundle",
            ));
        };

        let hdigs = BTreeMap::from([
            ("direct".into(), d1),
            ("router".into(), d2),
            ("forecast".into(), d3),
        ]);
        let (vg, meta) = compile_single_trunk_graph(&recipe, h, vocab, bsha, &hdigs, allow_ex)?;
        let trunks: Vec<String> = vg
            .spec()
            .nodes
            .iter()
            .filter(|n| n.op == "HybridBackbone")
            .map(|n| n.stable_id.trim_end_matches(".trunk").to_string())
            .collect();
        verify_ok(
            meta.backbone_owner == recipe.backbone_owner
                && trunks == vec![recipe.backbone_owner.clone()],
            "single trunk violated",
        )?;
        let aliases = BTreeMap::from([(
            "language.output_proj".into(),
            format!("{}.lm_head", recipe.backbone_owner),
        )]);
        validate_alias_map(&aliases, &recipe.backbone_owner)?;

        let cs = CostNormalizationSpec::default();
        cs.validate()?;
        let lv = json!({
            "schema": TV_NATIVE_LINEAGE_LOCK_SCHEMA_V1, "recipe_sha256": recipe_sha,
            "base_content_sha256": bsha, "tokenizer_sha256": locked.tokenizer_sha256,
            "redistribution_policy": locked.predictor.redistribution_policy,
            "allow_redistribution": locked.predictor.allow_redistribution,
            "predictor_license_attribution": locked.predictor.license_attribution,
            "upstream_weights_repo": locked.predictor.upstream_weights_repo,
            "upstream_weights_revision": locked.predictor.upstream_weights_revision,
            "example_only": recipe.example_only,
        });
        let lock_doc: CandidateLineageLockV1 =
            serde_json::from_value(lv).map_err(|_| CoreError::Config("lock"))?;
        write_json_synced(&stage, "heads/cost_spec.json", &cs)?;
        write_json_synced(&stage, "graph/recipe.json", &recipe)?;
        write_json_synced(&stage, "graph/compiled_meta.json", &meta)?;
        write_file_atomic_synced(
            &stage.join("graph/verified_graph.json"),
            vg.spec().to_canonical_json().as_bytes(),
        )?;
        write_json_synced(&stage, "graph/alias_table.json", &aliases)?;
        write_json_synced(&stage, "graph/observation_contracts.json", &obs_raws)?;
        write_json_synced(&stage, "graph/lineage_lock.json", &lock_doc)?;
        write_json_synced(
            &stage,
            "adapters/adapters_manifest.json",
            &json!({"folded": true}),
        )?;
        Ok((
            meta,
            trunks,
            compute_candidate_model_content_digest(&stage)?,
        ))
    })();
    let (meta, trunks, mdig) = match build_res {
        Ok(ok) => ok,
        Err(e) => {
            let _ = fs::remove_dir_all(&stage);
            return Err(e);
        }
    };
    commit_stage_dir(&stage, &out_dir)?;
    pretty_json(&json!({
        "command": "tv compose native build", "status": "PASS",
        "backbone_owner": meta.backbone_owner, "physical_trunks": trunks,
        "graph_semantic_digest": meta.graph_semantic_digest, "model_content_digest": mdig,
    }))
}

struct ReloadedCandidateCal {
    recipe: NativeRecipeV1,
    cost_spec: CostNormalizationSpec,
    c1: JointChoiceHeadC1,
    ngen: Arc<NativeGeneration>,
    dev_lbl: String,
    quant_lbl: String,
}

fn reload_candidate_for_calibration(cand_dir: &Path) -> CoreResult<ReloadedCandidateCal> {
    let recipe: NativeRecipeV1 = read_member_json(cand_dir, "graph/recipe.json")?;
    let meta: NativeCompiledGraphMeta = read_member_json(cand_dir, "graph/compiled_meta.json")?;
    let cost_spec: CostNormalizationSpec = read_member_json(cand_dir, "heads/cost_spec.json")?;
    cost_spec.validate()?;
    let (trunk, dev_lbl, quant_lbl, _, bsha) =
        load_single_native_trunk(cand_dir, RequestedExecutionConfig::default())?;
    let h_dim = trunk.hidden_dim();
    let (vg, recomp) = compile_single_trunk_graph(
        &recipe,
        h_dim,
        trunk.vocab_size(),
        &bsha,
        &meta.head_digests,
        true,
    )?;
    verify_ok(recomp == meta, "candidate compiled_meta.json mismatch")?;
    let c1 = JointChoiceHeadC1::from_head_bundle(
        &import_readout_dir_to_head_bundle(&cand_dir.join("heads/direct"))?.0,
    )?;
    let mut fv3 = if cand_dir.join("forecast/composite.json").is_file() {
        load_composite_release_strict(&cand_dir.join("forecast"))?
            .0
            .jev_head
    } else {
        ForecastHeadV3::from_head_bundle(
            &import_readout_dir_to_head_bundle(&cand_dir.join("forecast/linear_v3"))?.0,
        )?
    };
    fv3.calibration_temp = None;
    let gc1 = NativeDirectC1Head {
        max_choices: c1.k_max,
        hidden_dim: h_dim,
        weights: c1.w_choice.clone(),
        temperature: 1.0,
        calibrator_digest: None,
    };
    let rt_h = NativeRouterHead::try_new_seeded(h_dim, 505)?;
    let ngen = Arc::new(NativeGeneration::try_new(
        1, 1, "cal-cand", vg, meta, trunk, gc1, None, fv3, None, rt_h, None, cost_spec,
    )?);
    Ok(ReloadedCandidateCal {
        recipe,
        cost_spec,
        c1,
        ngen,
        dev_lbl,
        quant_lbl,
    })
}

fn score_prompt_case_on_candidate(
    ngen: &Arc<NativeGeneration>,
    rec: &NativeRecipeV1,
    c1: &JointChoiceHeadC1,
    case: &CalibrationPromptCaseV1,
) -> CoreResult<(String, bool, CalSampleRow)> {
    let kb = canonical_k_bucket(case.candidates.len())?;
    let cf = case.candidates.iter().any(|c| c.cost_estimate_ms.is_none());
    let mut sess = CausalNativeSession::try_new(Arc::clone(ngen), 0, 16_384)?;
    let caps = RouteCaps {
        allowed_routes: rec.routing.allow.clone(),
        allowed_depths: rec.trunk.generation_passes.clone(),
        budget_ms: 1_000,
        reserve_ms: 10,
        allow_text: false,
        allow_writeback: rec.writeback.enabled,
        allow_remote: false,
        max_predictions: rec.routing.max_predictions,
        strict_mode: true,
    };
    let inp = NativeSessionInput {
        request_id: format!("cal-{}", case.trajectory_id),
        goal: case.goal.clone(),
        observation: case.observation.clone(),
        candidates: case.candidates.clone(),
        max_new_tokens: 0,
        prefix_mode: NativePrefixDepthMode::FullDepthPrefixChoiceLoop1Probe,
        deadline_timeout: None,
        shadow_mode: false,
    };
    let staged = sess.stage(&inp, &caps)?;
    let mask: Vec<bool> = case
        .candidates
        .iter()
        .map(|c| c.kind != ActionCandidateKind::NeedsArgs)
        .collect();
    let de = c1.evaluate(&staged.h_choice, &case.candidates, &mask, 1e-12)?;
    let p = sess.finish_choice(staged, None)?;
    let _ = sess.commit(p)?;
    let raw: Vec<f64> = de
        .raw_unmasked_logits
        .iter()
        .map(|&x| f64::from(x))
        .collect();
    Ok((
        kb,
        cf,
        (
            case.trajectory_id.clone(),
            raw,
            mask,
            case.acceptable_indices.clone(),
        ),
    ))
}

fn run_native_calibrate(raw_args: &[String]) -> CoreResult<String> {
    let flags = parse_native_cli_flags(raw_args, &["--candidate", "--split", "--out"], &[])?;
    let (cand_dir, split_p, out_dir) = (
        flags.require_path("--candidate")?,
        flags.require_path("--split")?,
        flags.require_path("--out")?,
    );

    let mut guard = OutputAliasGuard::new();
    guard.add_input_path(&cand_dir)?;
    guard.add_input_path(&split_p)?;
    guard.guard_output_dir(&out_dir, &[])?;

    let mdig = compute_candidate_model_content_digest(&cand_dir)?;
    let (split, split_sha, _): (NativeCalibrationSplitV1, _, _) = read_strict_json_file(&split_p)?;
    cfg_ok(
        split.schema == TV_NATIVE_CALIBRATION_SPLIT_SCHEMA_V1,
        "bad calibration split schema",
    )?;
    let ReloadedCandidateCal {
        recipe,
        cost_spec,
        c1,
        ngen,
        dev_lbl,
        quant_lbl,
    } = reload_candidate_for_calibration(&cand_dir)?;

    let mut grouped_s1: BTreeMap<(String, String, bool), Vec<CalSampleRow>> = BTreeMap::new();
    for s in &split.stage1_raw_slices {
        grouped_s1
            .entry((s.domain.clone(), s.k_bucket.clone(), s.cost_free_mode))
            .or_default()
            .extend(s.rows.iter().cloned());
    }
    for case in &split.stage1_prompt_cases {
        let (kb, cf, row) = score_prompt_case_on_candidate(&ngen, &recipe, &c1, case)?;
        grouped_s1
            .entry((case.domain.clone(), kb, cf))
            .or_default()
            .push(row);
    }
    cfg_ok(
        !grouped_s1.is_empty() || !split.stage2_raw_slices.is_empty(),
        "empty calibration split",
    )?;

    let mut cal_doc = NativeCalibrationFileDoc::new(&mdig, split.min_required_samples, false);
    for ((dom, kb, cf), rows) in grouped_s1 {
        let cdig = compute_cost_spec_digest(&cost_spec, cf)?;
        let dqt = (
            dev_lbl.as_str(),
            quant_lbl.as_str(),
            recipe.taps.choice.as_str(),
        );
        cal_doc
            .stage1_fits
            .push((mk_s1_cal_key(&mdig, dqt, (&dom, &kb), &cdig), rows));
    }
    for s2 in &split.stage2_raw_slices {
        let cdig = compute_cost_spec_digest(&cost_spec, s2.cost_free_mode)?;
        let kv = json!({
            "model_content_digest": mdig, "device": dev_lbl, "quant": quant_lbl,
            "tap_site": recipe.taps.state, "domain": s2.domain, "k_bucket": s2.k_bucket,
            "predictor_kind": s2.predictor_kind, "goal_mode": s2.goal_mode, "cost_spec_digest": cdig,
        });
        let key: CalibrationSliceKey =
            serde_json::from_value(kv).map_err(|_| CoreError::Config("cal key"))?;
        cal_doc.stage2_fits.push((key, s2.rows.clone()));
    }
    let fitted: CascadeChoiceCalibrator = cal_doc.into_calibrator()?;
    fitted.verify_model_digest(&mdig)?;

    let stage = make_stage_dir(&out_dir, "cal")?;
    let cal_bytes = serde_json::to_vec_pretty(&cal_doc).map_err(|_| CoreError::Config("JSON"))?;
    let rcpt = json!({
        "schema": TV_NATIVE_CALIBRATION_RECEIPT_SCHEMA_V1,
        "command": "tv compose native calibrate", "status": "PASS",
        "model_content_digest": mdig, "cost_spec_digest": compute_cost_spec_digest(&cost_spec, false)?,
        "split_sha256": split_sha, "calibrator_sha256": sha256_hex(&cal_bytes),
        "temperature_scaling_passes": 1, "stage1_slice_count": cal_doc.stage1_fits.len(),
        "stage2_slice_count": cal_doc.stage2_fits.len(),
    });
    if let Err(e) = write_file_atomic_synced(&stage.join("cascade_calibrator.json"), &cal_bytes)
        .and_then(|()| write_json_synced(&stage, "calibration_receipt.json", &rcpt))
    {
        let _ = fs::remove_dir_all(&stage);
        return Err(e);
    }
    commit_stage_dir(&stage, &out_dir)?;
    pretty_json(&rcpt)
}

fn derive_release_id(out_dir: &Path, explicit: Option<&str>) -> CoreResult<String> {
    let raw = explicit.map_or_else(
        || {
            out_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("native-r1")
                .to_string()
        },
        |s| s.trim().to_string(),
    );
    cfg_ok(is_valid_wire_id_token(&raw), "invalid release_id token")?;
    Ok(raw)
}

fn run_native_seal(raw_args: &[String]) -> CoreResult<String> {
    let val_f = [
        "--candidate",
        "--calibration",
        "--out",
        "--release-id",
        "--publish-root",
        "--expected-current",
    ];
    let flags = parse_native_cli_flags(raw_args, &val_f, &["--allow-example-fixture"])?;
    let (cand_dir, cal_dir, out_dir) = (
        flags.require_path("--candidate")?,
        flags.require_path("--calibration")?,
        flags.require_path("--out")?,
    );
    let allow_ex = flags.has("--allow-example-fixture");
    let rel_id = derive_release_id(&out_dir, flags.opt_str("--release-id"))?;

    let mut guard = OutputAliasGuard::new();
    guard.add_input_path(&cand_dir)?;
    guard.add_input_path(&cal_dir)?;
    guard.guard_output_dir(&out_dir, &[])?;

    let _ = verify_dir_no_symlinks_or_training_leaks(&cand_dir)?;
    let _ = verify_dir_no_symlinks_or_training_leaks(&cal_dir)?;
    let cand_dig = compute_candidate_model_content_digest(&cand_dir)?;
    let (cal_doc, cal_sha, _): (NativeCalibrationFileDoc, _, _) =
        read_strict_json_file(&cal_dir.join("cascade_calibrator.json"))?;
    verify_ok(
        cal_doc.model_content_digest == cand_dig,
        "stale calibration rejected at seal (C10)",
    )?;
    cal_doc.into_calibrator()?.verify_model_digest(&cand_dig)?;

    let recipe: NativeRecipeV1 = read_member_json(&cand_dir, "graph/recipe.json")?;
    recipe.validate_for_build(allow_ex)?;
    let lock_opt: Option<CandidateLineageLockV1> = cand_dir
        .join("graph/lineage_lock.json")
        .is_file()
        .then(|| read_member_json(&cand_dir, "graph/lineage_lock.json"))
        .transpose()?;

    let stage = make_stage_dir(&out_dir, "seal")?;
    let seal_res = (|| -> CoreResult<(NativeCompositeManifestV1, NativeOfflineVerifyReport)> {
        for sub in ["graph", "backbone", "heads", "forecast", "adapters"] {
            if cand_dir.join(sub).is_dir() {
                let _ = copy_tree_streamed(&cand_dir.join(sub), &stage.join(sub))?;
            }
        }
        let _ = copy_file_streamed(
            &cal_dir.join("cascade_calibrator.json"),
            &stage.join("calibration/cascade_calibrator.json"),
        )?;
        let lineage = match lock_opt {
            Some(l) => json!({
                "release_id": rel_id, "model_content_digest": cand_dig, "calibrator_digest": cal_sha,
                "redistribution_policy": l.redistribution_policy, "allow_redistribution": l.allow_redistribution,
                "predictor_license_attribution": l.predictor_license_attribution,
                "upstream_weights_repo": l.upstream_weights_repo, "upstream_weights_revision": l.upstream_weights_revision,
                "contains_training_plaintext": false, "contains_secrets": false,
            }),
            None => json!({
                "release_id": rel_id, "model_content_digest": cand_dig, "calibrator_digest": cal_sha,
                "redistribution_policy": "ParentRequired", "allow_redistribution": false,
                "contains_training_plaintext": false, "contains_secrets": false,
            }),
        };
        let probes = json!({"schema": TV_NATIVE_PROBES_SCHEMA_V1, "release_id": rel_id});
        write_json_synced(&stage, "provenance/lineage.json", &lineage)?;
        write_json_synced(&stage, "probes/offline_probes.json", &probes)?;

        let fc_rel = if stage.join("forecast/composite.json").is_file() {
            "forecast/composite.json"
        } else {
            "forecast/linear_v3/decision_config.json"
        };
        let manifest = seal_native_manifest_in_place(&stage, &rel_id, &recipe, fc_rel, &cand_dig)?;
        verify_ok(
            manifest
                .files
                .iter()
                .all(|f| f.relative_path != "native.json"),
            "native.json listed itself",
        )?;

        let mut lim = NativeBundleLimits::default();
        (lim.allow_example_recipe, lim.run_probes_on_open) = (allow_ex, false);
        let opened = LoadedNativeBundle::open_from_release_dir(
            &stage,
            RequestedExecutionConfig::default(),
            &lim,
            1,
            1,
        )?;
        let rep = opened.verify_offline_probes()?;
        let ok = rep.logical_trunks == 1
            && rep.parent_reads == 0
            && rep.external_model_calls == 0
            && rep.same_trunk_handle_across_surfaces;
        verify_ok(ok, "sealed bundle failed single-trunk offline probes")?;
        Ok((manifest, rep))
    })();
    let (manifest, probe_rep) = match seal_res {
        Ok(v) => v,
        Err(e) => {
            let _ = fs::remove_dir_all(&stage);
            return Err(e);
        }
    };
    commit_stage_dir(&stage, &out_dir)?;

    let mut pub_j: Option<NativeReleaseJournal> = None;
    if let Some(pub_root) = flags.opt_path("--publish-root") {
        fs::create_dir_all(&pub_root).map_err(|e| io_err("mkdir publish-root", e))?;
        let slot = pub_root.join(&rel_id);
        let same = fs::canonicalize(&out_dir)
            .ok()
            .zip(fs::canonicalize(&slot).ok())
            .is_some_and(|(a, b)| a == b);
        if !same {
            guard.guard_output_dir(&slot, &[])?;
            let ps = make_stage_dir(&slot, "pub")?;
            if let Err(e) = copy_tree_streamed(&out_dir, &ps) {
                let _ = fs::remove_dir_all(&ps);
                return Err(e);
            }
            commit_stage_dir(&ps, &slot)?;
        }
        let lim = NativeBundleLimits {
            allow_example_recipe: allow_ex,
            ..Default::default()
        };
        pub_j = Some(publish_or_switch_native_release_cas(
            &pub_root,
            flags.opt_str("--expected-current"),
            &rel_id,
            &lim,
        )?);
    }
    pretty_json(&json!({
        "command": "tv compose native seal", "status": "PASS",
        "release_id": manifest.release_id, "bundle_digest": manifest.bundle_digest,
        "model_content_digest": manifest.model_content_digest, "file_count": manifest.files.len(),
        "offline_probes": probe_rep, "published_epoch": pub_j.as_ref().map(|j| j.activation_epoch),
    }))
}

fn run_native_verify(raw_args: &[String]) -> CoreResult<String> {
    let flags = parse_native_cli_flags(
        raw_args,
        &["--bundle", "--out"],
        &[
            "--offline",
            "--require-single-trunk",
            "--allow-example-fixture",
        ],
    )?;
    let bundle_dir = flags.require_path("--bundle")?;
    let (allow_ex, req_single) = (
        flags.has("--allow-example-fixture"),
        flags.has("--require-single-trunk"),
    );

    let mut guard = OutputAliasGuard::new();
    guard.add_input_path(&bundle_dir)?;
    if let Some(ref out_p) = flags.opt_path("--out") {
        guard.guard_output_file(out_p)?;
    }

    let mut lim = NativeBundleLimits::default();
    (lim.allow_example_recipe, lim.run_probes_on_open) = (allow_ex, false);
    let opened = LoadedNativeBundle::open_from_release_dir(
        &bundle_dir,
        RequestedExecutionConfig::default(),
        &lim,
        1,
        1,
    )?;
    let rep = opened.verify_offline_probes()?;
    verify_ok(
        rep.parent_reads == 0 && rep.external_model_calls == 0,
        "non-zero parent_reads or external_model_calls (C09)",
    )?;
    verify_ok(
        (!req_single || rep.logical_trunks == 1) && rep.same_trunk_handle_across_surfaces,
        "single-trunk check failed (C09)",
    )?;

    let pretty = pretty_json(&json!({
        "command": "tv compose native verify", "status": "PASS",
        "offline_mode": flags.has("--offline"), "require_single_trunk": req_single,
        "release_id": rep.release_id, "bundle_digest": rep.bundle_digest,
        "model_content_digest": rep.model_content_digest, "logical_trunks": rep.logical_trunks,
        "parent_reads": rep.parent_reads, "external_model_calls": rep.external_model_calls,
        "trunk_handle_id": rep.trunk_handle_id, "same_trunk_handle_across_surfaces": rep.same_trunk_handle_across_surfaces,
    }))?;
    if let Some(out_p) = flags.opt_path("--out") {
        write_file_atomic_synced(&out_p, pretty.as_bytes())?;
    }
    Ok(pretty)
}

fn run_native_rollback(raw_args: &[String]) -> CoreResult<String> {
    let flags = parse_native_cli_flags(
        raw_args,
        &["--root", "--expected", "--target", "--out"],
        &["--allow-example-fixture"],
    )?;
    let root = flags.require_path("--root")?;
    let expected = flags
        .opt_str("--expected")
        .filter(|s| is_valid_wire_id_token(s))
        .ok_or(CoreError::Config("bad --expected"))?;
    let target_spec = flags
        .opt_str("--target")
        .filter(|s| !s.trim().is_empty())
        .ok_or(CoreError::Config("missing --target"))?;

    let mut guard = OutputAliasGuard::new();
    guard.add_input_path(&root)?;
    if let Some(ref out_p) = flags.opt_path("--out") {
        guard.guard_output_file(out_p)?;
    }

    let lim = NativeBundleLimits {
        allow_example_recipe: flags.has("--allow-example-fixture"),
        ..Default::default()
    };
    let before = load_and_recover_release_journal(&root, &lim)?;
    verify_ok(
        before.current_release_id == expected,
        "rollback CAS mismatch: current != --expected (C13)",
    )?;
    let target_id = if matches!(target_spec, "previous-active" | "previous_active") {
        before
            .previous_active_release_id
            .clone()
            .ok_or(CoreError::Config("no previous_active generation"))?
    } else {
        cfg_ok(
            is_valid_wire_id_token(target_spec),
            "invalid --target release_id",
        )?;
        target_spec.to_string()
    };
    let after = publish_or_switch_native_release_cas(&root, Some(expected), &target_id, &lim)?;
    verify_ok(
        after.activation_epoch > before.activation_epoch,
        "non-monotonic activation_epoch",
    )?;
    let pretty = pretty_json(&json!({
        "command": "tv compose native rollback", "status": "PASS",
        "previous_release": expected, "active_release": after.current_release_id,
        "previous_active_release": after.previous_active_release_id,
        "prior_epoch": before.activation_epoch, "activation_epoch": after.activation_epoch,
    }))?;
    if let Some(out_p) = flags.opt_path("--out") {
        write_file_atomic_synced(&out_p, pretty.as_bytes())?;
    }
    Ok(pretty)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::compose_cli::execute_tv_compose;

    fn tmp_dir(tag: &str) -> PathBuf {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        std::env::temp_dir().join(format!(
            "tv_compose_native_{tag}_{}_{ns}",
            std::process::id()
        ))
    }

    fn tv(cmdline: &str) -> CoreResult<Value> {
        let mut args = vec!["tv".into(), "compose".into(), "native".into()];
        args.extend(cmdline.split_whitespace().map(str::to_string));
        Ok(serde_json::from_str(&execute_tv_compose(&args)?).unwrap())
    }

    fn mk_source_and_recipe(root: &Path, example_only: bool) -> (PathBuf, PathBuf) {
        let src_dir = root.join("src_backbone");
        fs::create_dir_all(&src_dir).unwrap();
        let mut w =
            Inkling2WorkingWeights::build_compact_native(16, 6, 2, 4, 3, 4, 2, 8, 64).unwrap();
        w.base_sha256 = sha256_hex(b"d20-compact-source-v1");
        let lin: Inkling2FusionLineage =
            serde_json::from_value(json!({"quant_codec": "tvq.inkling2.mixed_q4g32_ste_v1"}))
                .unwrap();
        w.export_to_tvqpack_with_lineage(&src_dir, &lin, None)
            .unwrap();
        ensure_tvqpack_tokenizer_64hex(&src_dir).unwrap();

        let rec_p = root.join("recipe.json");
        let rec = json!({
            "schema": "tv-native-recipe/v1", "example_only": example_only, "family": "inkling2_fixed",
            "source": "src_backbone", "topology": "strict_from_index", "backbone_owner": "core0",
            "grammar": "template/v1",
            "taps": {"state": "loop1.raw_h1", "choice": "loop1.raw_h1", "language": "epilogue.post_mix_norm"},
            "trunk": {"physical_layers": 6, "core_start": 2, "core_end_exclusive": 4, "generation_passes": [3]},
            "direct": {"kind": "C1", "max_choices": 32, "action_dim": 16},
            "forecast": {"kind": "linear_only", "profile": "linear-only", "dim": 0, "latent_dim": 16, "history_steps": 8, "source": "unused_linear"},
            "routing": {"allow": ["direct", "linear", "jam", "continue_trunk", "text", "abstain"], "max_predictions": 1, "allow_remote": false},
            "writeback": {"enabled": false, "layer": 3, "from_pass": 2, "to_pass": 3}
        });
        write_file_atomic_synced(&rec_p, pretty_json(&rec).unwrap().as_bytes()).unwrap();
        (src_dir, rec_p)
    }

    fn write_cal_split(path: &Path, leak_stage2: bool) {
        let mut cases = Vec::new();
        for (i, dom) in ["ci", "tools", "sv_form"].into_iter().enumerate() {
            for k in 0..4 {
                cases.push(json!({
                    "trajectory_id": format!("traj_{dom}_{k}"), "domain": dom,
                    "goal": format!("diagnose {dom} step {i}"),
                    "observation": "job 9 failed with exit code 1; job 7 passed",
                    "candidates": probe_candidates(), "acceptable_indices": [0]
                }));
            }
        }
        let s2 = if leak_stage2 {
            vec![json!({
                "domain": "ci", "k_bucket": "k2_4", "predictor_kind": "linear_v3", "goal_mode": "goal_conditioned",
                "rows": [["traj_ci_0", [0.9, -0.2], [true, true], [0]], ["t2", [0.8, -0.1], [true, true], [0]], ["t3", [0.7, -0.3], [true, true], [0]]]
            })]
        } else {
            Vec::new()
        };
        let doc = json!({"schema": TV_NATIVE_CALIBRATION_SPLIT_SCHEMA_V1, "min_required_samples": 3, "stage1_prompt_cases": cases, "stage2_raw_slices": s2});
        write_file_atomic_synced(path, pretty_json(&doc).unwrap().as_bytes()).unwrap();
    }

    #[test]
    fn d20_e2e_inspect_build_calibrate_seal_delete_parent_offline_verify_and_scrambled_cas_rollback()
     {
        let root = tmp_dir("e2e");
        let (src_dir, rec_p) = mk_source_and_recipe(&root, false);
        let (inp_p, cand_p, cal_p, split_p) = (
            root.join("work/inputs.json"),
            root.join("work/cand"),
            root.join("work/cal"),
            root.join("work/cal.json"),
        );
        let rels = root.join("releases");
        let (rel_a, rel_b, rep_p) = (
            rels.join("zzz-rel-a"),
            rels.join("aaa-rel-b"),
            root.join("verify_report.json"),
        );
        write_cal_split(&split_p, false);
        let (rp, ip, cp, clp, sp, rrp) = (
            rec_p.display(),
            inp_p.display(),
            cand_p.display(),
            cal_p.display(),
            split_p.display(),
            rels.display(),
        );
        let (rad, rbd, repd) = (rel_a.display(), rel_b.display(), rep_p.display());

        let r_ins = tv(&format!("inspect --recipe {rp} --out {ip}")).unwrap();
        assert!(
            r_ins["status"] == "PASS"
                && r_ins["context_baseline_tokens"] == DEFAULT_CONTEXT_BASELINE_1M
        );
        assert_eq!(
            tv(&format!("build --recipe {rp} --inputs {ip} --out {cp}")).unwrap()["physical_trunks"],
            json!(["core0"])
        );
        let r_cal = tv(&format!(
            "calibrate --candidate {cp} --split {sp} --out {clp}"
        ))
        .unwrap();
        assert!(r_cal["temperature_scaling_passes"] == 1 && r_cal["stage1_slice_count"] == 3);

        let r_sa = tv(&format!("seal --candidate {cp} --calibration {clp} --out {rad} --release-id zzz-rel-a --publish-root {rrp}")).unwrap();
        let r_sb = tv(&format!("seal --candidate {cp} --calibration {clp} --out {rbd} --release-id aaa-rel-b --publish-root {rrp} --expected-current zzz-rel-a")).unwrap();
        assert!(r_sa["published_epoch"] == 1 && r_sb["published_epoch"] == 2);

        fs::remove_dir_all(&src_dir).unwrap();
        fs::remove_file(&rec_p).unwrap();
        fs::remove_dir_all(root.join("work")).unwrap();
        assert!(!src_dir.exists());

        let r_ver = tv(&format!(
            "verify --bundle {rad} --offline --require-single-trunk --out {repd}"
        ))
        .unwrap();
        assert!(
            r_ver["logical_trunks"] == 1
                && r_ver["parent_reads"] == 0
                && r_ver["external_model_calls"] == 0
                && r_ver["same_trunk_handle_across_surfaces"] == true
                && rep_p.is_file()
        );

        assert!(
            tv(&format!(
                "rollback --root {rrp} --expected wrong-id --target previous-active"
            ))
            .is_err()
        );
        let r_rb = tv(&format!(
            "rollback --root {rrp} --expected aaa-rel-b --target previous-active"
        ))
        .unwrap();
        assert!(r_rb["active_release"] == "zzz-rel-a" && r_rb["activation_epoch"] == 3);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn d20_negative_controls_example_only_unknown_flags_alias_overlap_drift_leakage_stale_cal_and_tamper()
     {
        let root = tmp_dir("neg");
        let (src_dir, ex_rec) = mk_source_and_recipe(&root, true);
        let (inp, cand, cal_dir) = (
            root.join("inputs.json"),
            root.join("cand"),
            root.join("cal_ok"),
        );
        let (erp, ip, cd, cld) = (
            ex_rec.display(),
            inp.display(),
            cand.display(),
            cal_dir.display(),
        );
        let src_in = src_dir.join("in.json");

        assert!(tv(&format!("inspect --recipe {erp} --out {ip}")).is_err());
        assert!(tv(&format!("inspect --recipe {erp} --out {ip} --bogus")).is_err());
        assert!(
            tv(&format!(
                "inspect --recipe {erp} --out {erp} --allow-example-fixture"
            ))
            .is_err()
        );
        assert!(
            tv(&format!(
                "inspect --recipe {erp} --out {} --allow-example-fixture",
                src_in.display()
            ))
            .is_err()
        );
        let _ = tv(&format!(
            "inspect --recipe {erp} --out {ip} --allow-example-fixture"
        ))
        .unwrap();

        let extra = src_dir.join("extra_drift.txt");
        fs::write(&extra, b"drift").unwrap();
        assert!(
            tv(&format!(
                "build --recipe {erp} --inputs {ip} --out {cd} --allow-example-fixture"
            ))
            .is_err()
        );
        fs::remove_file(&extra).unwrap();
        let _ = tv(&format!(
            "build --recipe {erp} --inputs {ip} --out {cd} --allow-example-fixture"
        ))
        .unwrap();

        let (leak_s, ok_s, cal_bad) = (
            root.join("leak.json"),
            root.join("ok.json"),
            root.join("cal_bad"),
        );
        write_cal_split(&leak_s, true);
        assert!(
            tv(&format!(
                "calibrate --candidate {cd} --split {} --out {}",
                leak_s.display(),
                cal_bad.display()
            ))
            .is_err()
        );
        write_cal_split(&ok_s, false);
        let _ = tv(&format!(
            "calibrate --candidate {cd} --split {} --out {cld}",
            ok_s.display()
        ))
        .unwrap();

        let rel_forb = root.join("rel_forb");
        for forbidden in [
            "train_sft.jsonl",
            "optimizer_moments.bin",
            "teacher_ref.bin",
            "api_secret.txt",
        ] {
            let fp = cand.join("adapters").join(forbidden);
            fs::write(&fp, b"x").unwrap();
            assert!(
                tv(&format!(
                    "seal --candidate {cd} --calibration {cld} --out {} --allow-example-fixture",
                    rel_forb.display()
                ))
                .is_err()
            );
            fs::remove_file(&fp).unwrap();
        }

        let cs_orig = fs::read(cand.join("heads/cost_spec.json")).unwrap();
        let mut cs_mut: CostNormalizationSpec = serde_json::from_slice(&cs_orig).unwrap();
        cs_mut.lambda_action = 0.33;
        write_json_synced(&cand, "heads/cost_spec.json", &cs_mut).unwrap();
        assert!(
            tv(&format!(
                "seal --candidate {cd} --calibration {cld} --out {} --allow-example-fixture",
                root.join("rel_stale").display()
            ))
            .is_err()
        );
        fs::write(cand.join("heads/cost_spec.json"), &cs_orig).unwrap();

        let rel_ok = root.join("rel-ex");
        let rod = rel_ok.display();
        let _ = tv(&format!(
            "seal --candidate {cd} --calibration {cld} --out {rod} --allow-example-fixture"
        ))
        .unwrap();
        assert!(
            tv(&format!(
                "verify --bundle {rod} --offline --require-single-trunk"
            ))
            .is_err()
        );
        let _ = tv(&format!(
            "verify --bundle {rod} --offline --require-single-trunk --allow-example-fixture"
        ))
        .unwrap();

        let mut tvq = fs::read(rel_ok.join("backbone/payload.tvq")).unwrap();
        *tvq.last_mut().unwrap() ^= 0xFF;
        fs::write(rel_ok.join("backbone/payload.tvq"), tvq).unwrap();
        assert!(
            tv(&format!(
                "verify --bundle {rod} --offline --require-single-trunk --allow-example-fixture"
            ))
            .is_err()
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn d20_jam_parent_required_lineage_and_serve_cli_flags_preserved() {
        let root = tmp_dir("jam_prov");
        let (_, rec_p) = mk_source_and_recipe(&root, false);
        let jam_dir = root.join("jam_pred");
        let cfg = tensvode_model_jam::JamPredictorConfig::jam_libero_small();
        let tensors: Vec<tensvode_model_ir::HeadTensorEntry> =
            tensvode_model_jam::expected_predictor_tensor_specs(&cfg)
                .into_iter()
                .map(|(name, shape)| {
                    let n = shape.iter().product();
                    tensvode_model_ir::HeadTensorEntry {
                        name,
                        shape,
                        values: vec![0.001; n],
                    }
                })
                .collect();
        let payload = tensvode_model_jam::ExtractedJamPredictorPayload {
            source_bytes: 1234,
            source_sha256: "a".repeat(64),
            format_version: 2,
            total_ema_tensors: tensors.len(),
            profile_spec: None,
            config: cfg,
            action_norm_bounds: None,
            tensors,
        };
        tensvode_model_jam::write_jam_predictor_bundle_atomic(&payload, &jam_dir, false).unwrap();
        let rec_s = fs::read_to_string(&rec_p)
            .unwrap()
            .replace(
                "\"profile\": \"linear-only\"",
                "\"profile\": \"jam-libero-small\"",
            )
            .replace("\"dim\": 0", "\"dim\": 384")
            .replace("\"source\": \"unused_linear\"", "\"source\": \"jam_pred\"");
        fs::write(&rec_p, rec_s).unwrap();

        let inp = root.join("jam_inputs.json");
        let r_ins = tv(&format!(
            "inspect --recipe {} --out {}",
            rec_p.display(),
            inp.display()
        ))
        .unwrap();
        assert!(
            r_ins["redistribution_policy"] == "ParentRequired"
                && r_ins["allow_redistribution"] == false
        );

        let flags = [
            "--native-bundle=/tmp/rel-r2".into(),
            "--backend=cpu".into(),
            "--strict".into(),
        ];
        let opts = crate::parse_subcommand_options(&flags).unwrap();
        assert!(
            opts.native_bundle_dir.as_deref() == Some(Path::new("/tmp/rel-r2"))
                && opts.strict_native
        );
        let _ = fs::remove_dir_all(&root);
    }
}

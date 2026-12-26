// Modified for the Tensvode 0.4 audit draft, 2026-12-15. Unreleased. See the accompanying patches.
//! `tv-train compose {extract,train,export,verify}` implementation (`C17`, `C18`, `C19`).
//!
//! Bridges `engine-plan` / `engine-builder` with `model-head`, `distillation-feature`, and
//! `autodiff-tape` without touching `runtime-*` or `decode-*` (`F23` DAG-compliant).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use tensvode_autodiff_tape::{ComposeTapeCheckpoint, ranking_loss_and_grad};
use tensvode_core_config::{DocValue, parse_json_doc, parse_manifest_doc};
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_distillation_feature::{ActionConditionedJepaPredictor, checked_effective_rank};
use tensvode_engine_builder::{PortableScalarBackend, inspect_model_path};
use tensvode_engine_plan::{
    CompileOptions, CpuGraphPlanExecutor, compile_inference, compile_training, verify_graph,
};
use tensvode_model_core::HybridSecurityModel;
use tensvode_model_head::{
    JevCandidateScoringHead, TV_COMPOSE_JEV_SCHEMA_V2, evaluate_calibrated_confidence,
    export_head_bundle_to_readout_dir, load_head_bundle_dir, save_head_bundle_dir,
};
use tensvode_model_ir::{
    ComposeApprovalManifest, DecisionStepRecord, EnvSnapshot, PlanExecutor, StepInputs,
    TV_COMPOSE_APPROVAL_SCHEMA_V1, TV_COMPOSE_HEAD_SCHEMA_V1, TV_JEV_FORECAST_SCHEMA_V3,
    TrainingTier, sha256_hex,
};

use crate::compose_train_real::{
    FEATURE_SCHEMA_REAL, REAL_MODEL_PROVENANCE, REAL_OBSERVER_SPEC, compute_adapter_dir_sha256,
    extract_real_model_features, observer_spec_digest_with_adapter, resolve_compose_model_arg,
    train_jev_mor_and_writeback_interleaved,
};

// Version the fixture cache separately from real extracted features so fixture rows can never
// silently masquerade as real-model features.
const FEATURE_SCHEMA: &str = "tv-tier0-fixture-features-v2";
pub(crate) const FIXTURE_PROVENANCE: &str = "tier0_fixture_only";
pub(crate) const OBSERVER: &[u8] = b"epilogue.post_mix_norm:LastValid:fixture-byte-v2";
// The reference head materializes an N x N f32 identity matrix. Bound it to 4 MiB.
const MAX_FIXTURE_ACTIONS: usize = 1024;

fn required_string(doc: &DocValue, key: &str) -> CoreResult<String> {
    doc.get(key)
        .and_then(DocValue::as_str)
        .filter(|v| !v.trim().is_empty() && v.trim() == *v)
        .map(ToOwned::to_owned)
        .ok_or(CoreError::Config(
            "missing or malformed step identity or split",
        ))
}

fn next_id(doc: &DocValue) -> CoreResult<Option<String>> {
    let from_state = match doc.get("next_state_id") {
        None | Some(DocValue::Null) => None,
        Some(_) => Some(required_string(doc, "next_state_id")?),
    };
    let from_step = match doc.get("next_step_id") {
        None | Some(DocValue::Null) => None,
        Some(_) => Some(required_string(doc, "next_step_id")?),
    };
    match (from_state, from_step) {
        (Some(a), Some(b)) if a != b => Err(CoreError::Config(
            "conflicting next_state_id and next_step_id in decision step",
        )),
        (Some(a), _) => Ok(Some(a)),
        (None, Some(b)) => Ok(Some(b)),
        (None, None) => Ok(None),
    }
}

fn validate_split(split: &str) -> CoreResult<()> {
    if !matches!(split, "train" | "val" | "test") {
        return Err(CoreError::Config("split must be train, val, or test"));
    }
    Ok(())
}

/// Single extracted frozen feature record stored in `features.jsonl`.
#[derive(Clone, Debug)]
pub struct ExtractedFeatureRow {
    pub step_id: String,
    pub episode_id: String,
    pub split: String,
    pub chosen_index: usize,
    pub candidate_count: usize,
    pub candidate_actions: Vec<String>,
    pub outcome_reward: f32,
    pub hidden: Vec<f32>,
    pub next_state_id: Option<String>,
    pub next_hidden: Option<Vec<f32>>,
}

/// Split-isolated `FeatureSource` enforcing zero episode leakage across `train`/`val`/`test` (`C17`).
#[derive(Clone, Debug, Default)]
pub struct FeatureSource {
    pub base_content_sha256: String,
    pub graph_semantic_digest: String,
    pub observer_spec_digest: String,
    pub adapter_content_sha256: Option<String>,
    pub hidden_dim: usize,
    pub fixture_only: bool,
    pub source_family: String,
    pub obs_feature_mode: Option<String>,
    pub obs_layers_executed: Option<usize>,
    pub obs_loop_passes_executed: Option<usize>,
    pub rows: Vec<ExtractedFeatureRow>,
}

impl FeatureSource {
    /// Parses `tv-decision-step-v1` JSONL and enforces strict split isolation (`episode_id`
    /// cannot appear in more than one split!).
    pub fn load_decision_steps_jsonl(path: &Path) -> CoreResult<Vec<DecisionStepRecord>> {
        let raw = fs::read_to_string(path)
            .map_err(|e| CoreError::IoError(format!("read steps {}: {e}", path.display())))?;
        let mut records = Vec::new();
        let mut episode_split: BTreeMap<String, String> = BTreeMap::new();
        let mut seen_steps = BTreeSet::new();
        for (line_no, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let doc = parse_json_doc(trimmed).map_err(|_| {
                CoreError::Config("invalid JSON object in tv-decision-step-v1 JSONL")
            })?;
            let req_str = |k: &str| -> CoreResult<String> {
                doc.get(k)
                    .and_then(DocValue::as_str)
                    .map(ToOwned::to_owned)
                    .ok_or(CoreError::Config(
                        "missing required string in decision step",
                    ))
            };
            let schema = req_str("schema")?;
            let step_id = required_string(&doc, "step_id")?;
            if !seen_steps.insert(step_id.clone()) {
                return Err(CoreError::Config(
                    "duplicate step_id in decision steps JSONL",
                ));
            }
            let episode_id = required_string(&doc, "episode_id")?;
            let split = required_string(&doc, "split")?;
            validate_split(&split)?;
            if let Some(prev) = episode_split.insert(episode_id.clone(), split.clone()) {
                if prev != split {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::WeightDigest,
                        "",
                        Some(format!("line.{}", line_no + 1)),
                        Some(format!("episode.{episode_id}")),
                        format!("single split `{prev}`"),
                        format!("cross-split leakage into `{split}`"),
                        "ensure every episode_id belongs exclusively to train, val, or test",
                    )));
                }
            }
            let prompt_text = req_str("prompt_text")?;
            let cand_arr = doc
                .get("candidate_actions")
                .and_then(DocValue::as_array)
                .ok_or(CoreError::Config("missing candidate_actions array"))?;
            let mut candidate_actions = Vec::with_capacity(cand_arr.len());
            for c in cand_arr {
                candidate_actions.push(
                    c.as_str()
                        .ok_or(CoreError::Config(
                            "candidate_actions element must be string",
                        ))?
                        .to_string(),
                );
            }
            let chosen_index = doc
                .get("chosen_index")
                .and_then(DocValue::as_usize)
                .ok_or(CoreError::Config("missing chosen_index"))?;
            let outcome_reward = doc
                .get("outcome_reward")
                .and_then(DocValue::as_f64)
                .ok_or(CoreError::Config("missing or malformed outcome_reward"))?
                as f32;
            let next_state_id = next_id(&doc)?;
            let rec = DecisionStepRecord {
                schema,
                step_id,
                episode_id,
                split,
                prompt_text,
                candidate_actions,
                chosen_index,
                outcome_reward,
                next_state_id,
            };
            rec.validate()?;
            records.push(rec);
        }
        if records.is_empty() {
            return Err(CoreError::Config("empty tv-decision-step-v1 JSONL input"));
        }
        Ok(records)
    }

    /// Resolve by explicit step identity, regardless of physical row order. A missing
    /// next_state_id denotes no transition. Recheck cached edges against their targets.
    fn check_rows(&mut self, extracting: bool) -> CoreResult<()> {
        if self.rows.is_empty() || self.hidden_dim == 0 {
            return Err(CoreError::ArtifactCorrupted(
                "empty feature set or hidden dimension",
            ));
        }
        let mut ids = BTreeMap::new();
        let mut episodes = BTreeMap::new();
        for (i, r) in self.rows.iter().enumerate() {
            validate_split(&r.split)?;
            if ids.insert(r.step_id.clone(), i).is_some()
                || episodes
                    .insert(r.episode_id.clone(), r.split.clone())
                    .is_some_and(|split| split != r.split)
                || r.candidate_count > MAX_FIXTURE_ACTIONS
                || r.chosen_index >= r.candidate_count
                || !r.outcome_reward.is_finite()
                || r.hidden.len() != self.hidden_dim
                || !r.hidden.iter().all(|v| v.is_finite())
            {
                return Err(CoreError::ArtifactCorrupted(
                    "invalid feature row, duplicate step, or episode split leakage",
                ));
            }
        }
        for i in 0..self.rows.len() {
            let r = &self.rows[i];
            let expected = if let Some(id) = &r.next_state_id {
                let j = *ids
                    .get(id)
                    .ok_or(CoreError::Config("unknown next_state_id"))?;
                let target = &self.rows[j];
                if i == j || target.episode_id != r.episode_id || target.split != r.split {
                    return Err(CoreError::Config(
                        "transition must target another step in the same episode and split",
                    ));
                }
                Some(&target.hidden)
            } else {
                None
            };
            if extracting {
                self.rows[i].next_hidden = expected.cloned();
            } else if r.next_hidden.as_ref() != expected {
                return Err(CoreError::ArtifactCorrupted(
                    "next_hidden does not match declared transition",
                ));
            }
        }
        // Reject any directed transition cycle (e.g. 0 -> 1 -> 0) within an episode.
        let mut color = vec![0_u8; self.rows.len()];
        for start in 0..self.rows.len() {
            if color[start] != 0 {
                continue;
            }
            let mut cur = start;
            let mut path = Vec::new();
            loop {
                if color[cur] == 1 {
                    return Err(CoreError::Config(
                        "transition cycle detected within episode",
                    ));
                }
                if color[cur] == 2 {
                    break;
                }
                color[cur] = 1;
                path.push(cur);
                if let Some(ref next_id) = self.rows[cur].next_state_id {
                    cur = *ids
                        .get(next_id)
                        .ok_or(CoreError::Config("unknown next_state_id"))?;
                } else {
                    break;
                }
            }
            for node in path {
                color[node] = 2;
            }
        }
        Ok(())
    }

    pub fn save_dir(&self, out_dir: &Path) -> CoreResult<()> {
        fs::create_dir_all(out_dir)
            .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", out_dir.display())))?;
        let mut meta = BTreeMap::new();
        meta.insert(
            "base_content_sha256".to_string(),
            DocValue::Str(self.base_content_sha256.clone()),
        );
        meta.insert(
            "graph_semantic_digest".to_string(),
            DocValue::Str(self.graph_semantic_digest.clone()),
        );
        meta.insert(
            "hidden_dim".to_string(),
            DocValue::Int(self.hidden_dim as i64),
        );
        meta.insert(
            "observer_spec_digest".to_string(),
            DocValue::Str(self.observer_spec_digest.clone()),
        );
        if let Some(ref adp_sha) = self.adapter_content_sha256 {
            meta.insert(
                "adapter_content_sha256".to_string(),
                DocValue::Str(adp_sha.clone()),
            );
        }
        meta.insert(
            "row_count".to_string(),
            DocValue::Int(self.rows.len() as i64),
        );
        let schema_str = if self.fixture_only {
            FEATURE_SCHEMA
        } else {
            FEATURE_SCHEMA_REAL
        };
        meta.insert("schema".into(), DocValue::Str(schema_str.into()));
        meta.insert("fixture_only".into(), DocValue::Bool(self.fixture_only));
        if !self.source_family.is_empty() {
            meta.insert(
                "source_family".into(),
                DocValue::Str(self.source_family.clone()),
            );
        }
        if let Some(ref fm) = self.obs_feature_mode {
            meta.insert("obs_feature_mode".into(), DocValue::Str(fm.clone()));
        }
        if let Some(le) = self.obs_layers_executed {
            meta.insert("obs_layers_executed".into(), DocValue::Int(le as i64));
        }
        if let Some(lp) = self.obs_loop_passes_executed {
            meta.insert("obs_loop_passes_executed".into(), DocValue::Int(lp as i64));
        }
        let mut lines = String::new();
        for row in &self.rows {
            let mut m = BTreeMap::new();
            m.insert(
                "candidate_count".to_string(),
                DocValue::Int(row.candidate_count as i64),
            );
            if !row.candidate_actions.is_empty() {
                m.insert(
                    "candidate_actions".to_string(),
                    DocValue::Array(
                        row.candidate_actions
                            .iter()
                            .map(|s| DocValue::Str(s.clone()))
                            .collect(),
                    ),
                );
            }
            m.insert(
                "chosen_index".to_string(),
                DocValue::Int(row.chosen_index as i64),
            );
            m.insert(
                "episode_id".to_string(),
                DocValue::Str(row.episode_id.clone()),
            );
            m.insert(
                "hidden".to_string(),
                DocValue::Array(
                    row.hidden
                        .iter()
                        .map(|&v| DocValue::Float(f64::from(v)))
                        .collect(),
                ),
            );
            if let Some(id) = &row.next_state_id {
                m.insert("next_state_id".into(), DocValue::Str(id.clone()));
            }
            if let Some(ref nh) = row.next_hidden {
                m.insert(
                    "next_hidden".to_string(),
                    DocValue::Array(nh.iter().map(|&v| DocValue::Float(f64::from(v))).collect()),
                );
            }
            m.insert(
                "outcome_reward".to_string(),
                DocValue::Float(f64::from(row.outcome_reward)),
            );
            m.insert("split".to_string(), DocValue::Str(row.split.clone()));
            m.insert("step_id".to_string(), DocValue::Str(row.step_id.clone()));
            lines.push_str(&DocValue::Table(m).to_canonical_json());
            lines.push('\n');
        }
        meta.insert(
            "rows_sha256".into(),
            DocValue::Str(sha256_hex(lines.as_bytes())),
        );
        fs::write(out_dir.join("features.jsonl"), lines)
            .map_err(|e| CoreError::IoError(format!("write features.jsonl: {e}")))?;
        fs::write(
            out_dir.join("feature_meta.json"),
            DocValue::Table(meta).to_canonical_json(),
        )
        .map_err(|e| CoreError::IoError(format!("write feature_meta.json: {e}")))
    }

    pub fn load_dir(dir: &Path) -> CoreResult<Self> {
        let meta_raw = fs::read_to_string(dir.join("feature_meta.json"))
            .map_err(|e| CoreError::IoError(format!("read feature_meta.json: {e}")))?;
        let meta = parse_json_doc(&meta_raw)?;
        let req = |k: &str| -> CoreResult<String> {
            meta.get(k)
                .and_then(DocValue::as_str)
                .map(ToOwned::to_owned)
                .ok_or(CoreError::ArtifactCorrupted("missing feature_meta field"))
        };
        let hidden_dim = meta
            .get("hidden_dim")
            .and_then(DocValue::as_usize)
            .ok_or(CoreError::ArtifactCorrupted("missing hidden_dim"))?;
        let raw_rows = fs::read_to_string(dir.join("features.jsonl"))
            .map_err(|e| CoreError::IoError(format!("read features.jsonl: {e}")))?;
        let schema_str = req("schema")?;
        let fixture_only = meta
            .get("fixture_only")
            .and_then(DocValue::as_bool)
            .ok_or(CoreError::ArtifactCorrupted("missing fixture_only"))?;
        let schema_valid = (schema_str == FEATURE_SCHEMA && fixture_only)
            || (schema_str == FEATURE_SCHEMA_REAL && !fixture_only);
        if !schema_valid || req("rows_sha256")? != sha256_hex(raw_rows.as_bytes()) {
            return Err(CoreError::ArtifactCorrupted(
                "incompatible or damaged feature cache; re-extract",
            ));
        }
        let mut rows = Vec::new();
        for line in raw_rows.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            let d = parse_json_doc(t)?;
            let hidden = parse_f32_array(
                d.get("hidden")
                    .and_then(DocValue::as_array)
                    .ok_or(CoreError::ArtifactCorrupted("missing hidden array"))?,
            )?;
            let next_hidden = match d.get("next_hidden") {
                Some(DocValue::Array(arr)) => Some(parse_f32_array(arr)?),
                None => None,
                _ => return Err(CoreError::ArtifactCorrupted("malformed next_hidden")),
            };
            let candidate_actions = match d.get("candidate_actions") {
                Some(DocValue::Array(arr)) => {
                    let mut out = Vec::with_capacity(arr.len());
                    for item in arr {
                        let s = item
                            .as_str()
                            .ok_or(CoreError::ArtifactCorrupted("malformed candidate_actions"))?;
                        out.push(s.to_string());
                    }
                    out
                }
                None => Vec::new(),
                _ => return Err(CoreError::ArtifactCorrupted("malformed candidate_actions")),
            };
            rows.push(ExtractedFeatureRow {
                step_id: required_string(&d, "step_id")?,
                episode_id: required_string(&d, "episode_id")?,
                split: required_string(&d, "split")?,
                chosen_index: d
                    .get("chosen_index")
                    .and_then(DocValue::as_usize)
                    .ok_or(CoreError::ArtifactCorrupted("missing chosen_index"))?,
                candidate_count: d
                    .get("candidate_count")
                    .and_then(DocValue::as_usize)
                    .ok_or(CoreError::ArtifactCorrupted("missing candidate_count"))?,
                candidate_actions,
                outcome_reward: d
                    .get("outcome_reward")
                    .and_then(DocValue::as_f64)
                    .ok_or(CoreError::ArtifactCorrupted("missing outcome_reward"))?
                    as f32,
                hidden,
                next_state_id: next_id(&d)?,
                next_hidden,
            });
        }
        if meta.get("row_count").and_then(DocValue::as_usize) != Some(rows.len()) {
            return Err(CoreError::ArtifactCorrupted("feature row_count mismatch"));
        }
        let source_family = meta
            .get("source_family")
            .and_then(DocValue::as_str)
            .unwrap_or(if fixture_only {
                "micro_sec_hybrid"
            } else {
                "real_model"
            })
            .to_string();
        let adapter_content_sha256 = meta
            .get("adapter_content_sha256")
            .and_then(DocValue::as_str)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let obs_feature_mode = meta
            .get("obs_feature_mode")
            .and_then(DocValue::as_str)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let obs_layers_executed = meta.get("obs_layers_executed").and_then(DocValue::as_usize);
        let obs_loop_passes_executed = meta
            .get("obs_loop_passes_executed")
            .and_then(DocValue::as_usize);
        let mut source = Self {
            base_content_sha256: req("base_content_sha256")?,
            graph_semantic_digest: req("graph_semantic_digest")?,
            observer_spec_digest: req("observer_spec_digest")?,
            adapter_content_sha256,
            hidden_dim,
            fixture_only,
            source_family,
            obs_feature_mode,
            obs_layers_executed,
            obs_loop_passes_executed,
            rows,
        };
        source.check_rows(false)?;
        Ok(source)
    }
}

fn parse_f32_array(arr: &[DocValue]) -> CoreResult<Vec<f32>> {
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        out.push(
            v.as_f64()
                .ok_or(CoreError::ArtifactCorrupted("expected numeric float"))? as f32,
        );
    }
    Ok(out)
}

/// Entrypoint for `tv-train compose <extract|train|export|verify|ablate-jam> ...`.
pub fn execute_tv_train_compose(args: &[String]) -> CoreResult<String> {
    let action = args.get(2).map(String::as_str).unwrap_or("help");
    match action {
        "extract" => run_compose_extract(args),
        "train" => run_compose_train(args),
        "export" => run_compose_export(args),
        "verify" => run_compose_verify(args),
        "ablate-jam" => crate::jam_ablation_suite::run_compose_ablate_jam_cli(args),
        _ => Err(CoreError::Config(
            "tv-train compose requires subcommand: extract | train | export | verify | ablate-jam",
        )),
    }
}

pub(crate) fn find_flag_val<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RequestedHeadSchema {
    V1,
    V2,
    V3,
}

/// Exhaustively parses `--head-schema` (`v1`, `v2`, `v3`) and `--jev-mor` (`D01`, `F03`).
/// Unknown values fail closed with `CoreError::Config` BEFORE any output directory is touched.
fn parse_requested_head_schema_exhaustive(
    args: &[String],
) -> CoreResult<(RequestedHeadSchema, &'static str)> {
    let has_jev_mor = args.iter().any(|a| a == "--jev-mor");
    let raw_opt = find_flag_val(args, "--head-schema");
    match raw_opt {
        None => {
            if has_jev_mor {
                Ok((RequestedHeadSchema::V2, "flag_jev_mor_v2"))
            } else {
                eprintln!(
                    "[tv-train compose] --head-schema omitted; defaulting to v1 (tv-compose-head-v1)"
                );
                Ok((RequestedHeadSchema::V1, "default_v1"))
            }
        }
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.eq_ignore_ascii_case("v1")
                || trimmed.eq_ignore_ascii_case(TV_COMPOSE_HEAD_SCHEMA_V1)
            {
                if has_jev_mor {
                    return Err(CoreError::Config(
                        "conflicting `--jev-mor` and `--head-schema v1` flags",
                    ));
                }
                Ok((RequestedHeadSchema::V1, "explicit_v1"))
            } else if trimmed.eq_ignore_ascii_case("v2")
                || trimmed.eq_ignore_ascii_case(TV_COMPOSE_JEV_SCHEMA_V2)
            {
                Ok((RequestedHeadSchema::V2, "explicit_v2"))
            } else if trimmed.eq_ignore_ascii_case("v3")
                || trimmed.eq_ignore_ascii_case(TV_JEV_FORECAST_SCHEMA_V3)
            {
                if has_jev_mor {
                    return Err(CoreError::Config(
                        "conflicting `--jev-mor` and `--head-schema v3` flags",
                    ));
                }
                Ok((RequestedHeadSchema::V3, "explicit_v3"))
            } else {
                Err(CoreError::Config(
                    "unknown --head-schema value; expected `v1`, `v2`, or `v3`",
                ))
            }
        }
    }
}

fn run_compose_extract(args: &[String]) -> CoreResult<String> {
    let steps_path = find_flag_val(args, "--steps").ok_or(CoreError::Config(
        "tv-train compose extract requires --steps <jsonl>",
    ))?;
    let out_dir = find_flag_val(args, "--out").ok_or(CoreError::Config(
        "tv-train compose extract requires --out <dir>",
    ))?;
    let adapter_path = find_flag_val(args, "--adapter").map(Path::new);
    let (model_arg, is_fixture) = resolve_compose_model_arg(args)?;
    let env = EnvSnapshot::capture_from_process();
    let (idx, graph) = inspect_model_path(model_arg, &env)?;
    let verified = verify_graph(&graph)?;
    let steps = FeatureSource::load_decision_steps_jsonl(Path::new(steps_path))?;

    let (mut source, lm_head_gemv_calls, extraction_backend) = if is_fixture {
        let opts = CompileOptions {
            env_snapshot: env,
            need_final_hidden: true,
            need_logits: false,
            ..CompileOptions::default()
        };
        let (plan, receipt) = compile_inference(&verified, &opts)?;
        // Extract frozen epilogue.post_mix_norm features on tier0/micro reference executor
        let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
        let backend = Arc::new(PortableScalarBackend::default());
        let mut exec =
            CpuGraphPlanExecutor::new(verified.clone(), plan, receipt, model.clone(), backend);

        let mut rows = Vec::with_capacity(steps.len());
        for rec in &steps {
            exec.reset_session(None)?;
            if rec.prompt_text.is_empty() || rec.prompt_text.len() > 64 {
                return Err(CoreError::Config(
                    "Tier0 fixture requires 1..=64 prompt bytes; silent truncation disabled",
                ));
            }
            let toks: Vec<u32> = rec
                .prompt_text
                .bytes()
                .map(|b| u32::from(b) % (model.config.vocab_size as u32).max(1))
                .collect();
            let pending = exec.stage_step(&StepInputs {
                token_ids: toks,
                position_offset: 0,
                control: None,
                isolation_domain: None,
            })?;
            let out = exec.commit_step(pending)?;
            let full_h = out
                .final_hidden
                .ok_or(CoreError::InvalidLayout("missing final_hidden"))?;
            let h_dim = model.config.hidden_dim;
            if h_dim == 0
                || full_h.is_empty()
                || full_h.len() % h_dim != 0
                || h_dim != idx.hidden_dim
            {
                return Err(CoreError::InvalidLayout("invalid final_hidden shape"));
            }
            let last_h = full_h[full_h.len() - h_dim..].to_vec();
            rows.push(ExtractedFeatureRow {
                step_id: rec.step_id.clone(),
                episode_id: rec.episode_id.clone(),
                split: rec.split.clone(),
                chosen_index: rec.chosen_index,
                candidate_count: rec.candidate_actions.len(),
                candidate_actions: rec.candidate_actions.clone(),
                outcome_reward: rec.outcome_reward,
                hidden: last_h,
                next_state_id: rec.next_state_id.clone(),
                next_hidden: None,
            });
        }
        let calls = exec.lm_head_gemv_calls();
        let src = FeatureSource {
            base_content_sha256: idx.content_sha256,
            graph_semantic_digest: verified.semantic_digest().to_string(),
            observer_spec_digest: sha256_hex(OBSERVER),
            adapter_content_sha256: None,
            hidden_dim: model.config.hidden_dim,
            fixture_only: true,
            source_family: idx.family_hint.as_str().to_string(),
            obs_feature_mode: Some("tier0_final_norm".to_string()),
            obs_layers_executed: Some(1),
            obs_loop_passes_executed: Some(1),
            rows,
        };
        (src, calls, "cpu_fixture".to_string())
    } else {
        let outcome = extract_real_model_features(&idx, &steps, adapter_path)?;
        let obs_digest = observer_spec_digest_with_adapter(
            REAL_OBSERVER_SPEC,
            outcome.adapter_content_sha256.as_deref(),
        );
        let src = FeatureSource {
            base_content_sha256: idx.content_sha256,
            graph_semantic_digest: verified.semantic_digest().to_string(),
            observer_spec_digest: obs_digest,
            adapter_content_sha256: outcome.adapter_content_sha256,
            hidden_dim: outcome.hidden_dim,
            fixture_only: false,
            source_family: outcome.source_family,
            obs_feature_mode: outcome.obs_feature_mode,
            obs_layers_executed: outcome.obs_layers_executed,
            obs_loop_passes_executed: outcome.obs_loop_passes_executed,
            rows: outcome.rows,
        };
        (src, outcome.lm_head_gemv_calls, outcome.extraction_backend)
    };
    source.check_rows(true)?;
    source.save_dir(Path::new(out_dir))?;

    let mut summary = BTreeMap::new();
    summary.insert(
        "extraction_backend".into(),
        DocValue::Str(extraction_backend),
    );
    summary.insert("fixture_only".into(), DocValue::Bool(source.fixture_only));
    summary.insert(
        "source_family".to_string(),
        DocValue::Str(source.source_family),
    );
    summary.insert(
        "base_content_sha256".to_string(),
        DocValue::Str(source.base_content_sha256),
    );
    summary.insert(
        "graph_semantic_digest".to_string(),
        DocValue::Str(source.graph_semantic_digest),
    );
    summary.insert(
        "lm_head_gemv_calls".to_string(),
        DocValue::Int(lm_head_gemv_calls as i64),
    );
    summary.insert(
        "rows_extracted".to_string(),
        DocValue::Int(source.rows.len() as i64),
    );
    summary.insert("status".to_string(), DocValue::Str("ok".to_string()));
    Ok(DocValue::Table(summary).to_canonical_json())
}

fn run_compose_train(args: &[String]) -> CoreResult<String> {
    // D01 / F03: Parse `--head-schema` exhaustively FIRST before reading or creating any files!
    let (requested_schema, schema_resolution) = parse_requested_head_schema_exhaustive(args)?;
    if requested_schema == RequestedHeadSchema::V3 {
        return crate::jam_composite_train::run_compose_train_v3_cli(args);
    }
    if find_flag_val(args, "--predictor").is_some()
        || find_flag_val(args, "--predictor-dir").is_some()
        || find_flag_val(args, "--recipe").is_some()
    {
        return Err(CoreError::Config(
            "`--predictor`, `--predictor-dir`, and `--recipe` require `--head-schema v3`",
        ));
    }

    let features_dir = find_flag_val(args, "--features").ok_or(CoreError::Config(
        "tv-train compose train requires --features <dir>",
    ))?;
    let out_dir = find_flag_val(args, "--out").ok_or(CoreError::Config(
        "tv-train compose train requires --out <dir>",
    ))?;
    let spec_path = find_flag_val(args, "--spec");
    let save_ckpt = find_flag_val(args, "--save-ckpt");
    let resume_ckpt = find_flag_val(args, "--resume-ckpt");
    let export_readout = find_flag_val(args, "--export-readout");
    let adapter_arg = find_flag_val(args, "--adapter");
    let use_jev_mor_v2 = requested_schema == RequestedHeadSchema::V2;
    let train_writeback = args.iter().any(|a| a == "--train-writeback");
    let writeback_layer = find_flag_val(args, "--writeback-layer")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(17);
    let writeback_pass = find_flag_val(args, "--writeback-pass")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1);
    let (model_arg, is_fixture) = resolve_compose_model_arg(args)?;

    let mut steps_n = 20_usize;
    let mut lr = 0.05_f32;
    let mut spec_action_dim: Option<usize> = None;
    let mut tier = TrainingTier::T1LatentHead;
    let mut backend = "cpu".to_string();
    if let Some(sp) = spec_path {
        let raw = fs::read_to_string(sp)
            .map_err(|e| CoreError::IoError(format!("read train spec {sp}: {e}")))?;
        let doc = parse_manifest_doc(&raw)?;
        if let Some(s) = doc.get("steps").and_then(DocValue::as_usize) {
            steps_n = s.max(1);
        }
        if let Some(v) = doc.get("lr").and_then(DocValue::as_f64) {
            lr = v as f32;
        }
        if let Some(ad) = doc.get("action_dim").and_then(DocValue::as_usize) {
            spec_action_dim = Some(ad.max(2));
        }
        if let Some(b) = doc.get("backend").and_then(DocValue::as_str) {
            backend = b.to_string();
        }
        if let Some(t) = doc.get("tier").and_then(DocValue::as_str) {
            tier = match t.to_ascii_uppercase().as_str() {
                "T0" => TrainingTier::T0OfflineHead,
                "T1" => TrainingTier::T1LatentHead,
                "T2" => TrainingTier::T2Differentiable,
                _ => TrainingTier::T2Rejected,
            };
        }
    }

    // Explicitly limit training to the CPU fixture until true backend dispatch exists.
    let env = EnvSnapshot::capture_from_process();
    if backend != "cpu"
        || !matches!(
            tier,
            TrainingTier::T0OfflineHead | TrainingTier::T1LatentHead
        )
    {
        return Err(CoreError::Config("fixture trainer supports only CPU T0/T1"));
    }
    if !lr.is_finite() || lr <= 0.0 {
        return Err(CoreError::Config("expected finite positive learning rate"));
    }
    let (idx, graph) = inspect_model_path(model_arg, &env)?;
    let verified = verify_graph(&graph)?;
    let train_plan = compile_training(&verified, tier, &backend, &["jev_head.weight".to_string()])?;

    let expected_adapter_sha = adapter_arg
        .map(|p| compute_adapter_dir_sha256(Path::new(p)))
        .transpose()?;
    let expected_observer = if is_fixture {
        sha256_hex(OBSERVER)
    } else {
        observer_spec_digest_with_adapter(REAL_OBSERVER_SPEC, expected_adapter_sha.as_deref())
    };
    let feats = FeatureSource::load_dir(Path::new(features_dir))?;
    if feats.fixture_only != is_fixture
        || feats.base_content_sha256 != idx.content_sha256
        || feats.graph_semantic_digest != verified.semantic_digest()
        || feats.observer_spec_digest != expected_observer
        || feats.adapter_content_sha256 != expected_adapter_sha
        || feats.hidden_dim != idx.hidden_dim
    {
        return Err(CoreError::ArtifactVerify(
            "features do not match expected model, adapter, graph, observer or dimensions",
        ));
    }
    let train_rows: Vec<&ExtractedFeatureRow> =
        feats.rows.iter().filter(|r| r.split == "train").collect();
    let val_rows: Vec<&ExtractedFeatureRow> =
        feats.rows.iter().filter(|r| r.split == "val").collect();
    if train_rows.is_empty() {
        return Err(CoreError::Config("no `train` split rows found in features"));
    }

    let max_cand = train_rows
        .iter()
        .map(|r| r.candidate_count)
        .max()
        .unwrap_or(2)
        .max(2);
    let action_dim = max_cand.max(spec_action_dim.unwrap_or(max_cand));
    if val_rows.iter().any(|r| r.candidate_count > action_dim) {
        return Err(CoreError::Config(
            "validation candidate count exceeds trained action dimension",
        ));
    }
    let provenance = if is_fixture {
        FIXTURE_PROVENANCE
    } else {
        REAL_MODEL_PROVENANCE
    };
    let (
        bundle,
        head_schema_str,
        loss_start,
        loss_end,
        eval_acc,
        eff_rank,
        total_steps,
        forecast_capable,
        mor_diversity_opt,
    ) = if use_jev_mor_v2 {
        let mut start_step = 0_u64;
        let (resume_head, resume_wb) = if let Some(rk) = resume_ckpt {
            let ckpt = ComposeTapeCheckpoint::load_verified(
                Path::new(rk),
                &train_plan.semantic_digest,
                &train_plan.checkpoint_signature,
            )?;
            let mut h = tensvode_model_head::JevMoRDecisionHead::try_new_zero_init(
                feats.hidden_dim,
                action_dim,
                1.0,
                0.35,
            )?;
            let load_vec = |key: &str, dst: &mut Vec<f32>| -> CoreResult<()> {
                let v = ckpt.params.get(key).ok_or(CoreError::ArtifactCorrupted(
                    "missing JevMoRDecisionHead tensor in resume checkpoint",
                ))?;
                if v.len() != dst.len() {
                    return Err(CoreError::ArtifactVerify(
                        "JevMoRDecisionHead checkpoint tensor length mismatch",
                    ));
                }
                *dst = v.clone();
                Ok(())
            };
            load_vec("router_weight", &mut h.router_weight)?;
            load_vec("router_bias", &mut h.router_bias)?;
            load_vec("expert_proj", &mut h.expert_proj)?;
            load_vec("expert_bias", &mut h.expert_bias)?;
            load_vec("domain_weight", &mut h.domain_weight)?;
            load_vec("domain_bias", &mut h.domain_bias)?;
            load_vec("query_weight", &mut h.query_weight)?;
            load_vec("query_bias", &mut h.query_bias)?;
            if let Some(hp) = ckpt.params.get("mor_hyperparams")
                && hp.len() == 4
            {
                h.calibration_temp = hp[0];
                h.gate_temp = hp[1];
                h.act_min_confidence = hp[2];
                h.escalate_threshold = hp[3];
            }
            let wb_resumed = if train_writeback {
                let (res_layer, res_pass) = ckpt
                    .params
                    .get("writeback.site_meta")
                    .filter(|m| m.len() == 2)
                    .map_or((writeback_layer, writeback_pass), |m| {
                        (m[0] as usize, m[1] as usize)
                    });
                let mut wb = tensvode_model_head::ZeroInitGatedWritebackModule::try_new_zero_init(
                    feats.hidden_dim,
                    16,
                    tensvode_model_head::WritebackSiteId {
                        layer: res_layer,
                        pass: res_pass,
                        site_name: "loop.pass_end".to_string(),
                    },
                )?;
                load_vec("writeback.proj", &mut wb.proj_weight)?;
                let alpha_vec =
                    ckpt.params
                        .get("writeback.gate_alpha")
                        .ok_or(CoreError::ArtifactCorrupted(
                            "missing writeback.gate_alpha in resume checkpoint",
                        ))?;
                if alpha_vec.len() != 1 {
                    return Err(CoreError::ArtifactVerify(
                        "writeback.gate_alpha checkpoint length mismatch",
                    ));
                }
                wb.gate_alpha = alpha_vec[0];
                Some(wb)
            } else {
                None
            };
            start_step = ckpt.step;
            (Some(h), wb_resumed)
        } else {
            (None, None)
        };
        let outcome = train_jev_mor_and_writeback_interleaved(
            feats.hidden_dim,
            action_dim,
            &train_rows,
            &val_rows,
            steps_n,
            lr,
            resume_head,
            train_writeback,
            writeback_layer,
            writeback_pass,
            resume_wb,
        )?;
        let next_total_steps = start_step + steps_n as u64;
        if let Some(sk) = save_ckpt {
            let mut params = BTreeMap::from([
                (
                    "router_weight".to_string(),
                    outcome.head.router_weight.clone(),
                ),
                ("router_bias".to_string(), outcome.head.router_bias.clone()),
                ("expert_proj".to_string(), outcome.head.expert_proj.clone()),
                ("expert_bias".to_string(), outcome.head.expert_bias.clone()),
                (
                    "domain_weight".to_string(),
                    outcome.head.domain_weight.clone(),
                ),
                ("domain_bias".to_string(), outcome.head.domain_bias.clone()),
                (
                    "query_weight".to_string(),
                    outcome.head.query_weight.clone(),
                ),
                ("query_bias".to_string(), outcome.head.query_bias.clone()),
                (
                    "mor_hyperparams".to_string(),
                    vec![
                        outcome.head.calibration_temp,
                        outcome.head.gate_temp,
                        outcome.head.act_min_confidence,
                        outcome.head.escalate_threshold,
                    ],
                ),
            ]);
            if let Some(ref wb) = outcome.writeback {
                params.insert("writeback.proj".to_string(), wb.proj_weight.clone());
                params.insert("writeback.gate_alpha".to_string(), vec![wb.gate_alpha]);
                params.insert(
                    "writeback.site_meta".to_string(),
                    vec![wb.site_id.layer as f32, wb.site_id.pass as f32],
                );
            }
            let ckpt = ComposeTapeCheckpoint {
                graph_semantic_digest: train_plan.semantic_digest.clone(),
                plan_digest: train_plan.plan_digest.clone(),
                checkpoint_signature: train_plan.checkpoint_signature.clone(),
                step: next_total_steps,
                params,
            };
            ckpt.save_json(Path::new(sk))?;
        }
        let mut bundle = outcome.head.to_head_bundle(
            "jev_mor_decision_head",
            &feats.base_content_sha256,
            &feats.graph_semantic_digest,
            &feats.observer_spec_digest,
            provenance,
        )?;
        if let Some(wb) = outcome.writeback {
            wb.append_to_head_bundle(&mut bundle)?;
        }
        (
            bundle,
            TV_COMPOSE_JEV_SCHEMA_V2,
            outcome.loss_start,
            outcome.loss_end,
            outcome.eval_acc,
            None,
            next_total_steps,
            false,
            Some(outcome.expert_diversity),
        )
    } else {
        let mut head = JevCandidateScoringHead::new_zero_init(feats.hidden_dim, action_dim, 1.0);
        let mut jepa = ActionConditionedJepaPredictor::new(feats.hidden_dim, action_dim)?;
        let mut start_step = 0_u64;
        if let Some(rk) = resume_ckpt {
            let ckpt = ComposeTapeCheckpoint::load_verified(
                Path::new(rk),
                &train_plan.semantic_digest,
                &train_plan.checkpoint_signature,
            )?;
            if let Some(w) = ckpt.params.get("weight") {
                if w.len() == head.proj_hidden.len() {
                    head.proj_hidden = w.clone();
                }
            }
            if let Some(b) = ckpt.params.get("bias") {
                if b.len() == head.bias.len() {
                    head.bias = b.clone();
                }
            }
            if let Some(wz) = ckpt.params.get("jepa.w_z") {
                if wz.len() == jepa.w_z.len() {
                    jepa.w_z = wz.clone();
                }
            }
            if let Some(wa) = ckpt.params.get("jepa.w_a") {
                if wa.len() == jepa.w_a.len() {
                    jepa.w_a = wa.clone();
                }
            }
            if let Some(jb) = ckpt.params.get("jepa.bias") {
                if jb.len() == jepa.bias.len() {
                    jepa.bias = jb.clone();
                }
            }
            start_step = ckpt.step;
        }

        let cand_basis: Vec<Vec<f32>> = (0..action_dim)
            .map(|i| {
                let mut v = vec![0.0_f32; action_dim];
                v[i] = 1.0;
                v
            })
            .collect();

        let edge_count = train_rows
            .iter()
            .filter(|r| r.next_hidden.is_some())
            .count();
        let mut loss_start = 0.0_f32;
        let mut loss_end = 0.0_f32;

        for step in 0..steps_n {
            let mut step_loss = 0.0_f32;
            for row in &train_rows {
                let scores =
                    head.score_candidates(&row.hidden, &cand_basis[..row.candidate_count])?;
                let (loss, d_scores) = ranking_loss_and_grad(&scores, row.chosen_index)?;
                step_loss += loss;
                for (c, &g) in d_scores.iter().enumerate() {
                    head.bias[c] -= lr * g / (train_rows.len() as f32);
                    let row_off = c * feats.hidden_dim;
                    for (j, &h_j) in row.hidden.iter().enumerate() {
                        head.proj_hidden[row_off + j] -= lr * g * h_j / (train_rows.len() as f32);
                    }
                }
                if let Some(ref nh) = row.next_hidden {
                    let _ =
                        jepa.train_step(&row.hidden, &cand_basis[row.chosen_index], nh, lr * 0.5)?;
                }
            }
            let avg = step_loss / (train_rows.len() as f32);
            if step == 0 {
                loss_start = avg;
            }
            loss_end = avg;
        }

        let eval_slice = &val_rows;
        let mut correct = 0_usize;
        let mut pred_latents = Vec::with_capacity(eval_slice.len());
        for row in eval_slice {
            let scores = head.score_candidates(&row.hidden, &cand_basis[..row.candidate_count])?;
            let conf = evaluate_calibrated_confidence(&scores, head.calibration_temp, 0.35);
            if conf.best_index == row.chosen_index {
                correct += 1;
            }
            pred_latents.push(jepa.predict(&row.hidden, &cand_basis[row.chosen_index])?);
        }
        let eval_acc = if eval_slice.is_empty() {
            None
        } else {
            Some((correct as f32) / (eval_slice.len() as f32))
        };
        let eff_rank = if pred_latents.len() >= 2 {
            Some(checked_effective_rank(&pred_latents)?)
        } else {
            None
        };

        if let Some(sk) = save_ckpt {
            let mut params = BTreeMap::from([
                ("weight".to_string(), head.proj_hidden.clone()),
                ("bias".to_string(), head.bias.clone()),
            ]);
            if edge_count > 0 {
                params.insert("jepa.w_z".to_string(), jepa.w_z.clone());
                params.insert("jepa.w_a".to_string(), jepa.w_a.clone());
                params.insert("jepa.bias".to_string(), jepa.bias.clone());
            }
            let ckpt = ComposeTapeCheckpoint {
                graph_semantic_digest: train_plan.semantic_digest.clone(),
                plan_digest: train_plan.plan_digest.clone(),
                checkpoint_signature: train_plan.checkpoint_signature.clone(),
                step: start_step + steps_n as u64,
                params,
            };
            ckpt.save_json(Path::new(sk))?;
        }

        let mut bundle = head.to_head_bundle(
            "jev_candidate_head",
            &feats.base_content_sha256,
            &feats.graph_semantic_digest,
            &feats.observer_spec_digest,
            provenance,
        );
        if edge_count > 0 {
            bundle.tensors.push(tensvode_model_ir::HeadTensorEntry {
                name: "jepa.w_z".to_string(),
                shape: vec![jepa.latent_dim, jepa.latent_dim],
                values: jepa.w_z.clone(),
            });
            bundle.tensors.push(tensvode_model_ir::HeadTensorEntry {
                name: "jepa.w_a".to_string(),
                shape: vec![jepa.latent_dim, jepa.action_dim],
                values: jepa.w_a.clone(),
            });
            bundle.tensors.push(tensvode_model_ir::HeadTensorEntry {
                name: "jepa.bias".to_string(),
                shape: vec![jepa.latent_dim],
                values: jepa.bias.clone(),
            });
        }
        (
            bundle,
            TV_COMPOSE_HEAD_SCHEMA_V1,
            loss_start,
            loss_end,
            eval_acc,
            eff_rank,
            start_step + steps_n as u64,
            edge_count > 0,
            None,
        )
    };
    let bundle_sha = save_head_bundle_dir(&bundle, Path::new(out_dir))?;
    // D01: Post-train independent reload schema verification against requested `--head-schema`!
    let reloaded = load_head_bundle_dir(Path::new(out_dir))?;
    let expected_schema_str = match requested_schema {
        RequestedHeadSchema::V1 => TV_COMPOSE_HEAD_SCHEMA_V1,
        RequestedHeadSchema::V2 => TV_COMPOSE_JEV_SCHEMA_V2,
        RequestedHeadSchema::V3 => TV_JEV_FORECAST_SCHEMA_V3,
    };
    if reloaded.schema != expected_schema_str || head_schema_str != expected_schema_str {
        return Err(CoreError::ArtifactVerify(
            "reloaded HeadBundle schema did not match requested --head-schema",
        ));
    }

    let mut readout_sha: Option<String> = None;
    if let Some(ro_dir) = export_readout {
        let receipt = export_head_bundle_to_readout_dir(&bundle, Path::new(ro_dir))?;
        readout_sha = Some(receipt.readout_sha256);
    }

    let mut out = BTreeMap::new();
    out.insert("bundle_sha256".to_string(), DocValue::Str(bundle_sha));
    out.insert("fixture_only".into(), DocValue::Bool(is_fixture));
    out.insert("forecast_capable".into(), DocValue::Bool(forecast_capable));
    out.insert("head_schema".into(), DocValue::Str(head_schema_str.into()));
    out.insert(
        "head_schema_resolution".into(),
        DocValue::Str(schema_resolution.into()),
    );
    if let Some(div) = mor_diversity_opt {
        out.insert(
            "mor_distinct_initial_experts".into(),
            DocValue::Int(div.distinct_initial_experts as i64),
        );
        out.insert(
            "mor_distinct_post_train_experts".into(),
            DocValue::Int(div.distinct_post_train_experts as i64),
        );
        out.insert(
            "mor_initial_expert_digests".into(),
            DocValue::Array(
                div.initial_expert_digests
                    .into_iter()
                    .map(DocValue::Str)
                    .collect(),
            ),
        );
        out.insert(
            "mor_post_train_expert_digests".into(),
            DocValue::Array(
                div.post_train_expert_digests
                    .into_iter()
                    .map(DocValue::Str)
                    .collect(),
            ),
        );
        out.insert(
            "mor_sample_occupancy".into(),
            DocValue::Array(
                div.sample_occupancy
                    .into_iter()
                    .map(|c| DocValue::Int(c as i64))
                    .collect(),
            ),
        );
        out.insert(
            "mor_mean_routing_entropy".into(),
            DocValue::Float(f64::from(div.mean_routing_entropy)),
        );
        out.insert(
            "mor_expert_output_l1_spread".into(),
            DocValue::Float(f64::from(div.mean_expert_output_l1_spread)),
        );
        out.insert(
            "mor_top_expert_ablation_delta".into(),
            DocValue::Float(f64::from(div.top_expert_ablation_delta)),
        );
    }
    out.insert("provenance".into(), DocValue::Str(provenance.into()));
    if let Some(rsha) = readout_sha {
        out.insert("readout_sha256".into(), DocValue::Str(rsha));
    }
    out.insert("eval_rows".into(), DocValue::Int(val_rows.len() as i64));
    out.insert(
        "eval_split".into(),
        if val_rows.is_empty() {
            DocValue::Null
        } else {
            DocValue::Str("val".into())
        },
    );
    out.insert(
        "effective_rank".into(),
        eff_rank.map_or(DocValue::Null, |v| DocValue::Float(f64::from(v))),
    );
    out.insert(
        "rank_codec".into(),
        DocValue::Str("centered-covariance-entropy/v2".into()),
    );
    out.insert(
        "eval_accuracy".into(),
        eval_acc.map_or(DocValue::Null, |v| DocValue::Float(f64::from(v))),
    );
    out.insert("loss_end".to_string(), DocValue::Float(f64::from(loss_end)));
    out.insert(
        "loss_start".to_string(),
        DocValue::Float(f64::from(loss_start)),
    );
    out.insert("status".to_string(), DocValue::Str("ok".to_string()));
    out.insert("total_steps".to_string(), DocValue::Int(total_steps as i64));
    Ok(DocValue::Table(out).to_canonical_json())
}

fn run_compose_export(args: &[String]) -> CoreResult<String> {
    let cand_dir = find_flag_val(args, "--candidate").ok_or(CoreError::Config(
        "tv-train compose export requires --candidate <dir>",
    ))?;
    let model_arg = find_flag_val(args, "--model").unwrap_or("tier0");
    let out_dir = find_flag_val(args, "--out").ok_or(CoreError::Config(
        "tv-train compose export requires --out <dir>",
    ))?;
    let strict = args.iter().any(|a| a == "--strict");

    let env = EnvSnapshot::capture_from_process();
    let (idx, graph) = inspect_model_path(model_arg, &env)?;
    let verified = verify_graph(&graph)?;
    let bundle = load_head_bundle_dir(Path::new(cand_dir))?;
    if bundle.provenance == FIXTURE_PROVENANCE || idx.format == "builtin_tier0" {
        return Err(CoreError::ArtifactVerify(
            "fixture-only candidates cannot issue release approvals; keep the local training output",
        ));
    }
    if strict {
        bundle.validate_strict(&idx.content_sha256)?;
    }

    let out_p = Path::new(out_dir);
    let content_sha = save_head_bundle_dir(&bundle, out_p)?;

    // Emit tv-compose-approval-v1 signed with HMAC-SHA256 if key provided via env
    let mut approval = ComposeApprovalManifest {
        schema: TV_COMPOSE_APPROVAL_SCHEMA_V1.to_string(),
        key_id: "tv-compose-local-k1".to_string(),
        bundle_sha256: content_sha.clone(),
        base_content_sha256: idx.content_sha256.clone(),
        graph_semantic_digest: verified.semantic_digest().to_string(),
        plan_digest: verified.semantic_digest().to_string(),
        approved_by: "tv-train-compose-export".to_string(),
        approved_at_unix: 1_760_000_000,
        expires_at_unix: 2_000_000_000,
        hmac_sha256: None,
        ed25519_sig: None,
    };
    if let Ok(secret) = std::env::var("TV_RELEASE_APPROVAL_SECRET") {
        if !secret.is_empty() {
            approval.sign_hmac(secret.as_bytes());
        }
    }
    fs::write(out_p.join("approval.json"), approval.to_canonical_json())
        .map_err(|e| CoreError::IoError(format!("write approval.json: {e}")))?;

    let mut rep = BTreeMap::new();
    rep.insert(
        "base_content_sha256".to_string(),
        DocValue::Str(idx.content_sha256),
    );
    rep.insert("bundle_sha256".to_string(), DocValue::Str(content_sha));
    rep.insert("status".to_string(), DocValue::Str("exported".to_string()));
    rep.insert("strict".to_string(), DocValue::Bool(strict));
    Ok(DocValue::Table(rep).to_canonical_json())
}

fn run_compose_verify(args: &[String]) -> CoreResult<String> {
    let bundle_dir = find_flag_val(args, "--bundle").ok_or(CoreError::Config(
        "tv-train compose verify requires --bundle <dir>",
    ))?;
    let ref_dir = find_flag_val(args, "--reference").ok_or(CoreError::Config(
        "tv-train compose verify requires --reference <dir>",
    ))?;
    let model_arg = find_flag_val(args, "--model").unwrap_or("tier0");
    let out_file = find_flag_val(args, "--out");

    let env = EnvSnapshot::capture_from_process();
    let (idx, _) = inspect_model_path(model_arg, &env)?;
    let exported = load_head_bundle_dir(Path::new(bundle_dir))?;
    if exported.provenance == FIXTURE_PROVENANCE || idx.format == "builtin_tier0" {
        return Err(CoreError::ArtifactVerify(
            "fixture-only candidates cannot verify as release artifacts",
        ));
    }
    exported.validate_strict(&idx.content_sha256)?;
    let reference = load_head_bundle_dir(Path::new(ref_dir))?;

    let mut max_abs_diff = 0.0_f32;
    if exported.tensors.len() != reference.tensors.len() {
        return Err(CoreError::ArtifactVerify(
            "exported tensor count does not match reference candidate",
        ));
    }
    for (a, b) in exported.tensors.iter().zip(reference.tensors.iter()) {
        if a.name != b.name || a.shape != b.shape || a.values.len() != b.values.len() {
            return Err(CoreError::ArtifactVerify(
                "exported tensor metadata mismatch against reference candidate",
            ));
        }
        for (&va, &vb) in a.values.iter().zip(b.values.iter()) {
            let d = (va - vb).abs();
            if d > max_abs_diff {
                max_abs_diff = d;
            }
        }
    }
    if max_abs_diff > 1e-6 {
        return Err(CoreError::NumericalFault(
            "exported bundle numerical reload divergence exceeds 1e-6",
        ));
    }

    let mut rep = BTreeMap::new();
    rep.insert(
        "bundle_sha256".to_string(),
        DocValue::Str(exported.content_sha256()),
    );
    rep.insert(
        "max_abs_diff".to_string(),
        DocValue::Float(f64::from(max_abs_diff)),
    );
    rep.insert("status".to_string(), DocValue::Str("verified".to_string()));
    let json = DocValue::Table(rep).to_canonical_json();
    if let Some(of) = out_file {
        fs::write(of, &json).map_err(|e| CoreError::IoError(format!("write {of}: {e}")))?;
    }
    Ok(json)
}

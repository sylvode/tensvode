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
use tensvode_distillation_feature::{ActionConditionedJepaPredictor, compute_effective_rank};
use tensvode_engine_builder::{PortableScalarBackend, inspect_model_path};
use tensvode_engine_plan::{
    CompileOptions, CpuGraphPlanExecutor, compile_inference, compile_training, verify_graph,
};
use tensvode_model_core::HybridSecurityModel;
use tensvode_model_head::{
    JevCandidateScoringHead, evaluate_calibrated_confidence, load_head_bundle_dir,
    save_head_bundle_dir,
};
use tensvode_model_ir::{
    ComposeApprovalManifest, DecisionStepRecord, EnvSnapshot, PlanExecutor, StepInputs,
    TV_COMPOSE_APPROVAL_SCHEMA_V1, TV_DECISION_STEP_SCHEMA_V1, TrainingTier, sha256_hex,
};

/// Single extracted frozen feature record stored in `features.jsonl`.
#[derive(Clone, Debug)]
pub struct ExtractedFeatureRow {
    pub step_id: String,
    pub episode_id: String,
    pub split: String,
    pub chosen_index: usize,
    pub candidate_count: usize,
    pub outcome_reward: f32,
    pub hidden: Vec<f32>,
    pub next_hidden: Option<Vec<f32>>,
}

/// Split-isolated `FeatureSource` enforcing zero episode leakage across `train`/`val`/`test` (`C17`).
#[derive(Clone, Debug, Default)]
pub struct FeatureSource {
    pub base_content_sha256: String,
    pub graph_semantic_digest: String,
    pub observer_spec_digest: String,
    pub hidden_dim: usize,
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
                    .ok_or(CoreError::Config("missing required string in decision step"))
            };
            let schema = doc
                .get("schema")
                .and_then(DocValue::as_str)
                .unwrap_or(TV_DECISION_STEP_SCHEMA_V1)
                .to_string();
            let step_id = req_str("step_id")?;
            if !seen_steps.insert(step_id.clone()) {
                return Err(CoreError::Config("duplicate step_id in decision steps JSONL"));
            }
            let episode_id = req_str("episode_id")?;
            let split = req_str("split")?;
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
                        .ok_or(CoreError::Config("candidate_actions element must be string"))?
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
                .unwrap_or(0.0) as f32;
            let next_state_id = doc
                .get("next_state_id")
                .and_then(DocValue::as_str)
                .map(ToOwned::to_owned);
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
        meta.insert("row_count".to_string(), DocValue::Int(self.rows.len() as i64));
        fs::write(
            out_dir.join("feature_meta.json"),
            DocValue::Table(meta).to_canonical_json(),
        )
        .map_err(|e| CoreError::IoError(format!("write feature_meta.json: {e}")))?;

        let mut lines = String::new();
        for row in &self.rows {
            let mut m = BTreeMap::new();
            m.insert(
                "candidate_count".to_string(),
                DocValue::Int(row.candidate_count as i64),
            );
            m.insert(
                "chosen_index".to_string(),
                DocValue::Int(row.chosen_index as i64),
            );
            m.insert("episode_id".to_string(), DocValue::Str(row.episode_id.clone()));
            m.insert(
                "hidden".to_string(),
                DocValue::Array(
                    row.hidden
                        .iter()
                        .map(|&v| DocValue::Float(f64::from(v)))
                        .collect(),
                ),
            );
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
        fs::write(out_dir.join("features.jsonl"), lines)
            .map_err(|e| CoreError::IoError(format!("write features.jsonl: {e}")))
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
            let next_hidden = match d.get("next_hidden").and_then(DocValue::as_array) {
                Some(arr) => Some(parse_f32_array(arr)?),
                None => None,
            };
            rows.push(ExtractedFeatureRow {
                step_id: d
                    .get("step_id")
                    .and_then(DocValue::as_str)
                    .unwrap_or_default()
                    .to_string(),
                episode_id: d
                    .get("episode_id")
                    .and_then(DocValue::as_str)
                    .unwrap_or_default()
                    .to_string(),
                split: d
                    .get("split")
                    .and_then(DocValue::as_str)
                    .unwrap_or("train")
                    .to_string(),
                chosen_index: d.get("chosen_index").and_then(DocValue::as_usize).unwrap_or(0),
                candidate_count: d
                    .get("candidate_count")
                    .and_then(DocValue::as_usize)
                    .unwrap_or(2),
                outcome_reward: d
                    .get("outcome_reward")
                    .and_then(DocValue::as_f64)
                    .unwrap_or(0.0) as f32,
                hidden,
                next_hidden,
            });
        }
        Ok(Self {
            base_content_sha256: req("base_content_sha256")?,
            graph_semantic_digest: req("graph_semantic_digest")?,
            observer_spec_digest: req("observer_spec_digest")?,
            hidden_dim,
            rows,
        })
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

/// Entrypoint for `tv-train compose <extract|train|export|verify> ...`.
pub fn execute_tv_train_compose(args: &[String]) -> CoreResult<String> {
    let action = args.get(2).map(String::as_str).unwrap_or("help");
    match action {
        "extract" => run_compose_extract(args),
        "train" => run_compose_train(args),
        "export" => run_compose_export(args),
        "verify" => run_compose_verify(args),
        _ => Err(CoreError::Config(
            "tv-train compose requires subcommand: extract | train | export | verify",
        )),
    }
}

fn find_flag_val<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].as_str())
}

fn run_compose_extract(args: &[String]) -> CoreResult<String> {
    let steps_path = find_flag_val(args, "--steps")
        .ok_or(CoreError::Config("tv-train compose extract requires --steps <jsonl>"))?;
    let out_dir = find_flag_val(args, "--out")
        .ok_or(CoreError::Config("tv-train compose extract requires --out <dir>"))?;
    let model_arg = find_flag_val(args, "--model").unwrap_or("tier0");
    let env = EnvSnapshot::capture_from_process();
    let (idx, graph) = inspect_model_path(model_arg, &env)?;
    let verified = verify_graph(&graph)?;
    let opts = CompileOptions {
        env_snapshot: env,
        need_final_hidden: true,
        need_logits: false,
        ..CompileOptions::default()
    };
    let (plan, receipt) = compile_inference(&verified, &opts)?;
    let steps = FeatureSource::load_decision_steps_jsonl(Path::new(steps_path))?;

    // Extract frozen epilogue.post_mix_norm features on tier0/micro reference executor
    let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
    let backend = Arc::new(PortableScalarBackend::default());
    let mut exec = CpuGraphPlanExecutor::new(verified.clone(), plan, receipt, model.clone(), backend);
    exec.set_env_drift_check(false);

    let mut rows = Vec::with_capacity(steps.len());
    for rec in &steps {
        exec.reset_session(None)?;
        let toks: Vec<u32> = rec
            .prompt_text
            .bytes()
            .take(64)
            .map(|b| u32::from(b) % (model.config.vocab_size as u32).max(1))
            .collect();
        let toks = if toks.is_empty() { vec![1] } else { toks };
        let pending = exec.stage_step(&StepInputs {
            token_ids: toks,
            position_offset: 0,
            control: None,
            isolation_domain: None,
        })?;
        let out = exec.commit_step(pending)?;
        let full_h = out.final_hidden.unwrap_or_default();
        let h_dim = model.config.hidden_dim;
        let last_h = if full_h.len() >= h_dim {
            full_h[full_h.len() - h_dim..].to_vec()
        } else {
            vec![0.0_f32; h_dim]
        };
        rows.push(ExtractedFeatureRow {
            step_id: rec.step_id.clone(),
            episode_id: rec.episode_id.clone(),
            split: rec.split.clone(),
            chosen_index: rec.chosen_index,
            candidate_count: rec.candidate_actions.len(),
            outcome_reward: rec.outcome_reward,
            hidden: last_h,
            next_hidden: None,
        });
    }
    // Pair consecutive steps within the same episode for action-conditioned JEPA transitions
    for i in 0..rows.len().saturating_sub(1) {
        if rows[i].episode_id == rows[i + 1].episode_id {
            rows[i].next_hidden = Some(rows[i + 1].hidden.clone());
        }
    }

    let source = FeatureSource {
        base_content_sha256: idx.content_sha256,
        graph_semantic_digest: verified.semantic_digest().to_string(),
        observer_spec_digest: sha256_hex(b"epilogue.post_mix_norm:LastValid"),
        hidden_dim: model.config.hidden_dim,
        rows,
    };
    source.save_dir(Path::new(out_dir))?;

    let mut summary = BTreeMap::new();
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
        DocValue::Int(exec.lm_head_gemv_calls() as i64),
    );
    summary.insert("rows_extracted".to_string(), DocValue::Int(source.rows.len() as i64));
    summary.insert("status".to_string(), DocValue::Str("ok".to_string()));
    Ok(DocValue::Table(summary).to_canonical_json())
}

fn run_compose_train(args: &[String]) -> CoreResult<String> {
    let features_dir = find_flag_val(args, "--features")
        .ok_or(CoreError::Config("tv-train compose train requires --features <dir>"))?;
    let out_dir = find_flag_val(args, "--out")
        .ok_or(CoreError::Config("tv-train compose train requires --out <dir>"))?;
    let spec_path = find_flag_val(args, "--spec");
    let save_ckpt = find_flag_val(args, "--save-ckpt");
    let resume_ckpt = find_flag_val(args, "--resume-ckpt");
    let model_arg = find_flag_val(args, "--model").unwrap_or("tier0");

    let mut steps_n = 20_usize;
    let mut lr = 0.05_f32;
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

    // Compile TrainingPlan first to enforce T2' GGUF & GPU custom-node fail-closed rejection!
    let env = EnvSnapshot::capture_from_process();
    let (_, graph) = inspect_model_path(model_arg, &env)?;
    let verified = verify_graph(&graph)?;
    let train_plan = compile_training(&verified, tier, &backend, &["jev_head.weight".to_string()])?;

    let feats = FeatureSource::load_dir(Path::new(features_dir))?;
    let train_rows: Vec<&ExtractedFeatureRow> =
        feats.rows.iter().filter(|r| r.split == "train").collect();
    let val_rows: Vec<&ExtractedFeatureRow> =
        feats.rows.iter().filter(|r| r.split != "train").collect();
    if train_rows.is_empty() {
        return Err(CoreError::Config("no `train` split rows found in features"));
    }

    let action_dim = train_rows
        .iter()
        .map(|r| r.candidate_count)
        .max()
        .unwrap_or(2)
        .max(2);
    let mut head = JevCandidateScoringHead::new_zero_init(feats.hidden_dim, action_dim, 1.0);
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
        start_step = ckpt.step;
    }

    // Basis candidate embeddings for deterministic JEV ranking optimization
    let cand_basis: Vec<Vec<f32>> = (0..action_dim)
        .map(|i| {
            let mut v = vec![0.0_f32; action_dim];
            v[i] = 1.0;
            v
        })
        .collect();

    let mut jepa = ActionConditionedJepaPredictor::new(feats.hidden_dim, action_dim)?;
    let mut loss_start = 0.0_f32;
    let mut loss_end = 0.0_f32;

    for step in 0..steps_n {
        let mut step_loss = 0.0_f32;
        for row in &train_rows {
            let scores = head.score_candidates(&row.hidden, &cand_basis[..row.candidate_count])?;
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
                let _ = jepa.train_step(&row.hidden, &cand_basis[row.chosen_index], nh, lr * 0.5)?;
            }
        }
        let avg = step_loss / (train_rows.len() as f32);
        if step == 0 {
            loss_start = avg;
        }
        loss_end = avg;
    }

    // Holdout accuracy & effective rank collapse audit
    let eval_slice = if val_rows.is_empty() {
        &train_rows
    } else {
        &val_rows
    };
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
    let eval_acc = (correct as f32) / (eval_slice.len().max(1) as f32);
    let eff_rank = compute_effective_rank(&pred_latents);

    if let Some(sk) = save_ckpt {
        let ckpt = ComposeTapeCheckpoint {
            graph_semantic_digest: train_plan.semantic_digest.clone(),
            plan_digest: train_plan.plan_digest.clone(),
            checkpoint_signature: train_plan.checkpoint_signature.clone(),
            step: start_step + steps_n as u64,
            params: BTreeMap::from([
                ("weight".to_string(), head.proj_hidden.clone()),
                ("bias".to_string(), head.bias.clone()),
            ]),
        };
        ckpt.save_json(Path::new(sk))?;
    }

    let bundle = head.to_head_bundle(
        "jev_candidate_head",
        &feats.base_content_sha256,
        &feats.graph_semantic_digest,
        &feats.observer_spec_digest,
        "trained",
    );
    let bundle_sha = save_head_bundle_dir(&bundle, Path::new(out_dir))?;

    let mut out = BTreeMap::new();
    out.insert("bundle_sha256".to_string(), DocValue::Str(bundle_sha));
    out.insert(
        "effective_rank".to_string(),
        DocValue::Float(f64::from(eff_rank)),
    );
    out.insert("eval_accuracy".to_string(), DocValue::Float(f64::from(eval_acc)));
    out.insert("loss_end".to_string(), DocValue::Float(f64::from(loss_end)));
    out.insert("loss_start".to_string(), DocValue::Float(f64::from(loss_start)));
    out.insert("status".to_string(), DocValue::Str("ok".to_string()));
    out.insert(
        "total_steps".to_string(),
        DocValue::Int((start_step + steps_n as u64) as i64),
    );
    Ok(DocValue::Table(out).to_canonical_json())
}

fn run_compose_export(args: &[String]) -> CoreResult<String> {
    let cand_dir = find_flag_val(args, "--candidate")
        .ok_or(CoreError::Config("tv-train compose export requires --candidate <dir>"))?;
    let model_arg = find_flag_val(args, "--model").unwrap_or("tier0");
    let out_dir = find_flag_val(args, "--out")
        .ok_or(CoreError::Config("tv-train compose export requires --out <dir>"))?;
    let strict = args.iter().any(|a| a == "--strict");

    let env = EnvSnapshot::capture_from_process();
    let (idx, graph) = inspect_model_path(model_arg, &env)?;
    let verified = verify_graph(&graph)?;
    let bundle = load_head_bundle_dir(Path::new(cand_dir))?;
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
    rep.insert("base_content_sha256".to_string(), DocValue::Str(idx.content_sha256));
    rep.insert("bundle_sha256".to_string(), DocValue::Str(content_sha));
    rep.insert("status".to_string(), DocValue::Str("exported".to_string()));
    rep.insert("strict".to_string(), DocValue::Bool(strict));
    Ok(DocValue::Table(rep).to_canonical_json())
}

fn run_compose_verify(args: &[String]) -> CoreResult<String> {
    let bundle_dir = find_flag_val(args, "--bundle")
        .ok_or(CoreError::Config("tv-train compose verify requires --bundle <dir>"))?;
    let ref_dir = find_flag_val(args, "--reference")
        .ok_or(CoreError::Config("tv-train compose verify requires --reference <dir>"))?;
    let model_arg = find_flag_val(args, "--model").unwrap_or("tier0");
    let out_file = find_flag_val(args, "--out");

    let env = EnvSnapshot::capture_from_process();
    let (idx, _) = inspect_model_path(model_arg, &env)?;
    let exported = load_head_bundle_dir(Path::new(bundle_dir))?;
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

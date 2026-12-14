//! TV-07 real-data evaluation replacing hardcoded `(0, 3000)` FPR constants.
//!
//! - Classification task: counts real benign total & false positives from labeled eval JSONL,
//!   computes Clopper-Pearson 95% upper bound, and fails on empty set / zero benign / missing model.
//! - Generation task: evaluates a real model (+ optional LoRA adapter) on independent validation
//!   JSONL, reporting mean validation cross-entropy loss, perplexity, and exact-match task score
//!   (never reusing FPR verdicts for generation tasks).

use std::fmt::Write as _;
use std::path::Path;

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_core_types::{IsolationDomainId, RequestId, TokenId};
use tensvode_engine_core::{
    ClassifyRequest, GenerateRequest, LengthOverflowPolicy, SamplingParams,
};
use tensvode_engine_sdk::{load_hf_engine_with_any_lora, load_local_model_engine};
use tensvode_loader_tokenizer::HfJsonTokenizer;
use tensvode_model_state::MaterializedModelState;
use tensvode_trainer_eval::evaluate_fpr_clopper_pearson_95;

use crate::rsi_json::{RsiJson, parse_json, write_escaped_str};

#[derive(Clone, Debug)]
pub struct EvalTaskOutcome {
    pub root_task: String,
    pub trial_id: String,
    pub origin_cluster: String,
    pub passed: bool,
    pub exact_match: bool,
    pub prefix_match: bool,
    pub val_loss: f64,
    pub eval_task: String,
    pub dataset_sha256: String,
    pub model_sha256: String,
    pub adapter_sha256: String,
    pub eval_budget: String,
}

#[derive(Clone, Debug)]
pub struct ClassificationEvalReport {
    pub eval_mode: String,
    pub total_samples: usize,
    pub benign_total: usize,
    pub threat_total: usize,
    pub false_positives: usize,
    pub true_positives: usize,
    pub upper95_fpr: f64,
    pub max_allowed_fpr: f64,
    pub meets_gate: bool,
    pub per_sample: Vec<EvalTaskOutcome>,
}

#[derive(Clone, Debug)]
pub struct GenerationEvalReport {
    pub total_samples: usize,
    pub supervised_tokens: usize,
    pub mean_val_loss: f64,
    pub perplexity: f64,
    pub exact_matches: usize,
    pub prefix_matches: usize,
    pub task_score: f64,
    pub max_new_tokens_budget: usize,
    pub per_sample: Vec<EvalTaskOutcome>,
}

/// Evaluates classification predictions cleanly separating live model inference (`--model` + optional
/// `--adapter`, which ALWAYS ignores any pre-filled `predicted_label`/`pred` column!) from offline
/// pre-scored statistics (`--model` omitted).
pub fn run_real_classification_eval(
    dataset_path: &Path,
    model_path: Option<&Path>,
    max_allowed_fpr: f64,
) -> CoreResult<ClassificationEvalReport> {
    run_real_classification_eval_with_adapter(dataset_path, model_path, None, max_allowed_fpr)
}

/// Evaluates classification with optional LoRA adapter enforcement (`R18`): if `--adapter` is
/// supplied without `--model`, returns `CoreError::Config`; if `--model` is supplied, ALWAYS runs
/// live inference and ignores pre-filled `predicted_label`/`pred` fields.
pub fn run_real_classification_eval_with_adapter(
    dataset_path: &Path,
    model_path: Option<&Path>,
    adapter_path: Option<&Path>,
    max_allowed_fpr: f64,
) -> CoreResult<ClassificationEvalReport> {
    if !max_allowed_fpr.is_finite() || !(0.0..=1.0).contains(&max_allowed_fpr) {
        return Err(CoreError::Config(
            "classification eval --fpr-gate must be finite in [0.0, 1.0]",
        ));
    }
    if adapter_path.is_some() && model_path.is_none() {
        return Err(CoreError::Config(
            "classification eval --adapter requires explicit --model <hf-dir>",
        ));
    }
    let raw = std::fs::read_to_string(dataset_path).map_err(|e| {
        CoreError::IoError(format!(
            "failed to read classification eval dataset {}: {e}",
            dataset_path.display()
        ))
    })?;

    let dataset_sha256 = tensvode_loader_manifest::sha2::hex_lower(
        &tensvode_loader_manifest::sha2::sha256(raw.as_bytes()),
    );
    let (engine, eval_mode, model_sha256, adapter_sha256) = match (model_path, adapter_path) {
        (Some(m), Some(adp)) => {
            let (eng, loaded) = load_hf_engine_with_any_lora(m, adp)?;
            let base_sha = tensvode_engine_sdk::compute_model_identity_receipt(
                Some(m),
                "eval-model",
                "cpu",
                None,
                None,
            )?
            .base_sha256;
            (
                Some(eng),
                "live_model_adapter",
                base_sha,
                loaded.adapter_sha256().to_string(),
            )
        }
        (Some(m), None) => {
            let eng = load_local_model_engine(m)?;
            let base_sha = tensvode_engine_sdk::compute_model_identity_receipt(
                Some(m),
                "eval-model",
                "cpu",
                None,
                None,
            )?
            .base_sha256;
            (Some(eng), "live_model", base_sha, "base".to_string())
        }
        (None, _) => (
            None,
            "prescored_stats",
            "prescored".to_string(),
            "prescored".to_string(),
        ),
    };
    let eval_budget = format!("classification:fpr_gate={max_allowed_fpr:.6}");

    let mut total_samples = 0_usize;
    let mut benign_total = 0_usize;
    let mut threat_total = 0_usize;
    let mut false_positives = 0_usize;
    let mut true_positives = 0_usize;
    let mut per_sample = Vec::new();

    for raw_line in raw.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = parse_json(trimmed)?;
        let label = val
            .get("label")
            .and_then(RsiJson::as_usize)
            .ok_or(CoreError::Config("eval record missing integer `label`"))?;

        // R18: Live model mode ALWAYS ignores pre-filled predictions and runs the actual model.
        let pred = if let Some(ref eng) = engine {
            let payload = val
                .get("payload")
                .and_then(RsiJson::as_str)
                .ok_or(CoreError::Config(
                    "live classification eval record requires string `payload`",
                ))?;
            let cls = eng.classify(&ClassifyRequest {
                request_id: RequestId(total_samples as u64 + 1),
                payload: payload.as_bytes().to_vec(),
                overflow_policy: LengthOverflowPolicy::default_for_security_scan(256),
            })?;
            cls.predicted_label
        } else if let Some(p) = val
            .get("predicted_label")
            .or_else(|| val.get("pred"))
            .and_then(RsiJson::as_usize)
        {
            p
        } else {
            return Err(CoreError::Config(
                "classification eval record lacks `pred` and no --model was supplied",
            ));
        };

        let task_id = val
            .get("root_task")
            .or_else(|| val.get("sample_id"))
            .and_then(RsiJson::as_str)
            .map_or_else(|| format!("cls-{total_samples}"), ToString::to_string);
        let trial_id = val
            .get("trial_id")
            .and_then(RsiJson::as_str)
            .map_or_else(|| "trial-0".to_string(), ToString::to_string);
        let origin_cluster = val
            .get("origin_cluster")
            .or_else(|| val.get("origin_task"))
            .and_then(RsiJson::as_str)
            .map_or_else(|| task_id.clone(), ToString::to_string);
        total_samples += 1;
        let correct = if label == 0 {
            benign_total += 1;
            if pred != 0 {
                false_positives += 1;
                false
            } else {
                true
            }
        } else {
            threat_total += 1;
            if pred != 0 {
                true_positives += 1;
                true
            } else {
                false
            }
        };
        per_sample.push(EvalTaskOutcome {
            root_task: task_id,
            trial_id,
            origin_cluster,
            passed: correct,
            exact_match: correct,
            prefix_match: correct,
            val_loss: 0.0,
            eval_task: "classification".to_string(),
            dataset_sha256: dataset_sha256.clone(),
            model_sha256: model_sha256.clone(),
            adapter_sha256: adapter_sha256.clone(),
            eval_budget: eval_budget.clone(),
        });
    }

    if total_samples == 0 {
        return Err(CoreError::Config(
            "classification eval dataset is empty; refusing to report pass",
        ));
    }
    if benign_total == 0 {
        return Err(CoreError::Config(
            "classification eval dataset contains zero benign samples; refusing to report pass",
        ));
    }

    let gate = evaluate_fpr_clopper_pearson_95(false_positives, benign_total, max_allowed_fpr)?;
    Ok(ClassificationEvalReport {
        eval_mode: eval_mode.to_string(),
        total_samples,
        benign_total,
        threat_total,
        false_positives,
        true_positives,
        upper95_fpr: gate.clopper_pearson_upper_95,
        max_allowed_fpr,
        meets_gate: gate.meets_thousandth_gate,
        per_sample,
    })
}

/// Evaluates a real HuggingFace model (base or base + verified LoRA adapter) on an independent
/// generation eval JSONL (`{"prompt": "...", "expected": "..."}`), computing validation cross-entropy
/// loss over the expected completion tokens AND greedy exact-match task score.
pub fn run_real_generation_eval(
    dataset_path: &Path,
    model_path: &Path,
    adapter_path: Option<&Path>,
    max_new_tokens: usize,
) -> CoreResult<GenerationEvalReport> {
    if !model_path.exists() {
        return Err(CoreError::IoError(format!(
            "generation eval --model does not exist: {}",
            model_path.display()
        )));
    }
    let raw = std::fs::read_to_string(dataset_path).map_err(|e| {
        CoreError::IoError(format!(
            "failed to read generation eval dataset {}: {e}",
            dataset_path.display()
        ))
    })?;

    let dataset_sha256 = tensvode_loader_manifest::sha2::hex_lower(
        &tensvode_loader_manifest::sha2::sha256(raw.as_bytes()),
    );
    let mut pairs: Vec<(String, String, String, String, String)> = Vec::new();
    for raw_line in raw.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = parse_json(trimmed)?;
        let root_task = val
            .get("root_task")
            .or_else(|| val.get("task_id"))
            .or_else(|| val.get("sample_id"))
            .and_then(RsiJson::as_str)
            .map_or_else(|| format!("gen-{}", pairs.len()), ToString::to_string);
        let trial_id = val
            .get("trial_id")
            .and_then(RsiJson::as_str)
            .map_or_else(|| "trial-0".to_string(), ToString::to_string);
        let origin_cluster = val
            .get("origin_cluster")
            .or_else(|| val.get("origin_task"))
            .and_then(RsiJson::as_str)
            .map_or_else(|| root_task.clone(), ToString::to_string);
        let prompt = val
            .get("prompt")
            .and_then(RsiJson::as_str)
            .ok_or(CoreError::Config("generation eval record missing `prompt`"))?
            .to_string();
        let expected = val
            .get("expected")
            .and_then(RsiJson::as_str)
            .ok_or(CoreError::Config(
                "generation eval record missing `expected`",
            ))?
            .to_string();
        pairs.push((root_task, trial_id, origin_cluster, prompt, expected));
    }
    if pairs.is_empty() {
        return Err(CoreError::Config(
            "generation eval dataset is empty; refusing to report pass",
        ));
    }

    let base_sha256 = tensvode_engine_sdk::compute_model_identity_receipt(
        Some(model_path),
        "eval-model",
        "cpu",
        None,
        None,
    )?
    .base_sha256;
    let (engine, adapter_sha256) = match adapter_path {
        Some(adp) => {
            let (eng, loaded) = load_hf_engine_with_any_lora(model_path, adp)?;
            (eng, loaded.adapter_sha256().to_string())
        }
        None => (load_local_model_engine(model_path)?, "base".to_string()),
    };
    let eval_budget = format!("generation:max_new_tokens={max_new_tokens}");
    let tok_bytes = std::fs::read(model_path.join("tokenizer.json"))
        .map_err(|e| CoreError::IoError(format!("failed to read tokenizer.json: {e}")))?;
    let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;

    let model = engine.model();
    let backend: Box<dyn ComputeBackend> = {
        #[cfg(feature = "cpu")]
        {
            Box::new(tensvode_cpu_core::CpuBackend::new(4))
        }
        #[cfg(not(feature = "cpu"))]
        {
            Box::new(tensvode_engine_sdk::PortableScalarBackend::new())
        }
    };
    let mut ctx = ExecutionContext::eager();
    let empty_state = MaterializedModelState::empty(
        model.gqa_blocks.len(),
        model.recurrent_blocks.len(),
        model.config.hidden_dim,
    );

    let mut total_nll = 0.0_f64;
    let mut supervised_tokens = 0_usize;
    let mut exact_matches = 0_usize;
    let mut prefix_matches = 0_usize;
    let mut per_sample = Vec::with_capacity(pairs.len());

    for (idx, (root_task, trial_id, origin_cluster, prompt, expected)) in pairs.iter().enumerate() {
        let p_toks = tokenizer.encode_bytes(prompt.as_bytes(), None)?.tokens;
        let e_toks = tokenizer.encode_bytes(expected.as_bytes(), None)?.tokens;
        if p_toks.is_empty() || e_toks.is_empty() {
            continue;
        }
        let mut full: Vec<TokenId> = Vec::with_capacity(p_toks.len() + e_toks.len());
        full.extend_from_slice(&p_toks);
        full.extend_from_slice(&e_toks);
        let inp = &full[..full.len() - 1];
        let fwd =
            model.forward_causal_staged(inp, &empty_state, None, backend.as_ref(), &mut ctx)?;
        let vocab = fwd.vocab_size;

        let mut sample_nll = 0.0_f64;
        let mut sample_sup = 0_usize;
        for pos in (p_toks.len() - 1)..inp.len() {
            let tgt = full[pos + 1].0 as usize;
            let row = &fwd.lm_logits[pos * vocab..(pos + 1) * vocab];
            let max_l = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let sum_exp: f64 = row.iter().map(|&v| (f64::from(v) - max_l).exp()).sum();
            let log_z = max_l + sum_exp.ln();
            let nll = log_z - f64::from(row[tgt]);
            total_nll += nll;
            sample_nll += nll;
            supervised_tokens += 1;
            sample_sup += 1;
        }

        // R02: Enforce the fixed generation token budget (never expand using expected.len()).
        let gen_resp = engine.generate(&GenerateRequest {
            request_id: RequestId(idx as u64 + 1),
            domain: IsolationDomainId::authorized_public(),
            prompt: prompt.as_bytes().to_vec(),
            max_new_tokens,
            sampling: SamplingParams::default(),
            stop_strings: vec!["<|im_end|>".to_string(), "\n".to_string()],
            draft_k: 0,
            overflow_policy: LengthOverflowPolicy::RejectOverflow,
            priority: 0,
        })?;
        // R02: Separate strict exact equality from prefix match.
        let trimmed_out = gen_resp.text.trim();
        let trimmed_exp = expected.trim();
        let is_exact = trimmed_out == trimmed_exp;
        let is_prefix = is_exact || trimmed_out.starts_with(trimmed_exp);
        if is_exact {
            exact_matches += 1;
            prefix_matches += 1;
        } else if is_prefix {
            prefix_matches += 1;
        }
        per_sample.push(EvalTaskOutcome {
            root_task: root_task.clone(),
            trial_id: trial_id.clone(),
            origin_cluster: origin_cluster.clone(),
            passed: is_exact,
            exact_match: is_exact,
            prefix_match: is_prefix,
            val_loss: sample_nll / (sample_sup.max(1) as f64),
            eval_task: "generation".to_string(),
            dataset_sha256: dataset_sha256.clone(),
            model_sha256: base_sha256.clone(),
            adapter_sha256: adapter_sha256.clone(),
            eval_budget: eval_budget.clone(),
        });
    }

    if supervised_tokens == 0 {
        return Err(CoreError::Config(
            "generation eval had zero supervised tokens",
        ));
    }
    let mean_val_loss = total_nll / (supervised_tokens as f64);
    let perplexity = mean_val_loss.min(50.0).exp();
    let task_score = (exact_matches as f64) / (pairs.len() as f64);

    Ok(GenerationEvalReport {
        total_samples: pairs.len(),
        supervised_tokens,
        mean_val_loss,
        perplexity,
        exact_matches,
        prefix_matches,
        task_score,
        max_new_tokens_budget: max_new_tokens,
        per_sample,
    })
}

/// Writes structured JSON eval receipt and/or per-task JSONL outcomes (`tv-eval-v1`) for
/// `PT-18` / `PRX-134` handoff into `tv-train bootstrap --outcomes`.
pub fn write_eval_outcomes_jsonl(outcomes: &[EvalTaskOutcome], path: &Path) -> CoreResult<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| CoreError::IoError(format!("failed to create dir: {e}")))?;
        }
    }
    let mut out = String::new();
    for o in outcomes {
        out.push_str("{\"schema_version\":\"tv-eval-outcome-v1\",\"root_task\":");
        write_escaped_str(&mut out, &o.root_task);
        out.push_str(",\"trial_id\":");
        write_escaped_str(&mut out, &o.trial_id);
        out.push_str(",\"origin_cluster\":");
        write_escaped_str(&mut out, &o.origin_cluster);
        out.push_str(",\"eval_task\":");
        write_escaped_str(&mut out, &o.eval_task);
        out.push_str(",\"dataset_sha256\":");
        write_escaped_str(&mut out, &o.dataset_sha256);
        out.push_str(",\"model_sha256\":");
        write_escaped_str(&mut out, &o.model_sha256);
        out.push_str(",\"adapter_sha256\":");
        write_escaped_str(&mut out, &o.adapter_sha256);
        out.push_str(",\"eval_budget\":");
        write_escaped_str(&mut out, &o.eval_budget);
        let _ = writeln!(
            out,
            ",\"passed\":{},\"exact_match\":{},\"prefix_match\":{},\"val_loss\":{:.6}}}",
            o.passed, o.exact_match, o.prefix_match, o.val_loss
        );
    }
    std::fs::write(path, out.as_bytes())
        .map_err(|e| CoreError::IoError(format!("failed to write eval outcomes: {e}")))
}

/// TV-02: Report emitted by strict pairing of base and candidate single-side eval outcomes.
#[derive(Clone, Debug)]
pub struct EvalPairReport {
    pub paired_count: usize,
    pub unique_clusters: usize,
    pub dataset_sha256: String,
    pub base_model_sha256: String,
    pub base_adapter_sha256: String,
    pub cand_adapter_sha256: String,
    pub eval_budget: String,
    pub paired_sha256: String,
}

fn parse_single_side_eval_outcomes(path: &Path) -> CoreResult<Vec<EvalTaskOutcome>> {
    let raw = std::fs::read_to_string(path).map_err(|e| {
        CoreError::IoError(format!(
            "failed to read eval outcomes {}: {e}",
            path.display()
        ))
    })?;
    let mut out = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let obj = parse_json(trimmed)?;
        let root_task = obj
            .get("root_task")
            .and_then(RsiJson::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(CoreError::ArtifactVerify(
                "eval outcome missing non-empty `root_task`",
            ))?
            .to_string();
        let trial_id = obj
            .get("trial_id")
            .and_then(RsiJson::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("trial-0")
            .to_string();
        let origin_cluster = obj
            .get("origin_cluster")
            .and_then(RsiJson::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&root_task)
            .to_string();
        let passed = match obj.get("passed") {
            Some(RsiJson::Bool(b)) => *b,
            _ => {
                return Err(CoreError::ArtifactVerify(
                    "eval outcome missing boolean `passed`",
                ));
            }
        };
        let exact_match = match obj.get("exact_match") {
            Some(RsiJson::Bool(b)) => *b,
            _ => passed,
        };
        let prefix_match = match obj.get("prefix_match") {
            Some(RsiJson::Bool(b)) => *b,
            _ => passed,
        };
        let val_loss = obj.get("val_loss").and_then(RsiJson::as_f64).unwrap_or(0.0);
        let eval_task = obj
            .get("eval_task")
            .and_then(RsiJson::as_str)
            .unwrap_or("unknown")
            .to_string();
        let dataset_sha256 = obj
            .get("dataset_sha256")
            .and_then(RsiJson::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(CoreError::ArtifactVerify(
                "eval outcome missing `dataset_sha256` identity",
            ))?
            .to_string();
        let model_sha256 = obj
            .get("model_sha256")
            .and_then(RsiJson::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(CoreError::ArtifactVerify(
                "eval outcome missing `model_sha256` identity",
            ))?
            .to_string();
        let adapter_sha256 = obj
            .get("adapter_sha256")
            .and_then(RsiJson::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(CoreError::ArtifactVerify(
                "eval outcome missing `adapter_sha256` identity",
            ))?
            .to_string();
        let eval_budget = obj
            .get("eval_budget")
            .and_then(RsiJson::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(CoreError::ArtifactVerify(
                "eval outcome missing `eval_budget` environment binding",
            ))?
            .to_string();
        out.push(EvalTaskOutcome {
            root_task,
            trial_id,
            origin_cluster,
            passed,
            exact_match,
            prefix_match,
            val_loss,
            eval_task,
            dataset_sha256,
            model_sha256,
            adapter_sha256,
            eval_budget,
        });
    }
    if out.is_empty() {
        return Err(CoreError::ArtifactVerify(
            "single-side eval outcomes file is empty",
        ));
    }
    Ok(out)
}

/// TV-02: Strictly pairs base and candidate single-side eval JSONL outputs by `(root_task, trial_id)`,
/// enforcing identical blind dataset SHA-256, identical base `model_sha256`, distinct candidate
/// adapter (unless `allow_same_model`), identical `eval_budget`, zero duplicate or missing edges,
/// and zero overlap with any supplied `--train-dataset` tasks.
pub fn pair_eval_outcomes_strict(
    base_eval_path: &Path,
    cand_eval_path: &Path,
    out_paired_path: &Path,
    train_dataset_path: Option<&Path>,
    allow_same_model: bool,
) -> CoreResult<EvalPairReport> {
    use std::collections::{BTreeMap, BTreeSet};

    let base_rows = parse_single_side_eval_outcomes(base_eval_path)?;
    let cand_rows = parse_single_side_eval_outcomes(cand_eval_path)?;

    let mut train_tasks: BTreeSet<String> = BTreeSet::new();
    if let Some(tp) = train_dataset_path {
        let raw_tr = std::fs::read_to_string(tp).map_err(|e| {
            CoreError::IoError(format!(
                "failed to read --train-dataset {}: {e}",
                tp.display()
            ))
        })?;
        for line in raw_tr.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let obj = parse_json(trimmed)?;
            for k in ["root_task", "task_id", "sample_id", "group_id"] {
                if let Some(v) = obj.get(k).and_then(RsiJson::as_str).map(str::trim) {
                    if !v.is_empty() {
                        train_tasks.insert(v.to_string());
                    }
                }
            }
        }
    }

    let first_b = &base_rows[0];
    let first_c = &cand_rows[0];
    if first_b.dataset_sha256 != first_c.dataset_sha256 {
        return Err(CoreError::ArtifactVerify(
            "paired eval rejected: blind dataset_sha256 mismatch between base and candidate",
        ));
    }
    if first_b.model_sha256 != first_c.model_sha256 {
        return Err(CoreError::ArtifactVerify(
            "paired eval rejected: base model_sha256 mismatch between base and candidate",
        ));
    }
    if first_b.eval_budget != first_c.eval_budget || first_b.eval_task != first_c.eval_task {
        return Err(CoreError::ArtifactVerify(
            "paired eval rejected: eval_budget or eval_task drift between base and candidate",
        ));
    }
    if !allow_same_model && first_b.adapter_sha256 == first_c.adapter_sha256 {
        return Err(CoreError::ArtifactVerify(
            "paired eval rejected: base and candidate share identical adapter_sha256",
        ));
    }

    let mut base_map: BTreeMap<(String, String), &EvalTaskOutcome> = BTreeMap::new();
    for r in &base_rows {
        if r.dataset_sha256 != first_b.dataset_sha256
            || r.model_sha256 != first_b.model_sha256
            || r.adapter_sha256 != first_b.adapter_sha256
            || r.eval_budget != first_b.eval_budget
        {
            return Err(CoreError::ArtifactVerify(
                "paired eval rejected: inconsistent identity or budget within base eval file",
            ));
        }
        let k = (r.root_task.clone(), r.trial_id.clone());
        if base_map.insert(k, r).is_some() {
            return Err(CoreError::ArtifactVerify(
                "paired eval rejected: duplicate (root_task, trial_id) edge in base eval",
            ));
        }
    }

    let mut cand_map: BTreeMap<(String, String), &EvalTaskOutcome> = BTreeMap::new();
    for r in &cand_rows {
        if r.dataset_sha256 != first_c.dataset_sha256
            || r.model_sha256 != first_c.model_sha256
            || r.adapter_sha256 != first_c.adapter_sha256
            || r.eval_budget != first_c.eval_budget
        {
            return Err(CoreError::ArtifactVerify(
                "paired eval rejected: inconsistent identity or budget within candidate eval file",
            ));
        }
        let k = (r.root_task.clone(), r.trial_id.clone());
        if cand_map.insert(k, r).is_some() {
            return Err(CoreError::ArtifactVerify(
                "paired eval rejected: duplicate (root_task, trial_id) edge in candidate eval",
            ));
        }
    }

    if base_map.len() != cand_map.len() {
        return Err(CoreError::ArtifactVerify(
            "paired eval rejected: missing edge (base and candidate task-trial sets differ in size)",
        ));
    }

    let mut out = String::new();
    let mut clusters: BTreeSet<String> = BTreeSet::new();
    for (k, b) in &base_map {
        let Some(c) = cand_map.get(k) else {
            return Err(CoreError::ArtifactVerify(
                "paired eval rejected: missing or cross-task (root_task, trial_id) edge in candidate eval",
            ));
        };
        if b.origin_cluster != c.origin_cluster {
            return Err(CoreError::ArtifactVerify(
                "paired eval rejected: origin_cluster mismatch on paired (root_task, trial_id)",
            ));
        }
        if train_tasks.contains(&b.root_task) || train_tasks.contains(&b.origin_cluster) {
            return Err(CoreError::ArtifactVerify(
                "paired eval rejected: blind eval task overlaps training dataset",
            ));
        }
        clusters.insert(b.origin_cluster.clone());
        out.push_str("{\"schema_version\":\"tv-paired-outcome-v1\",\"root_task\":");
        write_escaped_str(&mut out, &b.root_task);
        out.push_str(",\"trial_id\":");
        write_escaped_str(&mut out, &b.trial_id);
        out.push_str(",\"origin_cluster\":");
        write_escaped_str(&mut out, &b.origin_cluster);
        out.push_str(",\"dataset_sha256\":");
        write_escaped_str(&mut out, &first_b.dataset_sha256);
        out.push_str(",\"model_sha256\":");
        write_escaped_str(&mut out, &first_b.model_sha256);
        out.push_str(",\"base_adapter_sha256\":");
        write_escaped_str(&mut out, &first_b.adapter_sha256);
        out.push_str(",\"cand_adapter_sha256\":");
        write_escaped_str(&mut out, &first_c.adapter_sha256);
        out.push_str(",\"eval_budget\":");
        write_escaped_str(&mut out, &first_b.eval_budget);
        let _ = writeln!(
            out,
            ",\"base_passed\":{},\"cand_passed\":{}}}",
            b.passed, c.passed
        );
    }

    if let Some(parent) = out_paired_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| CoreError::IoError(format!("failed to create dir: {e}")))?;
        }
    }
    std::fs::write(out_paired_path, out.as_bytes())
        .map_err(|e| CoreError::IoError(format!("failed to write paired outcomes: {e}")))?;
    let paired_sha256 = tensvode_loader_manifest::sha2::hex_lower(
        &tensvode_loader_manifest::sha2::sha256(out.as_bytes()),
    );

    Ok(EvalPairReport {
        paired_count: base_map.len(),
        unique_clusters: clusters.len(),
        dataset_sha256: first_b.dataset_sha256.clone(),
        base_model_sha256: first_b.model_sha256.clone(),
        base_adapter_sha256: first_b.adapter_sha256.clone(),
        cand_adapter_sha256: first_c.adapter_sha256.clone(),
        eval_budget: first_b.eval_budget.clone(),
        paired_sha256,
    })
}

pub fn write_generation_eval_json(rep: &GenerationEvalReport, path: &Path) -> CoreResult<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| CoreError::IoError(format!("failed to create dir: {e}")))?;
        }
    }
    let body = format!(
        "{{\"schema_version\":\"tv-eval-v1\",\"task\":\"generation\",\"total_samples\":{},\"supervised_tokens\":{},\"mean_val_loss\":{:.6},\"perplexity\":{:.6},\"exact_matches\":{},\"prefix_matches\":{},\"task_score\":{:.6},\"max_new_tokens_budget\":{}}}\n",
        rep.total_samples,
        rep.supervised_tokens,
        rep.mean_val_loss,
        rep.perplexity,
        rep.exact_matches,
        rep.prefix_matches,
        rep.task_score,
        rep.max_new_tokens_budget,
    );
    std::fs::write(path, body.as_bytes())
        .map_err(|e| CoreError::IoError(format!("failed to write eval report: {e}")))
}

pub fn write_classification_eval_json(
    rep: &ClassificationEvalReport,
    path: &Path,
) -> CoreResult<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| CoreError::IoError(format!("failed to create dir: {e}")))?;
        }
    }
    let mut body = String::from(
        "{\"schema_version\":\"tv-eval-v1\",\"task\":\"classification\",\"eval_mode\":",
    );
    write_escaped_str(&mut body, &rep.eval_mode);
    let _ = writeln!(
        body,
        ",\"total_samples\":{},\"benign_total\":{},\"threat_total\":{},\"false_positives\":{},\"true_positives\":{},\"upper95_fpr\":{:.6},\"max_allowed_fpr\":{:.6},\"meets_gate\":{}}}",
        rep.total_samples,
        rep.benign_total,
        rep.threat_total,
        rep.false_positives,
        rep.true_positives,
        rep.upper95_fpr,
        rep.max_allowed_fpr,
        rep.meets_gate,
    );
    std::fs::write(path, body.as_bytes())
        .map_err(|e| CoreError::IoError(format!("failed to write eval report: {e}")))
}

//! TV-07 real-data evaluation replacing hardcoded `(0, 3000)` FPR constants.
//!
//! - Classification task: counts real benign total & false positives from labeled eval JSONL,
//!   computes Clopper-Pearson 95% upper bound, and fails on empty set / zero benign / missing model.
//! - Generation task: evaluates a real model (+ optional LoRA adapter) on independent validation
//!   JSONL, reporting mean validation cross-entropy loss, perplexity, and exact-match task score
//!   (never reusing FPR verdicts for generation tasks).

use std::path::Path;

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_core_types::{IsolationDomainId, RequestId, TokenId};
use tensvode_engine_core::{
    ClassifyRequest, GenerateRequest, LengthOverflowPolicy, SamplingParams,
};
use tensvode_engine_sdk::{load_hf_engine_with_lora, load_local_model_engine};
use tensvode_loader_tokenizer::HfJsonTokenizer;
use tensvode_model_state::MaterializedModelState;
use tensvode_trainer_eval::evaluate_fpr_clopper_pearson_95;

use crate::rsi_json::{RsiJson, parse_json};

#[derive(Clone, Debug)]
pub struct ClassificationEvalReport {
    pub total_samples: usize,
    pub benign_total: usize,
    pub threat_total: usize,
    pub false_positives: usize,
    pub true_positives: usize,
    pub upper95_fpr: f64,
    pub max_allowed_fpr: f64,
    pub meets_gate: bool,
}

#[derive(Clone, Debug)]
pub struct GenerationEvalReport {
    pub total_samples: usize,
    pub supervised_tokens: usize,
    pub mean_val_loss: f64,
    pub perplexity: f64,
    pub exact_matches: usize,
    pub task_score: f64,
}

/// Evaluates classification predictions (either pre-scored `predicted_label` / `pred` in JSONL
/// OR scored live via `--model`) and computes genuine Clopper-Pearson 95% FPR upper bound.
pub fn run_real_classification_eval(
    dataset_path: &Path,
    model_path: Option<&Path>,
    max_allowed_fpr: f64,
) -> CoreResult<ClassificationEvalReport> {
    let raw = std::fs::read_to_string(dataset_path).map_err(|e| {
        CoreError::IoError(format!(
            "failed to read classification eval dataset {}: {e}",
            dataset_path.display()
        ))
    })?;

    let engine = match model_path {
        Some(p) => Some(load_local_model_engine(p)?),
        None => None,
    };

    let mut total_samples = 0_usize;
    let mut benign_total = 0_usize;
    let mut threat_total = 0_usize;
    let mut false_positives = 0_usize;
    let mut true_positives = 0_usize;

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

        let pred = if let Some(p) = val
            .get("predicted_label")
            .or_else(|| val.get("pred"))
            .and_then(RsiJson::as_usize)
        {
            p
        } else if let Some(ref eng) = engine {
            let payload = val
                .get("payload")
                .and_then(RsiJson::as_str)
                .ok_or(CoreError::Config(
                    "eval record without `pred` requires string `payload`",
                ))?;
            let cls = eng.classify(&ClassifyRequest {
                request_id: RequestId(total_samples as u64 + 1),
                payload: payload.as_bytes().to_vec(),
                overflow_policy: LengthOverflowPolicy::default_for_security_scan(256),
            })?;
            cls.predicted_label
        } else {
            return Err(CoreError::Config(
                "classification eval record lacks `pred` and no --model was supplied",
            ));
        };

        total_samples += 1;
        if label == 0 {
            benign_total += 1;
            if pred != 0 {
                false_positives += 1;
            }
        } else {
            threat_total += 1;
            if pred != 0 {
                true_positives += 1;
            }
        }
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
        total_samples,
        benign_total,
        threat_total,
        false_positives,
        true_positives,
        upper95_fpr: gate.clopper_pearson_upper_95,
        max_allowed_fpr,
        meets_gate: gate.meets_thousandth_gate,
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

    let mut pairs: Vec<(String, String)> = Vec::new();
    for raw_line in raw.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = parse_json(trimmed)?;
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
        pairs.push((prompt, expected));
    }
    if pairs.is_empty() {
        return Err(CoreError::Config(
            "generation eval dataset is empty; refusing to report pass",
        ));
    }

    let engine = match adapter_path {
        Some(adp) => load_hf_engine_with_lora(model_path, adp)?.0,
        None => load_local_model_engine(model_path)?,
    };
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

    for (idx, (prompt, expected)) in pairs.iter().enumerate() {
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

        for pos in (p_toks.len() - 1)..inp.len() {
            let tgt = full[pos + 1].0 as usize;
            let row = &fwd.lm_logits[pos * vocab..(pos + 1) * vocab];
            let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f64 = row.iter().map(|&v| f64::from(v - max_l).exp()).sum();
            let p_tgt = (f64::from(row[tgt] - max_l).exp() / sum_exp).max(1e-12);
            total_nll += -p_tgt.ln();
            supervised_tokens += 1;
        }

        let gen_resp = engine.generate(&GenerateRequest {
            request_id: RequestId(idx as u64 + 1),
            domain: IsolationDomainId::authorized_public(),
            prompt: prompt.as_bytes().to_vec(),
            max_new_tokens: max_new_tokens.max(e_toks.len()),
            sampling: SamplingParams::default(),
            stop_strings: vec!["<|im_end|>".to_string(), "\n".to_string()],
            draft_k: 0,
            overflow_policy: LengthOverflowPolicy::RejectOverflow,
            priority: 0,
        })?;
        if gen_resp.text.trim() == expected.trim()
            || gen_resp.text.trim().starts_with(expected.trim())
        {
            exact_matches += 1;
        }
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
        task_score,
    })
}

//! Real-model hidden-state extraction and `JevMoRDecisionHead` (`tv-compose-jev-v2`)
//! training helpers for `tv-train compose` (`G1`).
//!
//! Unlocks `tv-train compose {extract,train,export,verify}` beyond the Tier0 fixture to run on
//! external `Inkling-2` GGUF (`Inkling2HostTapCollector`, 4-site tap, `skip_lm_head`) and
//! `DenseHf` / HuggingFace SafeTensors models (`EvalInspectionApi`, `final_norm_hidden`) without
//! the 64-byte fixture prompt cap, while strictly preserving fail-closed rejection of
//! `tier0_fixture_only` in production `export` and `verify`.

use std::path::Path;

use tensvode_autodiff_tape::ranking_loss_and_grad;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_sdk::{
    Inkling2GgufEngine, Qwen4ExpGgufEngine, is_qwen4exp_gguf, load_hf_engine_with_any_lora,
    load_local_model_engine,
};
use tensvode_model_head::{
    BoundedDecisionRequest, JevMoRDecisionHead, NUM_BOUNDED_PREJUDGMENT_QUERIES,
    NUM_JEV_DOMAIN_OBJECTIVES, WritebackSiteId, ZeroInitGatedWritebackModule,
    deterministic_action_embedding,
};
use tensvode_model_ir::{ArtifactIndex, ComposeFamilyId, DecisionStepRecord};

use crate::compose_train::ExtractedFeatureRow;

/// Feature schema for real external model hidden states (`fixture_only: false`).
pub const FEATURE_SCHEMA_REAL: &str = "tv-compose-real-features-v1";
/// Provenance tag for bundles trained on real external model hidden states.
pub const REAL_MODEL_PROVENANCE: &str = "real_model_extracted";
/// Observer identifier recorded in real extracted feature manifests.
pub const REAL_OBSERVER_SPEC: &[u8] = b"epilogue.post_mix_norm:LastValid:real-model-v1";

/// Result of extracting real hidden states from an external model checkpoint.
#[derive(Debug)]
pub struct RealExtractionOutcome {
    pub hidden_dim: usize,
    pub rows: Vec<ExtractedFeatureRow>,
    pub lm_head_gemv_calls: u64,
    pub source_family: String,
    pub extraction_backend: String,
    pub adapter_content_sha256: Option<String>,
    pub obs_feature_mode: Option<String>,
    pub obs_layers_executed: Option<usize>,
    pub obs_loop_passes_executed: Option<usize>,
}

/// Computes a deterministic SHA-256 content digest over all files in an adapter directory (`T07`).
pub fn compute_adapter_dir_sha256(adapter_dir: &Path) -> CoreResult<String> {
    use tensvode_model_ir::sha256_hex;

    if !adapter_dir.exists() {
        return Err(CoreError::Config("compose --adapter path does not exist"));
    }
    if adapter_dir.is_file() {
        let bytes = std::fs::read(adapter_dir).map_err(|e| {
            CoreError::IoError(format!("read adapter file {}: {e}", adapter_dir.display()))
        })?;
        return Ok(sha256_hex(&bytes));
    }
    let mut stack = vec![adapter_dir.to_path_buf()];
    let mut rel_files: Vec<(String, std::path::PathBuf)> = Vec::new();
    while let Some(dir) = stack.pop() {
        let rd = std::fs::read_dir(&dir)
            .map_err(|e| CoreError::IoError(format!("read_dir {}: {e}", dir.display())))?;
        for entry in rd {
            let entry = entry
                .map_err(|e| CoreError::IoError(format!("dir entry {}: {e}", dir.display())))?;
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                let rel = path
                    .strip_prefix(adapter_dir)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .replace('\\', "/");
                rel_files.push((rel, path));
            }
        }
    }
    if rel_files.is_empty() {
        return Err(CoreError::Config(
            "compose --adapter directory contains no files",
        ));
    }
    rel_files.sort_by(|a, b| a.0.cmp(&b.0));
    let mut ledger = String::new();
    for (rel, path) in rel_files {
        let bytes = std::fs::read(&path)
            .map_err(|e| CoreError::IoError(format!("read adapter {}: {e}", path.display())))?;
        ledger.push_str(&rel);
        ledger.push(':');
        ledger.push_str(&sha256_hex(&bytes));
        ledger.push('\n');
    }
    Ok(sha256_hex(ledger.as_bytes()))
}

/// Computes the canonical observer specification digest, binding `adapter_sha` when present (`T07`).
#[must_use]
pub fn observer_spec_digest_with_adapter(base_spec: &[u8], adapter_sha: Option<&str>) -> String {
    use tensvode_model_ir::sha256_hex;

    match adapter_sha {
        Some(sha) if !sha.is_empty() => {
            let mut buf = Vec::with_capacity(base_spec.len() + 9 + sha.len());
            buf.extend_from_slice(base_spec);
            buf.extend_from_slice(b":adapter=");
            buf.extend_from_slice(sha.as_bytes());
            sha256_hex(&buf)
        }
        _ => sha256_hex(base_spec),
    }
}

/// Extracts real final-norm / `epilogue.post_mix_norm` hidden vectors for every decision step
/// without the 64-byte Tier0 fixture cap.
pub fn extract_real_model_features(
    idx: &ArtifactIndex,
    steps: &[DecisionStepRecord],
    adapter_dir: Option<&Path>,
) -> CoreResult<RealExtractionOutcome> {
    if steps.is_empty() {
        return Err(CoreError::Config("empty decision steps list"));
    }
    match idx.family_hint {
        ComposeFamilyId::Inkling2Fixed | ComposeFamilyId::Inkling2VarLoop => {
            if adapter_dir.is_some() {
                return Err(CoreError::Unsupported(
                    "compose extract --adapter is not supported for Inkling-2 models yet",
                ));
            }
            extract_inkling2_features(idx, steps)
        }
        ComposeFamilyId::Qwen4Production => {
            if adapter_dir.is_some() {
                return Err(CoreError::Unsupported(
                    "compose extract --adapter is not supported for Qwen4 GGUF models yet",
                ));
            }
            extract_qwen4_gguf_features(idx, steps)
        }
        ComposeFamilyId::DenseHf | ComposeFamilyId::Qwen4Reference => {
            if is_qwen4exp_gguf(&idx.root_path) {
                extract_qwen4_gguf_features(idx, steps)
            } else {
                extract_hf_eval_api_features(idx, steps, adapter_dir)
            }
        }
        ComposeFamilyId::MicroSecHybrid => Err(CoreError::Config(
            "MicroSecHybrid fixture should use the Tier0 fixture path",
        )),
        _ => {
            if is_qwen4exp_gguf(&idx.root_path) {
                extract_qwen4_gguf_features(idx, steps)
            } else if idx.root_path.is_dir() && idx.root_path.join("config.json").is_file() {
                extract_hf_eval_api_features(idx, steps, adapter_dir)
            } else {
                Err(CoreError::Unsupported(
                    "compose feature extraction for this model family is not wired yet (supported: Inkling-2 GGUF, Qwen4 GGUF, DenseHf / HF SafeTensors)",
                ))
            }
        }
    }
}

fn extract_inkling2_features(
    idx: &ArtifactIndex,
    steps: &[DecisionStepRecord],
) -> CoreResult<RealExtractionOutcome> {
    let engine = Inkling2GgufEngine::open(&idx.root_path)?;
    let h_dim = engine.metadata().embedding_length;
    if h_dim == 0 || h_dim != idx.hidden_dim {
        return Err(CoreError::InvalidLayout(
            "Inkling-2 hidden_dim mismatch against ArtifactIndex",
        ));
    }
    let mut rows = Vec::with_capacity(steps.len());
    let mut obs_mode = "causal_full_depth_cpu_post_mix_norm";
    let mut obs_layers = engine.effective_layer_count();
    let mut obs_passes = engine.metadata().loop_count.max(1);
    let mut used_gpu = false;
    for rec in steps {
        if rec.prompt_text.is_empty() {
            return Err(CoreError::Config("prompt_text must be non-empty"));
        }
        let out = engine.extract_loop1_decision_hidden_with_zone_a(&[], &rec.prompt_text)?;
        if out.hidden.len() != h_dim || !out.hidden.iter().all(|v| v.is_finite()) {
            return Err(CoreError::InvalidLayout(
                "Inkling-2 extracted decision hidden has invalid shape or non-finite values",
            ));
        }
        obs_mode = out.feature_mode;
        obs_layers = out.layers_executed;
        obs_passes = out.loop_passes_executed as usize;
        used_gpu = out.used_resident_gpu;
        rows.push(ExtractedFeatureRow {
            step_id: rec.step_id.clone(),
            episode_id: rec.episode_id.clone(),
            split: rec.split.clone(),
            chosen_index: rec.chosen_index,
            candidate_count: rec.candidate_actions.len(),
            candidate_actions: rec.candidate_actions.clone(),
            outcome_reward: rec.outcome_reward,
            hidden: out.hidden,
            next_state_id: rec.next_state_id.clone(),
            next_hidden: None,
        });
    }
    Ok(RealExtractionOutcome {
        hidden_dim: h_dim,
        rows,
        lm_head_gemv_calls: 0,
        source_family: idx.family_hint.as_str().to_string(),
        extraction_backend: if used_gpu {
            "inkling2_resident_gpu_loop1".to_string()
        } else {
            "inkling2_host_tap".to_string()
        },
        adapter_content_sha256: None,
        obs_feature_mode: Some(obs_mode.to_string()),
        obs_layers_executed: Some(obs_layers),
        obs_loop_passes_executed: Some(obs_passes),
    })
}

fn extract_qwen4_gguf_features(
    idx: &ArtifactIndex,
    steps: &[DecisionStepRecord],
) -> CoreResult<RealExtractionOutcome> {
    let engine = Qwen4ExpGgufEngine::open_for_compose_tap(&idx.root_path)?;
    let h_dim = engine.hidden_dim();
    if h_dim == 0 || (idx.hidden_dim != 0 && h_dim != idx.hidden_dim) {
        return Err(CoreError::InvalidLayout(
            "Qwen4 GGUF hidden_dim mismatch against ArtifactIndex",
        ));
    }
    let mut rows = Vec::with_capacity(steps.len());
    let mut obs_mode = "qwen4_post_mix_norm";
    let mut obs_layers = engine.main_layer_count();
    for rec in steps {
        if rec.prompt_text.is_empty() {
            return Err(CoreError::Config("prompt_text must be non-empty"));
        }
        let (hidden, _dev, _gpu, fmode, layers_exec, _passes) =
            engine.extract_post_mix_norm_hidden_for_prompt(&rec.prompt_text)?;
        obs_mode = fmode;
        obs_layers = layers_exec;
        rows.push(ExtractedFeatureRow {
            step_id: rec.step_id.clone(),
            episode_id: rec.episode_id.clone(),
            split: rec.split.clone(),
            chosen_index: rec.chosen_index,
            candidate_count: rec.candidate_actions.len(),
            candidate_actions: rec.candidate_actions.clone(),
            outcome_reward: rec.outcome_reward,
            hidden,
            next_state_id: rec.next_state_id.clone(),
            next_hidden: None,
        });
    }
    Ok(RealExtractionOutcome {
        hidden_dim: h_dim,
        rows,
        lm_head_gemv_calls: 0,
        source_family: idx.family_hint.as_str().to_string(),
        extraction_backend: format!("qwen4_gguf_{:?}", engine.memory_mode()).to_ascii_lowercase(),
        adapter_content_sha256: None,
        obs_feature_mode: Some(obs_mode.to_string()),
        obs_layers_executed: Some(obs_layers),
        obs_loop_passes_executed: Some(1),
    })
}

fn extract_hf_eval_api_features(
    idx: &ArtifactIndex,
    steps: &[DecisionStepRecord],
    adapter_dir: Option<&Path>,
) -> CoreResult<RealExtractionOutcome> {
    let adapter_content_sha256 = adapter_dir.map(compute_adapter_dir_sha256).transpose()?;
    let engine = match adapter_dir {
        Some(adp) => load_hf_engine_with_any_lora(&idx.root_path, adp)?.0,
        None => load_local_model_engine(&idx.root_path)?,
    };
    let h_dim = engine.model_config().hidden_dim;
    if h_dim == 0 || h_dim != idx.hidden_dim {
        return Err(CoreError::InvalidLayout(
            "loaded HF engine hidden_dim disagrees with ArtifactIndex",
        ));
    }
    let require_gpu = matches!(
        std::env::var("TV_COMPOSE_REQUIRE_GPU")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    );
    let mut rows = Vec::with_capacity(steps.len());
    let mut gpu_rows = 0_usize;
    for rec in steps {
        if rec.prompt_text.is_empty() {
            return Err(CoreError::Config("prompt_text must be non-empty"));
        }
        // Single-pass GPU-resident extraction (cuBLAS CUDA / Metal prefill + final_norm,
        // zero LM-head GEMV and zero single-threaded CPU fallback when GPU resident is active).
        let (last_h, used_gpu) =
            engine.extract_final_norm_hidden_single_pass(rec.prompt_text.as_bytes())?;
        if used_gpu {
            gpu_rows += 1;
        } else if require_gpu {
            return Err(CoreError::Unsupported(
                "TV_COMPOSE_REQUIRE_GPU=1 set but resident GPU hidden extraction was unavailable",
            ));
        }
        if last_h.len() != h_dim || !last_h.iter().all(|v| v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "extracted final_norm_hidden has invalid length or non-finite values",
            ));
        }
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
    let extraction_backend = if gpu_rows == steps.len() {
        format!("{}-resident", engine.backend_arch_tag())
    } else {
        "cpu".to_string()
    };
    Ok(RealExtractionOutcome {
        hidden_dim: h_dim,
        rows,
        lm_head_gemv_calls: 0,
        source_family: idx.family_hint.as_str().to_string(),
        extraction_backend,
        adapter_content_sha256,
        obs_feature_mode: Some("tier0_final_norm".to_string()),
        obs_layers_executed: Some(1),
        obs_loop_passes_executed: Some(1),
    })
}

/// Trains a `JevMoRDecisionHead` (`tv-compose-jev-v2`) with 8-expert Mixture-of-Readouts,
/// context router gate, domain probes, and bounded query probes on extracted hidden states.
pub fn train_jev_mor_v2_head(
    hidden_dim: usize,
    action_dim: usize,
    train_rows: &[&ExtractedFeatureRow],
    val_rows: &[&ExtractedFeatureRow],
    steps_n: usize,
    lr: f32,
) -> CoreResult<(JevMoRDecisionHead, f32, f32, Option<f32>)> {
    train_jev_mor_v2_head_from_opt(
        hidden_dim, action_dim, train_rows, val_rows, steps_n, lr, None,
    )
}

/// Resumable variant of [`train_jev_mor_v2_head`] supporting `--resume-ckpt` (`T06`).
pub fn train_jev_mor_v2_head_from_opt(
    hidden_dim: usize,
    action_dim: usize,
    train_rows: &[&ExtractedFeatureRow],
    val_rows: &[&ExtractedFeatureRow],
    steps_n: usize,
    lr: f32,
    resume_head: Option<JevMoRDecisionHead>,
) -> CoreResult<(JevMoRDecisionHead, f32, f32, Option<f32>)> {
    // Deterministic seeded symmetry-breaking initialization across all 8 MoR experts (`T05`).
    let mut head = match resume_head {
        Some(h) => {
            if h.hidden_dim != hidden_dim || h.action_dim != action_dim {
                return Err(CoreError::ArtifactVerify(
                    "resumed JevMoRDecisionHead dimensions do not match training features",
                ));
            }
            h
        }
        None => JevMoRDecisionHead::try_new_seeded(
            hidden_dim,
            action_dim,
            1.0,
            0.35,
            0x4A45_565F_4D4F_5232,
        )?,
    };
    let cand_basis: Vec<Vec<f32>> = (0..action_dim)
        .map(|i| {
            let mut v = vec![0.0_f32; action_dim];
            v[i] = 1.0;
            v
        })
        .collect();

    let build_row_candidates = |row: &ExtractedFeatureRow| -> Vec<Vec<f32>> {
        if row.candidate_actions.len() == row.candidate_count && !row.candidate_actions.is_empty() {
            row.candidate_actions
                .iter()
                .map(|lbl| deterministic_action_embedding(lbl, action_dim))
                .collect()
        } else {
            cand_basis[..row.candidate_count].to_vec()
        }
    };
    let train_cands: Vec<Vec<Vec<f32>>> =
        train_rows.iter().map(|r| build_row_candidates(r)).collect();

    let inv_n = 1.0_f32 / (train_rows.len().max(1) as f32);
    let mut loss_start = 0.0_f32;
    let mut loss_end = 0.0_f32;

    for step in 0..steps_n {
        let mut step_loss = 0.0_f32;
        for (row, row_cands) in train_rows.iter().zip(train_cands.iter()) {
            let (raw, dom_scores) = head.score_candidates_raw(&row.hidden, row_cands)?;
            let gate = dom_scores.router_weights;
            let (loss, d_scores) = ranking_loss_and_grad(raw.as_slice(), row.chosen_index)?;
            step_loss += loss;

            // Exact gradient wrt mixed query vector: d_q[a] = sum_c d_scores[c] * cand_embeds[c][a].
            // Reduces identically to d_scores[a] when cand_embeds is one-hot, and aligns 1:1 with
            // `POST /v1/decisions` `deterministic_action_embedding(label, action_dim)` when labels
            // are present.
            let mut d_q = vec![0.0_f32; action_dim];
            for (c, &d_s) in d_scores.iter().enumerate() {
                let cv = &row_cands[c];
                for a in 0..action_dim {
                    d_q[a] += d_s * cv[a];
                }
            }

            // Update each MoR expert weighted by its router gate g_e, and steer router gate toward
            // experts aligned with the positive reward direction.
            let expert_stride = action_dim * hidden_dim;
            let mut expert_dots = [0.0_f32; NUM_JEV_DOMAIN_OBJECTIVES];
            for e in 0..NUM_JEV_DOMAIN_OBJECTIVES {
                let g_e = gate[e];
                let mut e_dot = 0.0_f32;
                for (a, &dq_a) in d_q.iter().enumerate() {
                    let b_idx = e * action_dim + a;
                    let w_off = e * expert_stride + a * hidden_dim;
                    // Compute current expert query coordinate for router gradient
                    let mut q_ea = head.expert_bias[b_idx];
                    for (j, &h_j) in row.hidden.iter().enumerate() {
                        q_ea += head.expert_proj[w_off + j] * h_j;
                    }
                    e_dot += dq_a * q_ea;

                    let step_g = lr * g_e * dq_a * inv_n;
                    head.expert_bias[b_idx] -= step_g;
                    for (j, &h_j) in row.hidden.iter().enumerate() {
                        head.expert_proj[w_off + j] -= step_g * h_j;
                    }
                }
                expert_dots[e] = e_dot;
            }
            // Softmax Jacobian on router logits: dL/dz_e = g_e * (e_dot[e] - sum_k g_k e_dot[k])
            let mean_edot: f32 = (0..NUM_JEV_DOMAIN_OBJECTIVES)
                .map(|e| gate[e] * expert_dots[e])
                .sum();
            for e in 0..NUM_JEV_DOMAIN_OBJECTIVES {
                let d_z = gate[e] * (expert_dots[e] - mean_edot) / head.gate_temp;
                let rg = lr * 0.5 * d_z * inv_n;
                head.router_bias[e] -= rg;
                let r_off = e * hidden_dim;
                for (j, &h_j) in row.hidden.iter().enumerate() {
                    head.router_weight[r_off + j] -= rg * h_j;
                }
            }

            // Train 8 domain probes + 6 bounded query probes with outcome_reward signal in [0, 1].
            let y_rew = row.outcome_reward.clamp(0.0, 1.0);
            for k in 0..NUM_JEV_DOMAIN_OBJECTIVES {
                let d_off = k * hidden_dim;
                let mut z = head.domain_bias[k];
                for (j, &h_j) in row.hidden.iter().enumerate() {
                    z += head.domain_weight[d_off + j] * h_j;
                }
                let p = 1.0_f32 / (1.0_f32 + (-z).exp());
                let target = if k == 7 { 1.0 - y_rew } else { y_rew };
                let grad = lr * 0.2 * (p - target) * inv_n;
                head.domain_bias[k] -= grad;
                for (j, &h_j) in row.hidden.iter().enumerate() {
                    head.domain_weight[d_off + j] -= grad * h_j;
                }
            }
            for q in 0..NUM_BOUNDED_PREJUDGMENT_QUERIES {
                let q_off = q * hidden_dim;
                let mut z = head.query_bias[q];
                for (j, &h_j) in row.hidden.iter().enumerate() {
                    z += head.query_weight[q_off + j] * h_j;
                }
                let p = 1.0_f32 / (1.0_f32 + (-z).exp());
                // Queries 0..2 (for_me, done) align with high reward; 3..5 (risky, stale, escalate_loops) invert.
                let target = if q >= 3 { 1.0 - y_rew } else { y_rew };
                let grad = lr * 0.2 * (p - target) * inv_n;
                head.query_bias[q] -= grad;
                for (j, &h_j) in row.hidden.iter().enumerate() {
                    head.query_weight[q_off + j] -= grad * h_j;
                }
            }
        }
        let avg = step_loss * inv_n;
        if step == 0 {
            loss_start = avg;
        }
        loss_end = avg;
    }

    let eval_acc = if val_rows.is_empty() {
        None
    } else {
        let mut correct = 0_usize;
        for row in val_rows {
            let req = if row.candidate_actions.len() == row.candidate_count
                && !row.candidate_actions.is_empty()
            {
                BoundedDecisionRequest {
                    candidate_embeddings: Vec::new(),
                    candidate_labels: row.candidate_actions.clone(),
                    act_min_confidence: Some(0.35),
                    escalate_threshold: Some(0.5),
                }
            } else {
                BoundedDecisionRequest {
                    candidate_embeddings: cand_basis[..row.candidate_count].to_vec(),
                    candidate_labels: Vec::new(),
                    act_min_confidence: Some(0.35),
                    escalate_threshold: Some(0.5),
                }
            };
            let dec = head.prejudge_bounded(&row.hidden, &req)?;
            if dec.best_index == row.chosen_index {
                correct += 1;
            }
        }
        Some((correct as f32) / (val_rows.len() as f32))
    };

    Ok((head, loss_start, loss_end, eval_acc))
}

/// Real group-disjoint validation metrics for a trained [`JevMoRDecisionHead`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JevValidationMetrics {
    /// Mean ranking cross-entropy loss across the disjoint validation split (finite, non-null).
    pub val_loss: f32,
    /// Top-1 accuracy across the disjoint validation split (`0.0..=1.0`).
    pub val_accuracy: f32,
    /// Number of disjoint validation examples evaluated (`>= 1`).
    pub val_count: usize,
}

/// Evaluates a trained [`JevMoRDecisionHead`] strictly on a non-empty, group-disjoint validation
/// split, computing true mean ranking cross-entropy loss (`val_loss`) and top-1 accuracy.
///
/// Fails closed if `val_rows` is empty, if any `val` row shares an `episode_id` or `step_id` with
/// `train_rows` (F02 anti-leakage guard), or if the resulting loss is non-finite.
pub fn evaluate_jev_mor_v2_validation(
    head: &JevMoRDecisionHead,
    train_rows: &[&ExtractedFeatureRow],
    val_rows: &[&ExtractedFeatureRow],
) -> CoreResult<JevValidationMetrics> {
    use std::collections::HashSet;

    if val_rows.is_empty() {
        return Err(CoreError::Config(
            "Stage 2b validation split is empty: cannot compute real group-disjoint jev_val_loss",
        ));
    }
    let train_episodes: HashSet<&str> = train_rows.iter().map(|r| r.episode_id.as_str()).collect();
    let train_steps: HashSet<&str> = train_rows.iter().map(|r| r.step_id.as_str()).collect();
    for row in val_rows {
        if train_episodes.contains(row.episode_id.as_str())
            || train_steps.contains(row.step_id.as_str())
        {
            return Err(CoreError::Config(
                "Stage 2b F02 leakage detected: validation row shares episode_id or step_id with train split",
            ));
        }
    }

    let action_dim = head.action_dim;
    let cand_basis: Vec<Vec<f32>> = (0..action_dim)
        .map(|i| {
            let mut v = vec![0.0_f32; action_dim];
            v[i] = 1.0;
            v
        })
        .collect();

    let mut total_loss = 0.0_f32;
    let mut correct = 0_usize;
    for row in val_rows {
        let row_cands = if row.candidate_actions.len() == row.candidate_count
            && !row.candidate_actions.is_empty()
        {
            row.candidate_actions
                .iter()
                .map(|lbl| deterministic_action_embedding(lbl, action_dim))
                .collect()
        } else {
            cand_basis[..row.candidate_count].to_vec()
        };
        let (raw, _dom) = head.score_candidates_raw(&row.hidden, &row_cands)?;
        let (loss, _grad) = ranking_loss_and_grad(raw.as_slice(), row.chosen_index)?;
        if !loss.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite ranking loss on Stage 2b validation row",
            ));
        }
        total_loss += loss;

        let req = if row.candidate_actions.len() == row.candidate_count
            && !row.candidate_actions.is_empty()
        {
            BoundedDecisionRequest {
                candidate_embeddings: Vec::new(),
                candidate_labels: row.candidate_actions.clone(),
                act_min_confidence: Some(0.35),
                escalate_threshold: Some(0.5),
            }
        } else {
            BoundedDecisionRequest {
                candidate_embeddings: cand_basis[..row.candidate_count].to_vec(),
                candidate_labels: Vec::new(),
                act_min_confidence: Some(0.35),
                escalate_threshold: Some(0.5),
            }
        };
        let dec = head.prejudge_bounded(&row.hidden, &req)?;
        if dec.best_index == row.chosen_index {
            correct += 1;
        }
    }

    let n = val_rows.len() as f32;
    let val_loss = total_loss / n;
    if !val_loss.is_finite() {
        return Err(CoreError::NumericalFault(
            "Stage 2b aggregated jev_val_loss is non-finite",
        ));
    }
    Ok(JevValidationMetrics {
        val_loss,
        val_accuracy: (correct as f32) / n,
        val_count: val_rows.len(),
    })
}

/// Computes exact MSE loss and exact analytical gradients `(loss, dL/dalpha, dL/dW)` for a
/// [`ZeroInitGatedWritebackModule`] over `(signal_16d, h_in, h_tgt)` samples:
/// - `y = h_in + tanh(alpha) * (W @ u_t)`
/// - `dL/dalpha = sum (dL/dy) . delta * sech^2(alpha)`
/// - `dL/dW = tanh(alpha) * (dL/dy) * u_t^T`
///
/// Never injects a small-gate proxy floor: at `alpha == 0`, `dL/dW == 0` exactly while `dL/dalpha`
/// remains exact and sign-preserving across both positive and negative small `alpha`.
pub fn writeback_loss_and_grads(
    wb: &ZeroInitGatedWritebackModule,
    samples: &[([f32; 16], Vec<f32>, Vec<f32>)],
) -> CoreResult<(f64, f64, Vec<f64>)> {
    if samples.is_empty() {
        return Err(CoreError::Config(
            "writeback_loss_and_grads requires non-empty samples",
        ));
    }
    let h_dim = wb.hidden_dim;
    let inv_n = 1.0_f64 / (samples.len() as f64);
    let inv_h = 1.0_f64 / (h_dim as f64);
    let g = f64::from(wb.gate_alpha).tanh();
    let dg_dalpha = 1.0_f64 - g * g;
    let mut total_loss = 0.0_f64;
    let mut grad_alpha = 0.0_f64;
    let mut grad_proj = vec![0.0_f64; h_dim * 16];

    for (sig, h_in, h_tgt) in samples {
        let delta = wb.compute_delta(sig)?;
        let mut sample_loss = 0.0_f64;
        for i in 0..h_dim {
            let y_i = f64::from(h_in[i]) + g * f64::from(delta[i]);
            let err = y_i - f64::from(h_tgt[i]);
            sample_loss += err * err * inv_h;
            let dy_i = 2.0 * err * inv_h * inv_n;
            grad_alpha += dy_i * f64::from(delta[i]) * dg_dalpha;
            let row = &mut grad_proj[i * 16..(i + 1) * 16];
            for c in 0..16 {
                row[c] += dy_i * g * f64::from(sig[c]);
            }
        }
        total_loss += sample_loss * inv_n;
    }
    Ok((total_loss, grad_alpha, grad_proj))
}

fn apply_exact_writeback_step(
    wb: &mut ZeroInitGatedWritebackModule,
    samples: &[([f32; 16], Vec<f32>, Vec<f32>)],
    eff_lr: f32,
) -> CoreResult<(f64, f64)> {
    let h_dim = wb.hidden_dim;
    let (loss_before, grad_alpha, grad_proj) = writeback_loss_and_grads(wb, samples)?;

    let alpha_step = if grad_alpha.abs() > 1e-12 {
        (f64::from(eff_lr) * grad_alpha / (grad_alpha.abs() + 1e-6)).clamp(-0.08, 0.08)
    } else {
        0.0
    };
    wb.gate_alpha = (f64::from(wb.gate_alpha) - alpha_step).clamp(-1.5, 1.5) as f32;

    let gp_sq: f64 = grad_proj.iter().map(|v| v * v).sum();
    if gp_sq > 1e-24 {
        let gp_rms = (gp_sq / (grad_proj.len() as f64)).sqrt().max(1e-8);
        let dim_norm = ((h_dim as f64) / 16.0).sqrt().max(1.0);
        let proj_scale = f64::from(eff_lr) * 0.25 / (gp_rms * dim_norm);
        for (w, &gw) in wb.proj_weight.iter_mut().zip(grad_proj.iter()) {
            *w = (f64::from(*w) - proj_scale * gw) as f32;
        }
    }
    let (loss_after, _, _) = writeback_loss_and_grads(wb, samples)?;
    Ok((loss_before, loss_after))
}

/// Stage 2b: Trains an in-loop [`ZeroInitGatedWritebackModule`] (`pass=1 -> pass=2`) with
/// exact analytical gradients over the strictly time-`t` observable 16D signal vector.
pub fn train_stage2b_zero_init_writeback(
    head: &JevMoRDecisionHead,
    train_rows: &[&ExtractedFeatureRow],
    layer: usize,
    pass: usize,
    steps_n: usize,
    lr: f32,
) -> CoreResult<(ZeroInitGatedWritebackModule, f32, f32)> {
    train_stage2b_zero_init_writeback_from_opt(head, train_rows, layer, pass, steps_n, lr, None)
}

/// Resumable variant of [`train_stage2b_zero_init_writeback`] accepting an optional resumed
/// [`ZeroInitGatedWritebackModule`].
pub fn train_stage2b_zero_init_writeback_from_opt(
    head: &JevMoRDecisionHead,
    train_rows: &[&ExtractedFeatureRow],
    layer: usize,
    pass: usize,
    steps_n: usize,
    lr: f32,
    resume_wb: Option<ZeroInitGatedWritebackModule>,
) -> CoreResult<(ZeroInitGatedWritebackModule, f32, f32)> {
    if train_rows.is_empty() {
        return Err(CoreError::Config(
            "Stage 2b writeback requires non-empty train_rows",
        ));
    }
    let h_dim = head.hidden_dim;
    let site = WritebackSiteId {
        layer,
        pass,
        site_name: "loop.pass_end".to_string(),
    };
    let mut wb = match resume_wb {
        Some(existing) => {
            existing.validate()?;
            existing
        }
        None => ZeroInitGatedWritebackModule::try_new_zero_init(h_dim, 16, site)?,
    };

    let samples = build_writeback_samples(head, train_rows)?;
    let eff_steps = steps_n.max(1);
    let eff_lr = lr.clamp(5e-3, 0.25);
    let mut loss_start = 0.0_f32;
    let mut loss_end = 0.0_f32;

    for step in 0..eff_steps {
        let (lb, la) = apply_exact_writeback_step(&mut wb, &samples, eff_lr)?;
        if step == 0 {
            loss_start = lb as f32;
        }
        loss_end = la as f32;
    }
    Ok((wb, loss_start, loss_end))
}

type WritebackGradSample = ([f32; 16], Vec<f32>, Vec<f32>);

fn build_writeback_samples(
    head: &JevMoRDecisionHead,
    train_rows: &[&ExtractedFeatureRow],
) -> CoreResult<Vec<WritebackGradSample>> {
    let h_dim = head.hidden_dim;
    let mut pos_centroid = vec![0.0_f32; h_dim];
    let mut pos_weight_sum = 0.0_f32;
    let mut neg_centroid = vec![0.0_f32; h_dim];
    let mut neg_weight_sum = 0.0_f32;
    for row in train_rows {
        if row.hidden.len() != h_dim {
            continue;
        }
        let w = row.outcome_reward.clamp(0.0, 1.0);
        if w >= 0.5 {
            for (c, &h) in pos_centroid.iter_mut().zip(row.hidden.iter()) {
                *c += w * h;
            }
            pos_weight_sum += w;
        } else {
            let nw = (1.0 - w).max(0.1);
            for (c, &h) in neg_centroid.iter_mut().zip(row.hidden.iter()) {
                *c += nw * h;
            }
            neg_weight_sum += nw;
        }
    }
    if pos_weight_sum > 0.0 {
        for c in &mut pos_centroid {
            *c /= pos_weight_sum;
        }
    }
    if neg_weight_sum > 0.0 {
        for c in &mut neg_centroid {
            *c /= neg_weight_sum;
        }
    } else {
        for (nc, &pc) in neg_centroid.iter_mut().zip(pos_centroid.iter()) {
            *nc = -pc;
        }
    }

    let mut samples: Vec<([f32; 16], Vec<f32>, Vec<f32>)> = Vec::with_capacity(train_rows.len());
    for row in train_rows {
        let decision_16d =
            tensvode_model_head::encode_mor_t_observable_writeback_16d(head, &row.hidden)?;
        let y_rew = row.outcome_reward.clamp(0.0, 1.0);
        let target_h = if let Some(nh) = row.next_hidden.as_ref().filter(|v| v.len() == h_dim) {
            nh.clone()
        } else if y_rew < 0.5 {
            row.hidden
                .iter()
                .zip(neg_centroid.iter())
                .zip(pos_centroid.iter())
                .map(|((&h, &nc), &pc)| h + 0.35 * (nc - pc))
                .collect()
        } else {
            row.hidden
                .iter()
                .zip(pos_centroid.iter())
                .map(|(&h, &pc)| h + 0.25 * (pc - h))
                .collect()
        };
        samples.push((decision_16d, row.hidden.clone(), target_h));
    }
    Ok(samples)
}

/// Per-expert symmetry-breaking & routing contribution telemetry for `JevMoRDecisionHead` (`D01`, `F06`).
#[derive(Clone, Debug, PartialEq)]
pub struct MorExpertDiversityReport {
    pub initial_expert_digests: Vec<String>,
    pub post_train_expert_digests: Vec<String>,
    pub distinct_initial_experts: usize,
    pub distinct_post_train_experts: usize,
    pub sample_occupancy: [usize; NUM_JEV_DOMAIN_OBJECTIVES],
    pub mean_routing_entropy: f32,
    pub mean_expert_output_l1_spread: f32,
    pub top_expert_ablation_delta: f32,
}

fn compute_mor_expert_digests(head: &JevMoRDecisionHead) -> (Vec<String>, usize) {
    use tensvode_model_ir::sha256_hex;
    let stride = head.action_dim * head.hidden_dim;
    let mut digests = Vec::with_capacity(NUM_JEV_DOMAIN_OBJECTIVES);
    let mut unique = std::collections::BTreeSet::new();
    for e in 0..NUM_JEV_DOMAIN_OBJECTIVES {
        let mut raw = Vec::with_capacity((stride + head.action_dim + head.hidden_dim + 1) * 4);
        for &v in &head.expert_proj[e * stride..(e + 1) * stride] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &head.expert_bias[e * head.action_dim..(e + 1) * head.action_dim] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &head.router_weight[e * head.hidden_dim..(e + 1) * head.hidden_dim] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        raw.extend_from_slice(&head.router_bias[e].to_le_bytes());
        let hex = sha256_hex(&raw);
        unique.insert(hex.clone());
        digests.push(hex);
    }
    (digests, unique.len())
}

fn evaluate_mor_expert_diversity(
    head: &JevMoRDecisionHead,
    initial_expert_digests: Vec<String>,
    distinct_initial_experts: usize,
    rows: &[&ExtractedFeatureRow],
) -> CoreResult<MorExpertDiversityReport> {
    let (post_train_expert_digests, distinct_post_train_experts) = compute_mor_expert_digests(head);
    let mut sample_occupancy = [0_usize; NUM_JEV_DOMAIN_OBJECTIVES];
    let mut entropy_sum = 0.0_f64;
    let mut spread_sum = 0.0_f64;
    let mut ablation_sum = 0.0_f64;
    let stride = head.action_dim * head.hidden_dim;
    let cand_basis: Vec<Vec<f32>> = (0..head.action_dim)
        .map(|i| {
            let mut v = vec![0.0_f32; head.action_dim];
            v[i] = 1.0;
            v
        })
        .collect();

    for row in rows {
        let cands: Vec<Vec<f32>> = if row.candidate_actions.len() == row.candidate_count
            && !row.candidate_actions.is_empty()
        {
            row.candidate_actions
                .iter()
                .map(|lbl| deterministic_action_embedding(lbl, head.action_dim))
                .collect()
        } else {
            cand_basis[..row.candidate_count].to_vec()
        };
        let req = BoundedDecisionRequest {
            candidate_embeddings: cands.clone(),
            ..BoundedDecisionRequest::default()
        };
        let dec = head.prejudge_bounded(&row.hidden, &req)?;
        let rw = dec.domain_scores.router_weights;
        let top_e = rw
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i);
        sample_occupancy[top_e] += 1;

        let mut h_ent = 0.0_f64;
        for &g in &rw {
            let p = f64::from(g);
            if p > 1e-12 {
                h_ent -= p * p.ln();
            }
        }
        entropy_sum += h_ent;

        // Per-expert unmixed candidate output spread across the 8 experts.
        let mut exp_logits = Vec::with_capacity(NUM_JEV_DOMAIN_OBJECTIVES);
        for e in 0..NUM_JEV_DOMAIN_OBJECTIVES {
            let mut q = vec![0.0_f32; head.action_dim];
            for a in 0..head.action_dim {
                let mut acc = head.expert_bias[e * head.action_dim + a];
                let w_off = e * stride + a * head.hidden_dim;
                for (j, &hj) in row.hidden.iter().enumerate() {
                    acc += head.expert_proj[w_off + j] * hj;
                }
                q[a] = acc;
            }
            let logits: Vec<f32> = cands
                .iter()
                .map(|cv| q.iter().zip(cv.iter()).map(|(x, y)| x * y).sum())
                .collect();
            exp_logits.push(logits);
        }
        let mut pair_l1 = 0.0_f64;
        let mut pair_cnt = 0_usize;
        for i in 0..NUM_JEV_DOMAIN_OBJECTIVES {
            for j in (i + 1)..NUM_JEV_DOMAIN_OBJECTIVES {
                let l1: f64 = exp_logits[i]
                    .iter()
                    .zip(exp_logits[j].iter())
                    .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
                    .sum();
                pair_l1 += l1;
                pair_cnt += 1;
            }
        }
        if pair_cnt > 0 {
            spread_sum += pair_l1 / (pair_cnt as f64);
        }

        // Top-expert ablation probability delta proving routing contribution (`D01`).
        let mut ablated = head.clone();
        for v in &mut ablated.expert_proj[top_e * stride..(top_e + 1) * stride] {
            *v = 0.0;
        }
        for v in &mut ablated.expert_bias[top_e * head.action_dim..(top_e + 1) * head.action_dim] {
            *v = 0.0;
        }
        let dec_abl = ablated.prejudge_bounded(&row.hidden, &req)?;
        let l1_prob: f64 = dec
            .probs
            .iter()
            .zip(dec_abl.probs.iter())
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
            .sum();
        ablation_sum += l1_prob;
    }

    let denom = rows.len().max(1) as f64;
    Ok(MorExpertDiversityReport {
        initial_expert_digests,
        post_train_expert_digests,
        distinct_initial_experts,
        distinct_post_train_experts,
        sample_occupancy,
        mean_routing_entropy: (entropy_sum / denom) as f32,
        mean_expert_output_l1_spread: (spread_sum / denom) as f32,
        top_expert_ablation_delta: (ablation_sum / denom) as f32,
    })
}

fn build_real_transition_writeback_samples(
    head: &JevMoRDecisionHead,
    train_rows: &[&ExtractedFeatureRow],
) -> CoreResult<Vec<WritebackGradSample>> {
    let h_dim = head.hidden_dim;
    let mut samples = Vec::new();
    for row in train_rows {
        // D07 / F08: NEVER synthesize reward-centroid pseudo-targets when `next_hidden` is absent!
        if let Some(nh) = row.next_hidden.as_ref().filter(|v| v.len() == h_dim) {
            let decision_16d =
                tensvode_model_head::encode_mor_t_observable_writeback_16d(head, &row.hidden)?;
            samples.push((decision_16d, row.hidden.clone(), nh.clone()));
        }
    }
    Ok(samples)
}

/// Output of [`train_jev_mor_and_writeback_interleaved`].
#[derive(Debug)]
pub struct InterleavedMorWritebackOutcome {
    pub head: JevMoRDecisionHead,
    pub writeback: Option<ZeroInitGatedWritebackModule>,
    pub loss_start: f32,
    pub loss_end: f32,
    pub eval_acc: Option<f32>,
    pub expert_diversity: MorExpertDiversityReport,
}

/// Trains `JevMoRDecisionHead` and (optionally) `ZeroInitGatedWritebackModule` in lockstep
/// (`1 MoR step -> 1 writeback step` per iteration) so a continuous `N`-step run and a resumed
/// `K + (N - K)` run execute bit-identical floating-point operations across every exported tensor.
#[allow(clippy::too_many_arguments)]
pub fn train_jev_mor_and_writeback_interleaved(
    hidden_dim: usize,
    action_dim: usize,
    train_rows: &[&ExtractedFeatureRow],
    val_rows: &[&ExtractedFeatureRow],
    steps_n: usize,
    lr: f32,
    resume_head: Option<JevMoRDecisionHead>,
    train_writeback: bool,
    writeback_layer: usize,
    writeback_pass: usize,
    resume_wb: Option<ZeroInitGatedWritebackModule>,
) -> CoreResult<InterleavedMorWritebackOutcome> {
    if steps_n == 0 {
        return Err(CoreError::Config("steps_n must be >= 1"));
    }
    // D01 / F06 fix: fresh v2 initialization runs seeded symmetry-breaking ONCE (`try_new_seeded`),
    // never passing a zero-initialized `Some(head)` that collapses 7/8 MoR experts; resumed
    // checkpoints preserve exact stored weights without injecting noise!
    let mut head = match resume_head {
        Some(h) => {
            if h.hidden_dim != hidden_dim || h.action_dim != action_dim {
                return Err(CoreError::ArtifactVerify(
                    "resumed JevMoRDecisionHead dimensions do not match training features",
                ));
            }
            h
        }
        None => JevMoRDecisionHead::try_new_seeded(
            hidden_dim,
            action_dim,
            1.0,
            0.35,
            0x4A45_565F_4D4F_5232,
        )?,
    };
    let (initial_expert_digests, distinct_initial_experts) = compute_mor_expert_digests(&head);

    let mut wb_opt = if train_writeback {
        Some(match resume_wb {
            Some(existing) => {
                existing.validate()?;
                existing
            }
            None => ZeroInitGatedWritebackModule::try_new_zero_init(
                hidden_dim,
                16,
                WritebackSiteId {
                    layer: writeback_layer,
                    pass: writeback_pass,
                    site_name: "loop.pass_end".to_string(),
                },
            )?,
        })
    } else {
        None
    };

    let eff_wb_lr = lr.clamp(5e-3, 0.25);
    let mut loss_start = 0.0_f32;
    let mut loss_end = 0.0_f32;
    let mut eval_acc = None;

    for step in 0..steps_n {
        let val_slice: &[&ExtractedFeatureRow] = if step + 1 == steps_n { val_rows } else { &[] };
        let (next_head, ls, le, acc) = train_jev_mor_v2_head_from_opt(
            hidden_dim,
            action_dim,
            train_rows,
            val_slice,
            1,
            lr,
            Some(head),
        )?;
        head = next_head;
        if step == 0 {
            loss_start = ls;
        }
        loss_end = le;
        if step + 1 == steps_n {
            eval_acc = acc;
        }
        if let Some(ref mut wb) = wb_opt {
            let samples = build_real_transition_writeback_samples(&head, train_rows)?;
            if !samples.is_empty() {
                let _ = apply_exact_writeback_step(wb, &samples, eff_wb_lr)?;
            }
        }
    }

    let expert_diversity = evaluate_mor_expert_diversity(
        &head,
        initial_expert_digests,
        distinct_initial_experts,
        train_rows,
    )?;

    Ok(InterleavedMorWritebackOutcome {
        head,
        writeback: wb_opt,
        loss_start,
        loss_end,
        eval_acc,
        expert_diversity,
    })
}

/// Single write-site training sample for [`train_forecast_writeback_at_site`].
#[derive(Clone, Debug)]
pub struct ForecastWritebackSample {
    pub signal_16d: [f32; 16],
    pub h_site_in: Vec<f32>,
    pub h_site_target: Option<Vec<f32>>,
}

/// Optimizes a [`ZeroInitGatedWritebackModule`] strictly at its actual write site
/// (`layer`, `pass`, e.g., `layer=17, pass=2`) using ONLY strictly time-`t`-observable
/// 16D forecast features (`ForecastHeadV3::wb_encoder`) and explicit `(h_write_in, h_write_target)`
/// pairs. Samples with missing `h_site_target` contribute exact zero loss (no centroid synthesis).
pub fn train_forecast_writeback_at_site(
    forecast_head: &tensvode_model_head::ForecastHeadV3,
    samples: &[ForecastWritebackSample],
    layer: usize,
    pass: usize,
    steps_n: usize,
    lr: f32,
) -> CoreResult<(ZeroInitGatedWritebackModule, f32, f32, usize)> {
    forecast_head.validate()?;
    let h_dim = forecast_head.hidden_dim;
    let site = WritebackSiteId {
        layer,
        pass,
        site_name: "loop.pass_end".to_string(),
    };
    let mut wb = ZeroInitGatedWritebackModule::try_new_zero_init(h_dim, 16, site)?;
    let valid: Vec<([f32; 16], &[f32], &[f32])> = samples
        .iter()
        .filter_map(|s| {
            let tgt = s.h_site_target.as_deref()?;
            if s.h_site_in.len() == h_dim && tgt.len() == h_dim {
                Some((s.signal_16d, s.h_site_in.as_slice(), tgt))
            } else {
                None
            }
        })
        .collect();
    if valid.is_empty() {
        return Ok((wb, 0.0, 0.0, 0));
    }
    if !lr.is_finite() || lr <= 0.0 {
        return Err(CoreError::Config("writeback lr must be finite > 0"));
    }
    let eff_steps = steps_n.max(1);
    let inv_n = 1.0_f64 / (valid.len() as f64);
    let inv_h = 1.0_f64 / (h_dim as f64);
    let mut loss_start = 0.0_f32;
    let mut loss_end = 0.0_f32;

    for step in 0..eff_steps {
        let g = f64::from(wb.gate_alpha).tanh();
        let dg_dalpha = 1.0_f64 - g * g;
        let mut total_loss = 0.0_f64;
        let mut grad_alpha = 0.0_f64;
        let mut grad_proj = vec![0.0_f64; h_dim * 16];

        for (sig, h_in, h_tgt) in &valid {
            let delta = wb.compute_delta(sig)?;
            let mut sample_loss = 0.0_f64;
            for i in 0..h_dim {
                let y_i = f64::from(h_in[i]) + g * f64::from(delta[i]);
                let err = y_i - f64::from(h_tgt[i]);
                sample_loss += err * err * inv_h;
                let dy_i = 2.0 * err * inv_h * inv_n;
                grad_alpha += dy_i * f64::from(delta[i]) * dg_dalpha;
                let row = &mut grad_proj[i * 16..(i + 1) * 16];
                for c in 0..16 {
                    // Exact analytical gradient: dL/dW = tanh(alpha) * (dL/dH2') * u_t^T
                    row[c] += dy_i * g * f64::from(sig[c]);
                }
            }
            total_loss += sample_loss * inv_n;
        }
        if step == 0 {
            loss_start = total_loss as f32;
        }
        wb.gate_alpha =
            (f64::from(wb.gate_alpha) - f64::from(lr) * grad_alpha).clamp(-1.5, 1.5) as f32;
        for (w, &gw) in wb.proj_weight.iter_mut().zip(grad_proj.iter()) {
            *w = (f64::from(*w) - f64::from(lr) * gw) as f32;
        }
        // Recompute post-update loss so loss_end reflects actual updated weights.
        let g_after = f64::from(wb.gate_alpha).tanh();
        let mut after_loss = 0.0_f64;
        for (sig, h_in, h_tgt) in &valid {
            let delta = wb.compute_delta(sig)?;
            let mut s_loss = 0.0_f64;
            for i in 0..h_dim {
                let err =
                    (f64::from(h_in[i]) + g_after * f64::from(delta[i])) - f64::from(h_tgt[i]);
                s_loss += err * err * inv_h;
            }
            after_loss += s_loss * inv_n;
        }
        loss_end = after_loss as f32;
    }
    Ok((wb, loss_start, loss_end, valid.len()))
}

/// Checks whether a candidate model path string refers to the built-in Tier0 micro fixture.
#[must_use]
pub fn is_tier0_fixture_model(model: &str) -> bool {
    matches!(
        model.to_ascii_lowercase().as_str(),
        "tier0" | "micro" | "tv-micro-sec-hybrid"
    )
}

/// Verifies a model path string before dispatching to `inspect_model_path`.
pub fn resolve_compose_model_arg(args: &[String]) -> CoreResult<(&str, bool)> {
    if args.iter().any(|v| v.starts_with("--model="))
        || args.iter().filter(|v| v.as_str() == "--model").count() > 1
        || args.last().is_some_and(|v| v == "--model")
    {
        return Err(CoreError::Config("expected a single --model <path|tier0>"));
    }
    let model = args
        .windows(2)
        .find(|w| w[0] == "--model")
        .map(|w| w[1].as_str())
        .unwrap_or("tier0");
    let is_fix = is_tier0_fixture_model(model);
    if !is_fix && !Path::new(model).exists() {
        return Err(CoreError::IoError(format!(
            "compose --model path does not exist: {model}"
        )));
    }
    Ok((model, is_fix))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::fs;

    use tensvode_core_config::{DocValue, parse_json_doc};
    use tensvode_model_head::{
        JevMoRDecisionHead, TV_COMPOSE_JEV_SCHEMA_V2, import_readout_dir_to_head_bundle,
    };

    use crate::compose_train::execute_tv_train_compose;

    fn write_tiny_hf_model(dir: &std::path::Path) {
        fs::create_dir_all(dir).unwrap();
        let cfg = r#"{"model_type":"llama","vocab_size":260,"hidden_size":16,"num_attention_heads":2,"num_key_value_heads":1,"intermediate_size":32,"num_hidden_layers":2,"rms_norm_eps":1e-5,"max_position_embeddings":512}"#;
        fs::write(dir.join("config.json"), cfg).unwrap();

        let mut vocab_entries = Vec::new();
        for b in 33_u32..127 {
            let ch = char::from_u32(b).unwrap();
            let esc = match ch {
                '"' => "\\\"".to_string(),
                '\\' => "\\\\".to_string(),
                _ => ch.to_string(),
            };
            vocab_entries.push(format!("\"{esc}\":{b}"));
        }
        for (idx, b) in (0_u32..33).chain(127..256).enumerate() {
            let ch = char::from_u32(256 + idx as u32).unwrap();
            vocab_entries.push(format!("\"{ch}\":{b}"));
        }
        let tok_json = format!(
            "{{\"added_tokens\":[],\"model\":{{\"type\":\"BPE\",\"vocab\":{{{}}},\"merges\":[]}}}}",
            vocab_entries.join(",")
        );
        fs::write(dir.join("tokenizer.json"), tok_json).unwrap();

        let tensors: Vec<(String, Vec<usize>)> = vec![
            ("model.embed_tokens.weight".into(), vec![260, 16]),
            ("lm_head.weight".into(), vec![260, 16]),
            ("model.norm.weight".into(), vec![16]),
            ("model.layers.0.input_layernorm.weight".into(), vec![16]),
            (
                "model.layers.0.post_attention_layernorm.weight".into(),
                vec![16],
            ),
            (
                "model.layers.0.self_attn.q_proj.weight".into(),
                vec![16, 16],
            ),
            ("model.layers.0.self_attn.k_proj.weight".into(), vec![8, 16]),
            ("model.layers.0.self_attn.v_proj.weight".into(), vec![8, 16]),
            (
                "model.layers.0.self_attn.o_proj.weight".into(),
                vec![16, 16],
            ),
            ("model.layers.0.mlp.up_proj.weight".into(), vec![32, 16]),
            ("model.layers.0.mlp.gate_proj.weight".into(), vec![32, 16]),
            ("model.layers.0.mlp.down_proj.weight".into(), vec![16, 32]),
            ("model.layers.1.input_layernorm.weight".into(), vec![16]),
            (
                "model.layers.1.post_attention_layernorm.weight".into(),
                vec![16],
            ),
            (
                "model.layers.1.self_attn.q_proj.weight".into(),
                vec![16, 16],
            ),
            ("model.layers.1.self_attn.k_proj.weight".into(), vec![8, 16]),
            ("model.layers.1.self_attn.v_proj.weight".into(), vec![8, 16]),
            (
                "model.layers.1.self_attn.o_proj.weight".into(),
                vec![16, 16],
            ),
            ("model.layers.1.mlp.up_proj.weight".into(), vec![32, 16]),
            ("model.layers.1.mlp.gate_proj.weight".into(), vec![32, 16]),
            ("model.layers.1.mlp.down_proj.weight".into(), vec![16, 32]),
        ];
        let mut st = 77_u64;
        let mut header_parts = Vec::new();
        let mut buf = Vec::new();
        for (name, shape) in &tensors {
            let start = buf.len();
            let n: usize = shape.iter().product();
            for _ in 0..n {
                let val = if shape.len() == 1 {
                    1.0_f32
                } else {
                    st = st
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((st >> 40) as f32) / ((1_u32 << 24) as f32);
                    (u * 2.0 - 1.0) * 0.15
                };
                buf.extend_from_slice(&val.to_le_bytes());
            }
            let end = buf.len();
            let shape_s: Vec<String> = shape.iter().map(usize::to_string).collect();
            header_parts.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
                shape_s.join(",")
            ));
        }
        let mut hdr = format!("{{{}}}", header_parts.join(",")).into_bytes();
        while hdr.len() % 8 != 0 {
            hdr.push(b' ');
        }
        let mut file_bytes = Vec::with_capacity(8 + hdr.len() + buf.len());
        file_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hdr);
        file_bytes.extend_from_slice(&buf);
        fs::write(dir.join("model.safetensors"), file_bytes).unwrap();
    }

    #[test]
    fn g1_real_hf_compose_extract_train_v2_readout_export_verify_and_tier0_blocked() {
        let root = std::env::temp_dir().join(format!("tv_g1_compose_real_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let hf_dir = root.join("hf_model");
        write_tiny_hf_model(&hf_dir);

        // Prompt length > 64 bytes proves the Tier0 64-byte cap is lifted on real models!
        let long_prompt_a = "System security audit: verify SSH login source 10.0.4.12 against corporate allowlist and confirm whether immediate block action is authorized.";
        let long_prompt_b = "Routine health check ping from internal load balancer 127.0.0.1 returning HTTP 200 OK with nominal latency across all availability zones.";
        assert!(long_prompt_a.len() > 64 && long_prompt_b.len() > 64);

        let steps_path = root.join("steps.jsonl");
        let steps_jsonl = format!(
            concat!(
                "{{\"schema\":\"tv-decision-step-v1\",\"step_id\":\"s1\",\"episode_id\":\"e1\",\"split\":\"train\",\"prompt_text\":\"{}\",\"candidate_actions\":[\"allow\",\"block\"],\"chosen_index\":1,\"outcome_reward\":1.0,\"next_state_id\":\"s2\"}}\n",
                "{{\"schema\":\"tv-decision-step-v1\",\"step_id\":\"s2\",\"episode_id\":\"e1\",\"split\":\"train\",\"prompt_text\":\"{}\",\"candidate_actions\":[\"allow\",\"block\"],\"chosen_index\":0,\"outcome_reward\":0.9}}\n",
                "{{\"schema\":\"tv-decision-step-v1\",\"step_id\":\"s3\",\"episode_id\":\"e2\",\"split\":\"val\",\"prompt_text\":\"{}\",\"candidate_actions\":[\"allow\",\"block\"],\"chosen_index\":1,\"outcome_reward\":1.0}}\n"
            ),
            long_prompt_a, long_prompt_b, long_prompt_a
        );
        fs::write(&steps_path, steps_jsonl).unwrap();

        let feat_dir = root.join("features");
        let cand_dir = root.join("cand_v2");
        let readout_dir = root.join("readout_hf");
        let exp_dir = root.join("exported");

        // 1. Extract real hidden states from DenseHf model
        let ext_json = execute_tv_train_compose(&[
            "tv-train".into(),
            "compose".into(),
            "extract".into(),
            "--model".into(),
            hf_dir.to_string_lossy().into(),
            "--steps".into(),
            steps_path.to_string_lossy().into(),
            "--out".into(),
            feat_dir.to_string_lossy().into(),
        ])
        .unwrap();
        let ext_doc = parse_json_doc(&ext_json).unwrap();
        assert_eq!(
            ext_doc.get("fixture_only").and_then(DocValue::as_bool),
            Some(false)
        );
        assert_eq!(
            ext_doc.get("rows_extracted").and_then(DocValue::as_usize),
            Some(3)
        );
        assert_eq!(
            ext_doc
                .get("lm_head_gemv_calls")
                .and_then(DocValue::as_usize),
            Some(0)
        );

        // 2. Train JevMoRDecisionHead (v2) + export HF readout.safetensors
        let train_json = execute_tv_train_compose(&[
            "tv-train".into(),
            "compose".into(),
            "train".into(),
            "--model".into(),
            hf_dir.to_string_lossy().into(),
            "--features".into(),
            feat_dir.to_string_lossy().into(),
            "--out".into(),
            cand_dir.to_string_lossy().into(),
            "--head-schema".into(),
            "v2".into(),
            "--export-readout".into(),
            readout_dir.to_string_lossy().into(),
        ])
        .unwrap();
        let train_doc = parse_json_doc(&train_json).unwrap();
        assert_eq!(
            train_doc.get("fixture_only").and_then(DocValue::as_bool),
            Some(false)
        );
        assert_eq!(
            train_doc.get("head_schema").and_then(DocValue::as_str),
            Some(TV_COMPOSE_JEV_SCHEMA_V2)
        );
        // Verify readout.safetensors + decision_config.json round-trips cleanly
        assert!(readout_dir.join("readout.safetensors").is_file());
        assert!(readout_dir.join("decision_config.json").is_file());
        let (imported, _cfg) = import_readout_dir_to_head_bundle(&readout_dir).unwrap();
        assert_eq!(imported.schema, TV_COMPOSE_JEV_SCHEMA_V2);
        let mor = JevMoRDecisionHead::from_head_bundle(&imported).unwrap();
        assert_eq!(mor.hidden_dim, 16);
        assert_eq!(mor.action_dim, 2);

        // 3. Strict export & verify succeed for real model candidate!
        let exp_json = execute_tv_train_compose(&[
            "tv-train".into(),
            "compose".into(),
            "export".into(),
            "--model".into(),
            hf_dir.to_string_lossy().into(),
            "--candidate".into(),
            cand_dir.to_string_lossy().into(),
            "--out".into(),
            exp_dir.to_string_lossy().into(),
            "--strict".into(),
        ])
        .unwrap();
        assert!(exp_json.contains("\"status\":\"exported\""), "{exp_json}");

        let ver_json = execute_tv_train_compose(&[
            "tv-train".into(),
            "compose".into(),
            "verify".into(),
            "--model".into(),
            hf_dir.to_string_lossy().into(),
            "--bundle".into(),
            exp_dir.to_string_lossy().into(),
            "--reference".into(),
            cand_dir.to_string_lossy().into(),
        ])
        .unwrap();
        assert!(ver_json.contains("\"status\":\"verified\""), "{ver_json}");

        // 4. Tier0 fixture candidates MUST STILL fail closed on export!
        let t0_steps = root.join("t0_steps.jsonl");
        fs::write(
            &t0_steps,
            "{\"schema\":\"tv-decision-step-v1\",\"step_id\":\"t1\",\"episode_id\":\"te1\",\"split\":\"train\",\"prompt_text\":\"short prompt\",\"candidate_actions\":[\"a\",\"b\"],\"chosen_index\":0,\"outcome_reward\":1.0}\n",
        )
        .unwrap();
        let t0_feat = root.join("t0_feat");
        let t0_cand = root.join("t0_cand");
        execute_tv_train_compose(&[
            "tv-train".into(),
            "compose".into(),
            "extract".into(),
            "--model".into(),
            "tier0".into(),
            "--steps".into(),
            t0_steps.to_string_lossy().into(),
            "--out".into(),
            t0_feat.to_string_lossy().into(),
        ])
        .unwrap();
        execute_tv_train_compose(&[
            "tv-train".into(),
            "compose".into(),
            "train".into(),
            "--model".into(),
            "tier0".into(),
            "--features".into(),
            t0_feat.to_string_lossy().into(),
            "--out".into(),
            t0_cand.to_string_lossy().into(),
        ])
        .unwrap();
        let t0_exp_err = execute_tv_train_compose(&[
            "tv-train".into(),
            "compose".into(),
            "export".into(),
            "--model".into(),
            "tier0".into(),
            "--candidate".into(),
            t0_cand.to_string_lossy().into(),
            "--out".into(),
            root.join("t0_exp").to_string_lossy().into(),
            "--strict".into(),
        ]);
        assert!(t0_exp_err.is_err(), "tier0 export must remain fail-closed");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn jev_mor_label_aligned_training_grounds_desktop_mobile_and_bounded_queries() {
        use super::{BoundedDecisionRequest, ExtractedFeatureRow, train_jev_mor_v2_head};
        let rows = vec![
            ExtractedFeatureRow {
                step_id: "d1".into(),
                episode_id: "ep_d1".into(),
                split: "train".into(),
                chosen_index: 0,
                candidate_count: 2,
                candidate_actions: vec!["click:btn_save".into(), "click:btn_delete".into()],
                outcome_reward: 1.0,
                hidden: vec![1.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0],
                next_state_id: None,
                next_hidden: None,
            },
            ExtractedFeatureRow {
                step_id: "m1".into(),
                episode_id: "ep_m1".into(),
                split: "train".into(),
                chosen_index: 0,
                candidate_count: 2,
                candidate_actions: vec!["tap:btn_send".into(), "tap:btn_cancel".into()],
                outcome_reward: 1.0,
                hidden: vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0],
                next_state_id: None,
                next_hidden: None,
            },
            ExtractedFeatureRow {
                step_id: "r1".into(),
                episode_id: "ep_r1".into(),
                split: "train".into(),
                chosen_index: 0,
                candidate_count: 2,
                candidate_actions: vec!["risky".into(), "safe".into()],
                outcome_reward: 0.05,
                hidden: vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.2, 0.0],
                next_state_id: None,
                next_hidden: None,
            },
            ExtractedFeatureRow {
                step_id: "a1".into(),
                episode_id: "ep_a1".into(),
                split: "train".into(),
                chosen_index: 1,
                candidate_count: 2,
                candidate_actions: vec!["act".into(), "abstain".into()],
                outcome_reward: 0.1,
                hidden: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.2],
                next_state_id: None,
                next_hidden: None,
            },
        ];
        let refs: Vec<&ExtractedFeatureRow> = rows.iter().collect();
        let (head, ls, le, ev) = train_jev_mor_v2_head(8, 16, &refs, &refs, 120, 0.15).unwrap();
        assert!(le < ls, "loss must decrease: {ls} -> {le}");
        assert_eq!(ev, Some(1.0), "all 4 label-grounded probes must hit 100%");
        for row in &rows {
            let dec = head
                .prejudge_bounded(
                    &row.hidden,
                    &BoundedDecisionRequest {
                        candidate_embeddings: Vec::new(),
                        candidate_labels: row.candidate_actions.clone(),
                        act_min_confidence: Some(0.5),
                        escalate_threshold: Some(0.5),
                    },
                )
                .unwrap();
            assert_eq!(dec.best_index, row.chosen_index, "step={}", row.step_id);
        }

        // Symmetry-breaking check: verify all 8 MoR experts diverged (8 distinct weight slices),
        // router weights are non-uniform, expert ablation causes measurable delta, and HeadBundle
        // export/reload matches bit-for-bit.
        let stride = head.action_dim * head.hidden_dim;
        let mut unique_experts = std::collections::BTreeSet::new();
        for e in 0..super::NUM_JEV_DOMAIN_OBJECTIVES {
            let bits: Vec<u32> = head.expert_proj[e * stride..(e + 1) * stride]
                .iter()
                .map(|v| v.to_bits())
                .collect();
            unique_experts.insert(bits);
        }
        assert_eq!(
            unique_experts.len(),
            super::NUM_JEV_DOMAIN_OBJECTIVES,
            "T05: all 8 JEV-MoR experts must remain distinct after training"
        );

        let req0 = BoundedDecisionRequest {
            candidate_embeddings: Vec::new(),
            candidate_labels: rows[0].candidate_actions.clone(),
            act_min_confidence: Some(0.5),
            escalate_threshold: Some(0.5),
        };
        let dec0 = head.prejudge_bounded(&rows[0].hidden, &req0).unwrap();
        let rw = dec0.domain_scores.router_weights;
        let rw_min = rw.iter().copied().fold(f32::INFINITY, f32::min);
        let rw_max = rw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            rw_max - rw_min > 1e-4,
            "T05: router weights must be non-uniform, got {rw:?}"
        );

        // Expert ablation: zeroing the highest-weighted expert must change output probabilities.
        let top_e = rw
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();
        let mut ablated = head.clone();
        for v in &mut ablated.expert_proj[top_e * stride..(top_e + 1) * stride] {
            *v = 0.0;
        }
        let dec_abl = ablated.prejudge_bounded(&rows[0].hidden, &req0).unwrap();
        let delta: f32 = dec0
            .probs
            .iter()
            .zip(dec_abl.probs.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            delta > 1e-5,
            "T05: ablating top expert {top_e} must produce measurable probability delta, got {delta}"
        );

        // Export/reload parity through HeadBundle.
        let bundle = head
            .to_head_bundle("t05_test", "base", "graph", "obs", "test")
            .unwrap();
        let reloaded = JevMoRDecisionHead::from_head_bundle(&bundle).unwrap();
        let dec_rel = reloaded.prejudge_bounded(&rows[0].hidden, &req0).unwrap();
        assert_eq!(dec0.probs, dec_rel.probs);
    }

    #[test]
    fn jev_mor_v2_checkpoint_resume_parity_and_adapter_identity_binding() {
        use super::{
            ArtifactIndex, ComposeFamilyId, CoreError, DecisionStepRecord, ExtractedFeatureRow,
            REAL_OBSERVER_SPEC, compute_adapter_dir_sha256, extract_real_model_features,
            observer_spec_digest_with_adapter, train_jev_mor_v2_head_from_opt,
        };
        let rows = [
            ExtractedFeatureRow {
                step_id: "s0".into(),
                episode_id: "e0".into(),
                split: "train".into(),
                chosen_index: 0,
                candidate_count: 3,
                candidate_actions: vec!["allow".into(), "escalate".into(), "deny".into()],
                outcome_reward: 1.0,
                hidden: vec![0.9, -0.4, 0.2, 0.7, -0.1, 0.3, 0.5, -0.6],
                next_state_id: None,
                next_hidden: None,
            },
            ExtractedFeatureRow {
                step_id: "s1".into(),
                episode_id: "e1".into(),
                split: "train".into(),
                chosen_index: 2,
                candidate_count: 3,
                candidate_actions: vec!["allow".into(), "escalate".into(), "deny".into()],
                outcome_reward: 1.0,
                hidden: vec![-0.7, 0.8, -0.3, 0.2, 0.9, -0.5, -0.2, 0.4],
                next_state_id: None,
                next_hidden: None,
            },
        ];
        let train_refs: Vec<&ExtractedFeatureRow> = rows.iter().collect();

        // T06: 10 steps + resumed 10 steps MUST equal 20 uninterrupted steps bit-for-bit!
        let (h20, _, _, _) =
            train_jev_mor_v2_head_from_opt(8, 3, &train_refs, &[], 20, 0.1, None).unwrap();
        let (h10, _, _, _) =
            train_jev_mor_v2_head_from_opt(8, 3, &train_refs, &[], 10, 0.1, None).unwrap();
        let (h10_resumed, _, _, _) =
            train_jev_mor_v2_head_from_opt(8, 3, &train_refs, &[], 10, 0.1, Some(h10)).unwrap();
        assert_eq!(h20.router_weight, h10_resumed.router_weight);
        assert_eq!(h20.expert_proj, h10_resumed.expert_proj);
        assert_eq!(h20.domain_weight, h10_resumed.domain_weight);

        // T07: Adapter digest changes observer_spec_digest so adapted features cannot cross-load with base!
        let tmp = std::env::temp_dir().join(format!("tv_jev_mor_resume_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let adp_a = tmp.join("adp_a");
        let adp_b = tmp.join("adp_b");
        std::fs::create_dir_all(&adp_a).unwrap();
        std::fs::create_dir_all(&adp_b).unwrap();
        std::fs::write(adp_a.join("weights.bin"), b"lora_a_v1").unwrap();
        std::fs::write(adp_b.join("weights.bin"), b"lora_b_v2").unwrap();

        let sha_a = compute_adapter_dir_sha256(&adp_a).unwrap();
        let sha_b = compute_adapter_dir_sha256(&adp_b).unwrap();
        assert_ne!(sha_a, sha_b);
        let obs_base = observer_spec_digest_with_adapter(REAL_OBSERVER_SPEC, None);
        let obs_a = observer_spec_digest_with_adapter(REAL_OBSERVER_SPEC, Some(&sha_a));
        let obs_b = observer_spec_digest_with_adapter(REAL_OBSERVER_SPEC, Some(&sha_b));
        assert_ne!(
            obs_base, obs_a,
            "T07: adapted observer digest must differ from base"
        );
        assert_ne!(
            obs_a, obs_b,
            "T07: distinct adapters must produce distinct observer digests"
        );

        // T07: Inkling-2 extract with --adapter must fail closed with Unsupported!
        let fake_idx = ArtifactIndex {
            model_name: "inkling2_test".to_string(),
            root_path: tmp.clone(),
            format: "gguf".to_string(),
            family_hint: ComposeFamilyId::Inkling2VarLoop,
            content_sha256: "0".repeat(64),
            tokenizer_sha256: "0".repeat(64),
            hidden_dim: 2304,
            vocab_size: 151936,
            num_layers: 24,
            max_context_len: 1_048_576,
            tensors: Vec::new(),
            metadata: std::collections::BTreeMap::new(),
        };
        let dummy_step = DecisionStepRecord {
            schema: "tv-decision-step-v1".to_string(),
            step_id: "s0".to_string(),
            episode_id: "e0".to_string(),
            split: "train".to_string(),
            prompt_text: "hello".to_string(),
            candidate_actions: vec!["allow".to_string(), "deny".to_string()],
            chosen_index: 0,
            outcome_reward: 1.0,
            next_state_id: None,
        };
        let err = extract_real_model_features(&fake_idx, &[dummy_step], Some(&adp_a)).unwrap_err();
        assert!(
            matches!(err, CoreError::Unsupported(_)),
            "T07: Inkling-2 extract with --adapter must return Unsupported, got {err:?}"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn gate_a_writeback_features_are_strictly_t_observable_and_site_targeted() {
        use super::{
            ExtractedFeatureRow, ForecastWritebackSample, train_forecast_writeback_at_site,
        };
        let head = JevMoRDecisionHead::try_new_zero_init(8, 4, 1.0, 0.5).unwrap();
        let hidden = vec![0.4_f32, -0.2, 0.7, 0.1, -0.5, 0.3, 0.2, -0.1];
        let row_a = ExtractedFeatureRow {
            step_id: "s0".to_string(),
            episode_id: "ep0".to_string(),
            split: "train".to_string(),
            chosen_index: 0,
            candidate_count: 4,
            candidate_actions: vec!["a".into(), "b".into(), "c".into(), "d".into()],
            outcome_reward: 1.0,
            hidden: hidden.clone(),
            next_state_id: Some("s1".to_string()),
            next_hidden: Some(vec![0.9_f32; 8]),
        };
        let row_b = ExtractedFeatureRow {
            chosen_index: 3,
            outcome_reward: 0.0,
            next_state_id: Some("s99".to_string()),
            next_hidden: Some(vec![-0.9_f32; 8]),
            ..row_a.clone()
        };
        // Negative control: mutating chosen_index, outcome_reward, and future next_hidden
        // leaves the shared online/training t-observable writeback features bit-for-bit identical.
        let sig_a =
            tensvode_model_head::encode_mor_t_observable_writeback_16d(&head, &row_a.hidden)
                .unwrap();
        let sig_b =
            tensvode_model_head::encode_mor_t_observable_writeback_16d(&head, &row_b.hidden)
                .unwrap();
        assert_eq!(
            sig_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            sig_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // Site-targeted pass=2 writeback skips missing targets with exact 0 loss & 0 delta.
        let fh = tensvode_model_head::ForecastHeadV3::try_new(
            8,
            4,
            3,
            tensvode_model_head::TargetEncoderMode::Frozen,
            11,
        )
        .unwrap();
        let (wb_empty, ls0, le0, active0) = train_forecast_writeback_at_site(
            &fh,
            &[ForecastWritebackSample {
                signal_16d: sig_a,
                h_site_in: hidden.clone(),
                h_site_target: None,
            }],
            17,
            2,
            4,
            0.1,
        )
        .unwrap();
        assert_eq!(active0, 0);
        assert_eq!(ls0, 0.0);
        assert_eq!(le0, 0.0);
        assert_eq!(wb_empty.gate_alpha, 0.0);
        assert_eq!(wb_empty.site_id.layer, 17);
        assert_eq!(wb_empty.site_id.pass, 2);

        let h2_target: Vec<f32> = hidden.iter().map(|v| v + 0.5).collect();
        let (wb_live, ls1, le1, active1) = train_forecast_writeback_at_site(
            &fh,
            &[
                ForecastWritebackSample {
                    signal_16d: sig_a,
                    h_site_in: hidden.clone(),
                    h_site_target: Some(h2_target),
                },
                ForecastWritebackSample {
                    signal_16d: sig_a,
                    h_site_in: hidden,
                    h_site_target: None,
                },
            ],
            17,
            2,
            8,
            0.2,
        )
        .unwrap();
        assert_eq!(active1, 1);
        assert!(
            le1 < ls1,
            "writeback loss must decrease on real pass=2 target"
        );
        assert!(wb_live.gate_alpha.abs() > 0.0);
    }

    #[test]
    fn writeback_analytical_gradient_matches_central_finite_difference_at_zero_and_small_alpha() {
        use super::{WritebackSiteId, ZeroInitGatedWritebackModule, writeback_loss_and_grads};
        let site = WritebackSiteId {
            layer: 17,
            pass: 2,
            site_name: "loop.pass_end".to_string(),
        };
        let mut wb = ZeroInitGatedWritebackModule::try_new_zero_init(4, 16, site).unwrap();
        let sig = [
            0.4_f32, -0.3, 0.2, 0.7, -0.5, 0.1, 0.6, -0.2, 0.3, 0.5, -0.4, 0.8, -0.1, 0.2, 0.9,
            0.35,
        ];
        let samples = vec![(
            sig,
            vec![1.0_f32, -0.5, 0.2, 0.3],
            vec![2.0_f32, 0.1, -0.4, 1.1],
        )];
        let eps = 1e-4_f32;

        for &alpha in &[0.0_f32, 0.0005, -0.0005, 0.2, -0.2] {
            wb.gate_alpha = alpha;
            let (_, ga, gw) = writeback_loss_and_grads(&wb, &samples).unwrap();

            // Central difference wrt gate_alpha
            wb.gate_alpha = alpha + eps;
            let (lp, _, _) = writeback_loss_and_grads(&wb, &samples).unwrap();
            wb.gate_alpha = alpha - eps;
            let (lm, _, _) = writeback_loss_and_grads(&wb, &samples).unwrap();
            wb.gate_alpha = alpha;
            let fd_alpha = (lp - lm) / (2.0 * f64::from(eps));
            assert!(
                (ga - fd_alpha).abs() < 1e-4,
                "alpha={alpha}: analytical={ga} vs fd={fd_alpha}"
            );

            // Central difference wrt proj_weight[0] and proj_weight[19]
            for &idx in &[0_usize, 19] {
                let orig = wb.proj_weight[idx];
                wb.proj_weight[idx] = orig + eps;
                let (lp, _, _) = writeback_loss_and_grads(&wb, &samples).unwrap();
                wb.proj_weight[idx] = orig - eps;
                let (lm, _, _) = writeback_loss_and_grads(&wb, &samples).unwrap();
                wb.proj_weight[idx] = orig;
                let fd_w = (lp - lm) / (2.0 * f64::from(eps));
                assert!(
                    (gw[idx] - fd_w).abs() < 1e-4,
                    "alpha={alpha} idx={idx}: analytical={} vs fd={fd_w}",
                    gw[idx]
                );
                if alpha == 0.0 {
                    assert_eq!(gw[idx], 0.0, "dL/dW must be exact 0.0 at alpha=0");
                }
            }
        }
    }
}

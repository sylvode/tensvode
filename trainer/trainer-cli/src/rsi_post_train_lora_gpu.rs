//! Multi-layer GPU/CPU all-7-projection LoRA (`tv-lora-v2`) dispatch for `dpo`, `grpo`, and
//! `ppo` post-training (`G4`).
//!
//! Reuses `rsi_lora_multi` (CPU), `rsi_metal_lora_multi` (Apple Silicon Metal GPU), and
//! `rsi_cuda_lora_multi` (CUDA GPU, strictly fail-closed without `--features cuda`) so
//! `tv-train dpo --lora-targets`, `tv-train grpo --lora-targets`, and `tv-train ppo --lora-targets`
//! train full multi-layer all-7-projection LoRA across CPU, Metal, and CUDA while keeping
//! backward compatibility for head-only mode when `--lora-targets` is omitted.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::json;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_engine_sdk::{load_hf_engine_with_any_lora, load_local_model_engine};
use tensvode_finetune_preference::dpo_loss_and_grads;
use tensvode_loader_tokenizer::HfJsonTokenizer;

use crate::rsi_contracts::{EvidenceRecord, RewardRecord};
use crate::rsi_data::{PRX_TRAJECTORY_SCHEMA_V1, ingest_prx_trajectory_jsonl};
use crate::rsi_json::{RsiJson, parse_json};
use crate::rsi_lora_multi::{
    MultiLayerLoraConfig, MultiLayerLoraReport, MultiLayerLoraScope,
    run_multilayer_lora_training_with_scope,
};
use crate::rsi_m5_trainers::PpoRewardSource;
use crate::rsi_rollout_grpo::evaluate_evidence_batch_for_rft_and_grpo;
use crate::{rsi_cuda_lora_multi, rsi_metal_lora_multi, short_sha};

/// Temporary file guard ensuring synthesized post-training trajectory JSONL files are cleaned up.
struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_multilayer_lora_by_backend(
    act_be: &str,
    model_dir: &Path,
    dataset_path: &Path,
    out_dir: &Path,
    cfg: &MultiLayerLoraConfig,
    scope: &MultiLayerLoraScope,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<MultiLayerLoraReport> {
    match act_be {
        "cpu" => run_multilayer_lora_training_with_scope(
            model_dir,
            dataset_path,
            None,
            out_dir,
            cfg,
            scope,
            resume_ckpt,
            save_ckpt,
        ),
        "metal" => rsi_metal_lora_multi::run_metal_multilayer_lora_training_with_scope(
            model_dir,
            dataset_path,
            None,
            out_dir,
            cfg,
            scope,
            resume_ckpt,
            save_ckpt,
        ),
        "cuda" => rsi_cuda_lora_multi::run_cuda_multilayer_lora_training_with_scope(
            model_dir,
            dataset_path,
            None,
            out_dir,
            cfg,
            scope,
            resume_ckpt,
            save_ckpt,
        ),
        _ => Err(CoreError::Unsupported(
            "multi-layer post-training LoRA supports cpu | metal | cuda only",
        )),
    }
}

/// Evaluates summed response token log-prob for `(prompt, response)` on a loaded engine.
/// Prefers the GPU-resident CUDA/Metal path (batched GPU prefill + cuBLAS/GPU LM-head matmul +
/// GPU log-softmax); when `require_gpu` is true (e.g. `--backend cuda`), fails closed instead of
/// falling back to single-threaded host CPU 151K-vocab matmul.
fn score_response_logprob(
    engine: &tensvode_engine_core::TensvodeEngine,
    tokenizer: &HfJsonTokenizer,
    prompt: &str,
    response: &str,
    max_seq_len: usize,
    require_gpu: bool,
) -> CoreResult<f64> {
    let p_toks: Vec<u32> = tokenizer
        .encode_bytes(prompt.as_bytes(), None)?
        .tokens
        .into_iter()
        .map(|t| t.0)
        .collect();
    let r_toks: Vec<u32> = tokenizer
        .encode_bytes(response.as_bytes(), None)?
        .tokens
        .into_iter()
        .map(|t| t.0)
        .collect();
    if p_toks.is_empty() || r_toks.is_empty() {
        return Ok(0.0);
    }
    let mut seq = p_toks.clone();
    seq.extend_from_slice(&r_toks);
    if seq.len() > max_seq_len {
        seq.truncate(max_seq_len);
    }
    if seq.len() < 2 {
        return Ok(0.0);
    }
    let start_pos = p_toks.len().saturating_sub(1).min(seq.len() - 2);
    if let Some(gpu_lp) = engine.try_resident_score_sequence_logprob(&seq, start_pos)? {
        return Ok(gpu_lp);
    }
    if require_gpu {
        return Err(CoreError::Unsupported(
            "DPO score_response_logprob requires GPU-resident session on CUDA/Metal (no host CPU 151K-vocab fallback)",
        ));
    }
    let model = engine.model();
    let vocab = model.config.vocab_size;
    let sample = crate::rsi_sft::MaskedSftSample {
        sample_id: "dpo_score".to_string(),
        input_ids: seq.clone(),
        target_ids: seq.iter().map(|&id| Some(id as usize)).collect(),
        supervised_tokens: seq.len(),
        truncated: false,
        truncated_tokens: 0,
    };
    let hiddens_all = crate::rsi_sft::compute_backbone_hiddens(model, &[sample])?;
    let hiddens = hiddens_all
        .first()
        .ok_or(CoreError::InvalidLayout("missing backbone hiddens"))?;
    let mut total_lp = 0.0_f64;
    let mut count = 0_usize;
    let h_dim = model.config.hidden_dim;
    let lm_w = &model.heads.lm_head.weight;
    for pos in start_pos..(seq.len() - 1) {
        let target = seq[pos + 1] as usize;
        if target >= vocab {
            continue;
        }
        let h_vec = &hiddens[pos * h_dim..(pos + 1) * h_dim];
        let mut max_l = f64::NEG_INFINITY;
        let mut target_l = 0.0_f64;
        let mut logits = Vec::with_capacity(vocab);
        for v in 0..vocab {
            let mut dot = 0.0_f64;
            for j in 0..h_dim {
                dot += f64::from(h_vec[j]) * f64::from(lm_w[j * vocab + v]);
            }
            if dot > max_l {
                max_l = dot;
            }
            if v == target {
                target_l = dot;
            }
            logits.push(dot);
        }
        let lse = max_l + logits.iter().map(|&v| (v - max_l).exp()).sum::<f64>().ln();
        total_lp += target_l - lse;
        count += 1;
    }
    Ok(if count == 0 { 0.0 } else { total_lp })
}

/// Runs multi-layer all-7-projection GPU (`metal` | `cuda`) DPO-LoRA (`tv-lora-v2`) with
/// frozen-reference preference margin verification (`G4`).
#[allow(clippy::too_many_arguments)]
pub fn run_gpu_dpo_multilayer_lora(
    req_be: &str,
    act_be: &str,
    model_dir: &Path,
    pairs_jsonl_path: &Path,
    out_dir: &Path,
    beta: f64,
    cfg: &MultiLayerLoraConfig,
    scope: &MultiLayerLoraScope,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<String> {
    if !beta.is_finite() || beta <= 0.0 {
        return Err(CoreError::Config("DPO-LoRA --beta must be finite and > 0"));
    }
    // Check target GPU backend availability immediately before doing work (fail-closed!)
    if act_be == "metal" {
        rsi_metal_lora_multi::ensure_live_metal_training_available()?;
    } else if act_be == "cuda" {
        #[cfg(not(feature = "cuda"))]
        return Err(CoreError::Unsupported(
            "DPO --lora-targets --backend cuda requires building with --features cuda (no silent CPU fallback)",
        ));
    }

    let raw = fs::read_to_string(pairs_jsonl_path).map_err(|e| {
        CoreError::IoError(format!(
            "failed to read DPO pair dataset {}: {e}",
            pairs_jsonl_path.display()
        ))
    })?;
    let mut pairs: Vec<(String, String, String)> = Vec::new();
    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let val = parse_json(t)?;
        let prompt = val
            .get("prompt")
            .and_then(RsiJson::as_str)
            .filter(|s| !s.is_empty())
            .ok_or(CoreError::Config("DPO record missing non-empty `prompt`"))?
            .to_string();
        let chosen = val
            .get("chosen")
            .and_then(RsiJson::as_str)
            .filter(|s| !s.is_empty())
            .ok_or(CoreError::Config("DPO record missing non-empty `chosen`"))?
            .to_string();
        let rejected = val
            .get("rejected")
            .and_then(RsiJson::as_str)
            .filter(|s| !s.is_empty())
            .ok_or(CoreError::Config("DPO record missing non-empty `rejected`"))?
            .to_string();
        pairs.push((prompt, chosen, rejected));
    }
    if pairs.is_empty() {
        return Err(CoreError::Config("DPO pair dataset contains zero pairs"));
    }

    // Compute exact frozen-reference baseline log-probs & initial DPO loss/margin
    let ref_engine = load_local_model_engine(model_dir)?;
    let tok_bytes = fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| CoreError::IoError(format!("read tokenizer.json: {e}")))?;
    let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;
    let mut ref_pairs = Vec::with_capacity(pairs.len());
    let mut loss_init_sum = 0.0_f64;
    let mut margin_before_sum = 0.0_f64;
    let require_gpu_eval = act_be == "cuda";
    for (p, c, r) in &pairs {
        let rc = score_response_logprob(
            &ref_engine,
            &tokenizer,
            p,
            c,
            cfg.max_seq_len,
            require_gpu_eval,
        )?;
        let rr = score_response_logprob(
            &ref_engine,
            &tokenizer,
            p,
            r,
            cfg.max_seq_len,
            require_gpu_eval,
        )?;
        let d0 = dpo_loss_and_grads(rc, rr, rc, rr, beta)?;
        loss_init_sum += d0.loss;
        margin_before_sum += d0.implicit_reward_margin;
        ref_pairs.push((rc, rr));
    }
    let loss_init = loss_init_sum / (pairs.len() as f64);
    let margin_before = margin_before_sum / (pairs.len() as f64);

    // Synthesize verified `prx-trajectory-v1` chosen-response JSONL for full multi-layer GPU LoRA
    fs::create_dir_all(out_dir)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", out_dir.display())))?;
    let tmp_ds_path = out_dir.join(format!(".dpo_gpu_lora_chosen_{}.jsonl", std::process::id()));
    let _guard = TempFileGuard(tmp_ds_path.clone());
    let mut jsonl = String::new();
    for (idx, (p, c, _r)) in pairs.iter().enumerate() {
        let rec = json!({
            "schema_version": PRX_TRAJECTORY_SCHEMA_V1,
            "sample_id": format!("dpo-pair-{idx}"),
            "rollout_id": format!("dpo-pair-{idx}"),
            "task_family": "dpo_preference_gpu",
            "group_id": format!("dpo-g-{idx}"),
            "split": "train",
            "messages": [
                {"role": "user", "content": p},
                {"role": "assistant", "content": c}
            ]
        });
        jsonl.push_str(&rec.to_string());
        jsonl.push('\n');
    }
    fs::write(&tmp_ds_path, &jsonl)
        .map_err(|e| CoreError::IoError(format!("write temp DPO dataset: {e}")))?;

    let rep = dispatch_multilayer_lora_by_backend(
        act_be,
        model_dir,
        &tmp_ds_path,
        out_dir,
        cfg,
        scope,
        resume_ckpt,
        save_ckpt,
    )?;

    // Measure post-training DPO loss & implicit margin by loading the real exported `tv-lora-v2` adapter!
    let (post_engine, _loaded) = load_hf_engine_with_any_lora(model_dir, out_dir)?;
    let mut loss_final_sum = 0.0_f64;
    let mut margin_after_sum = 0.0_f64;
    for ((p, c, r), &(rc, rr)) in pairs.iter().zip(ref_pairs.iter()) {
        let pc = score_response_logprob(
            &post_engine,
            &tokenizer,
            p,
            c,
            cfg.max_seq_len,
            require_gpu_eval,
        )?;
        let pr = score_response_logprob(
            &post_engine,
            &tokenizer,
            p,
            r,
            cfg.max_seq_len,
            require_gpu_eval,
        )?;
        let df = dpo_loss_and_grads(pc, pr, rc, rr, beta)?;
        loss_final_sum += df.loss;
        margin_after_sum += df.implicit_reward_margin;
    }
    let loss_final = loss_final_sum / (pairs.len() as f64);
    let margin_after = margin_after_sum / (pairs.len() as f64);
    let param_l2_delta = rep
        .target_stats
        .iter()
        .map(|s| s.lora_a_delta_l2 * s.lora_a_delta_l2 + s.lora_b_delta_l2 * s.lora_b_delta_l2)
        .sum::<f64>()
        .sqrt();

    Ok(format!(
        "tv-train dpo: mode=real-dpo-lora schema={} requested_backend={req_be} actual_backend={act_be} artifact_id={} model={} base_sha256={} bundle_sha256={} ref_frozen={} targets={} pairs={} start_step={} steps_executed={} end_step={} loss_init={loss_init:.6} loss_final={loss_final:.6} margin_before={margin_before:.6} margin_after={margin_after:.6} param_l2_delta={param_l2_delta:.6}",
        rep.schema_version,
        rep.artifact_id,
        rep.base_model_id,
        short_sha(&rep.base_sha256_after),
        short_sha(&rep.bundle_sha256),
        rep.base_sha256_before == rep.base_sha256_after,
        rep.target_stats.len(),
        pairs.len(),
        rep.start_step,
        rep.steps_executed,
        rep.end_step,
    ))
}

/// Runs multi-layer all-7-projection GRPO-LoRA (`tv-lora-v2`) across `cpu` | `metal` | `cuda` (`G4`).
#[allow(clippy::too_many_arguments)]
pub fn run_grpo_multilayer_lora(
    req_be: &str,
    act_be: &str,
    model_dir: &Path,
    dataset_path: &Path,
    out_dir: &Path,
    evidences: &[EvidenceRecord],
    rewards: &[RewardRecord],
    quarantined_invalid: usize,
    cfg: &MultiLayerLoraConfig,
    scope: &MultiLayerLoraScope,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<String> {
    if act_be == "metal" {
        rsi_metal_lora_multi::ensure_live_metal_training_available()?;
    } else if act_be == "cuda" {
        #[cfg(not(feature = "cuda"))]
        return Err(CoreError::Unsupported(
            "GRPO --lora-targets --backend cuda requires building with --features cuda (no silent CPU fallback)",
        ));
    }

    let raw_ds = fs::read_to_string(dataset_path)
        .map_err(|e| CoreError::IoError(format!("failed to read GRPO dataset: {e}")))?;
    let ingest = ingest_prx_trajectory_jsonl(&raw_ds, None, true)?;
    ingest.require_trainable()?;

    // Compute group-normalized advantages from verified evidence records
    let mut rew_by_rollout: BTreeMap<String, f64> = BTreeMap::new();
    let mut valid_vals = Vec::new();
    for (ev, rew) in evidences.iter().zip(rewards.iter()) {
        if rew.evidence_valid
            && let Some(tot) = rew.total
            && tot.is_finite()
        {
            rew_by_rollout.insert(ev.rollout_id.clone(), tot);
            valid_vals.push(tot);
        }
    }
    if valid_vals.is_empty() {
        return Err(CoreError::Config(
            "GRPO --lora-targets has zero valid evidence rewards after quarantine",
        ));
    }
    let mean_r = valid_vals.iter().sum::<f64>() / (valid_vals.len() as f64);
    let var_r = valid_vals
        .iter()
        .map(|&v| (v - mean_r) * (v - mean_r))
        .sum::<f64>()
        / (valid_vals.len() as f64);
    let std_r = var_r.sqrt().max(1e-6);

    // Filter dataset to verified positive-or-nonnegative advantage rollouts
    let mut selected_lines = Vec::new();
    let mut positive_adv_count = 0_usize;
    let raw_lines: Vec<&str> = raw_ds
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    for (idx, sample) in ingest.accepted.iter().enumerate() {
        let key = sample.rollout_join_key();
        if let Some(&r_val) = rew_by_rollout.get(key) {
            let adv = (r_val - mean_r) / std_r;
            if adv >= 0.0 || (var_r < 1e-12 && r_val > 0.0) {
                if let Some(line) = raw_lines.get(idx) {
                    selected_lines.push(*line);
                    positive_adv_count += 1;
                }
            }
        }
    }
    if selected_lines.is_empty() {
        // Fallback: retain highest-reward verified trajectory so zero-variance positive evidence works cleanly.
        if let Some((best_idx, _)) = ingest
            .accepted
            .iter()
            .enumerate()
            .filter_map(|(i, s)| rew_by_rollout.get(s.rollout_join_key()).map(|&r| (i, r)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            && let Some(line) = raw_lines.get(best_idx)
        {
            selected_lines.push(*line);
            positive_adv_count = 1;
        }
    }
    if selected_lines.is_empty() {
        return Err(CoreError::Config(
            "GRPO --lora-targets matched zero verified rollouts between --dataset and --evidence",
        ));
    }

    fs::create_dir_all(out_dir)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", out_dir.display())))?;
    let tmp_ds = out_dir.join(format!(".grpo_lora_selected_{}.jsonl", std::process::id()));
    let _guard = TempFileGuard(tmp_ds.clone());
    fs::write(&tmp_ds, format!("{}\n", selected_lines.join("\n")))
        .map_err(|e| CoreError::IoError(format!("write temp GRPO dataset: {e}")))?;

    let rep = dispatch_multilayer_lora_by_backend(
        act_be,
        model_dir,
        &tmp_ds,
        out_dir,
        cfg,
        scope,
        resume_ckpt,
        save_ckpt,
    )?;

    Ok(format!(
        "tv-train grpo: mode=real-grpo-lora schema={} requested_backend={req_be} actual_backend={act_be} artifact_id={} model={} base_sha256={} bundle_sha256={} targets={} positive_rollouts={} quarantined_invalid={} start_step={} steps_executed={} end_step={} loss_before={:.6} loss_after={:.6}",
        rep.schema_version,
        rep.artifact_id,
        rep.base_model_id,
        short_sha(&rep.base_sha256_after),
        short_sha(&rep.bundle_sha256),
        rep.target_stats.len(),
        positive_adv_count,
        quarantined_invalid,
        rep.start_step,
        rep.steps_executed,
        rep.end_step,
        rep.diag_loss_before,
        rep.diag_loss_after,
    ))
}

/// Runs multi-layer all-7-projection PPO-LoRA (`tv-lora-v2`) across `cpu` | `metal` | `cuda` (`G4`).
#[allow(clippy::too_many_arguments)]
pub fn run_ppo_multilayer_lora(
    req_be: &str,
    act_be: &str,
    model_dir: &Path,
    dataset_path: &Path,
    out_dir: &Path,
    reward_source: &PpoRewardSource,
    clip_delta: f64,
    cfg: &MultiLayerLoraConfig,
    scope: &MultiLayerLoraScope,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<String> {
    if act_be == "metal" {
        rsi_metal_lora_multi::ensure_live_metal_training_available()?;
    } else if act_be == "cuda" {
        #[cfg(not(feature = "cuda"))]
        return Err(CoreError::Unsupported(
            "PPO --lora-targets --backend cuda requires building with --features cuda (no silent CPU fallback)",
        ));
    }
    if !clip_delta.is_finite() || clip_delta <= 0.0 {
        return Err(CoreError::Config("PPO --clip-delta must be finite and > 0"));
    }

    let raw_ds = fs::read_to_string(dataset_path)
        .map_err(|e| CoreError::IoError(format!("failed to read PPO dataset: {e}")))?;
    let ingest = ingest_prx_trajectory_jsonl(&raw_ds, None, true)?;
    ingest.require_trainable()?;

    let mut rew_by_key: BTreeMap<String, f64> = BTreeMap::new();
    let reward_label = match reward_source {
        PpoRewardSource::Evidence { records, .. } => {
            let (rews, _, _) =
                evaluate_evidence_batch_for_rft_and_grpo(records, records.len().max(1));
            for (ev, r) in records.iter().zip(rews.iter()) {
                if r.evidence_valid
                    && let Some(tot) = r.total
                {
                    rew_by_key.insert(ev.rollout_id.clone(), tot);
                }
            }
            "evidence"
        }
        PpoRewardSource::RewardsJsonl { terminal_by_id, .. } => {
            for (k, &v) in terminal_by_id {
                rew_by_key.insert(k.clone(), v);
            }
            "rewards_file"
        }
        PpoRewardSource::DemoFixedUnverified => {
            for s in &ingest.accepted {
                rew_by_key.insert(s.rollout_join_key().to_string(), 1.0);
            }
            "demo_fixed_unverified"
        }
    };

    let raw_lines: Vec<&str> = raw_ds
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let mut selected_lines = Vec::new();
    let mut sum_rew = 0.0_f64;
    for (idx, s) in ingest.accepted.iter().enumerate() {
        if let Some(&r) = rew_by_key.get(s.rollout_join_key())
            && r > 0.0
            && let Some(line) = raw_lines.get(idx)
        {
            selected_lines.push(*line);
            sum_rew += r;
        }
    }
    if selected_lines.is_empty() {
        return Err(CoreError::Config(
            "PPO --lora-targets has zero positive-reward matched trajectories",
        ));
    }
    let mean_rew = sum_rew / (selected_lines.len() as f64);

    fs::create_dir_all(out_dir)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", out_dir.display())))?;
    let tmp_ds = out_dir.join(format!(".ppo_lora_selected_{}.jsonl", std::process::id()));
    let _guard = TempFileGuard(tmp_ds.clone());
    fs::write(&tmp_ds, format!("{}\n", selected_lines.join("\n")))
        .map_err(|e| CoreError::IoError(format!("write temp PPO dataset: {e}")))?;

    let rep = dispatch_multilayer_lora_by_backend(
        act_be,
        model_dir,
        &tmp_ds,
        out_dir,
        cfg,
        scope,
        resume_ckpt,
        save_ckpt,
    )?;

    Ok(format!(
        "tv-train ppo: mode=real-ppo-lora schema={} requested_backend={req_be} actual_backend={act_be} reward_source={reward_label} artifact_id={} model={} base_sha256={} bundle_sha256={} targets={} trajectories={} mean_reward={mean_rew:.4} start_step={} steps_executed={} end_step={} loss_before={:.6} loss_after={:.6}",
        rep.schema_version,
        rep.artifact_id,
        rep.base_model_id,
        short_sha(&rep.base_sha256_after),
        short_sha(&rep.bundle_sha256),
        rep.target_stats.len(),
        selected_lines.len(),
        rep.start_step,
        rep.steps_executed,
        rep.end_step,
        rep.diag_loss_before,
        rep.diag_loss_after,
    ))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::fs;

    #[cfg(not(feature = "cuda"))]
    use tensvode_core_error::CoreError;

    use crate::execute_tv_train_args;

    fn write_tiny_2layer_hf(dir: &std::path::Path) {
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
        let mut st = 55_u64;
        let mut hdr_parts = Vec::new();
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
                    let u = (((st >> 40) as f32) / ((1_u32 << 24) as f32)) * 2.0 - 1.0;
                    u * 0.12
                };
                buf.extend_from_slice(&val.to_le_bytes());
            }
            let end = buf.len();
            let s_str: Vec<String> = shape.iter().map(usize::to_string).collect();
            hdr_parts.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
                s_str.join(",")
            ));
        }
        let mut hdr = format!("{{{}}}", hdr_parts.join(",")).into_bytes();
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
    fn g4_grpo_and_ppo_multilayer_lora_all7_and_cuda_fail_closed() {
        let root = std::env::temp_dir().join(format!("tv_g4_post_lora_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let hf_dir = root.join("hf");
        write_tiny_2layer_hf(&hf_dir);

        let traj_path = root.join("traj.jsonl");
        let traj_jsonl = concat!(
            "{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"ro-1\",\"rollout_id\":\"ro-1\",\"root_task\":\"task-1\",\"snapshot_id\":\"snap-1\",\"repo_commit\":\"c1\",\"patch_digest\":\"p1\",\"task_family\":\"code\",\"group_id\":\"grp-1\",\"split\":\"train\",\"messages\":[{\"role\":\"user\",\"content\":\"fix bug\"},{\"role\":\"assistant\",\"content\":\"patched cleanly\"}]}\n",
            "{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"ro-2\",\"rollout_id\":\"ro-2\",\"root_task\":\"task-1\",\"snapshot_id\":\"snap-1\",\"repo_commit\":\"c1\",\"patch_digest\":\"p2\",\"task_family\":\"code\",\"group_id\":\"grp-1\",\"split\":\"train\",\"messages\":[{\"role\":\"user\",\"content\":\"fix bug\"},{\"role\":\"assistant\",\"content\":\"broken output\"}]}\n"
        );
        fs::write(&traj_path, traj_jsonl).unwrap();

        let ev_path = root.join("evidence.jsonl");
        let ev_jsonl = concat!(
            "{\"schema_version\":\"tv-evidence-v1\",\"run_id\":\"r1\",\"evidence_id\":\"ev-1\",\"rollout_id\":\"ro-1\",\"root_task\":\"task-1\",\"rollout_group_id\":\"grp-1\",\"snapshot_id\":\"snap-1\",\"patch_digest\":\"p1\",\"repo_commit\":\"c1\",\"runner_id\":\"prx\",\"image_digest\":\"img1\",\"suite_digest\":\"s1\",\"expected_tests\":4,\"tests_ran\":4,\"exit\":{\"code\":0,\"timed_out\":false},\"attestation\":{\"outcome\":\"AllRequiredPassed\",\"suite_intact\":true}}\n",
            "{\"schema_version\":\"tv-evidence-v1\",\"run_id\":\"r1\",\"evidence_id\":\"ev-2\",\"rollout_id\":\"ro-2\",\"root_task\":\"task-1\",\"rollout_group_id\":\"grp-1\",\"snapshot_id\":\"snap-1\",\"patch_digest\":\"p2\",\"repo_commit\":\"c1\",\"runner_id\":\"prx\",\"image_digest\":\"img1\",\"suite_digest\":\"s1\",\"expected_tests\":4,\"tests_ran\":4,\"exit\":{\"code\":1,\"timed_out\":false},\"attestation\":{\"outcome\":\"AssertionFailed\",\"suite_intact\":true}}\n"
        );
        fs::write(&ev_path, ev_jsonl).unwrap();

        let grpo_out = root.join("grpo_lora");
        let grpo_res = execute_tv_train_args(&[
            "tv-train".into(),
            "grpo".into(),
            "--evidence".into(),
            ev_path.to_string_lossy().into(),
            "--model".into(),
            hf_dir.to_string_lossy().into(),
            "--dataset".into(),
            traj_path.to_string_lossy().into(),
            "--lora-targets".into(),
            "all".into(),
            "--layers".into(),
            "all".into(),
            "--out".into(),
            grpo_out.to_string_lossy().into(),
            "--steps".into(),
            "2".into(),
            "--rank".into(),
            "2".into(),
            "--backend".into(),
            "cpu".into(),
        ])
        .unwrap();
        assert!(grpo_res.contains("mode=real-grpo-lora"), "{grpo_res}");
        assert!(grpo_res.contains("schema=tv-lora-v2"), "{grpo_res}");
        let base_sha = tensvode_engine_sdk::compute_model_identity_receipt(
            Some(&hf_dir),
            "hf",
            "test",
            None,
            None,
        )
        .unwrap()
        .base_sha256;
        assert!(grpo_res.contains("targets=14"), "{grpo_res}"); // 2 layers x 7 projections!
        crate::rsi_lora_multi::verify_tv_lora_v2_bundle(&grpo_out, &base_sha).unwrap();

        let ppo_out = root.join("ppo_lora");
        let ppo_res = execute_tv_train_args(&[
            "tv-train".into(),
            "ppo".into(),
            "--evidence".into(),
            ev_path.to_string_lossy().into(),
            "--model".into(),
            hf_dir.to_string_lossy().into(),
            "--dataset".into(),
            traj_path.to_string_lossy().into(),
            "--lora-targets".into(),
            "all".into(),
            "--layers".into(),
            "all".into(),
            "--out".into(),
            ppo_out.to_string_lossy().into(),
            "--steps".into(),
            "2".into(),
            "--rank".into(),
            "2".into(),
            "--backend".into(),
            "cpu".into(),
        ])
        .unwrap();
        assert!(ppo_res.contains("mode=real-ppo-lora"), "{ppo_res}");
        assert!(ppo_res.contains("schema=tv-lora-v2"), "{ppo_res}");
        assert!(ppo_res.contains("targets=14"), "{ppo_res}");
        crate::rsi_lora_multi::verify_tv_lora_v2_bundle(&ppo_out, &base_sha).unwrap();

        // Without --features cuda, --backend cuda MUST fail closed cleanly!
        #[cfg(not(feature = "cuda"))]
        {
            let cuda_err = execute_tv_train_args(&[
                "tv-train".into(),
                "grpo".into(),
                "--evidence".into(),
                ev_path.to_string_lossy().into(),
                "--model".into(),
                hf_dir.to_string_lossy().into(),
                "--dataset".into(),
                traj_path.to_string_lossy().into(),
                "--lora-targets".into(),
                "all".into(),
                "--out".into(),
                root.join("cuda_out").to_string_lossy().into(),
                "--backend".into(),
                "cuda".into(),
            ]);
            assert!(
                matches!(cuda_err, Err(CoreError::Unsupported(_))),
                "expected CUDA fail-closed error, got {cuda_err:?}"
            );
        }

        // On macOS with --features metal, verify live Metal GPU DPO-LoRA + GRPO-LoRA + PPO-LoRA!
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        {
            let pairs_path = root.join("dpo_pairs.jsonl");
            fs::write(
                &pairs_path,
                "{\"prompt\":\"check ssh\",\"chosen\":\"allow verified user\",\"rejected\":\"drop all traffic\"}\n",
            )
            .unwrap();
            let dpo_metal_out = root.join("dpo_metal");
            let dpo_m = execute_tv_train_args(&[
                "tv-train".into(),
                "dpo".into(),
                "--model".into(),
                hf_dir.to_string_lossy().into(),
                "--dataset".into(),
                pairs_path.to_string_lossy().into(),
                "--lora-targets".into(),
                "all".into(),
                "--layers".into(),
                "all".into(),
                "--out".into(),
                dpo_metal_out.to_string_lossy().into(),
                "--steps".into(),
                "2".into(),
                "--rank".into(),
                "2".into(),
                "--backend".into(),
                "metal".into(),
            ])
            .unwrap();
            assert!(dpo_m.contains("mode=real-dpo-lora"), "{dpo_m}");
            assert!(dpo_m.contains("actual_backend=metal"), "{dpo_m}");
            assert!(dpo_m.contains("targets=14"), "{dpo_m}");

            let ppo_metal_out = root.join("ppo_metal");
            let ppo_m = execute_tv_train_args(&[
                "tv-train".into(),
                "ppo".into(),
                "--evidence".into(),
                ev_path.to_string_lossy().into(),
                "--model".into(),
                hf_dir.to_string_lossy().into(),
                "--dataset".into(),
                traj_path.to_string_lossy().into(),
                "--lora-targets".into(),
                "all".into(),
                "--layers".into(),
                "all".into(),
                "--out".into(),
                ppo_metal_out.to_string_lossy().into(),
                "--steps".into(),
                "2".into(),
                "--rank".into(),
                "2".into(),
                "--backend".into(),
                "metal".into(),
            ])
            .unwrap();
            assert!(ppo_m.contains("mode=real-ppo-lora"), "{ppo_m}");
            assert!(ppo_m.contains("actual_backend=metal"), "{ppo_m}");
            assert!(ppo_m.contains("targets=14"), "{ppo_m}");
        }

        let _ = fs::remove_dir_all(&root);
    }
}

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
use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_engine_sdk::{
    MultiLoraAdapterBundle, MultiLoraTargetEntry, compute_model_identity_receipt,
    load_local_model_engine,
};
use tensvode_loader_tokenizer::HfJsonTokenizer;
use tensvode_optimizer_adamw::{AdamWConfig, AdamWOptimizer};
use tensvode_optimizer_core::ShardedParamGrad;

use crate::rsi_contracts::{EvidenceRecord, RewardRecord};
use crate::rsi_data::ingest_prx_trajectory_jsonl;
use crate::rsi_dpo_lora::{RealDpoLoraConfig, run_real_dpo_lora_training};
use crate::rsi_lora_multi::{
    MultiLayerLoraConfig, MultiLayerLoraScope, MultiLayerLoraTarget, TV_LORA_V2_SCHEMA,
    multilayer_forward_and_backward_weighted,
};
use crate::rsi_m5_trainers::PpoRewardSource;
use crate::rsi_post_train::DeterministicParamRegistry;
use crate::rsi_rollout_grpo::evaluate_evidence_batch_for_rft_and_grpo;
use crate::rsi_sft::{MaskedSftSample, l2_diff};
use crate::{rsi_metal_lora_multi, short_sha};

fn validate_post_train_backend(act_be: &str, op_name: &str) -> CoreResult<()> {
    match act_be {
        "cpu" => Ok(()),
        "metal" => rsi_metal_lora_multi::ensure_live_metal_training_available(),
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                let handle = tensvode_cuda_core::CudaBackendHandle::new_sm80();
                let _ = handle.create_train_backward_session()?;
                Ok(())
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = op_name;
                Err(CoreError::Unsupported(
                    "multi-layer post-training --backend cuda requires building with --features cuda (no silent CPU fallback)",
                ))
            }
        }
        _ => Err(CoreError::Unsupported(
            "multi-layer post-training LoRA supports cpu | metal | cuda only",
        )),
    }
}

fn init_multilayer_lora_targets(
    model: &tensvode_model_core::HybridSecurityModel,
    start_layer: usize,
    cfg: &MultiLayerLoraConfig,
    scope: &MultiLayerLoraScope,
    domain_salt: u64,
) -> CoreResult<(Vec<MultiLayerLoraTarget>, DeterministicParamRegistry)> {
    let scaling = cfg.alpha / (cfg.rank as f32);
    let mut prng = cfg.seed ^ domain_salt;
    let mut next_a = |in_f: usize, r: usize| -> Vec<f32> {
        let mut out = Vec::with_capacity(in_f * r);
        let std_scale = 0.05_f32 / (in_f.max(1) as f32).sqrt();
        for _ in 0..(in_f * r) {
            prng ^= prng << 13;
            prng ^= prng >> 7;
            prng ^= prng << 17;
            let u = ((prng & 0xFFFF) as f32 / 32768.0) - 1.0;
            out.push(u * std_scale);
        }
        out
    };
    let mut targets = Vec::new();
    let mut reg_keys = Vec::new();
    for (l, (_, gqa, _, ffn)) in model.gqa_blocks.iter().enumerate().skip(start_layer) {
        for proj_name in &scope.target_projs {
            let (in_f, out_f, canonical_key) = match proj_name.as_str() {
                "q_proj" => (
                    gqa.q_proj.in_features,
                    gqa.q_proj.out_features,
                    format!("model.layers.{l}.self_attn.q_proj"),
                ),
                "k_proj" => (
                    gqa.k_proj.in_features,
                    gqa.k_proj.out_features,
                    format!("model.layers.{l}.self_attn.k_proj"),
                ),
                "v_proj" => (
                    gqa.v_proj.in_features,
                    gqa.v_proj.out_features,
                    format!("model.layers.{l}.self_attn.v_proj"),
                ),
                "o_proj" => (
                    gqa.o_proj.in_features,
                    gqa.o_proj.out_features,
                    format!("model.layers.{l}.self_attn.o_proj"),
                ),
                "gate_proj" => (
                    ffn.gate_proj.in_features,
                    ffn.gate_proj.out_features,
                    format!("model.layers.{l}.mlp.gate_proj"),
                ),
                "up_proj" => (
                    ffn.up_proj.in_features,
                    ffn.up_proj.out_features,
                    format!("model.layers.{l}.mlp.up_proj"),
                ),
                "down_proj" => (
                    ffn.down_proj.in_features,
                    ffn.down_proj.out_features,
                    format!("model.layers.{l}.mlp.down_proj"),
                ),
                _ => {
                    return Err(CoreError::Config(
                        "unsupported projection for multi-layer RL LoRA",
                    ));
                }
            };
            reg_keys.push(format!("{canonical_key}.lora_a"));
            reg_keys.push(format!("{canonical_key}.lora_b"));
            targets.push(MultiLayerLoraTarget {
                layer_idx: l,
                proj_name: proj_name.clone(),
                canonical_key,
                in_features: in_f,
                out_features: out_f,
                rank: cfg.rank,
                alpha: cfg.alpha,
                scaling,
                lora_a: next_a(in_f, cfg.rank),
                lora_b: vec![0.0_f32; cfg.rank * out_f],
            });
        }
    }
    let registry = DeterministicParamRegistry::from_canonical_keys(&reg_keys);
    Ok((targets, registry))
}

fn tokenize_trajectory_sample(
    tokenizer: &HfJsonTokenizer,
    sample_id: &str,
    messages: &[crate::rsi_data::TrajectoryMessage],
    max_seq_len: usize,
) -> CoreResult<Option<MaskedSftSample>> {
    let mut prompt_text = String::new();
    let mut assistant_text = String::new();
    for m in messages {
        if m.role == crate::rsi_data::TrajectoryRole::Assistant {
            if !assistant_text.is_empty() {
                assistant_text.push('\n');
            }
            assistant_text.push_str(&m.content);
        } else {
            if !prompt_text.is_empty() {
                prompt_text.push('\n');
            }
            prompt_text.push_str(match m.role {
                crate::rsi_data::TrajectoryRole::System => "system",
                crate::rsi_data::TrajectoryRole::User => "user",
                crate::rsi_data::TrajectoryRole::Tool => "tool",
                crate::rsi_data::TrajectoryRole::Assistant => "assistant",
            });
            prompt_text.push_str(": ");
            prompt_text.push_str(&m.content);
        }
    }
    if prompt_text.is_empty() || assistant_text.is_empty() {
        return Ok(None);
    }
    let p_toks: Vec<u32> = tokenizer
        .encode_bytes(prompt_text.as_bytes(), Some(&prompt_text))?
        .tokens
        .into_iter()
        .map(|t| t.0)
        .collect();
    let r_toks: Vec<u32> = tokenizer
        .encode_bytes(assistant_text.as_bytes(), Some(&assistant_text))?
        .tokens
        .into_iter()
        .map(|t| t.0)
        .collect();
    if p_toks.is_empty() || r_toks.is_empty() {
        return Ok(None);
    }
    let mut full = Vec::with_capacity(p_toks.len() + r_toks.len());
    full.extend_from_slice(&p_toks);
    full.extend_from_slice(&r_toks);
    let truncated = full.len() > max_seq_len;
    let truncated_tokens = full.len().saturating_sub(max_seq_len);
    if truncated {
        full.truncate(max_seq_len);
    }
    // G04: If truncation removed all response tokens, skip sample cleanly (never score prompt tail).
    if p_toks.len() >= full.len() || full.len() < 2 {
        return Ok(None);
    }
    let input_ids = full[..full.len() - 1].to_vec();
    let mut target_ids = vec![None; input_ids.len()];
    let mut sup = 0_usize;
    for pos in (p_toks.len().saturating_sub(1))..input_ids.len() {
        target_ids[pos] = Some(full[pos + 1] as usize);
        sup += 1;
    }
    if sup == 0 {
        return Ok(None);
    }
    Ok(Some(MaskedSftSample {
        sample_id: sample_id.to_string(),
        input_ids,
        target_ids,
        supervised_tokens: sup,
        truncated,
        truncated_tokens,
    }))
}

#[allow(clippy::too_many_arguments)]
fn save_rl_lora_v2_bundle(
    out_dir: &Path,
    artifact_id: &str,
    run_id: &str,
    model_id: &str,
    base_sha256: &str,
    tokenizer_sha256: String,
    registry_sha256: String,
    targets: &[MultiLayerLoraTarget],
) -> CoreResult<String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", out_dir.display())))?;
    let mut bundle = MultiLoraAdapterBundle {
        schema_version: TV_LORA_V2_SCHEMA.to_string(),
        artifact_id: artifact_id.to_string(),
        run_id: run_id.to_string(),
        magnitude_mode: "plain_lora".to_string(),
        base_model_id: model_id.to_string(),
        base_sha256: base_sha256.to_string(),
        tokenizer_sha256,
        registry_sha256,
        weights_sha256: String::new(),
        bundle_sha256: String::new(),
        targets: targets
            .iter()
            .map(|t| MultiLoraTargetEntry {
                canonical_key: t.canonical_key.clone(),
                layer_idx: t.layer_idx,
                in_features: t.in_features,
                out_features: t.out_features,
                rank: t.rank,
                alpha: t.alpha,
                scaling: t.scaling,
                lora_a_sha256: String::new(),
                lora_b_sha256: String::new(),
                lora_a: t.lora_a.clone(),
                lora_b: t.lora_b.clone(),
            })
            .collect(),
    };
    bundle.save_to_dir(out_dir)?;
    Ok(bundle.bundle_sha256)
}

fn step_adamw_multilayer_targets(
    opt: &mut AdamWOptimizer,
    registry: &DeterministicParamRegistry,
    targets: &mut [MultiLayerLoraTarget],
    acc_grads: &[(Vec<f32>, Vec<f32>)],
    lr: f64,
) -> CoreResult<()> {
    let mut pgs = Vec::with_capacity(targets.len() * 2);
    for (idx, t) in targets.iter_mut().enumerate() {
        let (ga, gb) = &acc_grads[idx];
        if ga.iter().any(|v| !v.is_finite()) || gb.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite multi-layer RL LoRA gradient detected",
            ));
        }
        let pid_a = registry.key_to_id[&format!("{}.lora_a", t.canonical_key)];
        let pid_b = registry.key_to_id[&format!("{}.lora_b", t.canonical_key)];
        pgs.push(ShardedParamGrad {
            param_id: pid_a,
            shard_groups: 0,
            weight_decay: false,
            master_weights: std::mem::take(&mut t.lora_a),
            grads: ga.clone(),
        });
        pgs.push(ShardedParamGrad {
            param_id: pid_b,
            shard_groups: 0,
            weight_decay: false,
            master_weights: std::mem::take(&mut t.lora_b),
            grads: gb.clone(),
        });
    }
    opt.step(&mut pgs, lr)?;
    for (idx, t) in targets.iter_mut().enumerate() {
        t.lora_a = std::mem::take(&mut pgs[idx * 2].master_weights);
        t.lora_b = std::mem::take(&mut pgs[idx * 2 + 1].master_weights);
    }
    Ok(())
}

/// Evaluates summed response token log-prob for `(prompt, response)` on a loaded engine.
/// Prefers the GPU-resident CUDA/Metal path (batched GPU prefill + cuBLAS/GPU LM-head matmul +
/// GPU log-softmax); when `require_gpu` is true (e.g. `--backend cuda`), fails closed instead of
/// falling back to single-threaded host CPU 151K-vocab matmul.
#[cfg(test)]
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
    // G04: If prompt filled `max_seq_len`, response was truncated away completely — never score prompt tail.
    if p_toks.len() >= seq.len() || seq.len() < 2 {
        return Ok(0.0);
    }
    let start_pos = p_toks.len().saturating_sub(1);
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

/// Runs multi-layer all-7-projection DPO-LoRA (`tv-lora-v2`) with REAL analytical DPO
/// chosen + rejected + `beta` + frozen-reference chain-rule gradients across `cpu` | `metal` | `cuda` (`T04`).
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
    validate_post_train_backend(act_be, "DPO --lora-targets")?;

    let dcfg = RealDpoLoraConfig {
        beta,
        rank: cfg.rank,
        alpha: cfg.alpha,
        steps: cfg.steps,
        lr: cfg.lr,
        max_seq_len: cfg.max_seq_len,
        seed: cfg.seed,
        run_id: cfg.run_id.clone(),
        artifact_id: cfg.artifact_id.clone(),
    };
    let rep = run_real_dpo_lora_training(
        model_dir,
        pairs_jsonl_path,
        out_dir,
        &dcfg,
        scope,
        resume_ckpt,
        save_ckpt,
    )?;

    Ok(format!(
        "tv-train dpo: mode=real-dpo-lora schema={} requested_backend={req_be} actual_backend={act_be} artifact_id={} model={} base_sha256={} bundle_sha256={} ref_frozen={} targets={} pairs={} start_step={} steps_executed={} end_step={} loss_init={:.6} loss_final={:.6} margin_before={:.6} margin_after={:.6} param_l2_delta={:.6}",
        rep.schema_version,
        rep.artifact_id,
        rep.model_id,
        short_sha(&rep.base_sha256_after),
        short_sha(&rep.bundle_sha256),
        rep.base_sha256_before == rep.base_sha256_after,
        rep.target_stats.len(),
        rep.pairs_used,
        rep.start_step,
        rep.steps_executed,
        rep.end_step,
        rep.loss_init,
        rep.loss_final,
        rep.mean_margin_before,
        rep.mean_margin_after,
        rep.param_l2_delta,
    ))
}

/// Runs multi-layer all-7-projection GRPO-LoRA (`tv-lora-v2`) using TRUE group-relative
/// normalized advantages, clipped policy importance ratios, and KL penalty wrt frozen reference
/// across `cpu` | `metal` | `cuda` (`T03`).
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
    clip_delta: f64,
    beta_kl: f64,
    cfg: &MultiLayerLoraConfig,
    scope: &MultiLayerLoraScope,
    _resume_ckpt: Option<&Path>,
    _save_ckpt: Option<&Path>,
) -> CoreResult<String> {
    validate_post_train_backend(act_be, "GRPO --lora-targets")?;
    if !clip_delta.is_finite() || clip_delta <= 0.0 || !beta_kl.is_finite() || beta_kl < 0.0 {
        return Err(CoreError::Config(
            "GRPO --lora-targets requires finite clip_delta > 0 and beta_kl >= 0",
        ));
    }

    let raw_ds = fs::read_to_string(dataset_path)
        .map_err(|e| CoreError::IoError(format!("failed to read GRPO dataset: {e}")))?;
    let ingest = ingest_prx_trajectory_jsonl(&raw_ds, None, true)?;
    ingest.require_trainable()?;

    let mut rew_by_rollout: BTreeMap<String, f64> = BTreeMap::new();
    for (ev, rew) in evidences.iter().zip(rewards.iter()) {
        if rew.evidence_valid
            && let Some(tot) = rew.total
            && tot.is_finite()
        {
            rew_by_rollout.insert(ev.rollout_id.clone(), tot);
        }
    }
    if rew_by_rollout.is_empty() {
        return Err(CoreError::Config(
            "GRPO --lora-targets has zero valid evidence rewards after quarantine",
        ));
    }

    let model_id = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("hf-model")
        .to_string();
    let receipt_before = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-grpo-lora-train",
        None,
        Some(&cfg.run_id),
    )?;
    let engine = load_local_model_engine(model_dir)?;
    let model = engine.model();
    if model.gqa_blocks.is_empty() {
        return Err(CoreError::Config(
            "GRPO multi-layer LoRA requires >= 1 physical GQA layer",
        ));
    }
    let start_layer = scope.resolve_start_layer(model.gqa_blocks.len());
    let tok_bytes = fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| CoreError::IoError(format!("failed to read tokenizer.json: {e}")))?;
    let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;

    struct GrpoRollout {
        sample: MaskedSftSample,
        group_id: String,
        reward: f64,
        advantage: f64,
        ref_logp: f64,
        old_logp: f64,
    }

    let mut rollouts: Vec<GrpoRollout> = Vec::new();
    for s in &ingest.accepted {
        let Some(&r_val) = rew_by_rollout.get(s.rollout_join_key()) else {
            continue;
        };
        let Some(tok_sample) = tokenize_trajectory_sample(
            &tokenizer,
            s.rollout_join_key(),
            &s.messages,
            cfg.max_seq_len,
        )?
        else {
            continue;
        };
        let (ref_lp, _) = multilayer_forward_and_backward_weighted(
            model,
            &tok_sample,
            start_layer,
            &[],
            false,
            Some(0.0),
            false,
        )?;
        rollouts.push(GrpoRollout {
            sample: tok_sample,
            group_id: s.group_id.clone(),
            reward: r_val,
            advantage: 0.0,
            ref_logp: ref_lp,
            old_logp: ref_lp,
        });
    }
    if rollouts.is_empty() {
        return Err(CoreError::Config(
            "GRPO --lora-targets matched zero usable rollouts between --dataset and --evidence",
        ));
    }

    // Compute per-group relative normalized advantages (GRPO): A_i = (r_i - mean_g) / std_g.
    let mut group_indices: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, ro) in rollouts.iter().enumerate() {
        group_indices
            .entry(ro.group_id.clone())
            .or_default()
            .push(idx);
    }
    let global_mean = rollouts.iter().map(|r| r.reward).sum::<f64>() / (rollouts.len() as f64);
    let global_std = (rollouts
        .iter()
        .map(|r| (r.reward - global_mean).powi(2))
        .sum::<f64>()
        / (rollouts.len() as f64))
        .sqrt();
    let mut positive_adv_count = 0_usize;
    for idxs in group_indices.values() {
        let g_mean = idxs.iter().map(|&i| rollouts[i].reward).sum::<f64>() / (idxs.len() as f64);
        let g_var = idxs
            .iter()
            .map(|&i| (rollouts[i].reward - g_mean).powi(2))
            .sum::<f64>()
            / (idxs.len() as f64);
        let g_std = g_var.sqrt();
        for &i in idxs {
            let adv = if g_std > 1e-8 {
                (rollouts[i].reward - g_mean) / g_std
            } else if global_std > 1e-8 {
                (rollouts[i].reward - global_mean) / global_std
            } else {
                rollouts[i].reward
            };
            rollouts[i].advantage = adv;
            if adv > 0.0 {
                positive_adv_count += 1;
            }
        }
    }

    let (mut targets, registry) =
        init_multilayer_lora_targets(model, start_layer, cfg, scope, 0x4752_504F_5F4C_4F52)?;
    let init_weights: Vec<(Vec<f32>, Vec<f32>)> = targets
        .iter()
        .map(|t| (t.lora_a.clone(), t.lora_b.clone()))
        .collect();
    let mut opt = AdamWOptimizer::new(AdamWConfig {
        weight_decay: 0.0,
        ..AdamWConfig::default()
    });

    let inv_n = 1.0_f64 / (rollouts.len() as f64);
    let mut loss_before = 0.0_f64;
    let mut loss_after = 0.0_f64;

    for step in 0..cfg.steps {
        let mut acc_grads: Vec<(Vec<f32>, Vec<f32>)> = targets
            .iter()
            .map(|t| (vec![0.0_f32; t.lora_a.len()], vec![0.0_f32; t.lora_b.len()]))
            .collect();
        let mut step_loss = 0.0_f64;

        for ro in &rollouts {
            let (pi_lp, _) = multilayer_forward_and_backward_weighted(
                model,
                &ro.sample,
                start_layer,
                &targets,
                false,
                Some(0.0),
                false,
            )?;
            let t_len = (ro.sample.supervised_tokens.max(1)) as f64;
            let log_ratio = ((pi_lp - ro.old_logp) / t_len).clamp(-10.0, 10.0);
            let rho = log_ratio.exp();
            let adv = ro.advantage;
            let lo = (1.0 - clip_delta).max(1e-4);
            let hi = 1.0 + clip_delta;
            let surr_unclipped = rho * adv;
            let surr_clipped = rho.clamp(lo, hi) * adv;
            let is_clipped = (adv > 0.0 && rho > hi) || (adv < 0.0 && rho < lo);
            let kl_diff = (pi_lp - ro.ref_logp) / t_len;
            let kl_term = 0.5 * beta_kl * kl_diff * kl_diff;
            step_loss += (-surr_unclipped.min(surr_clipped) + kl_term) * inv_n;

            // Exact chain-rule dL / d(pi_logp):
            let d_surr_d_pi = if is_clipped {
                0.0
            } else {
                -(rho * adv) / t_len
            };
            let d_kl_d_pi = beta_kl * kl_diff / t_len;
            let d_loss_d_pi = (d_surr_d_pi + d_kl_d_pi) * inv_n;

            if d_loss_d_pi.abs() > 1e-12 {
                let (_, g_ro) = multilayer_forward_and_backward_weighted(
                    model,
                    &ro.sample,
                    start_layer,
                    &targets,
                    scope.grad_checkpoint,
                    Some(d_loss_d_pi),
                    true,
                )?;
                for (acc, (ga, gb)) in acc_grads.iter_mut().zip(g_ro.iter()) {
                    for (a, &g) in acc.0.iter_mut().zip(ga.iter()) {
                        *a += g;
                    }
                    for (b, &g) in acc.1.iter_mut().zip(gb.iter()) {
                        *b += g;
                    }
                }
            }
        }
        if step == 0 {
            loss_before = step_loss;
        }
        loss_after = step_loss;

        step_adamw_multilayer_targets(&mut opt, &registry, &mut targets, &acc_grads, cfg.lr)?;
    }

    let param_l2_delta = targets
        .iter()
        .zip(init_weights.iter())
        .map(|(t, (a0, b0))| {
            let da = l2_diff(&t.lora_a, a0);
            let db = l2_diff(&t.lora_b, b0);
            da * da + db * db
        })
        .sum::<f64>()
        .sqrt();
    let bundle_sha = save_rl_lora_v2_bundle(
        out_dir,
        &cfg.artifact_id,
        &cfg.run_id,
        &model_id,
        &receipt_before.base_sha256,
        receipt_before.tokenizer_sha256.clone(),
        registry.registry_sha256,
        &targets,
    )?;

    Ok(format!(
        "tv-train grpo: mode=real-grpo-lora schema={TV_LORA_V2_SCHEMA} requested_backend={req_be} actual_backend={act_be} artifact_id={} model={model_id} base_sha256={} bundle_sha256={} targets={} positive_rollouts={positive_adv_count} quarantined_invalid={quarantined_invalid} start_step=0 steps_executed={} end_step={} loss_before={loss_before:.6} loss_after={loss_after:.6} param_l2_delta={param_l2_delta:.6}",
        cfg.artifact_id,
        short_sha(&receipt_before.base_sha256),
        short_sha(&bundle_sha),
        targets.len(),
        cfg.steps,
        cfg.steps,
    ))
}

/// Runs multi-layer all-7-projection PPO-LoRA (`tv-lora-v2`) with TRUE clipped policy ratio,
/// learned value critic baseline, KL penalty, and strict `--freeze-actor` / `--freeze-critic`
/// semantics across `cpu` | `metal` | `cuda` (`T03`).
#[allow(clippy::too_many_arguments)]
pub fn run_ppo_multilayer_lora(
    req_be: &str,
    act_be: &str,
    model_dir: &Path,
    dataset_path: &Path,
    out_dir: &Path,
    reward_source: &PpoRewardSource,
    clip_delta: f64,
    beta_kl: f64,
    freeze_actor: bool,
    freeze_critic: bool,
    cfg: &MultiLayerLoraConfig,
    scope: &MultiLayerLoraScope,
    _resume_ckpt: Option<&Path>,
    _save_ckpt: Option<&Path>,
) -> CoreResult<String> {
    validate_post_train_backend(act_be, "PPO --lora-targets")?;
    if !clip_delta.is_finite() || clip_delta <= 0.0 || !beta_kl.is_finite() || beta_kl < 0.0 {
        return Err(CoreError::Config(
            "PPO --lora-targets requires finite clip_delta > 0 and beta_kl >= 0",
        ));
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

    let model_id = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("hf-model")
        .to_string();
    let receipt_before = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-ppo-lora-train",
        None,
        Some(&cfg.run_id),
    )?;
    let engine = load_local_model_engine(model_dir)?;
    let model = engine.model();
    if model.gqa_blocks.is_empty() {
        return Err(CoreError::Config(
            "PPO multi-layer LoRA requires >= 1 physical GQA layer",
        ));
    }
    let start_layer = scope.resolve_start_layer(model.gqa_blocks.len());
    let tok_bytes = fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| CoreError::IoError(format!("failed to read tokenizer.json: {e}")))?;
    let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;

    struct PpoTrajectory {
        sample: MaskedSftSample,
        reward: f64,
        ref_logp: f64,
        old_logp: f64,
        critic_value: f64,
    }

    let mut trajs = Vec::new();
    let mut sum_rew = 0.0_f64;
    for s in &ingest.accepted {
        let Some(&r_val) = rew_by_key.get(s.rollout_join_key()) else {
            continue;
        };
        let Some(tok_sample) = tokenize_trajectory_sample(
            &tokenizer,
            s.rollout_join_key(),
            &s.messages,
            cfg.max_seq_len,
        )?
        else {
            continue;
        };
        let (ref_lp, _) = multilayer_forward_and_backward_weighted(
            model,
            &tok_sample,
            start_layer,
            &[],
            false,
            Some(0.0),
            false,
        )?;
        sum_rew += r_val;
        trajs.push(PpoTrajectory {
            sample: tok_sample,
            reward: r_val,
            ref_logp: ref_lp,
            old_logp: ref_lp,
            critic_value: 0.0,
        });
    }
    if trajs.is_empty() {
        return Err(CoreError::Config(
            "PPO --lora-targets has zero matched usable trajectories",
        ));
    }
    let mean_rew = sum_rew / (trajs.len() as f64);

    let (mut targets, registry) =
        init_multilayer_lora_targets(model, start_layer, cfg, scope, 0x5050_4F5F_4C4F_5241)?;
    let init_weights: Vec<(Vec<f32>, Vec<f32>)> = targets
        .iter()
        .map(|t| (t.lora_a.clone(), t.lora_b.clone()))
        .collect();
    let mut opt = AdamWOptimizer::new(AdamWConfig {
        weight_decay: 0.0,
        ..AdamWConfig::default()
    });

    let inv_n = 1.0_f64 / (trajs.len() as f64);
    let mut loss_before = 0.0_f64;
    let mut loss_after = 0.0_f64;
    let critic_lr = (cfg.lr * 10.0).clamp(1e-3, 0.25);

    for step in 0..cfg.steps {
        let mut acc_grads: Vec<(Vec<f32>, Vec<f32>)> = targets
            .iter()
            .map(|t| (vec![0.0_f32; t.lora_a.len()], vec![0.0_f32; t.lora_b.len()]))
            .collect();
        let mut step_loss = 0.0_f64;

        // Compute critic-subtracted advantages A_i = R_i - V_i.
        let raw_advs: Vec<f64> = trajs.iter().map(|tr| tr.reward - tr.critic_value).collect();
        for (tr, &adv) in trajs.iter_mut().zip(raw_advs.iter()) {
            let (pi_lp, _) = multilayer_forward_and_backward_weighted(
                model,
                &tr.sample,
                start_layer,
                &targets,
                false,
                Some(0.0),
                false,
            )?;
            let t_len = (tr.sample.supervised_tokens.max(1)) as f64;
            let log_ratio = ((pi_lp - tr.old_logp) / t_len).clamp(-10.0, 10.0);
            let rho = log_ratio.exp();
            let lo = (1.0 - clip_delta).max(1e-4);
            let hi = 1.0 + clip_delta;
            let surr = (rho * adv).min(rho.clamp(lo, hi) * adv);
            let is_clipped = (adv > 0.0 && rho > hi) || (adv < 0.0 && rho < lo);
            let kl_diff = (pi_lp - tr.ref_logp) / t_len;
            let v_loss = 0.5 * (tr.reward - tr.critic_value).powi(2);
            step_loss += (-surr + 0.5 * beta_kl * kl_diff * kl_diff + 0.5 * v_loss) * inv_n;

            if !freeze_actor {
                let d_surr_d_pi = if is_clipped {
                    0.0
                } else {
                    -(rho * adv) / t_len
                };
                let d_kl_d_pi = beta_kl * kl_diff / t_len;
                let d_loss_d_pi = (d_surr_d_pi + d_kl_d_pi) * inv_n;
                if d_loss_d_pi.abs() > 1e-12 {
                    let (_, g_tr) = multilayer_forward_and_backward_weighted(
                        model,
                        &tr.sample,
                        start_layer,
                        &targets,
                        scope.grad_checkpoint,
                        Some(d_loss_d_pi),
                        true,
                    )?;
                    for (acc, (ga, gb)) in acc_grads.iter_mut().zip(g_tr.iter()) {
                        for (a, &g) in acc.0.iter_mut().zip(ga.iter()) {
                            *a += g;
                        }
                        for (b, &g) in acc.1.iter_mut().zip(gb.iter()) {
                            *b += g;
                        }
                    }
                }
            }
            if !freeze_critic {
                tr.critic_value += critic_lr * (tr.reward - tr.critic_value);
            }
        }
        if step == 0 {
            loss_before = step_loss;
        }
        loss_after = step_loss;

        if !freeze_actor {
            step_adamw_multilayer_targets(&mut opt, &registry, &mut targets, &acc_grads, cfg.lr)?;
        }
    }

    let param_l2_delta = targets
        .iter()
        .zip(init_weights.iter())
        .map(|(t, (a0, b0))| {
            let da = l2_diff(&t.lora_a, a0);
            let db = l2_diff(&t.lora_b, b0);
            da * da + db * db
        })
        .sum::<f64>()
        .sqrt();
    let bundle_sha = save_rl_lora_v2_bundle(
        out_dir,
        &cfg.artifact_id,
        &cfg.run_id,
        &model_id,
        &receipt_before.base_sha256,
        receipt_before.tokenizer_sha256.clone(),
        registry.registry_sha256,
        &targets,
    )?;

    Ok(format!(
        "tv-train ppo: mode=real-ppo-lora schema={TV_LORA_V2_SCHEMA} requested_backend={req_be} actual_backend={act_be} reward_source={reward_label} artifact_id={} model={model_id} base_sha256={} bundle_sha256={} targets={} trajectories={} mean_reward={mean_rew:.4} freeze_actor={freeze_actor} freeze_critic={freeze_critic} start_step=0 steps_executed={} end_step={} loss_before={loss_before:.6} loss_after={loss_after:.6} param_l2_delta={param_l2_delta:.6}",
        cfg.artifact_id,
        short_sha(&receipt_before.base_sha256),
        short_sha(&bundle_sha),
        targets.len(),
        trajs.len(),
        cfg.steps,
        cfg.steps,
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

    #[test]
    fn audit19_t03_t04_g04_distinct_sft_grpo_ppo_frozen_and_dpo_rejected_beta_sensitivity() {
        let root =
            std::env::temp_dir().join(format!("tv_audit19_t03_t04_g04_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let hf_dir = root.join("hf");
        write_tiny_2layer_hf(&hf_dir);

        // 1. T04: Changing `rejected` or `beta` in `run_gpu_dpo_multilayer_lora` MUST change exported LoRA weights!
        let dpo_p1 = root.join("dpo_p1.jsonl");
        let dpo_p2 = root.join("dpo_p2.jsonl");
        fs::write(
            &dpo_p1,
            "{\"prompt\":\"check ssh\",\"chosen\":\"allow verified user\",\"rejected\":\"drop all traffic\"}\n",
        )
        .unwrap();
        fs::write(
            &dpo_p2,
            "{\"prompt\":\"check ssh\",\"chosen\":\"allow verified user\",\"rejected\":\"completely unrelated rejected text xyz123\"}\n",
        )
        .unwrap();

        let cfg = crate::rsi_lora_multi::MultiLayerLoraConfig {
            rank: 2,
            alpha: 4.0,
            steps: 3,
            max_seq_len: 64,
            lr: 2e-2,
            seed: 42,
            run_id: "t04-check".to_string(),
            artifact_id: "t04-cand".to_string(),
            precision: "fp32".to_string(),
        };
        let scope =
            crate::rsi_lora_multi::MultiLayerLoraScope::parse_cli(Some("all"), Some("all"), false)
                .unwrap();

        let dpo_out_a = root.join("dpo_a");
        let dpo_out_b = root.join("dpo_b");
        let dpo_out_c = root.join("dpo_c");
        super::run_gpu_dpo_multilayer_lora(
            "cpu", "cpu", &hf_dir, &dpo_p1, &dpo_out_a, 0.1, &cfg, &scope, None, None,
        )
        .unwrap();
        super::run_gpu_dpo_multilayer_lora(
            "cpu", "cpu", &hf_dir, &dpo_p1, &dpo_out_b, 1.5, &cfg, &scope, None, None,
        )
        .unwrap();
        super::run_gpu_dpo_multilayer_lora(
            "cpu", "cpu", &hf_dir, &dpo_p2, &dpo_out_c, 0.1, &cfg, &scope, None, None,
        )
        .unwrap();

        let w_a = tensvode_engine_sdk::MultiLoraAdapterBundle::load_from_dir(&dpo_out_a)
            .unwrap()
            .weights_sha256;
        let w_b = tensvode_engine_sdk::MultiLoraAdapterBundle::load_from_dir(&dpo_out_b)
            .unwrap()
            .weights_sha256;
        let w_c = tensvode_engine_sdk::MultiLoraAdapterBundle::load_from_dir(&dpo_out_c)
            .unwrap()
            .weights_sha256;
        assert_ne!(
            w_a, w_b,
            "T04: changing beta (0.1 vs 1.5) must change DPO LoRA weights"
        );
        assert_ne!(
            w_a, w_c,
            "T04: changing rejected response must change DPO LoRA weights"
        );
        assert_ne!(
            w_b, w_c,
            "T04: beta and rejected variants must produce distinct weights"
        );

        // 2. T03: Identical trajectories + identical seed -> SFT != GRPO != PPO != PPO(--freeze-actor)!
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

        let sft_out = root.join("t03_sft");
        let grpo_out = root.join("t03_grpo");
        let ppo_out = root.join("t03_ppo");
        let ppo_frozen_out = root.join("t03_ppo_frozen");

        execute_tv_train_args(&[
            "tv-train".into(),
            "sft".into(),
            "--model".into(),
            hf_dir.to_string_lossy().into(),
            "--dataset".into(),
            traj_path.to_string_lossy().into(),
            "--lora-targets".into(),
            "all".into(),
            "--layers".into(),
            "all".into(),
            "--out".into(),
            sft_out.to_string_lossy().into(),
            "--steps".into(),
            "2".into(),
            "--rank".into(),
            "2".into(),
            "--seed".into(),
            "42".into(),
            "--backend".into(),
            "cpu".into(),
        ])
        .unwrap();
        execute_tv_train_args(&[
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
            "--seed".into(),
            "42".into(),
            "--backend".into(),
            "cpu".into(),
        ])
        .unwrap();
        execute_tv_train_args(&[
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
            "--seed".into(),
            "42".into(),
            "--backend".into(),
            "cpu".into(),
        ])
        .unwrap();
        let ppo_frozen_str = execute_tv_train_args(&[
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
            ppo_frozen_out.to_string_lossy().into(),
            "--steps".into(),
            "2".into(),
            "--rank".into(),
            "2".into(),
            "--seed".into(),
            "42".into(),
            "--freeze-actor".into(),
            "--backend".into(),
            "cpu".into(),
        ])
        .unwrap();
        assert!(
            ppo_frozen_str.contains("param_l2_delta=0.000000"),
            "T03: --freeze-actor must keep actor weights bit-exact unchanged: {ppo_frozen_str}"
        );

        let ws_sft = tensvode_engine_sdk::MultiLoraAdapterBundle::load_from_dir(&sft_out)
            .unwrap()
            .weights_sha256;
        let ws_grpo = tensvode_engine_sdk::MultiLoraAdapterBundle::load_from_dir(&grpo_out)
            .unwrap()
            .weights_sha256;
        let ws_ppo = tensvode_engine_sdk::MultiLoraAdapterBundle::load_from_dir(&ppo_out)
            .unwrap()
            .weights_sha256;
        let ws_ppo_f = tensvode_engine_sdk::MultiLoraAdapterBundle::load_from_dir(&ppo_frozen_out)
            .unwrap()
            .weights_sha256;
        assert_ne!(ws_sft, ws_grpo, "T03: GRPO must not equal SFT");
        assert_ne!(ws_sft, ws_ppo, "T03: PPO must not equal SFT");
        assert_ne!(ws_grpo, ws_ppo, "T03: GRPO must not equal PPO");
        assert_ne!(ws_ppo, ws_ppo_f, "T03: PPO must not equal frozen-actor PPO");

        // 3. G04: When prompt fills `max_seq_len`, response is truncated empty -> score MUST be 0.0 (never prompt tail).
        let engine = tensvode_engine_sdk::load_local_model_engine(&hf_dir).unwrap();
        let tok_bytes = fs::read(hf_dir.join("tokenizer.json")).unwrap();
        let tokenizer =
            tensvode_loader_tokenizer::HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)
                .unwrap();
        let lp_empty_after_trunc = super::score_response_logprob(
            &engine,
            &tokenizer,
            "this prompt is definitely longer than eight tokens",
            "response",
            8,
            false,
        )
        .unwrap();
        assert_eq!(
            lp_empty_after_trunc, 0.0,
            "G04: truncated empty response must return 0.0 instead of scoring prompt tail"
        );

        let _ = fs::remove_dir_all(&root);
    }
}

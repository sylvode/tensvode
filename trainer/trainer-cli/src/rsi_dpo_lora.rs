//! TV-23: Real Multi-Projection LoRA DPO Trainer (`tv-lora-v2`).
//!
//! Computes exact frozen reference log-probs (`r+`, `r-`) with zero adapter overlay, runs
//! multi-layer GQA/FFN LoRA forward + exact analytical DPO chain-rule backward through all
//! selected projections (`q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`), updates ONLY
//! target LoRA `A/B` matrices via AdamW, verifies immutable base SHA-256, supports bound
//! `TVCKPT17` save/resume, and exports a deployable `tv-lora-v2` bundle.

use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_engine_sdk::{
    MultiLoraAdapterBundle, MultiLoraTargetEntry, compute_model_identity_receipt,
    load_local_model_engine,
};
use tensvode_finetune_preference::dpo_loss_and_grads;
use tensvode_loader_manifest::sha2::{hex_lower, sha256};
use tensvode_loader_tokenizer::HfJsonTokenizer;
use tensvode_optimizer_adamw::{AdamWConfig, AdamWOptimizer};
use tensvode_optimizer_core::ShardedParamGrad;
use tensvode_optimizer_state::ParamMomentState;

use crate::rsi_cuda_lora::{load_lora_resume_checkpoint_bound, save_lora_resume_checkpoint_bound};
use crate::rsi_json::{RsiJson, parse_json};
use crate::rsi_lora_multi::{
    MultiLayerLoraConfig, MultiLayerLoraScope, MultiLayerLoraTarget, TV_LORA_V2_SCHEMA,
    TargetUpdateStat, multilayer_forward_and_backward_weighted,
};
use crate::rsi_post_train::DeterministicParamRegistry;
use crate::rsi_sft::{CheckpointSemanticBinding, MaskedSftSample, l2_diff};

#[derive(Clone, Debug)]
pub struct RealDpoLoraConfig {
    pub beta: f64,
    pub rank: usize,
    pub alpha: f32,
    pub steps: usize,
    pub lr: f64,
    pub max_seq_len: usize,
    pub seed: u64,
    pub run_id: String,
    pub artifact_id: String,
}

#[derive(Clone, Debug)]
pub struct RealDpoLoraReport {
    pub artifact_id: String,
    pub schema_version: String,
    pub model_id: String,
    pub base_sha256_before: String,
    pub base_sha256_after: String,
    pub bundle_sha256: String,
    pub target_stats: Vec<TargetUpdateStat>,
    pub pairs_used: usize,
    pub start_step: u64,
    pub steps_executed: usize,
    pub end_step: u64,
    pub loss_init: f64,
    pub loss_final: f64,
    pub mean_margin_before: f64,
    pub mean_margin_after: f64,
    pub param_l2_delta: f64,
}

struct TokenizedDpoPair {
    chosen: MaskedSftSample,
    rejected: MaskedSftSample,
    ref_chosen_logp: f64,
    ref_rejected_logp: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn run_real_dpo_lora_training(
    model_dir: &Path,
    dataset_path: &Path,
    out_dir: &Path,
    cfg: &RealDpoLoraConfig,
    scope: &MultiLayerLoraScope,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<RealDpoLoraReport> {
    if !cfg.beta.is_finite() || cfg.beta <= 0.0 {
        return Err(CoreError::Config("DPO-LoRA --beta must be finite and > 0"));
    }
    if cfg.rank == 0 || cfg.steps == 0 || !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        return Err(CoreError::Config(
            "DPO-LoRA requires rank >= 1, steps >= 1, finite lr > 0",
        ));
    }

    let raw = std::fs::read_to_string(dataset_path).map_err(|e| {
        CoreError::IoError(format!(
            "failed to read DPO pair dataset {}: {e}",
            dataset_path.display()
        ))
    })?;
    let dataset_sha256 = hex_lower(&sha256(raw.as_bytes()));

    let mut raw_pairs: Vec<(String, String, String)> = Vec::new();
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
        if chosen == rejected {
            return Err(CoreError::Config(
                "DPO record has identical `chosen` and `rejected` responses",
            ));
        }
        raw_pairs.push((prompt, chosen, rejected));
    }
    if raw_pairs.is_empty() {
        return Err(CoreError::Config(
            "DPO dataset contains zero valid preference pairs",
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
        "hf-dpo-lora-train",
        None,
        Some(&cfg.run_id),
    )?;
    let engine = load_local_model_engine(model_dir)?;
    let model = engine.model();
    if model.gqa_blocks.is_empty() {
        return Err(CoreError::Config(
            "DPO multi-layer LoRA requires >= 1 physical GQA layer",
        ));
    }
    let start_layer = scope.resolve_start_layer(model.gqa_blocks.len());

    let tok_bytes = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| CoreError::IoError(format!("failed to read tokenizer.json: {e}")))?;
    let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;

    let mut pairs = Vec::with_capacity(raw_pairs.len());
    for (idx, (prompt, chosen, rejected)) in raw_pairs.iter().enumerate() {
        let p_toks: Vec<u32> = tokenizer
            .encode_bytes(prompt.as_bytes(), None)?
            .tokens
            .into_iter()
            .map(|t| t.0)
            .collect();
        let c_toks: Vec<u32> = tokenizer
            .encode_bytes(chosen.as_bytes(), None)?
            .tokens
            .into_iter()
            .map(|t| t.0)
            .collect();
        let r_toks: Vec<u32> = tokenizer
            .encode_bytes(rejected.as_bytes(), None)?
            .tokens
            .into_iter()
            .map(|t| t.0)
            .collect();
        if p_toks.is_empty() || c_toks.is_empty() || r_toks.is_empty() {
            return Err(CoreError::Config(
                "DPO pair tokenized to empty prompt/chosen/rejected",
            ));
        }

        let build_sample = |suffix: &[u32], tag: &str| -> MaskedSftSample {
            let mut full = Vec::with_capacity(p_toks.len() + suffix.len());
            full.extend_from_slice(&p_toks);
            full.extend_from_slice(suffix);
            if full.len() > cfg.max_seq_len {
                full.truncate(cfg.max_seq_len);
            }
            let input_ids = full[..full.len() - 1].to_vec();
            let mut target_ids = vec![None; input_ids.len()];
            let mut sup = 0_usize;
            for pos in (p_toks.len().saturating_sub(1))..input_ids.len() {
                target_ids[pos] = Some(full[pos + 1] as usize);
                sup += 1;
            }
            MaskedSftSample {
                sample_id: format!("dpo-lora-{idx}-{tag}"),
                input_ids,
                target_ids,
                supervised_tokens: sup,
                truncated: false,
                truncated_tokens: 0,
            }
        };
        let c_sample = build_sample(&c_toks, "chosen");
        let r_sample = build_sample(&r_toks, "rejected");
        if c_sample.supervised_tokens == 0 || r_sample.supervised_tokens == 0 {
            continue;
        }
        // Reference logp with zero LoRA overlay (immutable frozen base).
        let (ref_c, _) = multilayer_forward_and_backward_weighted(
            model,
            &c_sample,
            start_layer,
            &[],
            false,
            Some(0.0),
            false,
        )?;
        let (ref_r, _) = multilayer_forward_and_backward_weighted(
            model,
            &r_sample,
            start_layer,
            &[],
            false,
            Some(0.0),
            false,
        )?;
        pairs.push(TokenizedDpoPair {
            chosen: c_sample,
            rejected: r_sample,
            ref_chosen_logp: ref_c,
            ref_rejected_logp: ref_r,
        });
    }
    if pairs.is_empty() {
        return Err(CoreError::Config(
            "DPO dataset produced zero usable preference pairs within max_seq_len",
        ));
    }

    // Initialize multi-layer LoRA targets deterministically (zero-B => exact policy == ref at step 0!).
    let scaling = cfg.alpha / (cfg.rank as f32);
    let mut prng = cfg.seed ^ 0xD901_0A5A_7731_2026;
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

    let mut targets: Vec<MultiLayerLoraTarget> = Vec::new();
    let mut reg_keys: Vec<String> = Vec::new();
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
                    return Err(CoreError::Config("unsupported projection for DPO-LoRA"));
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
    let mut binding_params = Vec::with_capacity(targets.len() * 2);
    for t in &targets {
        let ka = format!("{}.lora_a", t.canonical_key);
        let kb = format!("{}.lora_b", t.canonical_key);
        binding_params.push((registry.key_to_id[&ka], ka, t.lora_a.len()));
        binding_params.push((registry.key_to_id[&kb], kb, t.lora_b.len()));
    }
    let ckpt_binding = CheckpointSemanticBinding {
        algorithm: format!("dpo-lora-v2:beta={:.6}", cfg.beta),
        rank: Some(cfg.rank),
        alpha_bits: Some(cfg.alpha.to_bits()),
        registry_digest: registry.registry_sha256.clone(),
        params: binding_params,
    };

    let init_weights: Vec<(Vec<f32>, Vec<f32>)> = targets
        .iter()
        .map(|t| (t.lora_a.clone(), t.lora_b.clone()))
        .collect();

    let eval_dpo_batch = |cur_targets: &[MultiLayerLoraTarget]| -> CoreResult<(f64, f64)> {
        let mut loss_sum = 0.0_f64;
        let mut margin_sum = 0.0_f64;
        for p in &pairs {
            let (pc, _) = multilayer_forward_and_backward_weighted(
                model,
                &p.chosen,
                start_layer,
                cur_targets,
                false,
                Some(0.0),
                false,
            )?;
            let (pr, _) = multilayer_forward_and_backward_weighted(
                model,
                &p.rejected,
                start_layer,
                cur_targets,
                false,
                Some(0.0),
                false,
            )?;
            let out = dpo_loss_and_grads(pc, pr, p.ref_chosen_logp, p.ref_rejected_logp, cfg.beta)?;
            loss_sum += out.loss;
            margin_sum += out.implicit_reward_margin;
        }
        let n = pairs.len() as f64;
        Ok((loss_sum / n, margin_sum / n))
    };

    let mut opt = AdamWOptimizer::new(AdamWConfig {
        weight_decay: 0.0,
        ..AdamWConfig::default()
    });
    let mut global_step = 0_u64;
    let mut sampler_cursor = 0_usize;

    if let Some(rp) = resume_ckpt {
        let loaded = load_lora_resume_checkpoint_bound(
            rp,
            &receipt_before.base_sha256,
            &dataset_sha256,
            &ckpt_binding,
        )?;
        global_step = loaded.inner.global_step;
        sampler_cursor = loaded.inner.sampler_cursor;
        opt.step_t = loaded.inner.optimizer.step_count;
        for t in &mut targets {
            let pid_a = registry.key_to_id[&format!("{}.lora_a", t.canonical_key)];
            let pid_b = registry.key_to_id[&format!("{}.lora_b", t.canonical_key)];
            let aw = loaded
                .inner
                .master_weights
                .get(&pid_a)
                .ok_or(CoreError::ArtifactCorrupted("missing DPO-LoRA A in ckpt"))?;
            let bw = loaded
                .inner
                .master_weights
                .get(&pid_b)
                .ok_or(CoreError::ArtifactCorrupted("missing DPO-LoRA B in ckpt"))?;
            t.lora_a.clone_from(aw);
            t.lora_b.clone_from(bw);
            for pid in [pid_a, pid_b] {
                if let Some(mom) = loaded.inner.optimizer.moments.get(&pid) {
                    opt.states.insert(
                        pid,
                        tensvode_optimizer_adamw::AdamWMoments {
                            m: mom.exp_avg.clone(),
                            v: mom.exp_avg_sq.clone(),
                        },
                    );
                }
            }
        }
    }
    let start_step = global_step;
    let (loss_init, mean_margin_before) = eval_dpo_batch(&targets)?;

    let mut steps_executed = 0_usize;
    let inv_n = 1.0_f64 / (pairs.len() as f64);
    while (global_step as usize) < cfg.steps {
        let mut acc_grads: Vec<(Vec<f32>, Vec<f32>)> = targets
            .iter()
            .map(|t| (vec![0.0_f32; t.lora_a.len()], vec![0.0_f32; t.lora_b.len()]))
            .collect();

        for p in &pairs {
            let (pc, _) = multilayer_forward_and_backward_weighted(
                model,
                &p.chosen,
                start_layer,
                &targets,
                false,
                Some(0.0),
                false,
            )?;
            let (pr, _) = multilayer_forward_and_backward_weighted(
                model,
                &p.rejected,
                start_layer,
                &targets,
                false,
                Some(0.0),
                false,
            )?;
            let dpo = dpo_loss_and_grads(pc, pr, p.ref_chosen_logp, p.ref_rejected_logp, cfg.beta)?;

            let (_, gc) = multilayer_forward_and_backward_weighted(
                model,
                &p.chosen,
                start_layer,
                &targets,
                scope.grad_checkpoint,
                Some(dpo.d_policy_chosen_logp * inv_n),
                true,
            )?;
            let (_, gr) = multilayer_forward_and_backward_weighted(
                model,
                &p.rejected,
                start_layer,
                &targets,
                scope.grad_checkpoint,
                Some(dpo.d_policy_rejected_logp * inv_n),
                true,
            )?;

            for idx in 0..targets.len() {
                for (dst, (&a, &b)) in acc_grads[idx]
                    .0
                    .iter_mut()
                    .zip(gc[idx].0.iter().zip(gr[idx].0.iter()))
                {
                    *dst += a + b;
                }
                for (dst, (&a, &b)) in acc_grads[idx]
                    .1
                    .iter_mut()
                    .zip(gc[idx].1.iter().zip(gr[idx].1.iter()))
                {
                    *dst += a + b;
                }
            }
        }

        let mut pgs = Vec::with_capacity(targets.len() * 2);
        for (idx, t) in targets.iter_mut().enumerate() {
            let (ga, gb) = &acc_grads[idx];
            if ga.iter().any(|v| !v.is_finite()) || gb.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "non-finite DPO-LoRA gradient detected",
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
        opt.step(&mut pgs, cfg.lr)?;
        for (idx, t) in targets.iter_mut().enumerate() {
            t.lora_a = std::mem::take(&mut pgs[idx * 2].master_weights);
            t.lora_b = std::mem::take(&mut pgs[idx * 2 + 1].master_weights);
        }
        global_step += 1;
        sampler_cursor += pairs.len();
        steps_executed += 1;
    }

    if let Some(sp) = save_ckpt {
        let mut tensors = Vec::with_capacity(targets.len() * 2);
        let mut moments = std::collections::BTreeMap::new();
        for t in &targets {
            let pid_a = registry.key_to_id[&format!("{}.lora_a", t.canonical_key)];
            let pid_b = registry.key_to_id[&format!("{}.lora_b", t.canonical_key)];
            tensors.push((pid_a.0, t.lora_a.clone()));
            tensors.push((pid_b.0, t.lora_b.clone()));
            for pid in [pid_a, pid_b] {
                if let Some(m) = opt.states.get(&pid) {
                    moments.insert(
                        pid,
                        ParamMomentState {
                            exp_avg: m.m.clone(),
                            exp_avg_sq: m.v.clone(),
                        },
                    );
                }
            }
        }
        save_lora_resume_checkpoint_bound(
            sp,
            &receipt_before.base_sha256,
            &dataset_sha256,
            &cfg.run_id,
            global_step,
            sampler_cursor,
            cfg.seed,
            tensors,
            moments,
            opt.step_t,
            &ckpt_binding,
        )?;
    }

    let (loss_final, mean_margin_after) = eval_dpo_batch(&targets)?;
    let receipt_after = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-dpo-lora-train",
        None,
        Some(&cfg.run_id),
    )?;
    if receipt_before.base_sha256 != receipt_after.base_sha256 {
        return Err(CoreError::ArtifactVerify(
            "frozen base model SHA-256 mutated during DPO-LoRA training",
        ));
    }

    let mut target_stats = Vec::with_capacity(targets.len());
    let mut param_l2_sq = 0.0_f64;
    for (t, (ia, ib)) in targets.iter().zip(init_weights.iter()) {
        let da = l2_diff(ia, &t.lora_a);
        let db = l2_diff(ib, &t.lora_b);
        param_l2_sq += da * da + db * db;
        target_stats.push(TargetUpdateStat {
            canonical_key: t.canonical_key.clone(),
            lora_a_delta_l2: da,
            lora_b_delta_l2: db,
        });
    }

    let mut bundle = MultiLoraAdapterBundle {
        schema_version: TV_LORA_V2_SCHEMA.to_string(),
        artifact_id: cfg.artifact_id.clone(),
        run_id: cfg.run_id.clone(),
        magnitude_mode: "plain_lora".to_string(),
        base_model_id: model_id.clone(),
        base_sha256: receipt_after.base_sha256.clone(),
        tokenizer_sha256: receipt_after.tokenizer_sha256.clone(),
        registry_sha256: registry.registry_sha256,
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

    // Keep reference to MultiLayerLoraConfig unused-warning-free when callers map configs.
    let _ = std::marker::PhantomData::<MultiLayerLoraConfig>;

    Ok(RealDpoLoraReport {
        artifact_id: cfg.artifact_id.clone(),
        schema_version: TV_LORA_V2_SCHEMA.to_string(),
        model_id,
        base_sha256_before: receipt_before.base_sha256,
        base_sha256_after: receipt_after.base_sha256,
        bundle_sha256: bundle.bundle_sha256,
        target_stats,
        pairs_used: pairs.len(),
        start_step,
        steps_executed,
        end_step: global_step,
        loss_init,
        loss_final,
        mean_margin_before,
        mean_margin_after,
        param_l2_delta: param_l2_sq.sqrt(),
    })
}

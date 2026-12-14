//! TV-08 real single LoRA adapter training on a frozen HuggingFace base model.
//!
//! Freezes all base weights (verifying `base_sha256` before == after), trains a real low-rank
//! `(A, B)` adapter on the target linear layer (`lm_head`) with exact analytical cross-entropy
//! gradients + AdamW over assistant-only masked PRX trajectories, and saves a cryptographically
//! bound `tv-lora-v1` adapter bundle loadable directly by `tv serve --model <base> --adapter <dir>`.

use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_core_types::ParamId;
use tensvode_engine_sdk::{
    LoraAdapterBundle, TV_LORA_SCHEMA_VERSION, compute_model_identity_receipt,
    load_local_model_engine,
};
use tensvode_finetune_core::LoraHyperparams;
use tensvode_finetune_lora::init_zero_b_lora_branch;
use tensvode_loader_tokenizer::HfJsonTokenizer;
use tensvode_optimizer_adamw::{AdamWConfig, AdamWOptimizer};
use tensvode_optimizer_core::ShardedParamGrad;

use crate::rsi_data::ingest_prx_trajectory_jsonl;
use crate::rsi_lora_attn::{cache_last_gqa_oproj_inputs, last_oproj_lora_loss_and_grads};
use crate::rsi_sft::{build_prx_assistant_sft_mask, compute_backbone_hiddens, l2_diff};

#[derive(Clone, Debug)]
pub struct RealLoraConfig {
    pub target_layer: String,
    pub rank: usize,
    pub alpha: f32,
    pub steps: usize,
    pub max_seq_len: usize,
    pub lr: f64,
    pub seed: u64,
    pub run_id: String,
    pub artifact_id: String,
}

#[derive(Clone, Debug)]
pub struct RealLoraReport {
    pub artifact_id: String,
    pub base_model_id: String,
    pub base_sha256_before: String,
    pub base_sha256_after: String,
    pub adapter_sha256: String,
    pub target_layer: String,
    pub rank: usize,
    pub steps_executed: usize,
    pub supervised_tokens: usize,
    pub loss_start: f64,
    pub loss_end: f64,
    pub lora_a_delta_l2: f64,
    pub lora_b_delta_l2: f64,
}

/// Trains a single verified LoRA adapter (`tv-lora-v1`) on a frozen real HuggingFace model
/// (`SmolLM2-135M-Instruct`, `Qwen2.5-0.5B-Instruct`, etc.) and saves it to `out_dir`.
pub fn run_real_lora_training(
    model_dir: &Path,
    dataset_path: &Path,
    manifest_path: Option<&Path>,
    out_dir: &Path,
    cfg: &RealLoraConfig,
) -> CoreResult<RealLoraReport> {
    run_real_lora_training_with_ckpt(
        model_dir,
        dataset_path,
        manifest_path,
        out_dir,
        cfg,
        None,
        None,
    )
}

/// Same as [`run_real_lora_training`] with deterministic `TVCKPT17` checkpoint save/resume
/// (`--resume-ckpt` / `--save-ckpt`) for both `lm_head` and `gqa_blocks.<last>.o_proj`.
pub fn run_real_lora_training_with_ckpt(
    model_dir: &Path,
    dataset_path: &Path,
    manifest_path: Option<&Path>,
    out_dir: &Path,
    cfg: &RealLoraConfig,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<RealLoraReport> {
    if cfg.rank == 0 || cfg.steps == 0 {
        return Err(CoreError::Config("LoRA --rank and --steps must be >= 1"));
    }

    let raw_jsonl = std::fs::read_to_string(dataset_path).map_err(|e| {
        CoreError::IoError(format!(
            "failed to read dataset {}: {e}",
            dataset_path.display()
        ))
    })?;
    let ingest = ingest_prx_trajectory_jsonl(&raw_jsonl, manifest_path, true)?;
    ingest.require_trainable()?;

    let model_id = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("hf-model")
        .to_string();
    let receipt_before = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-lora-train",
        None,
        Some(&cfg.run_id),
    )?;

    let tok_bytes = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| CoreError::IoError(format!("failed to read tokenizer.json: {e}")))?;
    let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;
    let encode_fn = |text: &str| -> CoreResult<Vec<u32>> {
        let enc = tokenizer.encode_bytes(text.as_bytes(), None)?;
        Ok(enc.tokens.into_iter().map(|t| t.0).collect())
    };

    let mut masked = Vec::new();
    let mut supervised_tokens = 0_usize;
    for s in &ingest.accepted {
        let m = build_prx_assistant_sft_mask(s, &encode_fn, cfg.max_seq_len)?;
        if m.supervised_tokens > 0 {
            supervised_tokens += m.supervised_tokens;
            masked.push(m);
        }
    }
    if masked.is_empty() {
        return Err(CoreError::Config(
            "all accepted samples produced zero supervised assistant tokens",
        ));
    }

    let engine = load_local_model_engine(model_dir)?;
    let model = engine.model();
    let hidden_dim = model.config.hidden_dim;
    let vocab_size = model.config.vocab_size;

    let last_gqa_layer_name = model
        .gqa_blocks
        .len()
        .checked_sub(1)
        .map(|idx| format!("gqa_blocks.{idx}.o_proj"));
    let resolved_target = if cfg.target_layer == "gqa_blocks.last.o_proj" {
        last_gqa_layer_name.clone().ok_or(CoreError::Config(
            "model has zero GQA blocks for gqa_blocks.last.o_proj",
        ))?
    } else {
        cfg.target_layer.clone()
    };

    let is_last_oproj = last_gqa_layer_name.as_deref() == Some(resolved_target.as_str());
    if resolved_target != "lm_head" && !is_last_oproj {
        return Err(CoreError::Config(
            "real LoRA training supports `lm_head`, `gqa_blocks.last.o_proj`, or `gqa_blocks.<last>.o_proj`",
        ));
    }

    let (in_features, out_features) = if is_last_oproj {
        let last_block = model
            .gqa_blocks
            .last()
            .ok_or(CoreError::Config("missing GQA block"))?;
        (
            last_block.1.o_proj.in_features,
            last_block.1.o_proj.out_features,
        )
    } else {
        (hidden_dim, vocab_size)
    };

    // Initialize LoRA branch `(A: [in_features, rank], B: [rank, out_features] = 0)`.
    let lora_hp = LoraHyperparams {
        rank: cfg.rank,
        alpha: cfg.alpha,
        dropout: 0.0,
        target_modules: vec![resolved_target.clone()],
    };
    let mut branch = init_zero_b_lora_branch(&cfg.artifact_id, in_features, out_features, &lora_hp);
    if cfg.seed != 0 {
        let bound = 1.0_f32 / (in_features.max(1) as f32).sqrt();
        let mut st = cfg.seed ^ 0x5456_4C4F_5241_2026_u64;
        for v in &mut branch.lora_a {
            st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = (((z ^ (z >> 31)) >> 40) as f32) / ((1_u32 << 24) as f32);
            *v = (u * 2.0 - 1.0) * bound;
        }
    }
    let init_a = branch.lora_a.clone();
    let init_b = branch.lora_b.clone();

    let mut opt = AdamWOptimizer::new(AdamWConfig {
        weight_decay: 0.0,
        ..AdamWConfig::default()
    });
    let mut global_step = 0_u64;
    let mut sampler_cursor = 0_usize;

    let single_binding = crate::rsi_sft::CheckpointSemanticBinding {
        algorithm: "lora-single-v1".to_string(),
        rank: Some(cfg.rank),
        alpha_bits: Some(cfg.alpha.to_bits()),
        registry_digest: tensvode_loader_manifest::sha2::hex_lower(
            &tensvode_loader_manifest::sha2::sha256(resolved_target.as_bytes()),
        ),
        params: vec![
            (
                ParamId(100),
                format!("{resolved_target}.lora_a"),
                branch.lora_a.len(),
            ),
            (
                ParamId(101),
                format!("{resolved_target}.lora_b"),
                branch.lora_b.len(),
            ),
        ],
    };

    if let Some(rp) = resume_ckpt {
        let loaded = crate::rsi_cuda_lora::load_lora_resume_checkpoint_bound(
            rp,
            &receipt_before.base_sha256,
            &ingest.dataset_sha256,
            &single_binding,
        )?;
        let a_w =
            loaded
                .inner
                .master_weights
                .get(&ParamId(100))
                .ok_or(CoreError::ArtifactCorrupted(
                    "missing LoRA A ParamId(100) in TVCKPT17 checkpoint",
                ))?;
        let b_w =
            loaded
                .inner
                .master_weights
                .get(&ParamId(101))
                .ok_or(CoreError::ArtifactCorrupted(
                    "missing LoRA B ParamId(101) in TVCKPT17 checkpoint",
                ))?;
        if a_w.len() != branch.lora_a.len() || b_w.len() != branch.lora_b.len() {
            return Err(CoreError::ArtifactVerify(
                "LoRA resume checkpoint dimensions do not match model/rank",
            ));
        }
        branch.lora_a.clone_from(a_w);
        branch.lora_b.clone_from(b_w);
        global_step = loaded.inner.global_step;
        sampler_cursor = loaded.inner.sampler_cursor;
        opt.step_t = loaded.inner.optimizer.step_count;
        for pid in [ParamId(100), ParamId(101)] {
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

    let mut loss_start = 0.0_f64;
    let mut loss_end = 0.0_f64;
    let mut steps_executed = 0_usize;

    if is_last_oproj {
        let cached_oproj = cache_last_gqa_oproj_inputs(model, &masked)?;
        while (global_step as usize) < cfg.steps {
            let batch = &cached_oproj[sampler_cursor % cached_oproj.len()];
            sampler_cursor += 1;
            let (step_loss, grad_a, grad_b) = last_oproj_lora_loss_and_grads(
                model,
                batch,
                &branch.lora_a,
                &branch.lora_b,
                branch.rank,
                branch.scaling,
            )?;
            if steps_executed == 0 {
                loss_start = step_loss;
            }
            loss_end = step_loss;
            let mut pgs = [
                ShardedParamGrad {
                    param_id: ParamId(100),
                    shard_groups: 0,
                    weight_decay: false,
                    master_weights: std::mem::take(&mut branch.lora_a),
                    grads: grad_a,
                },
                ShardedParamGrad {
                    param_id: ParamId(101),
                    shard_groups: 0,
                    weight_decay: false,
                    master_weights: std::mem::take(&mut branch.lora_b),
                    grads: grad_b,
                },
            ];
            opt.step(&mut pgs, cfg.lr)?;
            branch.lora_a = std::mem::take(&mut pgs[0].master_weights);
            branch.lora_b = std::mem::take(&mut pgs[1].master_weights);
            global_step += 1;
            steps_executed += 1;
        }
    } else {
        let base_lm = &model.heads.lm_head.weight;
        let cached_hiddens = compute_backbone_hiddens(model, &masked)?;
        let mut sup_samples: Vec<CachedSupBatch> = Vec::with_capacity(masked.len());
        for (sample, hidden) in masked.iter().zip(cached_hiddens.iter()) {
            let mut h_rows: Vec<f32> = Vec::new();
            let mut base_logits_rows: Vec<f32> = Vec::new();
            let mut tgts: Vec<usize> = Vec::new();
            for (t, tgt_opt) in sample.target_ids.iter().enumerate() {
                let Some(tgt) = *tgt_opt else {
                    continue;
                };
                let h_row = &hidden[t * hidden_dim..(t + 1) * hidden_dim];
                h_rows.extend_from_slice(h_row);
                let mut bl = vec![0.0_f32; vocab_size];
                for (i, &hi) in h_row.iter().enumerate() {
                    let w_row = &base_lm[i * vocab_size..(i + 1) * vocab_size];
                    for (dst, &w) in bl.iter_mut().zip(w_row.iter()) {
                        *dst += hi * w;
                    }
                }
                base_logits_rows.extend_from_slice(&bl);
                tgts.push(tgt);
            }
            sup_samples.push(CachedSupBatch {
                h_rows,
                base_logits_rows,
                tgts,
            });
        }

        let r = branch.rank;
        let s = f64::from(branch.scaling);
        while (global_step as usize) < cfg.steps {
            let batch = &sup_samples[sampler_cursor % sup_samples.len()];
            sampler_cursor += 1;
            let n_pos = batch.tgts.len();
            let inv_n = 1.0_f64 / (n_pos as f64);

            let mut grad_a = vec![0.0_f32; hidden_dim * r];
            let mut grad_b = vec![0.0_f32; r * vocab_size];
            let mut step_loss = 0.0_f64;
            let mut logits = vec![0.0_f64; vocab_size];
            let mut low = vec![0.0_f64; r];
            let mut d_low = vec![0.0_f64; r];

            for p in 0..n_pos {
                let h_row = &batch.h_rows[p * hidden_dim..(p + 1) * hidden_dim];
                let bl_row = &batch.base_logits_rows[p * vocab_size..(p + 1) * vocab_size];
                let tgt = batch.tgts[p];

                low.fill(0.0);
                for (i, &hi) in h_row.iter().enumerate() {
                    let hf = f64::from(hi);
                    let a_row = &branch.lora_a[i * r..(i + 1) * r];
                    for k in 0..r {
                        low[k] += hf * f64::from(a_row[k]);
                    }
                }

                for (v, &b_val) in bl_row.iter().enumerate() {
                    logits[v] = f64::from(b_val);
                }
                for k in 0..r {
                    let sl = s * low[k];
                    let b_row = &branch.lora_b[k * vocab_size..(k + 1) * vocab_size];
                    for (l, &bv) in logits.iter_mut().zip(b_row.iter()) {
                        *l += sl * f64::from(bv);
                    }
                }

                let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let z_tgt = logits[tgt];
                let mut sum_exp = 0.0_f64;
                for l in &mut logits {
                    *l = (*l - max_l).exp();
                    sum_exp += *l;
                }
                let log_z = max_l + sum_exp.ln();
                step_loss += log_z - z_tgt;

                let inv_sum = 1.0 / sum_exp;
                for (v, l) in logits.iter_mut().enumerate() {
                    let mut d = *l * inv_sum;
                    if v == tgt {
                        d -= 1.0;
                    }
                    *l = d * inv_n;
                }

                d_low.fill(0.0);
                for k in 0..r {
                    let sl = s * low[k];
                    let gb_row = &mut grad_b[k * vocab_size..(k + 1) * vocab_size];
                    let b_row = &branch.lora_b[k * vocab_size..(k + 1) * vocab_size];
                    let mut acc_dl = 0.0_f64;
                    for ((gb, &bv), &dl) in gb_row.iter_mut().zip(b_row.iter()).zip(logits.iter()) {
                        *gb += (sl * dl) as f32;
                        acc_dl += dl * f64::from(bv);
                    }
                    d_low[k] = s * acc_dl;
                }

                for (i, &hi) in h_row.iter().enumerate() {
                    let hf = f64::from(hi);
                    let ga_row = &mut grad_a[i * r..(i + 1) * r];
                    for k in 0..r {
                        ga_row[k] += (hf * d_low[k]) as f32;
                    }
                }
            }

            step_loss *= inv_n;
            if steps_executed == 0 {
                loss_start = step_loss;
            }
            loss_end = step_loss;

            let mut pgs = [
                ShardedParamGrad {
                    param_id: ParamId(100),
                    shard_groups: 0,
                    weight_decay: false,
                    master_weights: std::mem::take(&mut branch.lora_a),
                    grads: grad_a,
                },
                ShardedParamGrad {
                    param_id: ParamId(101),
                    shard_groups: 0,
                    weight_decay: false,
                    master_weights: std::mem::take(&mut branch.lora_b),
                    grads: grad_b,
                },
            ];
            opt.step(&mut pgs, cfg.lr)?;
            branch.lora_a = std::mem::take(&mut pgs[0].master_weights);
            branch.lora_b = std::mem::take(&mut pgs[1].master_weights);
            global_step += 1;
            steps_executed += 1;
        }
    }

    if let Some(sp) = save_ckpt {
        let mut moments = std::collections::BTreeMap::new();
        for pid in [ParamId(100), ParamId(101)] {
            if let Some(m) = opt.states.get(&pid) {
                moments.insert(
                    pid,
                    tensvode_optimizer_state::ParamMomentState {
                        exp_avg: m.m.clone(),
                        exp_avg_sq: m.v.clone(),
                    },
                );
            }
        }
        crate::rsi_cuda_lora::save_lora_resume_checkpoint_bound(
            sp,
            &receipt_before.base_sha256,
            &ingest.dataset_sha256,
            &cfg.run_id,
            global_step,
            sampler_cursor,
            cfg.seed,
            vec![(100, branch.lora_a.clone()), (101, branch.lora_b.clone())],
            moments,
            opt.step_t,
            &single_binding,
        )?;
    }

    let lora_a_delta_l2 = l2_diff(&init_a, &branch.lora_a);
    let lora_b_delta_l2 = l2_diff(&init_b, &branch.lora_b);

    let receipt_after = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-lora-train",
        None,
        Some(&cfg.run_id),
    )?;
    if receipt_before.base_sha256 != receipt_after.base_sha256 {
        return Err(CoreError::ArtifactVerify(
            "frozen base model SHA-256 changed during LoRA training",
        ));
    }

    let mut bundle = LoraAdapterBundle {
        schema_version: TV_LORA_SCHEMA_VERSION.to_string(),
        artifact_id: cfg.artifact_id.clone(),
        run_id: cfg.run_id.clone(),
        base_model_id: model_id.clone(),
        base_sha256: receipt_after.base_sha256.clone(),
        tokenizer_sha256: receipt_after.tokenizer_sha256.clone(),
        target_layer: resolved_target,
        in_features,
        out_features,
        rank: cfg.rank,
        alpha: cfg.alpha,
        scaling: branch.scaling,
        train_steps: cfg.steps,
        train_lr: cfg.lr,
        train_seed: cfg.seed,
        dataset_sha256: ingest.dataset_sha256,
        weights_sha256: String::new(),
        adapter_sha256: String::new(),
        lora_a: branch.lora_a,
        lora_b: branch.lora_b,
    };
    bundle.save_to_dir(out_dir)?;

    Ok(RealLoraReport {
        artifact_id: bundle.artifact_id,
        base_model_id: model_id,
        base_sha256_before: receipt_before.base_sha256,
        base_sha256_after: receipt_after.base_sha256,
        adapter_sha256: bundle.adapter_sha256,
        target_layer: bundle.target_layer,
        rank: bundle.rank,
        steps_executed,
        supervised_tokens,
        loss_start,
        loss_end,
        lora_a_delta_l2,
        lora_b_delta_l2,
    })
}

struct CachedSupBatch {
    h_rows: Vec<f32>,
    base_logits_rows: Vec<f32>,
    tgts: Vec<usize>,
}

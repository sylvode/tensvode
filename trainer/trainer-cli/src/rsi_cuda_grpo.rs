//! Post-Training v2.1 PT-11: Real CUDA Synchronous GRPO driver (`tv-train grpo --model --dataset
//! --evidence --backend cuda`) with exact full-vocab reverse KL (`tv_cuda_grpo_kl_bwd`), group
//! advantage normalization (`N04`/`N05`), clipped surrogate (`N06`), finiteness guard (`N09`),
//! GPU AdamW, and deterministic `TVCKPT17` save/resume (`ParamId(300)`).

use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};

use crate::rsi_contracts::RewardRecord;

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "cuda")]
pub fn run_cuda_model_backed_grpo(
    model_dir: &Path,
    dataset_path: &Path,
    rewards: &[RewardRecord],
    quarantined_invalid: usize,
    clip_delta: f64,
    beta_kl: f64,
    lr: f64,
    steps: usize,
    max_seq_len: usize,
    seed: u64,
    run_id: &str,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<String> {
    use std::collections::BTreeMap;

    use tensvode_core_traits::Tokenizer;
    use tensvode_core_types::ParamId;
    use tensvode_engine_sdk::{compute_model_identity_receipt, load_local_model_engine};
    use tensvode_loader_tokenizer::HfJsonTokenizer;
    use tensvode_optimizer_state::{OptimizerStateSnapshot, ParamMomentState};
    use tensvode_trainer_checkpoint::TrainingCheckpoint;
    use tensvode_trainer_rng::TrainerRngSuite;

    use crate::rsi_data::ingest_prx_trajectory_jsonl;
    use crate::rsi_post_train::compute_grpo_group_advantages;
    use crate::rsi_sft::{
        TV_CKPT_KIND_RESUME, VersionedResumeCheckpoint, build_prx_assistant_sft_mask,
        compute_backbone_hiddens, l2_diff,
    };

    if steps == 0 || !lr.is_finite() || lr <= 0.0 {
        return Err(CoreError::Config(
            "CUDA GRPO requires --steps >= 1 and finite --lr > 0",
        ));
    }

    let handle = tensvode_cuda_core::CudaBackendHandle::new_sm80();
    let mut sess = handle.create_train_backward_session()?;

    if rewards.is_empty() || rewards.iter().any(|r| !r.evidence_valid || !r.eligible_rl) {
        return Ok(format!(
            "tv-train grpo: mode=real-grpo-model requested_backend=cuda actual_backend=cuda updated=false skipped_reason=invalid_or_incomplete_group policy_version=1 eligible={} invalid={quarantined_invalid} param_l2_delta=0.000000",
            rewards.iter().filter(|r| r.evidence_valid).count()
        ));
    }
    let raw_rewards: Vec<f64> = rewards.iter().map(|r| r.total.unwrap_or(0.0)).collect();
    let Some(advantages) = compute_grpo_group_advantages(&raw_rewards, 1e-8)? else {
        return Ok(format!(
            "tv-train grpo: mode=real-grpo-model requested_backend=cuda actual_backend=cuda updated=false skipped_reason=zero_variance_group policy_version=1 eligible={} invalid={quarantined_invalid} param_l2_delta=0.000000",
            rewards.len()
        ));
    };

    let raw_ds = std::fs::read_to_string(dataset_path)
        .map_err(|e| CoreError::IoError(format!("failed to read GRPO dataset: {e}")))?;
    let ingest = ingest_prx_trajectory_jsonl(&raw_ds, None, true)?;
    ingest.require_trainable()?;

    let model_id = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("hf-model")
        .to_string();
    let receipt = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-cuda-grpo-train",
        None,
        Some(run_id),
    )?;
    let engine = load_local_model_engine(model_dir)?;
    let model = engine.model();
    let hidden_dim = model.config.hidden_dim;
    let vocab_size = model.config.vocab_size;

    let tok_bytes = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| CoreError::IoError(format!("failed to read tokenizer.json: {e}")))?;
    let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;
    let encode_fn = |text: &str| -> CoreResult<Vec<u32>> {
        let enc = tokenizer.encode_bytes(text.as_bytes(), None)?;
        Ok(enc.tokens.into_iter().map(|t| t.0).collect())
    };

    let mut masked = Vec::new();
    for s in &ingest.accepted {
        let m = build_prx_assistant_sft_mask(s, &encode_fn, max_seq_len)?;
        if m.supervised_tokens > 0 {
            masked.push(m);
        }
    }
    if masked.is_empty() {
        return Err(CoreError::Config(
            "CUDA GRPO dataset produced zero supervised tokens",
        ));
    }
    let cached_hiddens = compute_backbone_hiddens(model, &masked)?;

    // Pack all group member supervised rows flat for single-pass GPU GRPO evaluation & backward.
    let mut flat_h: Vec<f32> = Vec::new();
    let mut flat_tgts: Vec<i32> = Vec::new();
    let mut flat_advs: Vec<f32> = Vec::new();
    for (idx, &adv) in advantages.iter().enumerate() {
        let s_idx = idx % masked.len();
        let sample = &masked[s_idx];
        let hidden = &cached_hiddens[s_idx];
        for (t, opt) in sample.target_ids.iter().enumerate() {
            if let Some(tgt) = *opt {
                flat_h.extend_from_slice(&hidden[t * hidden_dim..(t + 1) * hidden_dim]);
                flat_tgts.push(tgt as i32);
                flat_advs.push(adv as f32);
            }
        }
    }
    let total_valid_tokens = flat_tgts.len();
    if total_valid_tokens == 0 {
        return Err(CoreError::Config("CUDA GRPO had zero valid action tokens"));
    }

    let ref_w = model.heads.lm_head.weight.clone();
    let mut policy_w = ref_w.clone();
    let mut init_m = vec![0.0_f32; policy_w.len()];
    let mut init_v = vec![0.0_f32; policy_w.len()];
    let mut global_step = 0_u64;

    if let Some(rp) = resume_ckpt {
        let loaded = VersionedResumeCheckpoint::load_verified(
            rp,
            Some(&receipt.base_sha256),
            Some(&ingest.dataset_sha256),
        )?;
        let Some(rw) = loaded.inner.master_weights.get(&ParamId(300)) else {
            return Err(CoreError::ArtifactCorrupted(
                "CUDA GRPO resume checkpoint missing ParamId(300) policy_w",
            ));
        };
        if rw.len() != policy_w.len() {
            return Err(CoreError::ArtifactVerify(
                "CUDA GRPO resume checkpoint shape mismatch",
            ));
        }
        policy_w.clone_from(rw);
        global_step = loaded.inner.global_step;
        if let Some(mom) = loaded.inner.optimizer.moments.get(&ParamId(300)) {
            if mom.exp_avg.len() == init_m.len() && mom.exp_avg_sq.len() == init_v.len() {
                init_m.copy_from_slice(&mom.exp_avg);
                init_v.copy_from_slice(&mom.exp_avg_sq);
            }
        }
    }

    let w_elems = policy_w.len();
    let d_ref_w = sess.alloc_managed(w_elems * 4)?;
    let d_policy_w = sess.alloc_managed(w_elems * 4)?;
    let d_grad_w = sess.alloc_managed(w_elems * 4)?;
    let d_m = sess.alloc_managed(w_elems * 4)?;
    let d_v = sess.alloc_managed(w_elems * 4)?;
    let d_h = sess.alloc_managed(flat_h.len() * 4)?;
    let d_tgts = sess.alloc_managed(flat_tgts.len() * 4)?;
    let d_advs = sess.alloc_managed(flat_advs.len() * 4)?;
    let d_ref_logits = sess.alloc_managed(total_valid_tokens * vocab_size * 4)?;
    let d_old_logps = sess.alloc_managed(total_valid_tokens * 4)?;
    let d_policy_logits = sess.alloc_managed(total_valid_tokens * vocab_size * 4)?;
    let d_grad_logits = sess.alloc_managed(total_valid_tokens * vocab_size * 4)?;
    let d_row_metrics = sess.alloc_managed(total_valid_tokens * 3 * 4)?;

    sess.upload_f32(d_ref_w, &ref_w)?;
    sess.upload_f32(d_policy_w, &policy_w)?;
    sess.upload_f32(d_m, &init_m)?;
    sess.upload_f32(d_v, &init_v)?;
    sess.upload_f32(d_h, &flat_h)?;
    sess.upload_i32(d_tgts, &flat_tgts)?;
    sess.upload_f32(d_advs, &flat_advs)?;

    // Precompute frozen reference logits and fixed old-policy log-probabilities on GPU.
    sess.launch_matmul_f32(
        d_h,
        d_ref_w,
        0,
        d_ref_logits,
        total_valid_tokens as u32,
        hidden_dim as u32,
        vocab_size as u32,
        false,
    )?;
    sess.launch_matmul_f32(
        d_h,
        d_policy_w,
        0,
        d_policy_logits,
        total_valid_tokens as u32,
        hidden_dim as u32,
        vocab_size as u32,
        false,
    )?;
    sess.launch_logp_scaled_bwd(
        d_policy_logits,
        d_tgts,
        0,
        d_old_logps,
        total_valid_tokens as u32,
        vocab_size as u32,
        0.0,
    )?;

    let inv_tok = 1.0_f32 / (total_valid_tokens as f32);
    let mut host_metrics = vec![0.0_f32; total_valid_tokens * 3];
    let mut host_grad_w = vec![0.0_f32; w_elems];
    let mut last_kl = 0.0_f64;
    let mut last_loss = 0.0_f64;
    let mut last_clip_frac = 0.0_f64;
    let beta1 = 0.9_f32;
    let beta2 = 0.999_f32;
    let eps = 1e-8_f32;

    while (global_step as usize) < steps {
        sess.launch_matmul_f32(
            d_h,
            d_policy_w,
            0,
            d_policy_logits,
            total_valid_tokens as u32,
            hidden_dim as u32,
            vocab_size as u32,
            false,
        )?;
        sess.launch_grpo_kl_bwd(
            d_policy_logits,
            d_ref_logits,
            d_tgts,
            d_old_logps,
            d_advs,
            d_grad_logits,
            d_row_metrics,
            total_valid_tokens as u32,
            vocab_size as u32,
            clip_delta as f32,
            beta_kl as f32,
            inv_tok,
        )?;
        sess.download_f32(d_row_metrics, &mut host_metrics)?;
        let mut kl_sum = 0.0_f64;
        let mut loss_sum = 0.0_f64;
        let mut clip_sum = 0.0_f64;
        for row in host_metrics.chunks_exact(3) {
            kl_sum += f64::from(row[0]);
            loss_sum += f64::from(row[1]);
            clip_sum += f64::from(row[2]);
        }
        if !kl_sum.is_finite() || !loss_sum.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite CUDA GRPO objective or KL (N09 aborted)",
            ));
        }

        sess.launch_matmul_tn_f32(
            d_h,
            d_grad_logits,
            d_grad_w,
            total_valid_tokens as u32,
            hidden_dim as u32,
            vocab_size as u32,
            false,
        )?;
        sess.download_f32(d_grad_w, &mut host_grad_w)?;
        if host_grad_w.iter().any(|g| !g.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite CUDA GRPO gradient (N09 aborted)",
            ));
        }
        let g_norm = host_grad_w
            .iter()
            .map(|&g| f64::from(g) * f64::from(g))
            .sum::<f64>()
            .sqrt();
        let clip_scale = if g_norm > 1.0 {
            (1.0 / g_norm) as f32
        } else {
            1.0_f32
        };

        let t = (global_step + 1) as i32;
        let inv_bc1 = 1.0_f32 / (1.0_f32 - beta1.powi(t));
        let inv_bc2 = 1.0_f32 / (1.0_f32 - beta2.powi(t));
        sess.launch_adamw_step_f32(
            d_policy_w,
            d_grad_w,
            d_m,
            d_v,
            w_elems as u32,
            lr as f32,
            beta1,
            beta2,
            eps,
            0.0,
            inv_bc1,
            inv_bc2,
            clip_scale,
        )?;
        global_step += 1;
        let inv_f64 = 1.0_f64 / (total_valid_tokens as f64);
        last_kl = kl_sum * inv_f64;
        last_loss = loss_sum * inv_f64;
        last_clip_frac = clip_sum * inv_f64;
    }

    sess.download_f32(d_policy_w, &mut policy_w)?;
    if save_ckpt.is_some() {
        sess.download_f32(d_m, &mut init_m)?;
        sess.download_f32(d_v, &mut init_v)?;
    }
    drop(sess);

    let delta = l2_diff(&ref_w, &policy_w);
    if let Some(sp) = save_ckpt {
        let mut weights_map = BTreeMap::new();
        weights_map.insert(ParamId(300), policy_w);
        let mut moments = BTreeMap::new();
        moments.insert(
            ParamId(300),
            ParamMomentState {
                exp_avg: init_m,
                exp_avg_sq: init_v,
            },
        );
        let rng = TrainerRngSuite::new(seed, global_step as usize);
        let ckpt = VersionedResumeCheckpoint {
            schema_version: 2,
            artifact_kind: TV_CKPT_KIND_RESUME.to_string(),
            model_sha256: receipt.base_sha256.clone(),
            dataset_sha256: ingest.dataset_sha256,
            seed,
            run_id: run_id.to_string(),
            inner: TrainingCheckpoint {
                global_step,
                epoch: 0,
                sampler_cursor: 0,
                loss_scaler_scale: 1.0,
                loss_scaler_consecutive_finite: global_step,
                rng_states: TrainingCheckpoint::capture_rng(&rng),
                master_weights: weights_map,
                optimizer: OptimizerStateSnapshot {
                    step_count: global_step,
                    moments,
                },
            },
        };
        ckpt.save_atomic(sp)?;
    }

    Ok(format!(
        "tv-train grpo: mode=real-grpo-model requested_backend=cuda actual_backend=cuda model={} base_sha256={} updated=true skipped_reason=none policy_version={} eligible={} invalid={quarantined_invalid} tokens={total_valid_tokens} clip_frac={last_clip_frac:.4} mean_kl={last_kl:.6} loss={last_loss:.6} param_l2_delta={delta:.6}",
        model_id,
        &receipt.base_sha256[..12],
        global_step + 1,
        rewards.len(),
    ))
}

#[allow(clippy::too_many_arguments)]
#[cfg(not(feature = "cuda"))]
pub fn run_cuda_model_backed_grpo(
    _model_dir: &Path,
    _dataset_path: &Path,
    _rewards: &[RewardRecord],
    _quarantined_invalid: usize,
    _clip_delta: f64,
    _beta_kl: f64,
    _lr: f64,
    _steps: usize,
    _max_seq_len: usize,
    _seed: u64,
    _run_id: &str,
    _resume_ckpt: Option<&Path>,
    _save_ckpt: Option<&Path>,
) -> CoreResult<String> {
    Err(CoreError::Unsupported(
        "requested backend `cuda` unavailable: binary compiled without `--features cuda` (no silent CPU fallback)",
    ))
}

//! Post-Training v2.1 PT-11: Real CUDA Synchronous GRPO driver (`tv-train grpo --model --dataset
//! --evidence --backend cuda`) with:
//! - Explicit `rollout_id` reward-to-trajectory matching & strict group isolation (`P0-1`),
//! - Logit-chunked GPU VRAM bounding (`P1`, <= 256 MiB logit workspace),
//! - Exact full-vocab reverse KL (`tv_cuda_grpo_kl_bwd`), group advantages (`N04`/`N05`),
//!   clipped surrogate (`N06`), finiteness guard (`N09`), GPU AdamW,
//! - Semantic `TVCKPT17` v3 save/resume (`P0-2`) and explicit execution-device telemetry (`P1`).

use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};

use crate::rsi_contracts::{EvidenceRecord, RewardRecord};

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "cuda")]
pub fn run_cuda_model_backed_grpo(
    model_dir: &Path,
    dataset_path: &Path,
    evidences: &[EvidenceRecord],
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
    use std::collections::{BTreeMap, BTreeSet};
    use std::time::Instant;

    use tensvode_core_traits::Tokenizer;
    use tensvode_core_types::ParamId;
    use tensvode_engine_sdk::{compute_model_identity_receipt, load_local_model_engine};
    use tensvode_loader_manifest::sha2::{hex_lower, sha256};
    use tensvode_loader_tokenizer::HfJsonTokenizer;
    use tensvode_optimizer_state::{OptimizerStateSnapshot, ParamMomentState};
    use tensvode_trainer_checkpoint::TrainingCheckpoint;
    use tensvode_trainer_rng::TrainerRngSuite;

    use crate::rsi_data::ingest_prx_trajectory_jsonl;
    use crate::rsi_rollout_grpo::build_verified_grpo_batch;
    use crate::rsi_sft::{
        CheckpointSemanticBinding, TV_CKPT_KIND_RESUME, VersionedResumeCheckpoint,
        build_prx_assistant_sft_mask, compute_backbone_hiddens, l2_diff,
    };

    if steps == 0 || !lr.is_finite() || lr <= 0.0 {
        return Err(CoreError::Config(
            "CUDA GRPO requires --steps >= 1 and finite --lr > 0",
        ));
    }

    let handle = tensvode_cuda_core::CudaBackendHandle::new_sm80();
    let mut sess = handle.create_train_backward_session()?;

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
    let mut masked_by_key: BTreeMap<String, usize> = BTreeMap::new();
    let mut seen_traj_keys: BTreeSet<String> = BTreeSet::new();
    let mut dup_traj_keys: BTreeSet<String> = BTreeSet::new();
    for s in &ingest.accepted {
        let jkey = s.rollout_join_key().to_string();
        if !seen_traj_keys.insert(jkey.clone()) {
            dup_traj_keys.insert(jkey);
            continue;
        }
        let m = build_prx_assistant_sft_mask(s, &encode_fn, max_seq_len)?;
        if m.supervised_tokens > 0 {
            let idx = masked.len();
            masked.push(m);
            masked_by_key.insert(jkey, idx);
        }
    }

    let verified = build_verified_grpo_batch(
        evidences,
        rewards,
        &ingest.accepted,
        &masked_by_key,
        &dup_traj_keys,
    )?;
    if verified.pairs.is_empty() {
        return Ok(format!(
            "tv-train grpo: mode=real-grpo-model requested_backend=cuda actual_backend=cuda model={model_id} base_sha256={} updated=false skipped_reason={} policy_version=1 valid_groups={} quarantined_groups={} eligible={} invalid={} start_step=0 steps_executed=0 end_step=0 param_l2_delta=0.000000",
            &receipt.base_sha256[..12],
            verified
                .skip_reason
                .unwrap_or("invalid_or_incomplete_group"),
            verified.valid_groups,
            verified.quarantined_groups,
            rewards.iter().filter(|r| r.evidence_valid).count(),
            verified.invalid_records.max(quarantined_invalid),
        ));
    }

    let cached_hiddens = compute_backbone_hiddens(model, &masked)?;

    // Pack verified, canonically rollout_id-ordered supervised token rows flat for GPU chunking.
    let mut flat_h: Vec<f32> = Vec::new();
    let mut flat_tgts: Vec<i32> = Vec::new();
    let mut flat_advs: Vec<f32> = Vec::new();
    for pair in &verified.pairs {
        let sample = &masked[pair.masked_idx];
        let hidden = &cached_hiddens[pair.masked_idx];
        for (t, opt) in sample.target_ids.iter().enumerate() {
            if let Some(tgt) = *opt {
                flat_h.extend_from_slice(&hidden[t * hidden_dim..(t + 1) * hidden_dim]);
                flat_tgts.push(tgt as i32);
                flat_advs.push(pair.advantage as f32);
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

    let binding = CheckpointSemanticBinding {
        algorithm: "grpo-lm-head".to_string(),
        rank: None,
        alpha_bits: None,
        registry_digest: hex_lower(&sha256(b"lm_head.weight")),
        params: vec![(ParamId(300), "lm_head.weight".to_string(), policy_w.len())],
    };

    if let Some(rp) = resume_ckpt {
        let loaded = VersionedResumeCheckpoint::load_verified_with_binding(
            rp,
            Some(&receipt.base_sha256),
            Some(&ingest.dataset_sha256),
            &binding,
        )?;
        let Some(rw) = loaded.inner.master_weights.get(&ParamId(300)) else {
            return Err(CoreError::ArtifactCorrupted(
                "CUDA GRPO resume checkpoint missing ParamId(300) policy_w",
            ));
        };
        policy_w.clone_from(rw);
        global_step = loaded.inner.global_step;
        if let Some(mom) = loaded.inner.optimizer.moments.get(&ParamId(300)) {
            if mom.exp_avg.len() == init_m.len() && mom.exp_avg_sq.len() == init_v.len() {
                init_m.copy_from_slice(&mom.exp_avg);
                init_v.copy_from_slice(&mom.exp_avg_sq);
            }
        }
    }
    let start_step = global_step;

    // P1: Logit-chunked VRAM bound (<= 256 MiB across the 3 logit buffers: ref, policy, grad).
    const LOGIT_BUDGET_BYTES: usize = 256 * 1024 * 1024;
    let bytes_per_token_logits = vocab_size.saturating_mul(3 * 4).max(12);
    let chunk_tokens = (LOGIT_BUDGET_BYTES / bytes_per_token_logits)
        .max(1)
        .min(total_valid_tokens);

    let w_elems = policy_w.len();
    let d_ref_w = sess.alloc_managed(w_elems * 4)?;
    let d_policy_w = sess.alloc_managed(w_elems * 4)?;
    let d_grad_w = sess.alloc_managed(w_elems * 4)?;
    let d_m = sess.alloc_managed(w_elems * 4)?;
    let d_v = sess.alloc_managed(w_elems * 4)?;
    let d_h_chunk = sess.alloc_managed(chunk_tokens * hidden_dim * 4)?;
    let d_tgts_chunk = sess.alloc_managed(chunk_tokens * 4)?;
    let d_advs_chunk = sess.alloc_managed(chunk_tokens * 4)?;
    let d_ref_logits = sess.alloc_managed(chunk_tokens * vocab_size * 4)?;
    let d_old_logps_chunk = sess.alloc_managed(chunk_tokens * 4)?;
    let d_policy_logits = sess.alloc_managed(chunk_tokens * vocab_size * 4)?;
    let d_grad_logits = sess.alloc_managed(chunk_tokens * vocab_size * 4)?;
    let d_row_metrics = sess.alloc_managed(chunk_tokens * 3 * 4)?;

    sess.upload_f32(d_ref_w, &ref_w)?;
    sess.upload_f32(d_policy_w, &policy_w)?;
    sess.upload_f32(d_m, &init_m)?;
    sess.upload_f32(d_v, &init_v)?;

    // Precompute frozen old-policy log-probabilities per chunk on GPU (only 4 bytes/token on host!).
    let mut host_old_logps = vec![0.0_f32; total_valid_tokens];
    for c_start in (0..total_valid_tokens).step_by(chunk_tokens) {
        let c_len = (total_valid_tokens - c_start).min(chunk_tokens);
        sess.upload_f32(
            d_h_chunk,
            &flat_h[c_start * hidden_dim..(c_start + c_len) * hidden_dim],
        )?;
        sess.upload_i32(d_tgts_chunk, &flat_tgts[c_start..c_start + c_len])?;
        sess.launch_matmul_f32(
            d_h_chunk,
            d_policy_w,
            0,
            d_policy_logits,
            c_len as u32,
            hidden_dim as u32,
            vocab_size as u32,
            false,
        )?;
        sess.launch_logp_scaled_bwd(
            d_policy_logits,
            d_tgts_chunk,
            0,
            d_old_logps_chunk,
            c_len as u32,
            vocab_size as u32,
            0.0,
        )?;
        sess.download_f32(
            d_old_logps_chunk,
            &mut host_old_logps[c_start..c_start + c_len],
        )?;
    }

    let inv_tok = 1.0_f32 / (total_valid_tokens as f32);
    let mut host_metrics = vec![0.0_f32; chunk_tokens * 3];
    let mut host_grad_w = vec![0.0_f32; w_elems];
    let mut last_kl = 0.0_f64;
    let mut last_loss = 0.0_f64;
    let mut last_clip_frac = 0.0_f64;
    let beta1 = 0.9_f32;
    let beta2 = 0.999_f32;
    let eps = 1e-8_f32;

    let t_steps = Instant::now();
    for _ in 0..steps {
        sess.zero_device_f32(d_grad_w, w_elems)?;
        let mut kl_sum = 0.0_f64;
        let mut loss_sum = 0.0_f64;
        let mut clip_sum = 0.0_f64;

        for c_start in (0..total_valid_tokens).step_by(chunk_tokens) {
            let c_len = (total_valid_tokens - c_start).min(chunk_tokens);
            sess.upload_f32(
                d_h_chunk,
                &flat_h[c_start * hidden_dim..(c_start + c_len) * hidden_dim],
            )?;
            sess.upload_i32(d_tgts_chunk, &flat_tgts[c_start..c_start + c_len])?;
            sess.upload_f32(d_advs_chunk, &flat_advs[c_start..c_start + c_len])?;
            sess.upload_f32(d_old_logps_chunk, &host_old_logps[c_start..c_start + c_len])?;

            sess.launch_matmul_f32(
                d_h_chunk,
                d_ref_w,
                0,
                d_ref_logits,
                c_len as u32,
                hidden_dim as u32,
                vocab_size as u32,
                false,
            )?;
            sess.launch_matmul_f32(
                d_h_chunk,
                d_policy_w,
                0,
                d_policy_logits,
                c_len as u32,
                hidden_dim as u32,
                vocab_size as u32,
                false,
            )?;
            sess.launch_grpo_kl_bwd(
                d_policy_logits,
                d_ref_logits,
                d_tgts_chunk,
                d_old_logps_chunk,
                d_advs_chunk,
                d_grad_logits,
                d_row_metrics,
                c_len as u32,
                vocab_size as u32,
                clip_delta as f32,
                beta_kl as f32,
                inv_tok,
            )?;
            sess.download_f32(d_row_metrics, &mut host_metrics[..c_len * 3])?;
            for row in host_metrics[..c_len * 3].chunks_exact(3) {
                kl_sum += f64::from(row[0]);
                loss_sum += f64::from(row[1]);
                clip_sum += f64::from(row[2]);
            }
            // Accumulate chunk gradient onto d_grad_w (`accumulate = true`).
            sess.launch_matmul_tn_f32(
                d_h_chunk,
                d_grad_logits,
                d_grad_w,
                c_len as u32,
                hidden_dim as u32,
                vocab_size as u32,
                true,
            )?;
        }

        if !kl_sum.is_finite() || !loss_sum.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite CUDA GRPO objective or KL (N09 aborted)",
            ));
        }

        sess.download_f32(d_grad_w, &mut host_grad_w)?;
        if host_grad_w.iter().any(|g| !g.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite gradient in CUDA GRPO step (N09 aborted)",
            ));
        }

        global_step += 1;
        let t_i = global_step as i32;
        let inv_bc1 = 1.0_f32 / (1.0_f32 - beta1.powi(t_i));
        let inv_bc2 = 1.0_f32 / (1.0_f32 - beta2.powi(t_i));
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
            1.0,
        )?;
        last_kl = kl_sum / (total_valid_tokens as f64);
        last_loss = loss_sum / (total_valid_tokens as f64);
        last_clip_frac = clip_sum / (total_valid_tokens as f64);
    }
    let step_ms = t_steps.elapsed().as_secs_f64() * 1000.0 / (steps as f64);
    let peak_vram_alloc_bytes = sess.allocated_vram_bytes();

    sess.download_f32(d_policy_w, &mut policy_w)?;
    sess.download_f32(d_m, &mut init_m)?;
    sess.download_f32(d_v, &mut init_v)?;
    let delta = l2_diff(&ref_w, &policy_w);
    let policy_version = 1_u64 + global_step;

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
            schema_version: 3,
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
        ckpt.save_atomic_with_binding(sp, &binding)?;
    }

    Ok(format!(
        "tv-train grpo: mode=real-grpo-model requested_backend=cuda actual_backend=cuda model={} base_sha256={} updated=true skipped_reason=none policy_version={policy_version} valid_groups={} quarantined_groups={} eligible={} invalid={} tokens={total_valid_tokens} chunk_tokens={chunk_tokens} start_step={start_step} steps_executed={steps} end_step={global_step} trainable_scope=lm_head_only trainable_params={w_elems} forward_dev=cpu_backbone+gpu_head bwd_dev=gpu opt_dev=gpu peak_vram_alloc_bytes={peak_vram_alloc_bytes} step_ms={step_ms:.2} clip_frac={last_clip_frac:.4} mean_kl={last_kl:.6} loss={last_loss:.6} param_l2_delta={delta:.6}",
        model_id,
        &receipt.base_sha256[..12],
        verified.valid_groups,
        verified.quarantined_groups,
        rewards.iter().filter(|r| r.evidence_valid).count(),
        verified.invalid_records.max(quarantined_invalid),
    ))
}

#[allow(clippy::too_many_arguments)]
#[cfg(not(feature = "cuda"))]
pub fn run_cuda_model_backed_grpo(
    _model_dir: &Path,
    _dataset_path: &Path,
    _evidences: &[EvidenceRecord],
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
    Err(CoreError::Config(
        "CUDA GRPO training requested, but binary was built without `--features cuda`",
    ))
}

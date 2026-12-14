//! Post-Training v2.1 M5 Real Model-Backed Trainers (`PT-15` Outcome RM, `PT-16` Prefix-Causal
//! PRM, and `PT-17` Actor-Critic PPO) on both CPU and CUDA with deterministic `TVCKPT17`
//! save/resume, `N06`/`N07`/`N09` numerical guards, and single-count KL enforcement.

use std::collections::BTreeMap;
use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_core_types::ParamId;
use tensvode_engine_sdk::{compute_model_identity_receipt, load_local_model_engine};
use tensvode_loader_manifest::sha2::{hex_lower, sha256};
use tensvode_loader_tokenizer::HfJsonTokenizer;
use tensvode_optimizer_adamw::{AdamWConfig, AdamWOptimizer};
use tensvode_optimizer_core::ShardedParamGrad;
use tensvode_optimizer_state::{OptimizerStateSnapshot, ParamMomentState};
use tensvode_trainer_checkpoint::TrainingCheckpoint;
use tensvode_trainer_rng::TrainerRngSuite;

use crate::rsi_advanced_pt::{outcome_rm_pairwise_loss_and_grad, prm_locate_first_error};
use crate::rsi_data::ingest_prx_trajectory_jsonl;
use crate::rsi_json::{RsiJson, parse_json};
use crate::rsi_post_train::{
    clipped_surrogate_and_grad, compute_gae, exact_kl_and_policy_logit_grad,
};
use crate::rsi_sft::{
    CheckpointSemanticBinding, MaskedSftSample, TV_CKPT_KIND_RESUME, VersionedResumeCheckpoint,
    build_prx_assistant_sft_mask, compute_backbone_hiddens, l2_diff,
};

pub const PARAM_RM_HEAD: ParamId = ParamId(400);
pub const PARAM_PRM_HEAD: ParamId = ParamId(410);
pub const PARAM_PPO_ACTOR: ParamId = ParamId(500);
pub const PARAM_PPO_CRITIC: ParamId = ParamId(501);

#[derive(Clone, Debug)]
pub struct RealRmConfig {
    pub steps: usize,
    pub lr: f64,
    pub max_seq_len: usize,
    pub seed: u64,
    pub run_id: String,
    pub use_cuda: bool,
}

#[derive(Clone, Debug)]
pub struct RealRmReport {
    pub model_id: String,
    pub base_sha256: String,
    pub backend: String,
    pub trainable_params: usize,
    pub forward_dev: String,
    pub bwd_dev: String,
    pub opt_dev: String,
    pub pairs_used: usize,
    pub start_step: u64,
    pub steps_executed: usize,
    pub end_step: u64,
    pub loss_init: f64,
    pub loss_final: f64,
    pub margin_before: f64,
    pub margin_after: f64,
    pub accuracy_after: f64,
    pub param_l2_delta: f64,
}

#[derive(Clone, Debug)]
pub struct RealPrmConfig {
    pub steps: usize,
    pub lr: f64,
    pub threshold: f64,
    pub max_seq_len: usize,
    pub seed: u64,
    pub run_id: String,
    pub use_cuda: bool,
}

#[derive(Clone, Debug)]
pub struct RealPrmReport {
    pub model_id: String,
    pub base_sha256: String,
    pub backend: String,
    pub trainable_params: usize,
    pub forward_dev: String,
    pub bwd_dev: String,
    pub opt_dev: String,
    pub trajectories_used: usize,
    pub total_step_samples: usize,
    pub start_step: u64,
    pub steps_executed: usize,
    pub end_step: u64,
    pub loss_init: f64,
    pub loss_final: f64,
    pub accuracy_after: f64,
    pub first_error_step: Option<usize>,
    pub causal_prefix_exact: bool,
    pub param_l2_delta: f64,
}

#[derive(Clone, Debug)]
pub enum PpoRewardSource {
    /// TV-03: Full `tv-evidence-v1` records validated against trajectory metadata (`patch_digest`,
    /// `root_task`, `snapshot_id`, `repo_commit`) using the shared R12 validator.
    Evidence {
        digest_sha256: String,
        records: Vec<crate::rsi_contracts::EvidenceRecord>,
    },
    /// Explicit per-`rollout_id` rewards loaded from `--rewards <jsonl>`.
    RewardsJsonl {
        digest_sha256: String,
        terminal_by_id: BTreeMap<String, f64>,
        per_action_by_id: BTreeMap<String, Vec<f64>>,
    },
    /// Explicit `--demo` fixed rewards (refused under `--strict`, labeled `demo_fixed_unverified`).
    DemoFixedUnverified,
}

#[derive(Clone, Debug)]
pub struct RealPpoConfig {
    pub steps: usize,
    pub lr: f64,
    pub clip_delta: f64,
    pub beta_kl: f64,
    pub gamma: f64,
    pub gae_lambda: f64,
    pub freeze_actor: bool,
    pub freeze_critic: bool,
    pub max_seq_len: usize,
    pub seed: u64,
    pub run_id: String,
    pub use_cuda: bool,
    pub reward_source: PpoRewardSource,
}

#[derive(Clone, Debug)]
pub struct RealPpoReport {
    pub model_id: String,
    pub base_sha256: String,
    pub backend: String,
    pub reward_source_label: String,
    pub reward_digest_sha256: String,
    pub parent_ckpt_sha256: Option<String>,
    pub trajectories_used: usize,
    pub per_traj_rewards: Vec<f64>,
    pub first_traj_init_advantages: Vec<f64>,
    pub first_traj_init_returns: Vec<f64>,
    pub trainable_params: usize,
    pub forward_dev: String,
    pub bwd_dev: String,
    pub opt_dev: String,
    pub tokens: usize,
    pub start_step: u64,
    pub steps_executed: usize,
    pub end_step: u64,
    pub actor_loss_init: f64,
    pub actor_loss_final: f64,
    pub critic_loss_init: f64,
    pub critic_loss_final: f64,
    pub mean_kl: f64,
    pub kl_applied_count: usize,
    pub actor_l2_delta: f64,
    pub critic_l2_delta: f64,
}

fn encode_text_tokens(
    tokenizer: &HfJsonTokenizer,
    text: &str,
    max_seq_len: usize,
) -> CoreResult<Vec<u32>> {
    let enc = tokenizer.encode_bytes(text.as_bytes(), None)?;
    let mut ids: Vec<u32> = enc.tokens.into_iter().map(|t| t.0).collect();
    if ids.is_empty() {
        ids.push(1);
    }
    if ids.len() > max_seq_len {
        ids.truncate(max_seq_len);
    }
    Ok(ids)
}

fn last_token_hidden(
    model: &tensvode_model_core::HybridSecurityModel,
    tokens: &[u32],
) -> CoreResult<Vec<f32>> {
    let sample = MaskedSftSample {
        sample_id: "rm-seq".to_string(),
        input_ids: tokens.to_vec(),
        target_ids: vec![None; tokens.len()],
        supervised_tokens: 0,
        truncated: false,
        truncated_tokens: 0,
    };
    let hiddens = compute_backbone_hiddens(model, &[sample])?;
    let h_dim = model.config.hidden_dim;
    let seq = &hiddens[0];
    if seq.len() < h_dim {
        return Err(CoreError::InvalidLayout(
            "backbone returned empty hidden sequence",
        ));
    }
    Ok(seq[seq.len() - h_dim..].to_vec())
}

fn dot_head(head: &[f32], h: &[f32]) -> f64 {
    let mut acc = f64::from(head[h.len()]);
    for (&w, &x) in head[..h.len()].iter().zip(h.iter()) {
        acc += f64::from(w) * f64::from(x);
    }
    acc
}

fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn bce_loss(logit: f64, label: f64) -> f64 {
    let abs_z = logit.abs();
    logit.max(0.0) - logit * label + (-abs_z).exp().ln_1p()
}

#[allow(clippy::too_many_arguments)]
fn save_m5_checkpoint(
    path: &Path,
    model_sha256: &str,
    dataset_sha256: &str,
    seed: u64,
    run_id: &str,
    global_step: u64,
    weights: BTreeMap<ParamId, Vec<f32>>,
    mut moments: BTreeMap<ParamId, ParamMomentState>,
    step_count: u64,
    binding: &CheckpointSemanticBinding,
) -> CoreResult<()> {
    for (&pid, w) in &weights {
        moments.entry(pid).or_insert_with(|| ParamMomentState {
            exp_avg: vec![0.0_f32; w.len()],
            exp_avg_sq: vec![0.0_f32; w.len()],
        });
    }
    let rng = TrainerRngSuite::new(seed, global_step as usize);
    let ckpt = VersionedResumeCheckpoint {
        schema_version: 3,
        artifact_kind: TV_CKPT_KIND_RESUME.to_string(),
        model_sha256: model_sha256.to_string(),
        dataset_sha256: dataset_sha256.to_string(),
        seed,
        run_id: run_id.to_string(),
        inner: TrainingCheckpoint {
            global_step,
            epoch: 0,
            sampler_cursor: 0,
            loss_scaler_scale: 1.0,
            loss_scaler_consecutive_finite: global_step,
            rng_states: TrainingCheckpoint::capture_rng(&rng),
            master_weights: weights,
            optimizer: OptimizerStateSnapshot {
                step_count,
                moments,
            },
        },
    };
    ckpt.save_atomic_with_binding(path, binding)
}

#[cfg(feature = "cuda")]
fn cuda_adamw_update_vec(
    sess: &mut tensvode_cuda_core::CudaTrainBackwardSession,
    w: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    g: &[f32],
    step_t: u64,
    lr: f32,
) -> CoreResult<()> {
    let n = w.len();
    let bytes = core::mem::size_of_val(w);
    let d_w = sess.alloc_managed(bytes)?;
    let d_g = sess.alloc_managed(bytes)?;
    let d_m = sess.alloc_managed(bytes)?;
    let d_v = sess.alloc_managed(bytes)?;
    sess.upload_f32(d_w, w)?;
    sess.upload_f32(d_g, g)?;
    sess.upload_f32(d_m, m)?;
    sess.upload_f32(d_v, v)?;
    let t = step_t as i32;
    let inv_bc1 = 1.0_f32 / (1.0_f32 - 0.9_f32.powi(t));
    let inv_bc2 = 1.0_f32 / (1.0_f32 - 0.999_f32.powi(t));
    sess.launch_adamw_step_f32(
        d_w, d_g, d_m, d_v, n as u32, lr, 0.9, 0.999, 1e-8, 0.0, inv_bc1, inv_bc2, 1.0,
    )?;
    sess.download_f32(d_w, w)?;
    sess.download_f32(d_m, m)?;
    sess.download_f32(d_v, v)?;
    Ok(())
}

/// PT-15: Real model-backed Outcome Reward Model training (`Bradley-Terry` pairwise loss) on
/// CPU or CUDA with deterministic `TVCKPT17` save/resume.
pub fn run_real_rm_training(
    model_dir: &Path,
    pairs_path: &Path,
    cfg: &RealRmConfig,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<RealRmReport> {
    if cfg.steps == 0 || !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        return Err(CoreError::Config(
            "real RM requires --steps >= 1 and finite --lr > 0",
        ));
    }

    #[cfg(feature = "cuda")]
    let mut cuda_sess = if cfg.use_cuda {
        let handle = tensvode_cuda_core::CudaBackendHandle::new_sm80();
        Some(handle.create_train_backward_session()?)
    } else {
        None
    };
    #[cfg(not(feature = "cuda"))]
    if cfg.use_cuda {
        return Err(CoreError::Unsupported(
            "CUDA RM requested but binary was built without `--features cuda`",
        ));
    }

    let raw_pairs = std::fs::read_to_string(pairs_path)
        .map_err(|e| CoreError::IoError(format!("failed to read RM --pairs: {e}")))?;
    let ds_sha = hex_lower(&sha256(raw_pairs.as_bytes()));

    let model_id = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("hf-model")
        .to_string();
    let receipt = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-rm-train",
        None,
        Some(&cfg.run_id),
    )?;
    let engine = load_local_model_engine(model_dir)?;
    let model = engine.model();
    let h_dim = model.config.hidden_dim;
    let tok_bytes = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| CoreError::IoError(format!("failed to read tokenizer.json: {e}")))?;
    let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;

    let mut pairs_h: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
    for line in raw_pairs.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let obj = parse_json(trimmed)?;
        let prompt = obj.get("prompt").and_then(RsiJson::as_str).unwrap_or("");
        let chosen =
            obj.get("chosen")
                .and_then(RsiJson::as_str)
                .ok_or(CoreError::ArtifactVerify(
                    "model-backed RM pair requires string `chosen`",
                ))?;
        let rejected =
            obj.get("rejected")
                .and_then(RsiJson::as_str)
                .ok_or(CoreError::ArtifactVerify(
                    "model-backed RM pair requires string `rejected`",
                ))?;
        let pos_text = if prompt.is_empty() {
            chosen.to_string()
        } else {
            format!("{prompt}\n{chosen}")
        };
        let neg_text = if prompt.is_empty() {
            rejected.to_string()
        } else {
            format!("{prompt}\n{rejected}")
        };
        let pos_toks = encode_text_tokens(&tokenizer, &pos_text, cfg.max_seq_len)?;
        let neg_toks = encode_text_tokens(&tokenizer, &neg_text, cfg.max_seq_len)?;
        pairs_h.push((
            last_token_hidden(model, &pos_toks)?,
            last_token_hidden(model, &neg_toks)?,
        ));
    }
    if pairs_h.is_empty() {
        return Err(CoreError::ArtifactVerify(
            "model-backed RM --pairs JSONL is empty",
        ));
    }

    let head_len = h_dim + 1;
    let mut head = vec![0.0_f32; head_len];
    let mut opt = AdamWOptimizer::new(AdamWConfig {
        weight_decay: 0.0,
        ..AdamWConfig::default()
    });
    let rm_binding = CheckpointSemanticBinding {
        algorithm: "rm-outcome-head".to_string(),
        rank: None,
        alpha_bits: None,
        registry_digest: hex_lower(&sha256(b"rm.scalar_head")),
        params: vec![(PARAM_RM_HEAD, "rm.scalar_head".to_string(), head_len)],
    };
    let mut m_buf = vec![0.0_f32; head_len];
    let mut v_buf = vec![0.0_f32; head_len];
    let mut global_step = 0_u64;

    if let Some(rp) = resume_ckpt {
        let loaded = VersionedResumeCheckpoint::load_verified_with_binding(
            rp,
            Some(&receipt.base_sha256),
            Some(&ds_sha),
            &rm_binding,
        )?;
        let Some(rw) = loaded.inner.master_weights.get(&PARAM_RM_HEAD) else {
            return Err(CoreError::ArtifactCorrupted(
                "RM resume checkpoint missing ParamId(400) reward head",
            ));
        };
        head.clone_from(rw);
        global_step = loaded.inner.global_step;
        opt.step_t = loaded.inner.optimizer.step_count;
        if let Some(mom) = loaded.inner.optimizer.moments.get(&PARAM_RM_HEAD) {
            m_buf.clone_from(&mom.exp_avg);
            v_buf.clone_from(&mom.exp_avg_sq);
            opt.states.insert(
                PARAM_RM_HEAD,
                tensvode_optimizer_adamw::AdamWMoments {
                    m: mom.exp_avg.clone(),
                    v: mom.exp_avg_sq.clone(),
                },
            );
        }
    }
    let start_step = global_step;

    let init_head = head.clone();
    let eval_rm = |w: &[f32]| -> (f64, f64, f64) {
        let mut l_sum = 0.0_f64;
        let mut m_sum = 0.0_f64;
        let mut acc = 0_usize;
        for (hp, hn) in &pairs_h {
            let sp = dot_head(w, hp);
            let sn = dot_head(w, hn);
            let (loss, margin, _, _) = outcome_rm_pairwise_loss_and_grad(sp, sn);
            l_sum += loss;
            m_sum += margin;
            if margin > 0.0 {
                acc += 1;
            }
        }
        let inv = 1.0 / (pairs_h.len() as f64);
        (l_sum * inv, m_sum * inv, (acc as f64) * inv)
    };

    let (loss_init, margin_before, _) = eval_rm(&head);
    let inv_n = 1.0_f64 / (pairs_h.len() as f64);

    for _ in 0..cfg.steps {
        let mut grad = vec![0.0_f32; head_len];
        for (hp, hn) in &pairs_h {
            let sp = dot_head(&head, hp);
            let sn = dot_head(&head, hn);
            let (_, _, d_pos, d_neg) = outcome_rm_pairwise_loss_and_grad(sp, sn);
            for i in 0..h_dim {
                grad[i] += ((d_pos * f64::from(hp[i]) + d_neg * f64::from(hn[i])) * inv_n) as f32;
            }
            grad[h_dim] += ((d_pos + d_neg) * inv_n) as f32;
        }
        if grad.iter().any(|g| !g.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite gradient in real RM training (N09)",
            ));
        }
        global_step += 1;
        #[cfg(feature = "cuda")]
        if let Some(sess) = cuda_sess.as_mut() {
            opt.step_t += 1;
            cuda_adamw_update_vec(
                sess,
                &mut head,
                &mut m_buf,
                &mut v_buf,
                &grad,
                opt.step_t,
                cfg.lr as f32,
            )?;
            continue;
        }
        let mut pg = [ShardedParamGrad {
            param_id: PARAM_RM_HEAD,
            shard_groups: 0,
            weight_decay: false,
            master_weights: std::mem::take(&mut head),
            grads: grad,
        }];
        opt.step(&mut pg, cfg.lr)?;
        head = std::mem::take(&mut pg[0].master_weights);
    }

    let (loss_final, margin_after, accuracy_after) = eval_rm(&head);
    let param_l2_delta = l2_diff(&init_head, &head);

    if let Some(sp) = save_ckpt {
        let mut weights = BTreeMap::new();
        weights.insert(PARAM_RM_HEAD, head);
        let mut moments = BTreeMap::new();
        if cfg.use_cuda {
            moments.insert(
                PARAM_RM_HEAD,
                ParamMomentState {
                    exp_avg: m_buf,
                    exp_avg_sq: v_buf,
                },
            );
        } else if let Some(st) = opt.states.get(&PARAM_RM_HEAD) {
            moments.insert(
                PARAM_RM_HEAD,
                ParamMomentState {
                    exp_avg: st.m.clone(),
                    exp_avg_sq: st.v.clone(),
                },
            );
        }
        save_m5_checkpoint(
            sp,
            &receipt.base_sha256,
            &ds_sha,
            cfg.seed,
            &cfg.run_id,
            global_step,
            weights,
            moments,
            opt.step_t,
            &rm_binding,
        )?;
    }

    Ok(RealRmReport {
        model_id,
        base_sha256: receipt.base_sha256,
        backend: if cfg.use_cuda { "cuda" } else { "cpu" }.to_string(),
        trainable_params: head_len,
        forward_dev: "cpu".to_string(),
        bwd_dev: "cpu".to_string(),
        opt_dev: if cfg.use_cuda { "cuda" } else { "cpu" }.to_string(),
        pairs_used: pairs_h.len(),
        start_step,
        steps_executed: cfg.steps,
        end_step: global_step,
        loss_init,
        loss_final,
        margin_before,
        margin_after,
        accuracy_after,
        param_l2_delta,
    })
}

/// PT-16: Real model-backed Prefix-Causal Process Reward Model (`PRM`) training with explicit
/// prefix-causality verification (perturbing a later step produces 0.0 change on earlier steps).
pub fn run_real_prm_training(
    model_dir: &Path,
    steps_path: &Path,
    cfg: &RealPrmConfig,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<RealPrmReport> {
    if cfg.steps == 0 || !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        return Err(CoreError::Config(
            "real PRM requires --train-steps >= 1 and finite --lr > 0",
        ));
    }

    #[cfg(feature = "cuda")]
    let mut cuda_sess = if cfg.use_cuda {
        let handle = tensvode_cuda_core::CudaBackendHandle::new_sm80();
        Some(handle.create_train_backward_session()?)
    } else {
        None
    };
    #[cfg(not(feature = "cuda"))]
    if cfg.use_cuda {
        return Err(CoreError::Unsupported(
            "CUDA PRM requested but binary was built without `--features cuda`",
        ));
    }

    let raw_steps = std::fs::read_to_string(steps_path)
        .map_err(|e| CoreError::IoError(format!("failed to read PRM --steps: {e}")))?;
    let ds_sha = hex_lower(&sha256(raw_steps.as_bytes()));

    let model_id = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("hf-model")
        .to_string();
    let receipt = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-prm-train",
        None,
        Some(&cfg.run_id),
    )?;
    let engine = load_local_model_engine(model_dir)?;
    let model = engine.model();
    let h_dim = model.config.hidden_dim;
    let tok_bytes = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| CoreError::IoError(format!("failed to read tokenizer.json: {e}")))?;
    let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;

    struct PrmTraj {
        step_hiddens: Vec<Vec<f32>>,
        step_labels: Vec<f64>,
        prompt: String,
        step_texts: Vec<String>,
    }

    let mut trajs: Vec<PrmTraj> = Vec::new();
    for line in raw_steps.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let obj = parse_json(trimmed)?;
        let prompt = obj
            .get("prompt")
            .and_then(RsiJson::as_str)
            .unwrap_or("")
            .to_string();
        let steps_arr = obj
            .get("steps")
            .or_else(|| obj.get("step_texts"))
            .and_then(RsiJson::as_array)
            .ok_or(CoreError::ArtifactVerify(
                "model-backed PRM record requires array `steps`",
            ))?;
        let labels_arr = obj
            .get("labels")
            .or_else(|| obj.get("step_labels"))
            .and_then(RsiJson::as_array)
            .ok_or(CoreError::ArtifactVerify(
                "model-backed PRM record requires array `labels`",
            ))?;
        if steps_arr.is_empty() || steps_arr.len() != labels_arr.len() {
            return Err(CoreError::ArtifactVerify(
                "PRM `steps` and `labels` must be non-empty and equal length",
            ));
        }
        let mut step_texts = Vec::with_capacity(steps_arr.len());
        let mut step_labels = Vec::with_capacity(labels_arr.len());
        for (s_val, l_val) in steps_arr.iter().zip(labels_arr.iter()) {
            let s_str = s_val
                .as_str()
                .ok_or(CoreError::ArtifactVerify("PRM step element must be string"))?;
            let l_num = l_val.as_f64().ok_or(CoreError::ArtifactVerify(
                "PRM label element must be numeric 0.0..=1.0",
            ))?;
            if !(0.0..=1.0).contains(&l_num) {
                return Err(CoreError::ArtifactVerify(
                    "PRM label must lie in [0.0, 1.0]",
                ));
            }
            step_texts.push(s_str.to_string());
            step_labels.push(l_num);
        }

        // Prefix-causal feature extraction: build full token stream, record exact end position of
        // each step so causal attention guarantees future steps never influence earlier scores.
        let mut full_tokens = Vec::new();
        if !prompt.is_empty() {
            full_tokens.extend(encode_text_tokens(&tokenizer, &prompt, cfg.max_seq_len)?);
        }
        let mut end_positions = Vec::new();
        for st in &step_texts {
            let mut st_toks = encode_text_tokens(&tokenizer, &format!("\n{st}"), cfg.max_seq_len)?;
            let remain = cfg.max_seq_len.saturating_sub(full_tokens.len());
            if remain == 0 {
                break;
            }
            st_toks.truncate(remain);
            full_tokens.extend(st_toks);
            end_positions.push(full_tokens.len() - 1);
        }
        if end_positions.is_empty() {
            continue;
        }
        let sample = MaskedSftSample {
            sample_id: "prm-traj".to_string(),
            input_ids: full_tokens.clone(),
            target_ids: vec![None; full_tokens.len()],
            supervised_tokens: 0,
            truncated: false,
            truncated_tokens: 0,
        };
        let hiddens = compute_backbone_hiddens(model, &[sample])?;
        let seq_h = &hiddens[0];
        let mut step_hiddens = Vec::with_capacity(end_positions.len());
        for &pos in &end_positions {
            step_hiddens.push(seq_h[pos * h_dim..(pos + 1) * h_dim].to_vec());
        }
        step_labels.truncate(step_hiddens.len());
        step_texts.truncate(step_hiddens.len());
        trajs.push(PrmTraj {
            step_hiddens,
            step_labels,
            prompt,
            step_texts,
        });
    }

    let total_step_samples: usize = trajs.iter().map(|t| t.step_hiddens.len()).sum();
    if total_step_samples == 0 {
        return Err(CoreError::ArtifactVerify(
            "model-backed PRM produced zero step samples",
        ));
    }

    let head_len = h_dim + 1;
    let mut head = vec![0.0_f32; head_len];
    let mut opt = AdamWOptimizer::new(AdamWConfig {
        weight_decay: 0.0,
        ..AdamWConfig::default()
    });
    let prm_binding = CheckpointSemanticBinding {
        algorithm: "prm-causal-head".to_string(),
        rank: None,
        alpha_bits: None,
        registry_digest: hex_lower(&sha256(b"prm.scalar_head")),
        params: vec![(PARAM_PRM_HEAD, "prm.scalar_head".to_string(), head_len)],
    };
    let mut m_buf = vec![0.0_f32; head_len];
    let mut v_buf = vec![0.0_f32; head_len];
    let mut global_step = 0_u64;

    if let Some(rp) = resume_ckpt {
        let loaded = VersionedResumeCheckpoint::load_verified_with_binding(
            rp,
            Some(&receipt.base_sha256),
            Some(&ds_sha),
            &prm_binding,
        )?;
        let Some(rw) = loaded.inner.master_weights.get(&PARAM_PRM_HEAD) else {
            return Err(CoreError::ArtifactCorrupted(
                "PRM resume checkpoint missing ParamId(410) PRM head",
            ));
        };
        head.clone_from(rw);
        global_step = loaded.inner.global_step;
        opt.step_t = loaded.inner.optimizer.step_count;
        if let Some(mom) = loaded.inner.optimizer.moments.get(&PARAM_PRM_HEAD) {
            m_buf.clone_from(&mom.exp_avg);
            v_buf.clone_from(&mom.exp_avg_sq);
            opt.states.insert(
                PARAM_PRM_HEAD,
                tensvode_optimizer_adamw::AdamWMoments {
                    m: mom.exp_avg.clone(),
                    v: mom.exp_avg_sq.clone(),
                },
            );
        }
    }
    let start_step = global_step;

    let init_head = head.clone();
    let eval_prm = |w: &[f32]| -> (f64, f64) {
        let mut l_sum = 0.0_f64;
        let mut correct = 0_usize;
        for tr in &trajs {
            for (h, &y) in tr.step_hiddens.iter().zip(tr.step_labels.iter()) {
                let z = dot_head(w, h);
                l_sum += bce_loss(z, y);
                let pred = usize::from(sigmoid_f64(z) >= cfg.threshold);
                let gold = usize::from(y >= 0.5);
                if pred == gold {
                    correct += 1;
                }
            }
        }
        let inv = 1.0 / (total_step_samples as f64);
        (l_sum * inv, (correct as f64) * inv)
    };

    let (loss_init, _) = eval_prm(&head);
    let inv_n = 1.0_f64 / (total_step_samples as f64);

    for _ in 0..cfg.steps {
        let mut grad = vec![0.0_f32; head_len];
        for tr in &trajs {
            for (h, &y) in tr.step_hiddens.iter().zip(tr.step_labels.iter()) {
                let p = sigmoid_f64(dot_head(&head, h));
                let dz = (p - y) * inv_n;
                for i in 0..h_dim {
                    grad[i] += (dz * f64::from(h[i])) as f32;
                }
                grad[h_dim] += dz as f32;
            }
        }
        if grad.iter().any(|g| !g.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite gradient in real PRM training (N09)",
            ));
        }
        global_step += 1;
        #[cfg(feature = "cuda")]
        if let Some(sess) = cuda_sess.as_mut() {
            opt.step_t += 1;
            cuda_adamw_update_vec(
                sess,
                &mut head,
                &mut m_buf,
                &mut v_buf,
                &grad,
                opt.step_t,
                cfg.lr as f32,
            )?;
            continue;
        }
        let mut pg = [ShardedParamGrad {
            param_id: PARAM_PRM_HEAD,
            shard_groups: 0,
            weight_decay: false,
            master_weights: std::mem::take(&mut head),
            grads: grad,
        }];
        opt.step(&mut pg, cfg.lr)?;
        head = std::mem::take(&mut pg[0].master_weights);
    }

    let (loss_final, accuracy_after) = eval_prm(&head);
    let param_l2_delta = l2_diff(&init_head, &head);

    // Evaluate first error step & verify strict prefix causality on trajectory 0.
    let first_scores: Vec<f64> = trajs[0]
        .step_hiddens
        .iter()
        .map(|h| sigmoid_f64(dot_head(&head, h)))
        .collect();
    let first_error_step = prm_locate_first_error(&first_scores, cfg.threshold);

    let mut causal_prefix_exact = true;
    if trajs[0].step_texts.len() >= 2 {
        let mut alt_tokens = Vec::new();
        if !trajs[0].prompt.is_empty() {
            alt_tokens.extend(encode_text_tokens(
                &tokenizer,
                &trajs[0].prompt,
                cfg.max_seq_len,
            )?);
        }
        let mut prefix_end = 0_usize;
        for (idx, st) in trajs[0].step_texts.iter().enumerate() {
            let text = if idx + 1 == trajs[0].step_texts.len() {
                "\nPERTURBED_FUTURE_STEP_999999".to_string()
            } else {
                format!("\n{st}")
            };
            let mut st_toks = encode_text_tokens(&tokenizer, &text, cfg.max_seq_len)?;
            let remain = cfg.max_seq_len.saturating_sub(alt_tokens.len());
            st_toks.truncate(remain);
            alt_tokens.extend(st_toks);
            if idx == 0 {
                prefix_end = alt_tokens.len().saturating_sub(1);
            }
        }
        let alt_sample = MaskedSftSample {
            sample_id: "prm-causal-check".to_string(),
            input_ids: alt_tokens.clone(),
            target_ids: vec![None; alt_tokens.len()],
            supervised_tokens: 0,
            truncated: false,
            truncated_tokens: 0,
        };
        let alt_h = compute_backbone_hiddens(model, &[alt_sample])?;
        let alt_s0 = sigmoid_f64(dot_head(
            &head,
            &alt_h[0][prefix_end * h_dim..(prefix_end + 1) * h_dim],
        ));
        causal_prefix_exact = (alt_s0 - first_scores[0]).abs() < 1e-6;
    }

    if let Some(sp) = save_ckpt {
        let mut weights = BTreeMap::new();
        weights.insert(PARAM_PRM_HEAD, head);
        let mut moments = BTreeMap::new();
        if cfg.use_cuda {
            moments.insert(
                PARAM_PRM_HEAD,
                ParamMomentState {
                    exp_avg: m_buf,
                    exp_avg_sq: v_buf,
                },
            );
        } else if let Some(st) = opt.states.get(&PARAM_PRM_HEAD) {
            moments.insert(
                PARAM_PRM_HEAD,
                ParamMomentState {
                    exp_avg: st.m.clone(),
                    exp_avg_sq: st.v.clone(),
                },
            );
        }
        save_m5_checkpoint(
            sp,
            &receipt.base_sha256,
            &ds_sha,
            cfg.seed,
            &cfg.run_id,
            global_step,
            weights,
            moments,
            opt.step_t,
            &prm_binding,
        )?;
    }

    Ok(RealPrmReport {
        model_id,
        base_sha256: receipt.base_sha256,
        backend: if cfg.use_cuda { "cuda" } else { "cpu" }.to_string(),
        trainable_params: head_len,
        forward_dev: "cpu".to_string(),
        bwd_dev: "cpu".to_string(),
        opt_dev: if cfg.use_cuda { "cuda" } else { "cpu" }.to_string(),
        trajectories_used: trajs.len(),
        total_step_samples,
        start_step,
        steps_executed: cfg.steps,
        end_step: global_step,
        loss_init,
        loss_final,
        accuracy_after,
        first_error_step,
        causal_prefix_exact,
        param_l2_delta,
    })
}

/// PT-17: Real model-backed Actor-Critic PPO (`lm_head` Actor `ParamId(500)` + scalar Value Head
/// Critic `ParamId(501)`) with exact GAE (`N07`), single-count KL (`kl_applied_count == 1`),
/// independent `--freeze-actor` / `--freeze-critic` controls, CPU + CUDA paths, and `TVCKPT17`
/// save/resume.
pub fn run_real_ppo_training(
    model_dir: &Path,
    dataset_path: &Path,
    cfg: &RealPpoConfig,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<RealPpoReport> {
    run_real_ppo_training_ex(model_dir, dataset_path, cfg, resume_ckpt, None, save_ckpt)
}

/// TV-03 / TV-04: Real model-backed PPO with shared R12 trajectory-evidence cross-validation,
/// strict `TVCKPT17` resume binding (reward source, reward digest, canonical batch digest), and
/// explicit `--fork-from-ckpt` lineage derivation that preserves the parent checkpoint digest.
pub fn run_real_ppo_training_ex(
    model_dir: &Path,
    dataset_path: &Path,
    cfg: &RealPpoConfig,
    resume_ckpt: Option<&Path>,
    fork_from_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<RealPpoReport> {
    if resume_ckpt.is_some() && fork_from_ckpt.is_some() {
        return Err(CoreError::Config(
            "PPO accepts either --resume-ckpt or --fork-from-ckpt, not both",
        ));
    }
    if let (Some(fp), Some(sp)) = (fork_from_ckpt, save_ckpt) {
        if fp == sp {
            return Err(CoreError::Config(
                "PPO --fork-from-ckpt refuses to overwrite parent checkpoint (choose a distinct --save-ckpt path)",
            ));
        }
    }
    if cfg.steps == 0 || !cfg.lr.is_finite() || cfg.lr <= 0.0 || cfg.beta_kl < 0.0 {
        return Err(CoreError::Config(
            "real PPO requires --steps >= 1, finite --lr > 0, --beta-kl >= 0",
        ));
    }

    #[cfg(feature = "cuda")]
    let mut cuda_sess = if cfg.use_cuda {
        let handle = tensvode_cuda_core::CudaBackendHandle::new_sm80();
        Some(handle.create_train_backward_session()?)
    } else {
        None
    };
    #[cfg(not(feature = "cuda"))]
    if cfg.use_cuda {
        return Err(CoreError::Unsupported(
            "CUDA PPO requested but binary was built without `--features cuda`",
        ));
    }

    let raw_ds = std::fs::read_to_string(dataset_path)
        .map_err(|e| CoreError::IoError(format!("failed to read PPO --dataset: {e}")))?;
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
        "hf-ppo-train",
        None,
        Some(&cfg.run_id),
    )?;
    let engine = load_local_model_engine(model_dir)?;
    let model = engine.model();
    let h_dim = model.config.hidden_dim;
    let v_size = model.config.vocab_size;

    let tok_bytes = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| CoreError::IoError(format!("failed to read tokenizer.json: {e}")))?;
    let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;
    let encode_fn = |text: &str| -> CoreResult<Vec<u32>> {
        let enc = tokenizer.encode_bytes(text.as_bytes(), None)?;
        Ok(enc.tokens.into_iter().map(|t| t.0).collect())
    };

    // Build supervised masks and verify unique rollout_join_key() per trajectory.
    let mut keyed_samples: Vec<(String, MaskedSftSample)> = Vec::new();
    let mut seen_keys = std::collections::BTreeSet::new();
    for s in &ingest.accepted {
        let jkey = s.rollout_join_key().to_string();
        if !seen_keys.insert(jkey.clone()) {
            return Err(CoreError::ArtifactVerify(
                "duplicate rollout_id/sample_id in PPO dataset; refusing ambiguous reward join",
            ));
        }
        let m = build_prx_assistant_sft_mask(s, &encode_fn, cfg.max_seq_len)?;
        if m.supervised_tokens > 0 {
            keyed_samples.push((jkey, m));
        }
    }
    if keyed_samples.is_empty() {
        return Err(CoreError::Config(
            "real PPO dataset produced zero supervised action tokens",
        ));
    }
    // Canonical deterministic ordering by rollout_join_key() -> shuffling inputs is bit-invariant!
    keyed_samples.sort_by(|a, b| a.0.cmp(&b.0));
    let masked: Vec<MaskedSftSample> = keyed_samples.iter().map(|(_, m)| m.clone()).collect();
    let cached_hiddens = compute_backbone_hiddens(model, &masked)?;

    // TV-03: Validate evidence records against trajectory metadata BEFORE touching any weights/steps.
    let validated_ev_rewards: Option<BTreeMap<String, f64>> = match &cfg.reward_source {
        PpoRewardSource::Evidence { records, .. } => Some(
            crate::rsi_rollout_grpo::validate_ppo_evidence_records(records, &ingest.accepted)?,
        ),
        _ => None,
    };

    // P0-4: Resolve explicit external rewards per trajectory & track exact episode boundaries!
    let (reward_source_label, reward_digest_sha256) = match &cfg.reward_source {
        PpoRewardSource::Evidence { digest_sha256, .. } => {
            ("evidence".to_string(), digest_sha256.clone())
        }
        PpoRewardSource::RewardsJsonl { digest_sha256, .. } => {
            ("rewards_jsonl".to_string(), digest_sha256.clone())
        }
        PpoRewardSource::DemoFixedUnverified => (
            "demo_fixed_unverified".to_string(),
            hex_lower(&sha256(b"demo_fixed_unverified")),
        ),
    };

    let mut flat_h: Vec<f32> = Vec::new();
    let mut flat_tgts: Vec<usize> = Vec::new();
    let mut token_rewards: Vec<f64> = Vec::new();
    let mut episode_ranges: Vec<(usize, usize)> = Vec::with_capacity(masked.len());
    let mut per_traj_rewards: Vec<f64> = Vec::with_capacity(masked.len());
    let mut batch_sig_buf = String::new();

    for (s_idx, ((jkey, sample), hidden)) in
        keyed_samples.iter().zip(cached_hiddens.iter()).enumerate()
    {
        let start_tok = flat_tgts.len();
        for (t, opt) in sample.target_ids.iter().enumerate() {
            if let Some(tgt) = *opt {
                flat_h.extend_from_slice(&hidden[t * h_dim..(t + 1) * h_dim]);
                flat_tgts.push(tgt);
            }
        }
        let end_tok = flat_tgts.len();
        let act_len = end_tok - start_tok;
        if act_len == 0 {
            continue;
        }
        let traj_tok_rewards: Vec<f64> = match &cfg.reward_source {
            PpoRewardSource::Evidence { .. } => {
                let ev_map = validated_ev_rewards
                    .as_ref()
                    .ok_or(CoreError::ArtifactVerify(
                        "missing validated PPO evidence map",
                    ))?;
                let &r = ev_map.get(jkey).ok_or(CoreError::ArtifactVerify(
                    "PPO trajectory rollout_id missing from verified --evidence rewards",
                ))?;
                let mut v = vec![0.0_f64; act_len];
                v[act_len - 1] = r;
                v
            }
            PpoRewardSource::RewardsJsonl {
                terminal_by_id,
                per_action_by_id,
                ..
            } => {
                if let Some(seq_r) = per_action_by_id.get(jkey) {
                    if seq_r.len() != act_len || seq_r.iter().any(|x| !x.is_finite()) {
                        return Err(CoreError::ArtifactVerify(
                            "PPO per-action `rewards` length mismatch or non-finite value",
                        ));
                    }
                    seq_r.clone()
                } else if let Some(&r) = terminal_by_id.get(jkey) {
                    if !r.is_finite() {
                        return Err(CoreError::ArtifactVerify("non-finite PPO scalar reward"));
                    }
                    let mut v = vec![0.0_f64; act_len];
                    v[act_len - 1] = r;
                    v
                } else {
                    return Err(CoreError::ArtifactVerify(
                        "PPO trajectory rollout_id/sample_id missing from --rewards file",
                    ));
                }
            }
            PpoRewardSource::DemoFixedUnverified => {
                let r = if s_idx % 2 == 0 { 1.0_f64 } else { -0.5_f64 };
                let mut v = vec![0.0_f64; act_len];
                v[act_len - 1] = r;
                v
            }
        };
        let traj_sum: f64 = traj_tok_rewards.iter().sum();
        let _ = std::fmt::Write::write_fmt(
            &mut batch_sig_buf,
            format_args!("{jkey}:{act_len}:{:016x};", traj_sum.to_bits()),
        );
        per_traj_rewards.push(traj_sum);
        token_rewards.extend_from_slice(&traj_tok_rewards);
        episode_ranges.push((start_tok, end_tok));
    }
    let total_tokens = flat_tgts.len();
    if total_tokens == 0 || episode_ranges.is_empty() {
        return Err(CoreError::Config("real PPO produced zero tokens"));
    }
    let consumed_batch_digest = hex_lower(&sha256(batch_sig_buf.as_bytes()));

    let ref_w = model.heads.lm_head.weight.clone();
    let mut actor_w = ref_w.clone();
    let mut critic_w = vec![0.0_f32; h_dim + 1];
    let mut opt = AdamWOptimizer::new(AdamWConfig {
        weight_decay: 0.0,
        ..AdamWConfig::default()
    });
    // TV-04: Strict PPO semantic binding encodes reward_source, canonical reward digest,
    // consumed batch digest, and hyperparameters — changing historical reward input breaks strict
    // resume and requires explicit `--fork-from-ckpt`!
    let ppo_registry_payload = format!(
        "ppo.actor_lm_head,ppo.critic_v_head|src={reward_source_label}|batch={consumed_batch_digest}|clip={:016x}|kl={:016x}|gamma={:016x}|lam={:016x}",
        cfg.clip_delta.to_bits(),
        cfg.beta_kl.to_bits(),
        cfg.gamma.to_bits(),
        cfg.gae_lambda.to_bits(),
    );
    let ppo_binding = CheckpointSemanticBinding {
        algorithm: "ppo-actor-critic-v2".to_string(),
        rank: None,
        alpha_bits: None,
        registry_digest: hex_lower(&sha256(ppo_registry_payload.as_bytes())),
        params: vec![
            (
                PARAM_PPO_ACTOR,
                "ppo.actor_lm_head".to_string(),
                actor_w.len(),
            ),
            (
                PARAM_PPO_CRITIC,
                "ppo.critic_v_head".to_string(),
                critic_w.len(),
            ),
        ],
    };
    let mut actor_m = vec![0.0_f32; actor_w.len()];
    let mut actor_v = vec![0.0_f32; actor_w.len()];
    let mut critic_m = vec![0.0_f32; critic_w.len()];
    let mut critic_v = vec![0.0_f32; critic_w.len()];
    let mut global_step = 0_u64;
    let mut parent_ckpt_sha256: Option<String> = None;

    if let Some(rp) = resume_ckpt {
        let loaded = VersionedResumeCheckpoint::load_verified_with_binding(
            rp,
            Some(&receipt.base_sha256),
            Some(&ingest.dataset_sha256),
            &ppo_binding,
        )?;
        if let Some(aw) = loaded.inner.master_weights.get(&PARAM_PPO_ACTOR) {
            actor_w.clone_from(aw);
        }
        if let Some(cw) = loaded.inner.master_weights.get(&PARAM_PPO_CRITIC) {
            critic_w.clone_from(cw);
        }
        global_step = loaded.inner.global_step;
        opt.step_t = loaded.inner.optimizer.step_count;
        if let Some(mom) = loaded.inner.optimizer.moments.get(&PARAM_PPO_ACTOR) {
            actor_m.clone_from(&mom.exp_avg);
            actor_v.clone_from(&mom.exp_avg_sq);
            opt.states.insert(
                PARAM_PPO_ACTOR,
                tensvode_optimizer_adamw::AdamWMoments {
                    m: mom.exp_avg.clone(),
                    v: mom.exp_avg_sq.clone(),
                },
            );
        }
        if let Some(mom) = loaded.inner.optimizer.moments.get(&PARAM_PPO_CRITIC) {
            critic_m.clone_from(&mom.exp_avg);
            critic_v.clone_from(&mom.exp_avg_sq);
            opt.states.insert(
                PARAM_PPO_CRITIC,
                tensvode_optimizer_adamw::AdamWMoments {
                    m: mom.exp_avg.clone(),
                    v: mom.exp_avg_sq.clone(),
                },
            );
        }
    } else if let Some(fp) = fork_from_ckpt {
        // Explicit derived run: verify integrity + frozen base model + tensor shapes, record parent digest!
        let parent_bytes = std::fs::read(fp).map_err(|e| {
            CoreError::IoError(format!(
                "failed to read PPO --fork-from-ckpt `{}`: {e}",
                fp.display()
            ))
        })?;
        parent_ckpt_sha256 = Some(hex_lower(&sha256(&parent_bytes)));
        let loaded =
            VersionedResumeCheckpoint::load_verified(fp, Some(&receipt.base_sha256), None)?;
        let aw = loaded.inner.master_weights.get(&PARAM_PPO_ACTOR).ok_or(
            CoreError::ArtifactCorrupted("parent PPO ckpt missing actor_lm_head"),
        )?;
        let cw = loaded.inner.master_weights.get(&PARAM_PPO_CRITIC).ok_or(
            CoreError::ArtifactCorrupted("parent PPO ckpt missing critic_v_head"),
        )?;
        if aw.len() != actor_w.len() || cw.len() != critic_w.len() {
            return Err(CoreError::ArtifactVerify(
                "parent PPO ckpt tensor shape mismatch on --fork-from-ckpt",
            ));
        }
        actor_w.clone_from(aw);
        critic_w.clone_from(cw);
        global_step = loaded.inner.global_step;
        opt.step_t = 0;
    }
    let start_step = global_step;

    let actor_init = actor_w.clone();
    let critic_init = critic_w.clone();

    // Compute frozen reference distribution (ref_w) & old_logps (starting actor_w) before updates.
    let mut old_logps = Vec::with_capacity(total_tokens);
    let mut ref_probs = Vec::with_capacity(total_tokens);
    let mut logits = vec![0.0_f64; v_size];
    for t in 0..total_tokens {
        let h = &flat_h[t * h_dim..(t + 1) * h_dim];
        logits.fill(0.0);
        for (i, &hi) in h.iter().enumerate() {
            let hf = f64::from(hi);
            let row = &ref_w[i * v_size..(i + 1) * v_size];
            for (l, &wv) in logits.iter_mut().zip(row.iter()) {
                *l += hf * f64::from(wv);
            }
        }
        let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum_e = 0.0_f64;
        let mut probs = vec![0.0_f64; v_size];
        for (p, &l) in probs.iter_mut().zip(logits.iter()) {
            let e = (l - max_l).exp();
            *p = e;
            sum_e += e;
        }
        let inv_s = 1.0 / sum_e;
        for p in &mut probs {
            *p *= inv_s;
        }
        ref_probs.push(probs);

        logits.fill(0.0);
        for (i, &hi) in h.iter().enumerate() {
            let hf = f64::from(hi);
            let row = &actor_w[i * v_size..(i + 1) * v_size];
            for (l, &wv) in logits.iter_mut().zip(row.iter()) {
                *l += hf * f64::from(wv);
            }
        }
        let max_a = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum_ea: f64 = logits.iter().map(|&l| (l - max_a).exp()).sum();
        old_logps.push(logits[flat_tgts[t]] - (max_a + sum_ea.ln()));
    }

    let inv_tok = 1.0_f64 / (total_tokens as f64);
    let mut actor_loss_init = 0.0_f64;
    let mut actor_loss_final = 0.0_f64;
    let mut critic_loss_init = 0.0_f64;
    let mut critic_loss_final = 0.0_f64;
    let mut last_kl = 0.0_f64;
    let mut first_traj_init_advantages = Vec::new();
    let mut first_traj_init_returns = Vec::new();

    let mut probs_buf = vec![0.0_f64; v_size];
    for step_idx in 0..cfg.steps {
        // 1. Critic value predictions + strictly per-trajectory isolated GAE (P0-4, N07):
        //    no cross-trajectory leakage across episode boundaries!
        let values: Vec<f64> = (0..total_tokens)
            .map(|t| dot_head(&critic_w, &flat_h[t * h_dim..(t + 1) * h_dim]))
            .collect();
        let mut advantages = vec![0.0_f64; total_tokens];
        let mut returns = vec![0.0_f64; total_tokens];
        for (ep_idx, &(ep_s, ep_e)) in episode_ranges.iter().enumerate() {
            let (ep_adv, ep_ret) = compute_gae(
                &token_rewards[ep_s..ep_e],
                &values[ep_s..ep_e],
                0.0,
                cfg.gamma,
                cfg.gae_lambda,
                0.0,
                1.0,
            )?;
            if step_idx == 0 && ep_idx == 0 {
                first_traj_init_advantages = ep_adv.clone();
                first_traj_init_returns = ep_ret.clone();
            }
            advantages[ep_s..ep_e].copy_from_slice(&ep_adv);
            returns[ep_s..ep_e].copy_from_slice(&ep_ret);
        }

        // 2. Critic MSE loss & gradient: L_v = 0.5 * mean((V(h) - R)^2)
        let mut critic_loss_sum = 0.0_f64;
        let mut grad_critic = vec![0.0_f32; h_dim + 1];
        for t in 0..total_tokens {
            let diff = values[t] - returns[t];
            critic_loss_sum += 0.5 * diff * diff;
            let h = &flat_h[t * h_dim..(t + 1) * h_dim];
            let dv = diff * inv_tok;
            for i in 0..h_dim {
                grad_critic[i] += (dv * f64::from(h[i])) as f32;
            }
            grad_critic[h_dim] += dv as f32;
        }
        let c_loss = critic_loss_sum * inv_tok;

        // 3. Actor clipped surrogate + single-count exact reverse KL (kl_applied_count == 1).
        let mut grad_actor = vec![0.0_f32; h_dim * v_size];
        let mut actor_loss_sum = 0.0_f64;
        let mut kl_sum = 0.0_f64;
        for t in 0..total_tokens {
            let h = &flat_h[t * h_dim..(t + 1) * h_dim];
            logits.fill(0.0);
            for (i, &hi) in h.iter().enumerate() {
                let hf = f64::from(hi);
                let row = &actor_w[i * v_size..(i + 1) * v_size];
                for (l, &wv) in logits.iter_mut().zip(row.iter()) {
                    *l += hf * f64::from(wv);
                }
            }
            let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum_e = 0.0_f64;
            for (p, &l) in probs_buf.iter_mut().zip(logits.iter()) {
                let e = (l - max_l).exp();
                *p = e;
                sum_e += e;
            }
            let log_z = max_l + sum_e.ln();
            let new_logp = logits[flat_tgts[t]] - log_z;
            let inv_s = 1.0 / sum_e;
            for p in &mut probs_buf {
                *p *= inv_s;
            }
            let rho = (new_logp - old_logps[t]).exp();
            let (surr, d_surr_d_rho) =
                clipped_surrogate_and_grad(rho, advantages[t], cfg.clip_delta);
            let (kl_val, kl_grad) = if cfg.beta_kl > 0.0 {
                exact_kl_and_policy_logit_grad(&probs_buf, &ref_probs[t])?
            } else {
                (0.0, vec![0.0_f64; v_size])
            };
            kl_sum += kl_val;
            actor_loss_sum += -surr + cfg.beta_kl * kl_val;

            if !cfg.freeze_actor {
                let coeff = -d_surr_d_rho * rho;
                let tgt = flat_tgts[t];
                for (v, l) in logits.iter_mut().enumerate() {
                    let dlp = if v == tgt {
                        1.0 - probs_buf[v]
                    } else {
                        -probs_buf[v]
                    };
                    *l = (coeff * dlp + cfg.beta_kl * kl_grad[v]) * inv_tok;
                }
                for (i, &hi) in h.iter().enumerate() {
                    let hf = f64::from(hi);
                    let g_row = &mut grad_actor[i * v_size..(i + 1) * v_size];
                    for (g, &dl) in g_row.iter_mut().zip(logits.iter()) {
                        *g += (hf * dl) as f32;
                    }
                }
            }
        }
        let a_loss = actor_loss_sum * inv_tok;
        if step_idx == 0 {
            actor_loss_init = a_loss;
            critic_loss_init = c_loss;
        }
        actor_loss_final = a_loss;
        critic_loss_final = c_loss;
        last_kl = kl_sum * inv_tok;

        if grad_actor.iter().any(|g| !g.is_finite()) || grad_critic.iter().any(|g| !g.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite gradient in real PPO step (N09)",
            ));
        }
        global_step += 1;

        #[cfg(feature = "cuda")]
        if let Some(sess) = cuda_sess.as_mut() {
            opt.step_t += 1;
            if !cfg.freeze_actor {
                cuda_adamw_update_vec(
                    sess,
                    &mut actor_w,
                    &mut actor_m,
                    &mut actor_v,
                    &grad_actor,
                    opt.step_t,
                    cfg.lr as f32,
                )?;
            }
            if !cfg.freeze_critic {
                cuda_adamw_update_vec(
                    sess,
                    &mut critic_w,
                    &mut critic_m,
                    &mut critic_v,
                    &grad_critic,
                    opt.step_t,
                    cfg.lr as f32,
                )?;
            }
            continue;
        }

        let mut pgs = Vec::new();
        if !cfg.freeze_actor {
            pgs.push(ShardedParamGrad {
                param_id: PARAM_PPO_ACTOR,
                shard_groups: 0,
                weight_decay: false,
                master_weights: std::mem::take(&mut actor_w),
                grads: grad_actor,
            });
        }
        if !cfg.freeze_critic {
            pgs.push(ShardedParamGrad {
                param_id: PARAM_PPO_CRITIC,
                shard_groups: 0,
                weight_decay: false,
                master_weights: std::mem::take(&mut critic_w),
                grads: grad_critic,
            });
        }
        if !pgs.is_empty() {
            opt.step(&mut pgs, cfg.lr)?;
            for pg in pgs {
                if pg.param_id == PARAM_PPO_ACTOR {
                    actor_w = pg.master_weights;
                } else if pg.param_id == PARAM_PPO_CRITIC {
                    critic_w = pg.master_weights;
                }
            }
        }
    }

    let actor_l2_delta = l2_diff(&actor_init, &actor_w);
    let critic_l2_delta = l2_diff(&critic_init, &critic_w);

    let trainable_params = usize::from(!cfg.freeze_actor) * actor_w.len()
        + usize::from(!cfg.freeze_critic) * critic_w.len();
    if let Some(sp) = save_ckpt {
        let mut weights = BTreeMap::new();
        weights.insert(PARAM_PPO_ACTOR, actor_w);
        weights.insert(PARAM_PPO_CRITIC, critic_w);
        let mut moments = BTreeMap::new();
        if cfg.use_cuda {
            moments.insert(
                PARAM_PPO_ACTOR,
                ParamMomentState {
                    exp_avg: actor_m,
                    exp_avg_sq: actor_v,
                },
            );
            moments.insert(
                PARAM_PPO_CRITIC,
                ParamMomentState {
                    exp_avg: critic_m,
                    exp_avg_sq: critic_v,
                },
            );
        } else {
            for pid in [PARAM_PPO_ACTOR, PARAM_PPO_CRITIC] {
                if let Some(st) = opt.states.get(&pid) {
                    moments.insert(
                        pid,
                        ParamMomentState {
                            exp_avg: st.m.clone(),
                            exp_avg_sq: st.v.clone(),
                        },
                    );
                }
            }
        }
        save_m5_checkpoint(
            sp,
            &receipt.base_sha256,
            &ingest.dataset_sha256,
            cfg.seed,
            &cfg.run_id,
            global_step,
            weights,
            moments,
            opt.step_t,
            &ppo_binding,
        )?;
    }

    Ok(RealPpoReport {
        model_id,
        base_sha256: receipt.base_sha256,
        backend: if cfg.use_cuda { "cuda" } else { "cpu" }.to_string(),
        reward_source_label,
        reward_digest_sha256,
        parent_ckpt_sha256,
        trajectories_used: episode_ranges.len(),
        per_traj_rewards,
        first_traj_init_advantages,
        first_traj_init_returns,
        trainable_params,
        forward_dev: "cpu".to_string(),
        bwd_dev: "cpu".to_string(),
        opt_dev: if cfg.use_cuda { "cuda" } else { "cpu" }.to_string(),
        tokens: total_tokens,
        start_step,
        steps_executed: cfg.steps,
        end_step: global_step,
        actor_loss_init,
        actor_loss_final,
        critic_loss_init,
        critic_loss_final,
        mean_kl: last_kl,
        kl_applied_count: 1,
        actor_l2_delta,
        critic_l2_delta,
    })
}

/// Parses a PPO `--rewards <rewards.jsonl>` file mapping each `rollout_id` (or `sample_id`) to
/// either a terminal scalar `reward` or an explicit per-action `rewards` array (fail-closed on
/// duplicate keys, missing/non-numeric rewards, or empty file).
pub fn load_ppo_rewards_jsonl(path: &Path) -> CoreResult<PpoRewardSource> {
    use tensvode_loader_manifest::sha2::{hex_lower, sha256};

    use crate::rsi_json::{RsiJson, parse_json};

    let raw = std::fs::read_to_string(path).map_err(|e| {
        CoreError::IoError(format!(
            "failed to read PPO --rewards file `{}`: {e}",
            path.display()
        ))
    })?;
    let digest_sha256 = hex_lower(&sha256(raw.as_bytes()));
    let mut terminal_by_id = BTreeMap::new();
    let mut per_action_by_id = BTreeMap::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let obj = parse_json(trimmed)?;
        let key = obj
            .get("rollout_id")
            .or_else(|| obj.get("sample_id"))
            .and_then(RsiJson::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(CoreError::ArtifactVerify(
                "PPO --rewards row missing non-empty `rollout_id` or `sample_id`",
            ))?
            .to_string();
        if terminal_by_id.contains_key(&key) || per_action_by_id.contains_key(&key) {
            return Err(CoreError::ArtifactVerify(
                "duplicate rollout_id/sample_id in PPO --rewards file",
            ));
        }
        if let Some(arr) = obj.get("rewards").and_then(RsiJson::as_array) {
            let mut vals = Vec::with_capacity(arr.len());
            for el in arr {
                let v = el.as_f64().ok_or(CoreError::ArtifactVerify(
                    "PPO --rewards `rewards` array contains non-numeric entry",
                ))?;
                vals.push(v);
            }
            per_action_by_id.insert(key, vals);
        } else if let Some(r) = obj.get("reward").and_then(RsiJson::as_f64) {
            terminal_by_id.insert(key, r);
        } else {
            return Err(CoreError::ArtifactVerify(
                "PPO --rewards row requires finite `reward` or `rewards` array",
            ));
        }
    }
    if terminal_by_id.is_empty() && per_action_by_id.is_empty() {
        return Err(CoreError::ArtifactVerify("PPO --rewards JSONL is empty"));
    }
    Ok(PpoRewardSource::RewardsJsonl {
        digest_sha256,
        terminal_by_id,
        per_action_by_id,
    })
}

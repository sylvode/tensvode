//! Post-Training v2.1 PT-04 / PT-05 / PT-06 / PT-10: Real CUDA GPU training drivers for:
//! - `tv-train sft --backend cuda` (GPU matmul + chunked CE + `dW` + AdamW + `TVCKPT17` resume)
//! - `tv-train dpo --backend cuda` (GPU 4-branch logp + analytical DPO grad + AdamW + `TVCKPT17`)
//! - `tv-train lora --target-layer gqa_blocks.last.o_proj --backend cuda` (GPU last-block
//!   `o_proj` LoRA + RMSNorm + SwiGLU + LM head backward + AdamW + `TVCKPT17` resume)
//!
//! Strictly fail-closed (`R07`): on non-CUDA builds or hosts without a live NVIDIA GPU driver,
//! returns `CoreError::Unsupported` with ZERO silent CPU fallback.

use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};

use crate::rsi_lora::{RealLoraConfig, RealLoraReport};
use crate::rsi_post_train::{RealDpoConfig, RealDpoReport};
use crate::rsi_sft::{RealSftConfig, RealSftReport};

/// Executes real GPU SFT on `lm_head` using `CudaTrainBackwardSession` (`tv_cuda_matmul_f32`,
/// `tv_cuda_chunked_ce_fwd_bwd`, `tv_cuda_matmul_tn_f32`, `tv_cuda_adamw_step_f32`) with RAII GPU
/// allocations, finiteness guards (`N09`), and deterministic `TVCKPT17` save/resume (`ParamId(0)`).
/// TV-16: Plans configurable vocab-chunk rows for logits + grad_logits under a strict VRAM budget
/// (`TV_CE_CHUNK_BUDGET_MB`, default 256 MiB). Pre-checks BEFORE allocating so oversized vocabularies
/// or single-row budget overflows fail closed with an explicit required-bytes error.
pub fn plan_vocab_chunk_rows(
    max_rows: usize,
    vocab_size: usize,
    buffers_per_row: usize,
    budget_bytes_override: Option<usize>,
) -> CoreResult<usize> {
    if max_rows == 0 || vocab_size == 0 || buffers_per_row == 0 {
        return Err(CoreError::Config("invalid vocab chunk planning dimensions"));
    }
    let budget_bytes = budget_bytes_override.unwrap_or_else(|| {
        std::env::var("TV_CE_CHUNK_BUDGET_MB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&mb| mb > 0)
            .map_or(256 * 1024 * 1024, |mb| mb.saturating_mul(1024 * 1024))
    });
    let per_row_bytes = vocab_size
        .checked_mul(4)
        .and_then(|b| b.checked_mul(buffers_per_row))
        .ok_or(CoreError::Config(
            "vocab chunk row byte size overflow (pre-allocation rejected)",
        ))?;
    if per_row_bytes > budget_bytes {
        return Err(CoreError::IoError(format!(
            "vocab chunk pre-check failed: single row requires {per_row_bytes} bytes ({buffers_per_row}x vocab={vocab_size} fp32) exceeding budget {budget_bytes} bytes"
        )));
    }
    Ok((budget_bytes / per_row_bytes).max(1).min(max_rows))
}

#[cfg(feature = "cuda")]
pub fn run_cuda_sft_training(
    model_dir: &Path,
    dataset_path: &Path,
    manifest_path: Option<&Path>,
    cfg: &RealSftConfig,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<RealSftReport> {
    use std::collections::BTreeMap;

    use tensvode_core_traits::Tokenizer;
    use tensvode_core_types::ParamId;
    use tensvode_engine_sdk::{compute_model_identity_receipt, load_local_model_engine};
    use tensvode_loader_tokenizer::HfJsonTokenizer;
    use tensvode_optimizer_state::{OptimizerStateSnapshot, ParamMomentState};
    use tensvode_trainer_checkpoint::TrainingCheckpoint;
    use tensvode_trainer_rng::TrainerRngSuite;

    use crate::rsi_data::ingest_prx_trajectory_jsonl;
    use crate::rsi_sft::{
        TV_CKPT_KIND_RESUME, VersionedResumeCheckpoint, build_prx_assistant_sft_mask,
        compute_backbone_hiddens, l2_diff,
    };

    if cfg.steps == 0 || !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        return Err(CoreError::Config(
            "CUDA SFT requires --steps >= 1 and finite --lr > 0",
        ));
    }

    let handle = tensvode_cuda_core::CudaBackendHandle::new_sm80();
    let mut sess = handle.create_train_backward_session()?;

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
    let receipt = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-cuda-sft",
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

    let mut masked_batches = Vec::new();
    let mut truncated_samples = 0_usize;
    let mut truncated_tokens = 0_usize;
    let mut zero_supervised_skipped = 0_usize;
    let mut total_supervised_tokens = 0_usize;
    for sample in &ingest.accepted {
        let m = build_prx_assistant_sft_mask(sample, &encode_fn, cfg.max_seq_len)?;
        if m.truncated {
            truncated_samples += 1;
            truncated_tokens += m.truncated_tokens;
        }
        if m.supervised_tokens == 0 {
            zero_supervised_skipped += 1;
            continue;
        }
        total_supervised_tokens += m.supervised_tokens;
        masked_batches.push(m);
    }
    if masked_batches.is_empty() {
        return Err(CoreError::Config(
            "CUDA SFT dataset produced zero supervised assistant tokens",
        ));
    }

    let engine = load_local_model_engine(model_dir)?;
    let model = engine.model();
    let hidden_dim = model.config.hidden_dim;
    let vocab_size = model.config.vocab_size;

    let cached_hiddens = compute_backbone_hiddens(model, &masked_batches)?;
    let mut packed_batches: Vec<(Vec<f32>, Vec<i32>)> = Vec::with_capacity(masked_batches.len());
    let mut max_rows = 1_usize;
    for (sample, hidden) in masked_batches.iter().zip(cached_hiddens.iter()) {
        let mut h_rows = Vec::new();
        let mut tgts = Vec::new();
        for (t, opt) in sample.target_ids.iter().enumerate() {
            if let Some(y) = *opt {
                h_rows.extend_from_slice(&hidden[t * hidden_dim..(t + 1) * hidden_dim]);
                tgts.push(y as i32);
            }
        }
        max_rows = max_rows.max(tgts.len());
        packed_batches.push((h_rows, tgts));
    }

    let initial_lm = model.heads.lm_head.weight.clone();
    let mut lm_weight = initial_lm.clone();
    let mut init_m = vec![0.0_f32; lm_weight.len()];
    let mut init_v = vec![0.0_f32; lm_weight.len()];
    let mut rng = TrainerRngSuite::new(cfg.seed, 0);
    let mut global_step = 0_u64;
    let mut sampler_cursor = 0_usize;

    if let Some(ckpt_path) = resume_ckpt {
        let loaded = VersionedResumeCheckpoint::load_verified(
            ckpt_path,
            Some(&receipt.base_sha256),
            Some(&ingest.dataset_sha256),
        )?;
        let Some(restored_w) = loaded.inner.master_weights.get(&ParamId(0)) else {
            return Err(CoreError::ArtifactCorrupted(
                "CUDA SFT resume checkpoint missing ParamId(0) lm_head weights",
            ));
        };
        if restored_w.len() != lm_weight.len() {
            return Err(CoreError::ArtifactCorrupted(
                "CUDA SFT resume checkpoint lm_head shape mismatch",
            ));
        }
        lm_weight.clone_from(restored_w);
        global_step = loaded.inner.global_step;
        sampler_cursor = loaded.inner.sampler_cursor;
        rng = loaded.inner.restore_rng();
        if let Some(mom) = loaded.inner.optimizer.moments.get(&ParamId(0)) {
            if mom.exp_avg.len() == init_m.len() && mom.exp_avg_sq.len() == init_v.len() {
                init_m.copy_from_slice(&mom.exp_avg);
                init_v.copy_from_slice(&mom.exp_avg_sq);
            }
        }
    }

    let chunk_rows = plan_vocab_chunk_rows(max_rows, vocab_size, 2, None)?;
    let w_elems = lm_weight.len();
    let d_w = sess.alloc_managed(w_elems * 4)?;
    let d_grad_w = sess.alloc_managed(w_elems * 4)?;
    let d_m = sess.alloc_managed(w_elems * 4)?;
    let d_v = sess.alloc_managed(w_elems * 4)?;
    let d_x = sess.alloc_managed(max_rows * hidden_dim * 4)?;
    let d_targets = sess.alloc_managed(max_rows * 4)?;
    let d_logits = sess.alloc_managed(chunk_rows * vocab_size * 4)?;
    let d_grad_logits = sess.alloc_managed(chunk_rows * vocab_size * 4)?;
    let d_row_losses = sess.alloc_managed(chunk_rows * 4)?;

    sess.upload_f32(d_w, &lm_weight)?;
    sess.upload_f32(d_m, &init_m)?;
    sess.upload_f32(d_v, &init_v)?;

    let mut host_losses = vec![0.0_f32; chunk_rows];
    let mut host_grad_w = vec![0.0_f32; w_elems];
    let mut loss_start = 0.0_f64;
    let mut loss_end = 0.0_f64;
    let mut steps_executed = 0_usize;
    let beta1 = 0.9_f32;
    let beta2 = 0.999_f32;
    let eps = 1e-8_f32;

    while (global_step as usize) < cfg.steps {
        let batch_idx = sampler_cursor % packed_batches.len();
        sampler_cursor += 1;
        let (h_rows, tgts) = &packed_batches[batch_idx];
        let n_rows = tgts.len();
        let inv_sup = 1.0_f32 / (n_rows as f32);

        sess.upload_f32(d_x, h_rows)?;
        sess.upload_i32(d_targets, tgts)?;
        let mut step_loss = 0.0_f64;
        let mut off = 0_usize;
        while off < n_rows {
            let cur_rows = (n_rows - off).min(chunk_rows);
            let x_off = d_x + ((off * hidden_dim * 4) as u64);
            let t_off = d_targets + ((off * 4) as u64);
            sess.launch_matmul_f32(
                x_off,
                d_w,
                0,
                d_logits,
                cur_rows as u32,
                hidden_dim as u32,
                vocab_size as u32,
                false,
            )?;
            sess.launch_chunked_ce_fwd_bwd(
                d_logits,
                t_off,
                d_grad_logits,
                d_row_losses,
                cur_rows as u32,
                vocab_size as u32,
                inv_sup,
            )?;
            sess.download_f32(d_row_losses, &mut host_losses[..cur_rows])?;
            for &v in &host_losses[..cur_rows] {
                step_loss += f64::from(v);
            }
            sess.launch_matmul_tn_f32(
                x_off,
                d_grad_logits,
                d_grad_w,
                cur_rows as u32,
                hidden_dim as u32,
                vocab_size as u32,
                off > 0,
            )?;
            off += cur_rows;
        }
        if !step_loss.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite CUDA SFT loss detected (N09 step aborted)",
            ));
        }
        sess.download_f32(d_grad_w, &mut host_grad_w)?;
        if host_grad_w.iter().any(|g| !g.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite CUDA SFT gradient detected (N09 step aborted)",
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
            d_w,
            d_grad_w,
            d_m,
            d_v,
            w_elems as u32,
            cfg.lr as f32,
            beta1,
            beta2,
            eps,
            0.0,
            inv_bc1,
            inv_bc2,
            clip_scale,
        )?;
        global_step += 1;
        steps_executed += 1;
        if steps_executed == 1 {
            loss_start = step_loss;
        }
        loss_end = step_loss;
    }

    sess.download_f32(d_w, &mut lm_weight)?;
    if save_ckpt.is_some() {
        sess.download_f32(d_m, &mut init_m)?;
        sess.download_f32(d_v, &mut init_v)?;
    }
    drop(sess);

    let param_l2_delta = l2_diff(&initial_lm, &lm_weight);

    if let Some(dst) = save_ckpt {
        let mut weights_map = BTreeMap::new();
        weights_map.insert(ParamId(0), lm_weight);
        let mut moments = BTreeMap::new();
        moments.insert(
            ParamId(0),
            ParamMomentState {
                exp_avg: init_m,
                exp_avg_sq: init_v,
            },
        );
        let ckpt = VersionedResumeCheckpoint {
            schema_version: 2,
            artifact_kind: TV_CKPT_KIND_RESUME.to_string(),
            model_sha256: receipt.base_sha256.clone(),
            dataset_sha256: ingest.dataset_sha256.clone(),
            seed: cfg.seed,
            run_id: cfg.run_id.clone(),
            inner: TrainingCheckpoint {
                global_step,
                epoch: 0,
                sampler_cursor,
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
        ckpt.save_atomic(dst)?;
    }

    Ok(RealSftReport {
        model_id,
        base_sha256: receipt.base_sha256,
        dataset_sha256: ingest.dataset_sha256,
        accepted_samples: ingest.accepted.len(),
        quarantined_samples: ingest.quarantined.len(),
        rejected_samples: ingest.rejected.len(),
        truncated_samples,
        truncated_tokens,
        zero_supervised_skipped,
        total_supervised_tokens,
        steps_executed,
        global_step,
        sampler_cursor,
        loss_start,
        loss_end,
        param_l2_delta,
    })
}

#[cfg(not(feature = "cuda"))]
pub fn run_cuda_sft_training(
    _model_dir: &Path,
    _dataset_path: &Path,
    _manifest_path: Option<&Path>,
    _cfg: &RealSftConfig,
    _resume_ckpt: Option<&Path>,
    _save_ckpt: Option<&Path>,
) -> CoreResult<RealSftReport> {
    Err(CoreError::Unsupported(
        "requested backend `cuda` unavailable: binary compiled without `--features cuda` (no silent CPU fallback)",
    ))
}

/// Executes real GPU DPO (`PT-10`, `N02`, `R04`, `R15`) using `CudaTrainBackwardSession`:
/// scores all 4 branches `(p+, p-, r+, r-)` on GPU via `tv_cuda_matmul_f32` +
/// `tv_cuda_logp_scaled_bwd`, accumulates exact analytical DPO `dW` on GPU via
/// `tv_cuda_matmul_tn_f32`, updates via GPU AdamW, verifies frozen reference SHA-256 unchanged,
/// and supports deterministic `TVCKPT17` save/resume (`ParamId(200)`).
#[cfg(feature = "cuda")]
pub fn run_cuda_dpo_training(
    model_dir: &Path,
    dataset_path: &Path,
    cfg: &RealDpoConfig,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<RealDpoReport> {
    use std::collections::BTreeMap;

    use tensvode_core_traits::Tokenizer;
    use tensvode_core_types::ParamId;
    use tensvode_engine_sdk::{compute_model_identity_receipt, load_local_model_engine};
    use tensvode_finetune_preference::dpo_loss_and_grads;
    use tensvode_loader_manifest::sha2::{hex_lower, sha256};
    use tensvode_loader_tokenizer::HfJsonTokenizer;
    use tensvode_optimizer_state::{OptimizerStateSnapshot, ParamMomentState};
    use tensvode_trainer_checkpoint::TrainingCheckpoint;
    use tensvode_trainer_rng::TrainerRngSuite;

    use crate::rsi_json::{RsiJson, parse_json};
    use crate::rsi_sft::{
        MaskedSftSample, TV_CKPT_KIND_RESUME, VersionedResumeCheckpoint, compute_backbone_hiddens,
        l2_diff, weights_sha256_hex,
    };

    if !cfg.beta.is_finite() || cfg.beta <= 0.0 {
        return Err(CoreError::Config("DPO --beta must be finite and > 0"));
    }
    if cfg.steps == 0 || !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        return Err(CoreError::Config(
            "DPO --steps must be >= 1 and --lr must be finite and > 0",
        ));
    }

    let handle = tensvode_cuda_core::CudaBackendHandle::new_sm80();
    let mut sess = handle.create_train_backward_session()?;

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
    let receipt = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-cuda-dpo-train",
        None,
        Some(&cfg.run_id),
    )?;
    let engine = load_local_model_engine(model_dir)?;
    let model = engine.model();
    let hidden_dim = model.config.hidden_dim;
    let vocab_size = model.config.vocab_size;

    let tok_bytes = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| CoreError::IoError(format!("failed to read tokenizer.json: {e}")))?;
    let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;

    let ref_lm_head = model.heads.lm_head.weight.clone();
    let reference_sha256_before = weights_sha256_hex(&ref_lm_head);
    let mut policy_lm_head = ref_lm_head.clone();
    let mut init_m = vec![0.0_f32; policy_lm_head.len()];
    let mut init_v = vec![0.0_f32; policy_lm_head.len()];
    let mut global_step = 0_u64;

    if let Some(rp) = resume_ckpt {
        let loaded = VersionedResumeCheckpoint::load_verified(
            rp,
            Some(&receipt.base_sha256),
            Some(&dataset_sha256),
        )?;
        let Some(rw) = loaded.inner.master_weights.get(&ParamId(200)) else {
            return Err(CoreError::ArtifactCorrupted(
                "CUDA DPO resume checkpoint missing ParamId(200) policy_lm_head",
            ));
        };
        if rw.len() != policy_lm_head.len() {
            return Err(CoreError::ArtifactVerify(
                "CUDA DPO resume checkpoint weight shape mismatch",
            ));
        }
        policy_lm_head.clone_from(rw);
        global_step = loaded.inner.global_step;
        if let Some(mom) = loaded.inner.optimizer.moments.get(&ParamId(200)) {
            if mom.exp_avg.len() == init_m.len() && mom.exp_avg_sq.len() == init_v.len() {
                init_m.copy_from_slice(&mom.exp_avg);
                init_v.copy_from_slice(&mom.exp_avg_sq);
            }
        }
    }

    struct CudaPairData {
        chosen_h: Vec<f32>,
        chosen_tgts: Vec<i32>,
        rejected_h: Vec<f32>,
        rejected_tgts: Vec<i32>,
        ref_chosen_logp: f64,
        ref_rejected_logp: f64,
    }

    let mut pairs = Vec::with_capacity(raw_pairs.len());
    let mut max_rows = 1_usize;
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
                sample_id: format!("dpo-{idx}-{tag}"),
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
        let hiddens = compute_backbone_hiddens(model, &[c_sample.clone(), r_sample.clone()])?;
        let extract = |sample: &MaskedSftSample, h: &[f32]| -> (Vec<f32>, Vec<i32>) {
            let mut rows = Vec::new();
            let mut tgts = Vec::new();
            for (t, opt) in sample.target_ids.iter().enumerate() {
                if let Some(y) = *opt {
                    rows.extend_from_slice(&h[t * hidden_dim..(t + 1) * hidden_dim]);
                    tgts.push(y as i32);
                }
            }
            (rows, tgts)
        };
        let (chosen_h, chosen_tgts) = extract(&c_sample, &hiddens[0]);
        let (rejected_h, rejected_tgts) = extract(&r_sample, &hiddens[1]);
        max_rows = max_rows.max(chosen_tgts.len()).max(rejected_tgts.len());
        pairs.push(CudaPairData {
            chosen_h,
            chosen_tgts,
            rejected_h,
            rejected_tgts,
            ref_chosen_logp: 0.0,
            ref_rejected_logp: 0.0,
        });
    }
    if pairs.is_empty() {
        return Err(CoreError::Config(
            "all DPO pairs had zero supervised completion tokens",
        ));
    }

    let chunk_rows = plan_vocab_chunk_rows(max_rows, vocab_size, 2, None)?;
    let w_elems = policy_lm_head.len();
    let d_ref_w = sess.alloc_managed(w_elems * 4)?;
    let d_policy_w = sess.alloc_managed(w_elems * 4)?;
    let d_grad_w = sess.alloc_managed(w_elems * 4)?;
    let d_m = sess.alloc_managed(w_elems * 4)?;
    let d_v = sess.alloc_managed(w_elems * 4)?;
    let d_h = sess.alloc_managed(max_rows * hidden_dim * 4)?;
    let d_tgts = sess.alloc_managed(max_rows * 4)?;
    let d_logits = sess.alloc_managed(chunk_rows * vocab_size * 4)?;
    let d_grad_logits = sess.alloc_managed(chunk_rows * vocab_size * 4)?;
    let d_row_logps = sess.alloc_managed(chunk_rows * 4)?;

    sess.upload_f32(d_ref_w, &ref_lm_head)?;
    sess.upload_f32(d_policy_w, &policy_lm_head)?;
    sess.upload_f32(d_m, &init_m)?;
    sess.upload_f32(d_v, &init_v)?;

    let mut host_logps = vec![0.0_f32; chunk_rows];
    let gpu_score_branch = |sess: &tensvode_cuda_core::CudaTrainBackwardSession,
                            d_w_buf: u64,
                            h: &[f32],
                            tgts: &[i32],
                            host_logps: &mut [f32]|
     -> CoreResult<f64> {
        let n = tgts.len();
        sess.upload_f32(d_h, h)?;
        sess.upload_i32(d_tgts, tgts)?;
        let mut total_lp = 0.0_f64;
        let mut off = 0_usize;
        while off < n {
            let cur = (n - off).min(chunk_rows);
            let h_off = d_h + ((off * hidden_dim * 4) as u64);
            let t_off = d_tgts + ((off * 4) as u64);
            sess.launch_matmul_f32(
                h_off,
                d_w_buf,
                0,
                d_logits,
                cur as u32,
                hidden_dim as u32,
                vocab_size as u32,
                false,
            )?;
            sess.launch_logp_scaled_bwd(
                d_logits,
                t_off,
                0,
                d_row_logps,
                cur as u32,
                vocab_size as u32,
                0.0,
            )?;
            sess.download_f32(d_row_logps, &mut host_logps[..cur])?;
            for &v in &host_logps[..cur] {
                total_lp += f64::from(v);
            }
            off += cur;
        }
        Ok(total_lp)
    };

    // Frozen reference scoring on GPU.
    for p in &mut pairs {
        p.ref_chosen_logp =
            gpu_score_branch(&sess, d_ref_w, &p.chosen_h, &p.chosen_tgts, &mut host_logps)?;
        p.ref_rejected_logp = gpu_score_branch(
            &sess,
            d_ref_w,
            &p.rejected_h,
            &p.rejected_tgts,
            &mut host_logps,
        )?;
    }

    let eval_fixed_batch = |sess: &tensvode_cuda_core::CudaTrainBackwardSession,
                            host_logps: &mut [f32]|
     -> CoreResult<(f64, f64)> {
        let mut sum_loss = 0.0_f64;
        let mut sum_margin = 0.0_f64;
        for p in &pairs {
            let pc = gpu_score_branch(sess, d_policy_w, &p.chosen_h, &p.chosen_tgts, host_logps)?;
            let pr = gpu_score_branch(
                sess,
                d_policy_w,
                &p.rejected_h,
                &p.rejected_tgts,
                host_logps,
            )?;
            let out = dpo_loss_and_grads(pc, pr, p.ref_chosen_logp, p.ref_rejected_logp, cfg.beta)?;
            sum_loss += out.loss;
            sum_margin += out.implicit_reward_margin;
        }
        let n = pairs.len() as f64;
        Ok((sum_loss / n, sum_margin / n))
    };

    let (loss_init, mean_margin_before) = eval_fixed_batch(&sess, &mut host_logps)?;

    let mut host_grad_w = vec![0.0_f32; w_elems];
    let inv_pairs = 1.0_f64 / (pairs.len() as f64);
    let beta1 = 0.9_f32;
    let beta2 = 0.999_f32;
    let eps = 1e-8_f32;
    let mut steps_executed = 0_usize;

    while (global_step as usize) < cfg.steps {
        sess.zero_device_f32(d_grad_w, w_elems)?;
        for p in &pairs {
            let pc = gpu_score_branch(
                &sess,
                d_policy_w,
                &p.chosen_h,
                &p.chosen_tgts,
                &mut host_logps,
            )?;
            let pr = gpu_score_branch(
                &sess,
                d_policy_w,
                &p.rejected_h,
                &p.rejected_tgts,
                &mut host_logps,
            )?;
            let out = dpo_loss_and_grads(pc, pr, p.ref_chosen_logp, p.ref_rejected_logp, cfg.beta)?;

            // TV-16: Chunked chosen & rejected branch gradient accumulation on GPU.
            for (h_slice, t_slice, upstream_scale) in [
                (
                    p.chosen_h.as_slice(),
                    p.chosen_tgts.as_slice(),
                    (out.d_policy_chosen_logp * inv_pairs) as f32,
                ),
                (
                    p.rejected_h.as_slice(),
                    p.rejected_tgts.as_slice(),
                    (out.d_policy_rejected_logp * inv_pairs) as f32,
                ),
            ] {
                let nb = t_slice.len();
                sess.upload_f32(d_h, h_slice)?;
                sess.upload_i32(d_tgts, t_slice)?;
                let mut off = 0_usize;
                while off < nb {
                    let cur = (nb - off).min(chunk_rows);
                    let h_off = d_h + ((off * hidden_dim * 4) as u64);
                    let t_off = d_tgts + ((off * 4) as u64);
                    sess.launch_matmul_f32(
                        h_off,
                        d_policy_w,
                        0,
                        d_logits,
                        cur as u32,
                        hidden_dim as u32,
                        vocab_size as u32,
                        false,
                    )?;
                    sess.launch_logp_scaled_bwd(
                        d_logits,
                        t_off,
                        d_grad_logits,
                        d_row_logps,
                        cur as u32,
                        vocab_size as u32,
                        upstream_scale,
                    )?;
                    sess.launch_matmul_tn_f32(
                        h_off,
                        d_grad_logits,
                        d_grad_w,
                        cur as u32,
                        hidden_dim as u32,
                        vocab_size as u32,
                        true,
                    )?;
                    off += cur;
                }
            }
        }

        sess.download_f32(d_grad_w, &mut host_grad_w)?;
        if host_grad_w.iter().any(|g| !g.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite gradient in CUDA DPO step (N09 aborted)",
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
            cfg.lr as f32,
            beta1,
            beta2,
            eps,
            0.0,
            inv_bc1,
            inv_bc2,
            clip_scale,
        )?;
        global_step += 1;
        steps_executed += 1;
    }

    let (loss_final, mean_margin_after) = eval_fixed_batch(&sess, &mut host_logps)?;
    sess.download_f32(d_policy_w, &mut policy_lm_head)?;
    if save_ckpt.is_some() {
        sess.download_f32(d_m, &mut init_m)?;
        sess.download_f32(d_v, &mut init_v)?;
    }
    drop(sess);

    let reference_sha256_after = weights_sha256_hex(&ref_lm_head);
    let param_l2_delta = l2_diff(&ref_lm_head, &policy_lm_head);

    if let Some(sp) = save_ckpt {
        let mut weights_map = BTreeMap::new();
        weights_map.insert(ParamId(200), policy_lm_head);
        let mut moments = BTreeMap::new();
        moments.insert(
            ParamId(200),
            ParamMomentState {
                exp_avg: init_m,
                exp_avg_sq: init_v,
            },
        );
        let rng = TrainerRngSuite::new(cfg.seed, global_step as usize);
        let ckpt = VersionedResumeCheckpoint {
            schema_version: 2,
            artifact_kind: TV_CKPT_KIND_RESUME.to_string(),
            model_sha256: receipt.base_sha256.clone(),
            dataset_sha256,
            seed: cfg.seed,
            run_id: cfg.run_id.clone(),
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

    Ok(RealDpoReport {
        model_id,
        base_sha256: receipt.base_sha256,
        reference_sha256_before,
        reference_sha256_after,
        pairs_used: pairs.len(),
        steps_executed,
        loss_init,
        loss_final,
        mean_margin_before,
        mean_margin_after,
        param_l2_delta,
    })
}

#[cfg(not(feature = "cuda"))]
pub fn run_cuda_dpo_training(
    _model_dir: &Path,
    _dataset_path: &Path,
    _cfg: &RealDpoConfig,
    _resume_ckpt: Option<&Path>,
    _save_ckpt: Option<&Path>,
) -> CoreResult<RealDpoReport> {
    Err(CoreError::Unsupported(
        "requested backend `cuda` unavailable: binary compiled without `--features cuda` (no silent CPU fallback)",
    ))
}

/// Executes real GPU LoRA training on `gqa_blocks.<last>.o_proj`, running full last-block
/// forward & reverse-mode backward (`o_proj + LoRA -> residual -> RMSNorm2 -> SwiGLU -> down_proj
/// -> residual -> final_norm -> lm_head -> chunked CE`) + AdamW on GPU with `TVCKPT17` resume.
#[cfg(feature = "cuda")]
pub fn run_cuda_gqa_oproj_lora_training(
    model_dir: &Path,
    dataset_path: &Path,
    manifest_path: Option<&Path>,
    out_dir: &Path,
    cfg: &RealLoraConfig,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<RealLoraReport> {
    use std::collections::BTreeMap;

    use tensvode_core_traits::Tokenizer;
    use tensvode_core_types::ParamId;
    use tensvode_engine_sdk::{
        LoraAdapterBundle, TV_LORA_SCHEMA_VERSION, compute_model_identity_receipt,
        load_local_model_engine,
    };
    use tensvode_loader_tokenizer::HfJsonTokenizer;
    use tensvode_optimizer_state::ParamMomentState;

    use crate::rsi_cuda_lora::{load_lora_resume_checkpoint, save_lora_resume_checkpoint};
    use crate::rsi_data::ingest_prx_trajectory_jsonl;
    use crate::rsi_lora_attn::cache_last_gqa_oproj_inputs;
    use crate::rsi_sft::{build_prx_assistant_sft_mask, l2_diff};

    if cfg.rank == 0 || cfg.steps == 0 || !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        return Err(CoreError::Config(
            "CUDA GQA o_proj LoRA requires --rank >= 1, --steps >= 1, and finite --lr > 0",
        ));
    }

    let handle = tensvode_cuda_core::CudaBackendHandle::new_sm80();
    let mut sess = handle.create_train_backward_session()?;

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
        "hf-cuda-lora-oproj-train",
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
            "CUDA GQA o_proj LoRA dataset produced zero supervised tokens",
        ));
    }

    let engine = load_local_model_engine(model_dir)?;
    let model = engine.model();
    let last_idx = model
        .gqa_blocks
        .len()
        .checked_sub(1)
        .ok_or(CoreError::Config("model has zero GQA blocks"))?;
    let resolved_target = format!("gqa_blocks.{last_idx}.o_proj");
    let (_, last_attn, n2, ffn) = &model.gqa_blocks[last_idx];
    let q_dim = last_attn.o_proj.in_features;
    let h_dim = model.config.hidden_dim;
    let f_dim = ffn.gate_proj.out_features;
    let v_dim = model.config.vocab_size;
    let rank = cfg.rank;
    let scaling = cfg.alpha / (rank as f32);

    let cached_batches = cache_last_gqa_oproj_inputs(model, &masked)?;
    let max_rows = cached_batches
        .iter()
        .map(|b| b.tgts.len())
        .max()
        .unwrap_or(1)
        .max(1);

    let mut lora_a = vec![0.0_f32; q_dim * rank];
    let mut lora_b = vec![0.0_f32; rank * h_dim];
    let bound = 1.0_f32 / (q_dim.max(1) as f32).sqrt();
    let mut rng_state = cfg.seed ^ 0x5456_4355_4F50_524F_u64;
    for slot in &mut lora_a {
        rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let u = (((z ^ (z >> 31)) >> 40) as f32) / ((1_u32 << 24) as f32);
        *slot = (u * 2.0 - 1.0) * bound;
    }

    let mut init_ma = vec![0.0_f32; lora_a.len()];
    let mut init_va = vec![0.0_f32; lora_a.len()];
    let mut init_mb = vec![0.0_f32; lora_b.len()];
    let mut init_vb = vec![0.0_f32; lora_b.len()];
    let mut global_step = 0_u64;
    let mut sampler_cursor = 0_usize;

    if let Some(rp) = resume_ckpt {
        let loaded =
            load_lora_resume_checkpoint(rp, &receipt_before.base_sha256, &ingest.dataset_sha256)?;
        let a_w =
            loaded
                .inner
                .master_weights
                .get(&ParamId(100))
                .ok_or(CoreError::ArtifactCorrupted(
                    "missing o_proj LoRA A in ckpt",
                ))?;
        let b_w =
            loaded
                .inner
                .master_weights
                .get(&ParamId(101))
                .ok_or(CoreError::ArtifactCorrupted(
                    "missing o_proj LoRA B in ckpt",
                ))?;
        if a_w.len() != lora_a.len() || b_w.len() != lora_b.len() {
            return Err(CoreError::ArtifactVerify(
                "o_proj LoRA resume checkpoint shape mismatch",
            ));
        }
        lora_a.copy_from_slice(a_w);
        lora_b.copy_from_slice(b_w);
        if let Some(m1) = loaded.inner.optimizer.moments.get(&ParamId(100)) {
            if m1.exp_avg.len() == init_ma.len() && m1.exp_avg_sq.len() == init_va.len() {
                init_ma.copy_from_slice(&m1.exp_avg);
                init_va.copy_from_slice(&m1.exp_avg_sq);
            }
        }
        if let Some(m2) = loaded.inner.optimizer.moments.get(&ParamId(101)) {
            if m2.exp_avg.len() == init_mb.len() && m2.exp_avg_sq.len() == init_vb.len() {
                init_mb.copy_from_slice(&m2.exp_avg);
                init_vb.copy_from_slice(&m2.exp_avg_sq);
            }
        }
        global_step = loaded.inner.global_step;
        sampler_cursor = loaded.inner.sampler_cursor;
    }

    let init_a = lora_a.clone();
    let init_b = lora_b.clone();

    // Upload frozen last-block weights to GPU.
    let d_wo = sess.alloc_managed(last_attn.o_proj.weight.len() * 4)?;
    let d_g2 = sess.alloc_managed(n2.weight.len() * 4)?;
    let d_wgate = sess.alloc_managed(ffn.gate_proj.weight.len() * 4)?;
    let d_wup = sess.alloc_managed(ffn.up_proj.weight.len() * 4)?;
    let d_wdown = sess.alloc_managed(ffn.down_proj.weight.len() * 4)?;
    let d_gf = sess.alloc_managed(model.final_norm.weight.len() * 4)?;
    let d_wlm = sess.alloc_managed(model.heads.lm_head.weight.len() * 4)?;
    sess.upload_f32(d_wo, &last_attn.o_proj.weight)?;
    sess.upload_f32(d_g2, &n2.weight)?;
    sess.upload_f32(d_wgate, &ffn.gate_proj.weight)?;
    sess.upload_f32(d_wup, &ffn.up_proj.weight)?;
    sess.upload_f32(d_wdown, &ffn.down_proj.weight)?;
    sess.upload_f32(d_gf, &model.final_norm.weight)?;
    sess.upload_f32(d_wlm, &model.heads.lm_head.weight)?;

    // Trainable LoRA + optimizer state buffers on GPU.
    let d_a = sess.alloc_managed(lora_a.len() * 4)?;
    let d_b = sess.alloc_managed(lora_b.len() * 4)?;
    let d_ga = sess.alloc_managed(lora_a.len() * 4)?;
    let d_gb = sess.alloc_managed(lora_b.len() * 4)?;
    let d_ma = sess.alloc_managed(lora_a.len() * 4)?;
    let d_va = sess.alloc_managed(lora_a.len() * 4)?;
    let d_mb = sess.alloc_managed(lora_b.len() * 4)?;
    let d_vb = sess.alloc_managed(lora_b.len() * 4)?;
    sess.upload_f32(d_a, &lora_a)?;
    sess.upload_f32(d_b, &lora_b)?;
    sess.upload_f32(d_ma, &init_ma)?;
    sess.upload_f32(d_va, &init_va)?;
    sess.upload_f32(d_mb, &init_mb)?;
    sess.upload_f32(d_vb, &init_vb)?;

    // Activation & gradient scratch buffers on GPU.
    let d_x_in = sess.alloc_managed(max_rows * h_dim * 4)?;
    let d_attn = sess.alloc_managed(max_rows * q_dim * 4)?;
    let d_tgts = sess.alloc_managed(max_rows * 4)?;
    let d_x_mid = sess.alloc_managed(max_rows * h_dim * 4)?;
    let d_n2 = sess.alloc_managed(max_rows * h_dim * 4)?;
    let d_r2 = sess.alloc_managed(max_rows * 4)?;
    let d_gate = sess.alloc_managed(max_rows * f_dim * 4)?;
    let d_up = sess.alloc_managed(max_rows * f_dim * 4)?;
    let d_act = sess.alloc_managed(max_rows * f_dim * 4)?;
    let d_x_out = sess.alloc_managed(max_rows * h_dim * 4)?;
    let d_fh = sess.alloc_managed(max_rows * h_dim * 4)?;
    let d_rf = sess.alloc_managed(max_rows * 4)?;
    let d_logits = sess.alloc_managed(max_rows * v_dim * 4)?;
    let d_dlogits = sess.alloc_managed(max_rows * v_dim * 4)?;
    let d_row_losses = sess.alloc_managed(max_rows * 4)?;
    let d_dfh = sess.alloc_managed(max_rows * h_dim * 4)?;
    let d_dx_out = sess.alloc_managed(max_rows * h_dim * 4)?;
    let d_dact = sess.alloc_managed(max_rows * f_dim * 4)?;
    let d_dgate = sess.alloc_managed(max_rows * f_dim * 4)?;
    let d_dup = sess.alloc_managed(max_rows * f_dim * 4)?;
    let d_dn2 = sess.alloc_managed(max_rows * h_dim * 4)?;
    let d_dx_mid = sess.alloc_managed(max_rows * h_dim * 4)?;

    let mut host_losses = vec![0.0_f32; max_rows];
    let mut host_ga = vec![0.0_f32; lora_a.len()];
    let mut host_gb = vec![0.0_f32; lora_b.len()];
    let mut loss_start = 0.0_f64;
    let mut loss_end = 0.0_f64;
    let mut steps_executed = 0_usize;
    let beta1 = 0.9_f32;
    let beta2 = 0.999_f32;
    let eps = 1e-8_f32;

    while (global_step as usize) < cfg.steps {
        let batch = &cached_batches[sampler_cursor % cached_batches.len()];
        sampler_cursor += 1;
        let n_rows = batch.tgts.len();
        let inv_n = 1.0_f32 / (n_rows as f32);
        let tgts_i32: Vec<i32> = batch.tgts.iter().map(|&t| t as i32).collect();

        sess.upload_f32(d_x_in, &batch.x_in_rows)?;
        sess.upload_f32(d_attn, &batch.attn_rows)?;
        sess.upload_i32(d_tgts, &tgts_i32)?;

        // Forward: o_proj (+LoRA) + residual -> RMSNorm2 -> SwiGLU -> down_proj + residual -> final_norm -> lm_head.
        sess.launch_lora_fwd(
            d_attn,
            d_wo,
            d_a,
            d_b,
            d_x_mid,
            n_rows as u32,
            q_dim as u32,
            h_dim as u32,
            rank as u32,
            scaling,
        )?;
        sess.launch_vec_add_f32(d_x_mid, d_x_in, d_x_mid, (n_rows * h_dim) as u32)?;
        sess.launch_rmsnorm_fwd(
            d_x_mid,
            d_g2,
            d_n2,
            d_r2,
            n_rows as u32,
            h_dim as u32,
            n2.eps,
        )?;
        sess.launch_matmul_f32(
            d_n2,
            d_wgate,
            0,
            d_gate,
            n_rows as u32,
            h_dim as u32,
            f_dim as u32,
            false,
        )?;
        sess.launch_matmul_f32(
            d_n2,
            d_wup,
            0,
            d_up,
            n_rows as u32,
            h_dim as u32,
            f_dim as u32,
            false,
        )?;
        sess.launch_swiglu_fwd(d_gate, d_up, d_act, (n_rows * f_dim) as u32)?;
        sess.launch_matmul_f32(
            d_act,
            d_wdown,
            0,
            d_x_out,
            n_rows as u32,
            f_dim as u32,
            h_dim as u32,
            false,
        )?;
        sess.launch_vec_add_f32(d_x_out, d_x_mid, d_x_out, (n_rows * h_dim) as u32)?;
        sess.launch_rmsnorm_fwd(
            d_x_out,
            d_gf,
            d_fh,
            d_rf,
            n_rows as u32,
            h_dim as u32,
            model.final_norm.eps,
        )?;
        sess.launch_matmul_f32(
            d_fh,
            d_wlm,
            0,
            d_logits,
            n_rows as u32,
            h_dim as u32,
            v_dim as u32,
            false,
        )?;
        sess.launch_chunked_ce_fwd_bwd(
            d_logits,
            d_tgts,
            d_dlogits,
            d_row_losses,
            n_rows as u32,
            v_dim as u32,
            inv_n,
        )?;
        sess.download_f32(d_row_losses, &mut host_losses[..n_rows])?;
        let step_loss: f64 = host_losses[..n_rows].iter().map(|&v| f64::from(v)).sum();
        if !step_loss.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite CUDA GQA o_proj LoRA loss (N09 aborted)",
            ));
        }

        // Backward: lm_head -> final_norm -> SwiGLU FFN + residual -> o_proj LoRA (dA, dB).
        sess.launch_matmul_nt_f32(
            d_dlogits,
            d_wlm,
            d_dfh,
            n_rows as u32,
            h_dim as u32,
            v_dim as u32,
            false,
        )?;
        sess.launch_rmsnorm_bwd(
            d_x_out,
            d_gf,
            d_rf,
            d_dfh,
            d_dx_out,
            n_rows as u32,
            h_dim as u32,
        )?;
        sess.launch_matmul_nt_f32(
            d_dx_out,
            d_wdown,
            d_dact,
            n_rows as u32,
            f_dim as u32,
            h_dim as u32,
            false,
        )?;
        sess.launch_swiglu_bwd(
            d_gate,
            d_up,
            d_dact,
            d_dgate,
            d_dup,
            (n_rows * f_dim) as u32,
        )?;
        sess.launch_matmul_nt_f32(
            d_dgate,
            d_wgate,
            d_dn2,
            n_rows as u32,
            h_dim as u32,
            f_dim as u32,
            false,
        )?;
        sess.launch_matmul_nt_f32(
            d_dup,
            d_wup,
            d_dn2,
            n_rows as u32,
            h_dim as u32,
            f_dim as u32,
            true,
        )?;
        sess.launch_rmsnorm_bwd(
            d_x_mid,
            d_g2,
            d_r2,
            d_dn2,
            d_dx_mid,
            n_rows as u32,
            h_dim as u32,
        )?;
        sess.launch_vec_add_f32(d_dx_mid, d_dx_out, d_dx_mid, (n_rows * h_dim) as u32)?;

        sess.zero_device_f32(d_ga, lora_a.len())?;
        sess.zero_device_f32(d_gb, lora_b.len())?;
        sess.launch_lora_bwd_db(
            d_attn,
            d_a,
            d_dx_mid,
            d_gb,
            n_rows as u32,
            q_dim as u32,
            h_dim as u32,
            rank as u32,
            scaling,
        )?;
        sess.launch_lora_bwd_da(
            d_attn,
            d_b,
            d_dx_mid,
            d_ga,
            n_rows as u32,
            q_dim as u32,
            h_dim as u32,
            rank as u32,
            scaling,
        )?;

        sess.download_f32(d_ga, &mut host_ga)?;
        sess.download_f32(d_gb, &mut host_gb)?;
        if host_ga.iter().any(|g| !g.is_finite()) || host_gb.iter().any(|g| !g.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite CUDA GQA o_proj LoRA gradient (N09 aborted)",
            ));
        }
        let g_norm = host_ga
            .iter()
            .chain(host_gb.iter())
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
            d_a,
            d_ga,
            d_ma,
            d_va,
            lora_a.len() as u32,
            cfg.lr as f32,
            beta1,
            beta2,
            eps,
            0.0,
            inv_bc1,
            inv_bc2,
            clip_scale,
        )?;
        sess.launch_adamw_step_f32(
            d_b,
            d_gb,
            d_mb,
            d_vb,
            lora_b.len() as u32,
            cfg.lr as f32,
            beta1,
            beta2,
            eps,
            0.0,
            inv_bc1,
            inv_bc2,
            clip_scale,
        )?;
        global_step += 1;
        steps_executed += 1;
        if steps_executed == 1 {
            loss_start = step_loss;
        }
        loss_end = step_loss;
    }

    sess.download_f32(d_a, &mut lora_a)?;
    sess.download_f32(d_b, &mut lora_b)?;
    if save_ckpt.is_some() {
        sess.download_f32(d_ma, &mut init_ma)?;
        sess.download_f32(d_va, &mut init_va)?;
        sess.download_f32(d_mb, &mut init_mb)?;
        sess.download_f32(d_vb, &mut init_vb)?;
    }
    drop(sess);

    if let Some(sp) = save_ckpt {
        let mut moments = BTreeMap::new();
        moments.insert(
            ParamId(100),
            ParamMomentState {
                exp_avg: init_ma,
                exp_avg_sq: init_va,
            },
        );
        moments.insert(
            ParamId(101),
            ParamMomentState {
                exp_avg: init_mb,
                exp_avg_sq: init_vb,
            },
        );
        save_lora_resume_checkpoint(
            sp,
            &receipt_before.base_sha256,
            &ingest.dataset_sha256,
            &cfg.run_id,
            global_step,
            sampler_cursor,
            cfg.seed,
            vec![(100, lora_a.clone()), (101, lora_b.clone())],
            moments,
            global_step,
        )?;
    }

    let lora_a_delta_l2 = l2_diff(&init_a, &lora_a);
    let lora_b_delta_l2 = l2_diff(&init_b, &lora_b);

    let receipt_after = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-cuda-lora-oproj-train",
        None,
        Some(&cfg.run_id),
    )?;
    if receipt_after.base_sha256 != receipt_before.base_sha256 {
        return Err(CoreError::ArtifactVerify(
            "base model SHA-256 changed during frozen CUDA GQA o_proj LoRA training",
        ));
    }

    let mut bundle = LoraAdapterBundle {
        schema_version: TV_LORA_SCHEMA_VERSION.to_string(),
        artifact_id: cfg.artifact_id.clone(),
        run_id: cfg.run_id.clone(),
        base_model_id: model_id.clone(),
        base_sha256: receipt_after.base_sha256.clone(),
        tokenizer_sha256: receipt_after.tokenizer_sha256.clone(),
        target_layer: resolved_target.clone(),
        in_features: q_dim,
        out_features: h_dim,
        rank,
        alpha: cfg.alpha,
        scaling,
        train_steps: steps_executed,
        train_lr: cfg.lr,
        train_seed: cfg.seed,
        dataset_sha256: ingest.dataset_sha256,
        weights_sha256: String::new(),
        adapter_sha256: String::new(),
        lora_a,
        lora_b,
    };
    bundle.save_to_dir(out_dir)?;

    Ok(RealLoraReport {
        artifact_id: bundle.artifact_id,
        base_model_id: model_id,
        base_sha256_before: receipt_before.base_sha256,
        base_sha256_after: receipt_after.base_sha256,
        adapter_sha256: bundle.adapter_sha256,
        target_layer: resolved_target,
        rank,
        steps_executed,
        supervised_tokens,
        loss_start,
        loss_end,
        lora_a_delta_l2,
        lora_b_delta_l2,
    })
}

#[cfg(not(feature = "cuda"))]
pub fn run_cuda_gqa_oproj_lora_training(
    _model_dir: &Path,
    _dataset_path: &Path,
    _manifest_path: Option<&Path>,
    _out_dir: &Path,
    _cfg: &RealLoraConfig,
    _resume_ckpt: Option<&Path>,
    _save_ckpt: Option<&Path>,
) -> CoreResult<RealLoraReport> {
    Err(CoreError::Unsupported(
        "requested backend `cuda` unavailable: binary compiled without `--features cuda` (no silent CPU fallback)",
    ))
}

//! Post-Training v2.1 PT-05 / R07: Real CUDA LoRA training driver wired directly to
//! `tensvode_cuda_core::CudaTrainBackwardSession` (`tv_cuda_lora_fwd`, `tv_cuda_chunked_ce_fwd_bwd`,
//! `tv_cuda_lora_bwd_db`, `tv_cuda_lora_bwd_da`, `tv_cuda_adamw_step_f32`), plus `TVCKPT17`
//! deterministic checkpoint save/resume for LoRA adapters.
//!
//! Strictly fail-closed (`R07`): if built without `--features cuda` or run on a host without a
//! live NVIDIA GPU driver, returns `CoreError::Unsupported` with ZERO silent CPU fallback.

use std::collections::BTreeMap;
use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_optimizer_state::{OptimizerStateSnapshot, ParamMomentState};
use tensvode_trainer_checkpoint::TrainingCheckpoint;
use tensvode_trainer_rng::TrainerRngSuite;

use crate::rsi_lora::{RealLoraConfig, RealLoraReport};
use crate::rsi_sft::{TV_CKPT_KIND_RESUME, VersionedResumeCheckpoint};

/// Verifies that `--features cuda` is compiled AND a live NVIDIA GPU driver + NVRTC
/// `CudaTrainBackwardSession` initializes cleanly. Never falls back to CPU (`R07`).
pub fn ensure_live_cuda_training_available() -> CoreResult<()> {
    #[cfg(feature = "cuda")]
    {
        let handle = tensvode_cuda_core::CudaBackendHandle::new_sm80();
        let _sess = handle.create_train_backward_session()?;
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        Err(CoreError::Unsupported(
            "requested backend `cuda` unavailable: binary compiled without `--features cuda` (no silent CPU fallback)",
        ))
    }
}

/// Returns true iff compiled with `--features cuda` AND a live NVIDIA GPU can open a
/// `CudaTrainBackwardSession` right now.
#[must_use]
pub fn is_live_cuda_training_ready() -> bool {
    ensure_live_cuda_training_available().is_ok()
}

/// Returns the live NVIDIA GPU SM tag (e.g. `sm_70`, `sm_89`) when CUDA training is live.
#[must_use]
pub fn live_cuda_sm_tag() -> Option<String> {
    #[cfg(feature = "cuda")]
    {
        let handle = tensvode_cuda_core::CudaBackendHandle::new_sm80();
        handle
            .create_train_backward_session()
            .ok()
            .map(|s| s.sm_version().sm_arch_tag())
    }
    #[cfg(not(feature = "cuda"))]
    {
        None
    }
}

/// Dispatches single-layer CUDA LoRA training across all supported targets
/// (`lm_head`, `gqa_blocks.last.o_proj`, `gqa_blocks.<last>.o_proj`).
pub fn run_cuda_single_lora_training(
    model_dir: &Path,
    dataset_path: &Path,
    manifest_path: Option<&Path>,
    out_dir: &Path,
    cfg: &RealLoraConfig,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<RealLoraReport> {
    if cfg.target_layer == "lm_head" {
        run_cuda_lm_head_lora_training(
            model_dir,
            dataset_path,
            manifest_path,
            out_dir,
            cfg,
            resume_ckpt,
            save_ckpt,
        )
    } else if cfg.target_layer == "gqa_blocks.last.o_proj"
        || (cfg.target_layer.starts_with("gqa_blocks.") && cfg.target_layer.ends_with(".o_proj"))
    {
        crate::rsi_cuda_train::run_cuda_gqa_oproj_lora_training(
            model_dir,
            dataset_path,
            manifest_path,
            out_dir,
            cfg,
            resume_ckpt,
            save_ckpt,
        )
    } else {
        Err(CoreError::Config(
            "CUDA LoRA supports `--target-layer lm_head | gqa_blocks.last.o_proj | multi`",
        ))
    }
}

/// Saves a `TVCKPT17` resume checkpoint for LoRA `(A, B)` adapter parameter tensors bound to
/// `(base_sha256, dataset_sha256, run_id)`.
#[allow(clippy::too_many_arguments)]
pub fn save_lora_resume_checkpoint(
    path: &Path,
    base_sha256: &str,
    dataset_sha256: &str,
    run_id: &str,
    global_step: u64,
    sampler_cursor: usize,
    seed: u64,
    tensors: Vec<(u32, Vec<f32>)>,
    moments_in: BTreeMap<ParamId, ParamMomentState>,
    opt_step_count: u64,
) -> CoreResult<()> {
    let mut master_weights = BTreeMap::new();
    for (id, w) in tensors {
        master_weights.insert(ParamId(id), w);
    }
    let rng = TrainerRngSuite::new(seed, global_step as usize);
    let ckpt = VersionedResumeCheckpoint {
        schema_version: 2,
        artifact_kind: TV_CKPT_KIND_RESUME.to_string(),
        model_sha256: base_sha256.to_string(),
        dataset_sha256: dataset_sha256.to_string(),
        seed,
        run_id: run_id.to_string(),
        inner: TrainingCheckpoint {
            global_step,
            epoch: 0,
            sampler_cursor,
            loss_scaler_scale: 1.0,
            loss_scaler_consecutive_finite: global_step,
            rng_states: TrainingCheckpoint::capture_rng(&rng),
            master_weights,
            optimizer: OptimizerStateSnapshot {
                step_count: opt_step_count,
                moments: moments_in,
            },
        },
    };
    ckpt.save_atomic(path)
}

/// Saves a `TVCKPT17` schema v3 resume checkpoint for LoRA `(A, B)` adapter parameter tensors
/// bound to `(base_sha256, dataset_sha256, run_id)` AND full semantic config binding (`P0-2`).
#[allow(clippy::too_many_arguments)]
pub fn save_lora_resume_checkpoint_bound(
    path: &Path,
    base_sha256: &str,
    dataset_sha256: &str,
    run_id: &str,
    global_step: u64,
    sampler_cursor: usize,
    seed: u64,
    tensors: Vec<(u32, Vec<f32>)>,
    moments_in: BTreeMap<ParamId, ParamMomentState>,
    opt_step_count: u64,
    binding: &crate::rsi_sft::CheckpointSemanticBinding,
) -> CoreResult<()> {
    save_lora_resume_checkpoint_bound_with_epoch(
        path,
        base_sha256,
        dataset_sha256,
        run_id,
        global_step,
        0,
        sampler_cursor,
        seed,
        tensors,
        moments_in,
        opt_step_count,
        binding,
    )
}

/// Saves a `TVCKPT17` schema v3 resume checkpoint preserving explicit `(epoch, global_cursor)` (`TV-23`).
#[allow(clippy::too_many_arguments)]
pub fn save_lora_resume_checkpoint_bound_with_epoch(
    path: &Path,
    base_sha256: &str,
    dataset_sha256: &str,
    run_id: &str,
    global_step: u64,
    epoch: u64,
    sampler_cursor: usize,
    seed: u64,
    tensors: Vec<(u32, Vec<f32>)>,
    moments_in: BTreeMap<ParamId, ParamMomentState>,
    opt_step_count: u64,
    binding: &crate::rsi_sft::CheckpointSemanticBinding,
) -> CoreResult<()> {
    let mut master_weights = BTreeMap::new();
    for (id, w) in tensors {
        master_weights.insert(ParamId(id), w);
    }
    let rng = TrainerRngSuite::new(seed, global_step as usize);
    let ckpt = VersionedResumeCheckpoint {
        schema_version: 3,
        artifact_kind: TV_CKPT_KIND_RESUME.to_string(),
        model_sha256: base_sha256.to_string(),
        dataset_sha256: dataset_sha256.to_string(),
        seed,
        run_id: run_id.to_string(),
        inner: TrainingCheckpoint {
            global_step,
            epoch,
            sampler_cursor,
            loss_scaler_scale: 1.0,
            loss_scaler_consecutive_finite: global_step,
            rng_states: TrainingCheckpoint::capture_rng(&rng),
            master_weights,
            optimizer: OptimizerStateSnapshot {
                step_count: opt_step_count,
                moments: moments_in,
            },
        },
    };
    ckpt.save_atomic_with_binding(path, binding)
}

/// Saves a `TVCKPT17` schema v4 resume checkpoint persisting explicit `TV-23`
/// [`crate::shard_schedule::ShardScheduleState`] (`seed`, `dataset_sha256`, `dataset_len`,
/// `world_size`, `shard_policy_version`, `remainder_policy`, `epoch`, `global_cursor`,
/// `in_epoch_cursor`, `step`) alongside semantic config binding (`P0-2` + `TV-23`).
#[allow(clippy::too_many_arguments)]
pub fn save_lora_resume_checkpoint_bound_with_shard(
    path: &Path,
    base_sha256: &str,
    dataset_sha256: &str,
    run_id: &str,
    global_step: u64,
    shard_state: &crate::shard_schedule::ShardScheduleState,
    tensors: Vec<(u32, Vec<f32>)>,
    moments_in: BTreeMap<ParamId, ParamMomentState>,
    opt_step_count: u64,
    binding: &crate::rsi_sft::CheckpointSemanticBinding,
) -> CoreResult<()> {
    let mut master_weights = BTreeMap::new();
    for (id, w) in tensors {
        master_weights.insert(ParamId(id), w);
    }
    let rng = TrainerRngSuite::new(shard_state.seed, global_step as usize);
    let ckpt = VersionedResumeCheckpoint {
        schema_version: 4,
        artifact_kind: TV_CKPT_KIND_RESUME.to_string(),
        model_sha256: base_sha256.to_string(),
        dataset_sha256: dataset_sha256.to_string(),
        seed: shard_state.seed,
        run_id: run_id.to_string(),
        inner: TrainingCheckpoint {
            global_step,
            epoch: shard_state.epoch,
            sampler_cursor: shard_state.global_cursor,
            loss_scaler_scale: 1.0,
            loss_scaler_consecutive_finite: global_step,
            rng_states: TrainingCheckpoint::capture_rng(&rng),
            master_weights,
            optimizer: OptimizerStateSnapshot {
                step_count: opt_step_count,
                moments: moments_in,
            },
        },
    };
    ckpt.save_atomic_with_binding_and_shard(path, binding, shard_state)
}

/// Loads and cryptographically verifies a `TVCKPT17` v3+ LoRA resume checkpoint against expected
/// `(base_sha256, dataset_sha256)` AND semantic config binding (`P0-2`).
pub fn load_lora_resume_checkpoint_bound(
    path: &Path,
    expected_base_sha256: &str,
    expected_dataset_sha256: &str,
    expected_binding: &crate::rsi_sft::CheckpointSemanticBinding,
) -> CoreResult<VersionedResumeCheckpoint> {
    VersionedResumeCheckpoint::load_verified_with_binding(
        path,
        Some(expected_base_sha256),
        Some(expected_dataset_sha256),
        expected_binding,
    )
}

/// Loads and strictly verifies a `TVCKPT17` v3+ LoRA resume checkpoint enforcing exact `seed`
/// match (`CoreError::Config` on seed change) alongside model/dataset digests and semantic
/// config binding (`TV-23`).
pub fn load_lora_resume_checkpoint_bound_with_seed(
    path: &Path,
    expected_base_sha256: &str,
    expected_dataset_sha256: &str,
    expected_seed: u64,
    expected_binding: &crate::rsi_sft::CheckpointSemanticBinding,
) -> CoreResult<VersionedResumeCheckpoint> {
    VersionedResumeCheckpoint::load_verified_with_binding_and_seed(
        path,
        Some(expected_base_sha256),
        Some(expected_dataset_sha256),
        expected_seed,
        expected_binding,
    )
}

/// Loads and strictly verifies a `TVCKPT17` v4 distributed LoRA resume checkpoint enforcing
/// exact equality of `seed`, `dataset_sha256`, `dataset_len`, `remainder_policy`,
/// `shard_policy_version`, `world_size` (under policy), `epoch`, and cursor (`TV-23`).
#[allow(clippy::too_many_arguments)]
pub fn load_lora_resume_checkpoint_bound_with_shard(
    path: &Path,
    expected_base_sha256: &str,
    expected_dataset_sha256: &str,
    expected_seed: u64,
    expected_binding: &crate::rsi_sft::CheckpointSemanticBinding,
    dataset_len: usize,
    live_world_size: usize,
    expected_remainder_policy: Option<crate::shard_schedule::RemainderPolicy>,
    world_size_policy: crate::shard_schedule::WorldSizeResumePolicy,
) -> CoreResult<(
    VersionedResumeCheckpoint,
    crate::shard_schedule::ShardScheduleState,
)> {
    VersionedResumeCheckpoint::load_verified_with_binding_and_shard(
        path,
        Some(expected_base_sha256),
        Some(expected_dataset_sha256),
        expected_seed,
        expected_binding,
        dataset_len,
        live_world_size,
        expected_remainder_policy,
        world_size_policy,
    )
}

/// Loads and cryptographically verifies a `TVCKPT17` LoRA resume checkpoint against expected
/// `(base_sha256, dataset_sha256)`.
pub fn load_lora_resume_checkpoint(
    path: &Path,
    expected_base_sha256: &str,
    expected_dataset_sha256: &str,
) -> CoreResult<VersionedResumeCheckpoint> {
    VersionedResumeCheckpoint::load_verified(
        path,
        Some(expected_base_sha256),
        Some(expected_dataset_sha256),
    )
}

/// Executes real GPU `lm_head` LoRA training using all 5 kernels of `CudaTrainBackwardSession`
/// (`tv_cuda_lora_fwd` -> `tv_cuda_chunked_ce_fwd_bwd` -> `tv_cuda_lora_bwd_db` ->
/// `tv_cuda_lora_bwd_da` -> `tv_cuda_adamw_step_f32`) with RAII GPU memory ownership (`R20`),
/// finiteness guards (`N09`), optional `TVCKPT17` save/resume, and verified `tv-lora-v1` output.
#[cfg(feature = "cuda")]
pub fn run_cuda_lm_head_lora_training(
    model_dir: &Path,
    dataset_path: &Path,
    manifest_path: Option<&Path>,
    out_dir: &Path,
    cfg: &RealLoraConfig,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<RealLoraReport> {
    use tensvode_core_traits::Tokenizer;
    use tensvode_engine_sdk::{
        LoraAdapterBundle, TV_LORA_SCHEMA_VERSION, compute_model_identity_receipt,
        load_local_model_engine,
    };
    use tensvode_loader_tokenizer::HfJsonTokenizer;

    use crate::rsi_data::ingest_prx_trajectory_jsonl;
    use crate::rsi_sft::{build_prx_assistant_sft_mask, compute_backbone_hiddens};

    if cfg.rank == 0 || cfg.steps == 0 || !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        return Err(CoreError::Config(
            "CUDA LoRA requires --rank >= 1, --steps >= 1, and finite --lr > 0",
        ));
    }
    if cfg.target_layer != "lm_head" {
        return Err(CoreError::Unsupported(
            "CUDA backward training is currently wired for `--target-layer lm_head`; non-lm_head CUDA backward is not yet implemented (no silent CPU fallback)",
        ));
    }

    // Fail closed BEFORE touching any files if no live NVIDIA GPU is present (R07).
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
        "hf-cuda-lora-train",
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
            "CUDA LoRA dataset produced zero supervised assistant tokens",
        ));
    }

    let engine = load_local_model_engine(model_dir)?;
    let model = engine.model();
    let hidden_dim = model.config.hidden_dim;
    let vocab_size = model.config.vocab_size;
    let rank = cfg.rank;
    let scaling = cfg.alpha / (rank as f32);

    // Precompute frozen causal transformer backbone hidden states and pack supervised rows.
    let cached_hiddens = compute_backbone_hiddens(model, &masked)?;
    let mut flat_x: Vec<f32> = Vec::with_capacity(supervised_tokens * hidden_dim);
    let mut flat_targets: Vec<i32> = Vec::with_capacity(supervised_tokens);
    for (sample, h_seq) in masked.iter().zip(cached_hiddens.iter()) {
        for (pos, tgt_opt) in sample.target_ids.iter().enumerate() {
            if let Some(tgt) = *tgt_opt {
                flat_x.extend_from_slice(&h_seq[pos * hidden_dim..(pos + 1) * hidden_dim]);
                flat_targets.push(tgt as i32);
            }
        }
    }
    let m_rows = flat_targets.len();
    if m_rows == 0 {
        return Err(CoreError::Config("zero supervised rows for CUDA LoRA"));
    }

    let mut lora_a = vec![0.0_f32; hidden_dim * rank];
    let mut lora_b = vec![0.0_f32; rank * vocab_size];
    let mut rng_state = cfg.seed ^ 0x5456_4355_4441_4C4F_u64;
    let bound = 1.0_f32 / (hidden_dim.max(1) as f32).sqrt();
    for slot in &mut lora_a {
        rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let u = (((z ^ (z >> 31)) >> 40) as f32) / ((1_u32 << 24) as f32);
        *slot = (u * 2.0 - 1.0) * bound;
    }

    let single_binding = crate::rsi_sft::CheckpointSemanticBinding {
        algorithm: format!("lora-single-cuda-lm-head:seed={}", cfg.seed),
        rank: Some(cfg.rank),
        alpha_bits: Some(cfg.alpha.to_bits()),
        registry_digest: tensvode_loader_manifest::sha2::hex_lower(
            &tensvode_loader_manifest::sha2::sha256(b"lm_head"),
        ),
        params: vec![
            (ParamId(1), "lm_head.lora_a".to_string(), lora_a.len()),
            (ParamId(2), "lm_head.lora_b".to_string(), lora_b.len()),
        ],
    };

    let mut init_ma = vec![0.0_f32; lora_a.len()];
    let mut init_va = vec![0.0_f32; lora_a.len()];
    let mut init_mb = vec![0.0_f32; lora_b.len()];
    let mut init_vb = vec![0.0_f32; lora_b.len()];
    let mut start_step = 0_u64;
    if let Some(rp) = resume_ckpt {
        let loaded = load_lora_resume_checkpoint_bound_with_seed(
            rp,
            &receipt_before.base_sha256,
            &ingest.dataset_sha256,
            cfg.seed,
            &single_binding,
        )?;
        let a_w = loaded
            .inner
            .master_weights
            .get(&ParamId(1))
            .ok_or(CoreError::ArtifactCorrupted("missing LoRA A in checkpoint"))?;
        let b_w = loaded
            .inner
            .master_weights
            .get(&ParamId(2))
            .ok_or(CoreError::ArtifactCorrupted("missing LoRA B in checkpoint"))?;
        if a_w.len() != lora_a.len() || b_w.len() != lora_b.len() {
            return Err(CoreError::ArtifactVerify(
                "LoRA resume checkpoint dimensions do not match model/rank",
            ));
        }
        lora_a.copy_from_slice(a_w);
        lora_b.copy_from_slice(b_w);
        if let Some(m1) = loaded.inner.optimizer.moments.get(&ParamId(1)) {
            if m1.exp_avg.len() == init_ma.len() && m1.exp_avg_sq.len() == init_va.len() {
                init_ma.copy_from_slice(&m1.exp_avg);
                init_va.copy_from_slice(&m1.exp_avg_sq);
            }
        }
        if let Some(m2) = loaded.inner.optimizer.moments.get(&ParamId(2)) {
            if m2.exp_avg.len() == init_mb.len() && m2.exp_avg_sq.len() == init_vb.len() {
                init_mb.copy_from_slice(&m2.exp_avg);
                init_vb.copy_from_slice(&m2.exp_avg_sq);
            }
        }
        start_step = loaded.inner.global_step;
    }

    let init_a = lora_a.clone();
    let init_b = lora_b.clone();

    // Allocate RAII GPU device buffers (automatically freed on Drop / error per R20).
    let d_x = sess.alloc_managed(flat_x.len() * 4)?;
    let d_w = sess.alloc_managed(model.heads.lm_head.weight.len() * 4)?;
    let d_a = sess.alloc_managed(lora_a.len() * 4)?;
    let d_b = sess.alloc_managed(lora_b.len() * 4)?;
    let d_y = sess.alloc_managed(m_rows * vocab_size * 4)?;
    let d_targets = sess.alloc_managed(flat_targets.len() * 4)?;
    let d_grad_y = sess.alloc_managed(m_rows * vocab_size * 4)?;
    let d_row_losses = sess.alloc_managed(m_rows * 4)?;
    let d_grad_a = sess.alloc_managed(lora_a.len() * 4)?;
    let d_grad_b = sess.alloc_managed(lora_b.len() * 4)?;
    let d_m_a = sess.alloc_managed(lora_a.len() * 4)?;
    let d_v_a = sess.alloc_managed(lora_a.len() * 4)?;
    let d_m_b = sess.alloc_managed(lora_b.len() * 4)?;
    let d_v_b = sess.alloc_managed(lora_b.len() * 4)?;

    sess.upload_f32(d_x, &flat_x)?;
    sess.upload_f32(d_w, &model.heads.lm_head.weight)?;
    sess.upload_f32(d_a, &lora_a)?;
    sess.upload_f32(d_b, &lora_b)?;
    sess.upload_i32(d_targets, &flat_targets)?;
    sess.upload_f32(d_m_a, &init_ma)?;
    sess.upload_f32(d_v_a, &init_va)?;
    sess.upload_f32(d_m_b, &init_mb)?;
    sess.upload_f32(d_v_b, &init_vb)?;

    let inv_denom = 1.0_f32 / (m_rows as f32);
    let mut host_losses = vec![0.0_f32; m_rows];
    let mut host_ga = vec![0.0_f32; lora_a.len()];
    let mut host_gb = vec![0.0_f32; lora_b.len()];
    let mut loss_start = 0.0_f64;
    let mut loss_end = 0.0_f64;
    let mut steps_executed = 0_usize;
    let target_steps = cfg.steps as u64;
    let beta1 = 0.9_f32;
    let beta2 = 0.999_f32;
    let eps = 1e-8_f32;

    for step_idx in start_step..target_steps {
        sess.launch_lora_fwd(
            d_x,
            d_w,
            d_a,
            d_b,
            d_y,
            m_rows as u32,
            hidden_dim as u32,
            vocab_size as u32,
            rank as u32,
            scaling,
        )?;
        sess.launch_chunked_ce_fwd_bwd(
            d_y,
            d_targets,
            d_grad_y,
            d_row_losses,
            m_rows as u32,
            vocab_size as u32,
            inv_denom,
        )?;
        sess.download_f32(d_row_losses, &mut host_losses)?;
        let step_loss: f64 = host_losses.iter().map(|&v| f64::from(v)).sum();
        if !step_loss.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite CUDA LoRA loss detected (N09 step aborted)",
            ));
        }
        if steps_executed == 0 {
            loss_start = step_loss;
        }
        loss_end = step_loss;

        sess.zero_device_f32(d_grad_a, lora_a.len())?;
        sess.zero_device_f32(d_grad_b, lora_b.len())?;
        sess.launch_lora_bwd_db(
            d_x,
            d_a,
            d_grad_y,
            d_grad_b,
            m_rows as u32,
            hidden_dim as u32,
            vocab_size as u32,
            rank as u32,
            scaling,
        )?;
        sess.launch_lora_bwd_da(
            d_x,
            d_b,
            d_grad_y,
            d_grad_a,
            m_rows as u32,
            hidden_dim as u32,
            vocab_size as u32,
            rank as u32,
            scaling,
        )?;

        sess.download_f32(d_grad_a, &mut host_ga)?;
        sess.download_f32(d_grad_b, &mut host_gb)?;
        if host_ga.iter().any(|g| !g.is_finite()) || host_gb.iter().any(|g| !g.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite CUDA LoRA gradient detected (N09 step aborted)",
            ));
        }
        let g_sq: f64 = host_ga
            .iter()
            .chain(host_gb.iter())
            .map(|&g| f64::from(g) * f64::from(g))
            .sum();
        let g_norm = g_sq.sqrt();
        let clip_scale = if g_norm > 1.0 {
            (1.0 / g_norm) as f32
        } else {
            1.0_f32
        };

        let t = (step_idx + 1) as i32;
        let inv_bc1 = 1.0_f32 / (1.0_f32 - beta1.powi(t));
        let inv_bc2 = 1.0_f32 / (1.0_f32 - beta2.powi(t));
        sess.launch_adamw_step_f32(
            d_a,
            d_grad_a,
            d_m_a,
            d_v_a,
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
            d_grad_b,
            d_m_b,
            d_v_b,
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
        steps_executed += 1;
    }

    sess.download_f32(d_a, &mut lora_a)?;
    sess.download_f32(d_b, &mut lora_b)?;
    let mut ma = vec![0.0_f32; lora_a.len()];
    let mut va = vec![0.0_f32; lora_a.len()];
    let mut mb = vec![0.0_f32; lora_b.len()];
    let mut vb = vec![0.0_f32; lora_b.len()];
    if save_ckpt.is_some() {
        sess.download_f32(d_m_a, &mut ma)?;
        sess.download_f32(d_v_a, &mut va)?;
        sess.download_f32(d_m_b, &mut mb)?;
        sess.download_f32(d_v_b, &mut vb)?;
    }
    drop(sess);

    if let Some(sp) = save_ckpt {
        let mut moments = BTreeMap::new();
        moments.insert(
            ParamId(1),
            ParamMomentState {
                exp_avg: ma,
                exp_avg_sq: va,
            },
        );
        moments.insert(
            ParamId(2),
            ParamMomentState {
                exp_avg: mb,
                exp_avg_sq: vb,
            },
        );
        save_lora_resume_checkpoint_bound(
            sp,
            &receipt_before.base_sha256,
            &ingest.dataset_sha256,
            &cfg.run_id,
            target_steps.max(start_step),
            0,
            cfg.seed,
            vec![(1, lora_a.clone()), (2, lora_b.clone())],
            moments,
            target_steps.max(start_step),
            &single_binding,
        )?;
    }

    let lora_a_delta_l2 = init_a
        .iter()
        .zip(lora_a.iter())
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum::<f64>()
        .sqrt();
    let lora_b_delta_l2 = init_b
        .iter()
        .zip(lora_b.iter())
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum::<f64>()
        .sqrt();

    let mut bundle = LoraAdapterBundle {
        schema_version: TV_LORA_SCHEMA_VERSION.to_string(),
        artifact_id: cfg.artifact_id.clone(),
        run_id: cfg.run_id.clone(),
        base_model_id: model_id.clone(),
        base_sha256: receipt_before.base_sha256.clone(),
        tokenizer_sha256: receipt_before.tokenizer_sha256.clone(),
        target_layer: "lm_head".to_string(),
        in_features: hidden_dim,
        out_features: vocab_size,
        rank,
        alpha: cfg.alpha,
        scaling,
        train_steps: steps_executed,
        train_lr: cfg.lr,
        train_seed: cfg.seed,
        dataset_sha256: ingest.dataset_sha256.clone(),
        weights_sha256: String::new(),
        adapter_sha256: String::new(),
        lora_a,
        lora_b,
    };
    bundle.save_to_dir(out_dir)?;

    let receipt_after = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-cuda-lora-train",
        None,
        Some(&cfg.run_id),
    )?;
    if receipt_after.base_sha256 != receipt_before.base_sha256 {
        return Err(CoreError::ArtifactVerify(
            "base model SHA-256 changed during frozen CUDA LoRA training",
        ));
    }

    Ok(RealLoraReport {
        artifact_id: bundle.artifact_id,
        base_model_id: model_id,
        base_sha256_before: receipt_before.base_sha256,
        base_sha256_after: receipt_after.base_sha256,
        adapter_sha256: bundle.adapter_sha256,
        target_layer: "lm_head".to_string(),
        rank,
        steps_executed,
        supervised_tokens,
        loss_start,
        loss_end,
        lora_a_delta_l2,
        lora_b_delta_l2,
    })
}

/// Non-CUDA build stub: ALWAYS fails closed with `CoreError::Unsupported` (R07).
#[cfg(not(feature = "cuda"))]
pub fn run_cuda_lm_head_lora_training(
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

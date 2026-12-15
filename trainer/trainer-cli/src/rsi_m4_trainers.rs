//! Post-Training v2.1 M4 Real Training Loops:
//! - `PT-12`: Multi-Rank DDP / NCCL synchronized training (`N09` two-phase post-reduction vote,
//!   single global token denominator, 0-token / Inf / finite-overflow handling, atomic `TVCKPT17`).
//! - `PT-13`: Fixed-Loop (`K=1|2|3`) Inkling float recurrent transformer training with shared core
//!   weights, causal short-conv, SITU, softcap + L2 norm clip (`N13`), exact reverse-mode BPTT
//!   across all loops (`N08`), multi-target LoRA, reversible detach, and `TVCKPT17` save/resume.
//! - `PT-14`: Sigmoid Top-K MoE (`4e/top-2` and `128e/top-8`) zero-drop dispatch/combine training
//!   with unbiased combine weights (`N12`), per-expert LoRA exact backward + router `d_logits`,
//!   and `TVCKPT17` save/resume.

use std::collections::BTreeMap;
use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_core_types::ParamId;
use tensvode_distributed_ccl::InProcessRankComm;
use tensvode_distributed_core::CollectiveCommunicator;
use tensvode_distributed_ddp::ddp_allreduce_and_vote_finite;
use tensvode_engine_sdk::{compute_model_identity_receipt, load_local_model_engine};
use tensvode_loader_manifest::sha2::{hex_lower, sha256};
use tensvode_loader_tokenizer::HfJsonTokenizer;
use tensvode_optimizer_adamw::{AdamWConfig, AdamWOptimizer};
use tensvode_optimizer_core::ShardedParamGrad;
use tensvode_optimizer_state::{OptimizerStateSnapshot, ParamMomentState};
use tensvode_trainer_checkpoint::TrainingCheckpoint;
use tensvode_trainer_rng::TrainerRngSuite;

use crate::rsi_advanced_pt::{inkling_causal_sconv_fwd_bwd, inkling_situ_fwd_bwd};
use crate::rsi_data::ingest_prx_trajectory_jsonl;
use crate::rsi_post_train::{sigmoid_topk_moe_route, softcap_and_deriv};
use crate::rsi_sft::{
    CheckpointSemanticBinding, TV_CKPT_KIND_RESUME, VersionedResumeCheckpoint,
    build_prx_assistant_sft_mask, compute_backbone_hiddens, l2_diff,
};

pub const PARAM_DDP_HEAD: ParamId = ParamId(600);
pub const PARAM_INKLING_BASE: u32 = 700;
pub const PARAM_MOE_ROUTER: ParamId = ParamId(799);
pub const PARAM_MOE_EXPERT_BASE: u32 = 800;

pub(crate) fn det_init_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = (((s >> 33) as f64) / ((u32::MAX as f64) + 1.0)) * 2.0 - 1.0;
        out.push((u as f32) * scale);
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn save_m4_ckpt(
    path: &Path,
    model_sha: &str,
    ds_sha: &str,
    seed: u64,
    run_id: &str,
    global_step: u64,
    weights: BTreeMap<ParamId, Vec<f32>>,
    opt: &AdamWOptimizer,
    binding: &CheckpointSemanticBinding,
) -> CoreResult<()> {
    let mut moments = BTreeMap::new();
    for (&pid, w) in &weights {
        if let Some(st) = opt.states.get(&pid) {
            moments.insert(
                pid,
                ParamMomentState {
                    exp_avg: st.m.clone(),
                    exp_avg_sq: st.v.clone(),
                },
            );
        } else {
            moments.insert(
                pid,
                ParamMomentState {
                    exp_avg: vec![0.0_f32; w.len()],
                    exp_avg_sq: vec![0.0_f32; w.len()],
                },
            );
        }
    }
    let rng = TrainerRngSuite::new(seed, global_step as usize);
    let ckpt = VersionedResumeCheckpoint {
        schema_version: 3,
        artifact_kind: TV_CKPT_KIND_RESUME.to_string(),
        model_sha256: model_sha.to_string(),
        dataset_sha256: ds_sha.to_string(),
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
                step_count: opt.step_t,
                moments,
            },
        },
    };
    ckpt.save_atomic_with_binding(path, binding)
}

// =================================================================================================
// PT-12: Multi-Rank DDP / NCCL Synchronized Training Loop
// =================================================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DdpFaultInjection {
    None,
    ZeroTokenRank,
    InfRank,
    FiniteOverflow,
}

impl DdpFaultInjection {
    pub fn parse(raw: Option<&str>) -> CoreResult<Self> {
        match raw.map(str::trim) {
            None | Some("") | Some("none") => Ok(Self::None),
            Some("zero_rank") => Ok(Self::ZeroTokenRank),
            Some("inf_rank") | Some("non_finite_rank") => Ok(Self::InfRank),
            Some("finite_overflow") => Ok(Self::FiniteOverflow),
            _ => Err(CoreError::Config(
                "invalid --inject-fault (expected none|zero_rank|inf_rank|non_finite_rank|finite_overflow)",
            )),
        }
    }
}

#[derive(Clone, Debug)]
pub struct DdpTrainConfig {
    pub world_size: usize,
    pub steps: usize,
    pub lr: f64,
    pub max_seq_len: usize,
    pub seed: u64,
    pub run_id: String,
    pub use_cuda: bool,
    pub verify_parity: bool,
    pub inject_fault: DdpFaultInjection,
}

#[derive(Clone, Debug)]
pub struct DdpTrainReport {
    pub model_id: String,
    pub base_sha256: String,
    pub backend: String,
    pub world_size: usize,
    pub requested_topology: crate::shard_schedule::DistributedTopologySpec,
    pub actual_topology: crate::shard_schedule::DistributedTopologySpec,
    pub start_step: u64,
    pub steps_requested: usize,
    pub steps_applied: usize,
    pub end_step: u64,
    pub steps_skipped_nonfinite: usize,
    pub global_tokens_per_step: usize,
    pub loss_start: f64,
    pub loss_end: f64,
    pub max_rank_weight_diff: f64,
    pub max_rank_weight_diff_verified: Option<f64>,
    pub parity_vs_single_rank_diff: Option<f64>,
    pub param_l2_delta: f64,
}

pub(crate) fn compute_unnorm_lm_head_ce(
    h_rows: &[f32],
    tgts: &[usize],
    w: &[f32],
    h_dim: usize,
    v_size: usize,
) -> (f64, Vec<f32>) {
    let mut loss_sum = 0.0_f64;
    let mut grad = vec![0.0_f32; h_dim * v_size];
    let mut logits = vec![0.0_f64; v_size];
    let mut probs = vec![0.0_f64; v_size];
    for (row_idx, &tgt) in tgts.iter().enumerate() {
        let h = &h_rows[row_idx * h_dim..(row_idx + 1) * h_dim];
        logits.fill(0.0);
        for (i, &hi) in h.iter().enumerate() {
            let hf = f64::from(hi);
            let w_row = &w[i * v_size..(i + 1) * v_size];
            for (l, &wv) in logits.iter_mut().zip(w_row.iter()) {
                *l += hf * f64::from(wv);
            }
        }
        let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum_e = 0.0_f64;
        for (p, &l) in probs.iter_mut().zip(logits.iter()) {
            let e = (l - max_l).exp();
            *p = e;
            sum_e += e;
        }
        loss_sum += max_l + sum_e.ln() - logits[tgt];
        let inv_s = 1.0 / sum_e;
        for (v, p) in probs.iter_mut().enumerate() {
            let mut g_l = *p * inv_s;
            if v == tgt {
                g_l -= 1.0;
            }
            *p = g_l;
        }
        for (i, &hi) in h.iter().enumerate() {
            let hf = f64::from(hi);
            let g_row = &mut grad[i * v_size..(i + 1) * v_size];
            for (g, &dl) in g_row.iter_mut().zip(probs.iter()) {
                *g += (hf * dl) as f32;
            }
        }
    }
    (loss_sum, grad)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_ddp_single_rank_parity(
    w_before: &[f32],
    w_rank0: &[f32],
    all_h: &[f32],
    all_tgts: &[usize],
    h_dim: usize,
    v_size: usize,
    steps: usize,
    lr: f64,
    init_step_t: u64,
    init_mom: Option<ParamMomentState>,
) -> CoreResult<f64> {
    let mut sw = w_before.to_vec();
    let mut sopt = AdamWOptimizer::new(AdamWConfig {
        weight_decay: 0.0,
        ..AdamWConfig::default()
    });
    sopt.step_t = init_step_t;
    if let Some(m) = init_mom {
        sopt.states.insert(
            PARAM_DDP_HEAD,
            tensvode_optimizer_adamw::AdamWMoments {
                m: m.exp_avg,
                v: m.exp_avg_sq,
            },
        );
    }
    let inv_g = (1.0_f64 / (all_tgts.len() as f64)) as f32;
    for _ in 0..steps {
        let (_, mut sg) = compute_unnorm_lm_head_ce(all_h, all_tgts, &sw, h_dim, v_size);
        for v in &mut sg {
            *v *= inv_g;
        }
        let mut pg = [ShardedParamGrad {
            param_id: PARAM_DDP_HEAD,
            shard_groups: 0,
            weight_decay: false,
            master_weights: std::mem::take(&mut sw),
            grads: sg,
        }];
        sopt.step(&mut pg, lr)?;
        sw = std::mem::take(&mut pg[0].master_weights);
    }
    Ok(w_rank0
        .iter()
        .zip(sw.iter())
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
        .fold(0.0_f64, f64::max))
}

/// PT-12: Real multi-rank DDP training with exact `N09` two-phase post-reduction finiteness voting,
/// single global token denominator (`D_global`), rank-to-rank weight bit equality verification,
/// optional single-rank parity proof, and rank-0 atomic `TVCKPT17` barrier save/resume.
pub fn run_ddp_training(
    model_dir: Option<&Path>,
    dataset_path: Option<&Path>,
    cfg: &DdpTrainConfig,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<DdpTrainReport> {
    let mesh_cfg = crate::rsi_cuda_ddp::CudaDistributedMeshConfig::from_world_size(cfg.world_size)?;
    run_ddp_training_with_mesh(
        model_dir,
        dataset_path,
        cfg,
        &mesh_cfg,
        resume_ckpt,
        save_ckpt,
    )
}

/// PT-12: Multi-rank DDP training parameterized by an explicit 3D/EP [`CudaDistributedMeshConfig`].
pub fn run_ddp_training_with_mesh(
    model_dir: Option<&Path>,
    dataset_path: Option<&Path>,
    cfg: &DdpTrainConfig,
    mesh_cfg: &crate::rsi_cuda_ddp::CudaDistributedMeshConfig,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<DdpTrainReport> {
    if cfg.world_size < 2 || cfg.steps == 0 || !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        return Err(CoreError::Config(
            "DDP requires --world-size >= 2, --steps >= 1, and finite --lr > 0",
        ));
    }
    // TV-28: DDP implements Data Parallelism only; strictly fail closed on tp/cp/ep > 1!
    let requested_topology = mesh_cfg.requested_topology_spec();
    let actual_topology = mesh_cfg.require_dp_only("ddp")?;
    if actual_topology.world_size != cfg.world_size {
        return Err(CoreError::Config(
            "DDP mesh world_size disagrees with cfg.world_size",
        ));
    }
    if cfg.use_cuda {
        return crate::rsi_cuda_ddp::run_cuda_nccl_ddp_training(
            model_dir,
            dataset_path,
            cfg,
            mesh_cfg,
            resume_ckpt,
            save_ckpt,
        );
    }

    // P0-3: never silently fall back to synthetic micro-model when only one of model/dataset is given!
    let (model_id, base_sha, ds_sha, h_dim, v_size, mut init_w, all_h, all_tgts) =
        match (model_dir, dataset_path) {
            (Some(_), None) => {
                return Err(CoreError::Config(
                    "DDP with --model requires paired --dataset",
                ));
            }
            (None, Some(_)) => {
                return Err(CoreError::Config(
                    "DDP with --dataset requires paired --model",
                ));
            }
            (Some(mdir), Some(dpath)) => {
                let raw_ds = std::fs::read_to_string(dpath)
                    .map_err(|e| CoreError::IoError(format!("failed to read DDP dataset: {e}")))?;
                let ingest = ingest_prx_trajectory_jsonl(&raw_ds, None, true)?;
                ingest.require_trainable()?;
                let mid = mdir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("hf-model")
                    .to_string();
                let rec = compute_model_identity_receipt(
                    Some(mdir),
                    &mid,
                    "hf-ddp-train",
                    None,
                    Some(&cfg.run_id),
                )?;
                let engine = load_local_model_engine(mdir)?;
                let model = engine.model();
                let tok_bytes = std::fs::read(mdir.join("tokenizer.json")).map_err(|e| {
                    CoreError::IoError(format!("failed to read tokenizer.json: {e}"))
                })?;
                let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;
                let encode_fn = |text: &str| -> CoreResult<Vec<u32>> {
                    let enc = tokenizer.encode_bytes(text.as_bytes(), None)?;
                    Ok(enc.tokens.into_iter().map(|t| t.0).collect())
                };
                let mut masked = Vec::new();
                for s in &ingest.accepted {
                    let m = build_prx_assistant_sft_mask(s, &encode_fn, cfg.max_seq_len)?;
                    if m.supervised_tokens > 0 {
                        masked.push(m);
                    }
                }
                if masked.is_empty() {
                    return Err(CoreError::Config(
                        "DDP dataset produced zero supervised tokens",
                    ));
                }
                let hiddens = compute_backbone_hiddens(model, &masked)?;
                let hd = model.config.hidden_dim;
                let vs = model.config.vocab_size;
                let mut fh = Vec::new();
                let mut ft = Vec::new();
                for (s, h) in masked.iter().zip(hiddens.iter()) {
                    for (t, opt) in s.target_ids.iter().enumerate() {
                        if let Some(tgt) = *opt {
                            fh.extend_from_slice(&h[t * hd..(t + 1) * hd]);
                            ft.push(tgt);
                        }
                    }
                }
                (
                    mid,
                    rec.base_sha256,
                    ingest.dataset_sha256,
                    hd,
                    vs,
                    model.heads.lm_head.weight.clone(),
                    fh,
                    ft,
                )
            }
            (None, None) => {
                let hd = 16_usize;
                let vs = 32_usize;
                let n_tok = cfg.world_size * 4;
                let w0 = det_init_vec(hd * vs, cfg.seed, 0.08);
                let fh = det_init_vec(n_tok * hd, cfg.seed.wrapping_add(17), 0.5);
                let ft: Vec<usize> = (0..n_tok).map(|i| (i * 5 + 3) % vs).collect();
                let msha = hex_lower(&sha256(b"ddp-micro-model-v1"));
                let dsha = hex_lower(&sha256(b"ddp-micro-dataset-v1"));
                ("ddp-micro-lm".to_string(), msha, dsha, hd, vs, w0, fh, ft)
            }
        };

    let ddp_binding = CheckpointSemanticBinding {
        algorithm: format!(
            "ddp-lm-head:shard_v{}:ws={}:rem=pad_masked",
            crate::shard_schedule::SHARD_POLICY_VERSION,
            cfg.world_size
        ),
        rank: None,
        alpha_bits: None,
        registry_digest: hex_lower(&sha256(b"ddp.lm_head.weight")),
        params: vec![(
            PARAM_DDP_HEAD,
            "ddp.lm_head.weight".to_string(),
            init_w.len(),
        )],
    };

    let mut init_step_t = 0_u64;
    let mut init_global_step = 0_u64;
    let mut init_mom: Option<ParamMomentState> = None;

    if let Some(rp) = resume_ckpt {
        let loaded = VersionedResumeCheckpoint::load_verified_with_binding(
            rp,
            Some(&base_sha),
            Some(&ds_sha),
            &ddp_binding,
        )?;
        let Some(rw) = loaded.inner.master_weights.get(&PARAM_DDP_HEAD) else {
            return Err(CoreError::ArtifactCorrupted(
                "DDP resume checkpoint missing ParamId(600)",
            ));
        };
        init_w.clone_from(rw);
        init_global_step = loaded.inner.global_step;
        init_step_t = loaded.inner.optimizer.step_count;
        init_mom = loaded.inner.optimizer.moments.get(&PARAM_DDP_HEAD).cloned();
    }
    let w_before = init_w.clone();

    // Shard tokens across ranks; if ZeroTokenRank fault is injected, last rank receives 0 tokens!
    let world = cfg.world_size;
    let mut rank_shards: Vec<(Vec<f32>, Vec<usize>)> = vec![(Vec::new(), Vec::new()); world];
    let active_ranks = if cfg.inject_fault == DdpFaultInjection::ZeroTokenRank {
        world - 1
    } else {
        world
    };
    for (idx, &tgt) in all_tgts.iter().enumerate() {
        let r = idx % active_ranks.max(1);
        rank_shards[r]
            .0
            .extend_from_slice(&all_h[idx * h_dim..(idx + 1) * h_dim]);
        rank_shards[r].1.push(tgt);
    }

    let comms = InProcessRankComm::create_world(world);
    struct RankOut {
        w: Vec<f32>,
        opt: AdamWOptimizer,
        loss_start: f64,
        loss_end: f64,
        steps_applied: usize,
        steps_skipped: usize,
        global_tokens: usize,
        global_parity: crate::shard_schedule::GlobalRankParityReport,
    }

    let base_sha_ref = base_sha.as_str();
    let ds_sha_ref = ds_sha.as_str();
    let binding_ref = &ddp_binding;
    let rank_outputs: Vec<CoreResult<RankOut>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(world);
        for (rank_id, comm) in comms.into_iter().enumerate() {
            let shard_h = rank_shards[rank_id].0.clone();
            let shard_t = rank_shards[rank_id].1.clone();
            let w0 = init_w.clone();
            let mom0 = init_mom.clone();
            handles.push(scope.spawn(move || -> CoreResult<RankOut> {
                let mut w = w0;
                let mut opt = AdamWOptimizer::new(AdamWConfig {
                    weight_decay: 0.0,
                    ..AdamWConfig::default()
                });
                opt.step_t = init_step_t;
                if let Some(m) = mom0 {
                    opt.states.insert(
                        PARAM_DDP_HEAD,
                        tensvode_optimizer_adamw::AdamWMoments {
                            m: m.exp_avg,
                            v: m.exp_avg_sq,
                        },
                    );
                }
                let mut loss_start = 0.0_f64;
                let mut loss_end = 0.0_f64;
                let mut steps_applied = 0_usize;
                let mut steps_skipped = 0_usize;
                let mut global_tokens = 0_usize;

                for step_idx in 0..cfg.steps {
                    let (local_loss_sum, mut local_grad) =
                        compute_unnorm_lm_head_ce(&shard_h, &shard_t, &w, h_dim, v_size);
                    let local_toks = shard_t.len() as f64;

                    // Optional fault injection for PT-12 negative gates.
                    if step_idx == 0 {
                        match cfg.inject_fault {
                            DdpFaultInjection::InfRank
                                if rank_id == world - 1 && !local_grad.is_empty() =>
                            {
                                local_grad[0] = f32::INFINITY;
                            }
                            DdpFaultInjection::FiniteOverflow if !local_grad.is_empty() => {
                                local_grad[0] = 3.0e38_f32;
                            }
                            _ => {}
                        }
                    }

                    // Global token & loss reduction (single denominator D_global, NEVER / world_size!).
                    let red_stats = comm.all_reduce_sum_f64(&[local_loss_sum, local_toks])?;
                    let g_loss_sum = red_stats[0];
                    let g_toks = red_stats[1];
                    global_tokens = g_toks.round() as usize;
                    if g_toks <= 0.0 {
                        return Err(CoreError::NumericalFault(
                            "DDP global valid token count is zero (N09)",
                        ));
                    }
                    let mean_loss = g_loss_sum / g_toks;
                    if step_idx == 0 {
                        loss_start = mean_loss;
                    }
                    loss_end = mean_loss;

                    // Phase 1 & 2: FP32 AllReduce SUM + unanimous POST-reduction finiteness vote!
                    let sync = ddp_allreduce_and_vote_finite(&[local_grad], true, &comm)?;
                    if !sync.global_all_finite {
                        steps_skipped += 1;
                        continue;
                    }
                    let mut g_synced = sync.synced_grads.into_iter().next().unwrap_or_default();
                    let inv_g = (1.0_f64 / g_toks) as f32;
                    for v in &mut g_synced {
                        *v *= inv_g;
                    }
                    let mut pg = [ShardedParamGrad {
                        param_id: PARAM_DDP_HEAD,
                        shard_groups: 0,
                        weight_decay: false,
                        master_weights: std::mem::take(&mut w),
                        grads: g_synced,
                    }];
                    opt.step(&mut pg, cfg.lr)?;
                    w = std::mem::take(&mut pg[0].master_weights);
                    steps_applied += 1;
                }
                // TV-22: Compute global cross-rank weight consistency via collectives across ALL ranks!
                let global_parity =
                    crate::shard_schedule::compute_global_weight_consistency_with_comm(&w, &comm)?;
                let end_step_r = init_global_step + steps_applied as u64;
                // TV-22: Global rank 0 ONLY writes checkpoint + broadcasts commit status via MIN u32!
                if let Some(sp) = save_ckpt {
                    let rid = cfg.run_id.as_str();
                    let seed_v = cfg.seed;
                    let w_ref = &w;
                    let opt_ref = &opt;
                    let _ = crate::shard_schedule::execute_rank0_atomic_publish_with_comm(
                        rank_id,
                        &comm,
                        || {
                            let mut weights = BTreeMap::new();
                            weights.insert(PARAM_DDP_HEAD, w_ref.clone());
                            save_m4_ckpt(
                                sp,
                                base_sha_ref,
                                ds_sha_ref,
                                seed_v,
                                rid,
                                end_step_r,
                                weights,
                                opt_ref,
                                binding_ref,
                            )
                        },
                    )?;
                }
                Ok(RankOut {
                    w,
                    opt,
                    loss_start,
                    loss_end,
                    steps_applied,
                    steps_skipped,
                    global_tokens,
                    global_parity,
                })
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| CoreError::Cancelled("DDP worker thread panicked"))?
            })
            .collect()
    });

    let mut outs = Vec::with_capacity(world);
    for r in rank_outputs {
        outs.push(r?);
    }

    let verified_max_diff = outs[0].global_parity.max_rank_weight_diff;
    let max_rank_diff = verified_max_diff.unwrap_or(f64::NAN);

    // Optional single-rank mathematical parity verification (`DDP_world_N == single_rank`).
    let parity_diff = if cfg.verify_parity && cfg.inject_fault == DdpFaultInjection::None {
        Some(verify_ddp_single_rank_parity(
            &w_before,
            &outs[0].w,
            &all_h,
            &all_tgts,
            h_dim,
            v_size,
            cfg.steps,
            cfg.lr,
            init_step_t,
            init_mom,
        )?)
    } else {
        None
    };

    let end_step = init_global_step + outs[0].steps_applied as u64;
    let param_l2_delta = l2_diff(&w_before, &outs[0].w);
    let _ = &outs[0].opt;

    Ok(DdpTrainReport {
        model_id,
        base_sha256: base_sha,
        backend: "cpu-inprocess-ccl".to_string(),
        world_size: world,
        requested_topology,
        actual_topology,
        start_step: init_global_step,
        steps_requested: cfg.steps,
        steps_applied: outs[0].steps_applied,
        end_step,
        steps_skipped_nonfinite: outs[0].steps_skipped,
        global_tokens_per_step: outs[0].global_tokens,
        loss_start: outs[0].loss_start,
        loss_end: outs[0].loss_end,
        max_rank_weight_diff: max_rank_diff,
        max_rank_weight_diff_verified: verified_max_diff,
        parity_vs_single_rank_diff: parity_diff,
        param_l2_delta,
    })
}

// =================================================================================================
// PT-13: Fixed-Loop Inkling Float Recurrent Training (Shared Core Tape + BPTT + Multi-LoRA)
// =================================================================================================

#[derive(Clone, Debug)]
pub struct InklingTrainConfig {
    pub num_loops: usize,
    pub hidden_dim: usize,
    pub seq_len: usize,
    pub rank: usize,
    pub alpha: f32,
    pub steps: usize,
    pub lr: f64,
    pub seed: u64,
    pub run_id: String,
}

#[derive(Clone, Debug)]
pub struct InklingTrainReport {
    pub num_loops: usize,
    pub hidden_dim: usize,
    pub seq_len: usize,
    pub rank: usize,
    pub start_step: u64,
    pub steps_executed: usize,
    pub end_step: u64,
    pub loss_start: f64,
    pub loss_end: f64,
    pub lora_targets_updated: usize,
    pub param_l2_delta: f64,
    pub detach_exact_diff: f64,
}

fn matmul_rm(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0_f64; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            let brow = &b[p * n..(p + 1) * n];
            let crow = &mut c[i * n..(i + 1) * n];
            for (dst, &bv) in crow.iter_mut().zip(brow.iter()) {
                *dst += av * bv;
            }
        }
    }
    c
}

#[allow(clippy::too_many_arguments)]
fn linear_lora_fwd(
    x: &[f64],
    w_base: &[f64],
    lora_a: &[f32],
    lora_b: &[f32],
    seq: usize,
    d: usize,
    rank: usize,
    scale: f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut y = matmul_rm(x, w_base, seq, d, d);
    let a64: Vec<f64> = lora_a.iter().map(|&v| f64::from(v)).collect();
    let b64: Vec<f64> = lora_b.iter().map(|&v| f64::from(v)).collect();
    let xa = matmul_rm(x, &a64, seq, d, rank);
    let xab = matmul_rm(&xa, &b64, seq, rank, d);
    for (yi, &di) in y.iter_mut().zip(xab.iter()) {
        *yi += scale * di;
    }
    (y, xa)
}

#[allow(clippy::too_many_arguments)]
fn linear_lora_bwd(
    x: &[f64],
    xa: &[f64],
    dy: &[f64],
    w_base: &[f64],
    lora_a: &[f32],
    lora_b: &[f32],
    d_lora_a: &mut [f32],
    d_lora_b: &mut [f32],
    seq: usize,
    d: usize,
    rank: usize,
    scale: f64,
) -> Vec<f64> {
    let mut dx = vec![0.0_f64; seq * d];
    // dx += dy @ W_base^T
    for t in 0..seq {
        for i in 0..d {
            let mut acc = 0.0_f64;
            for j in 0..d {
                acc += dy[t * d + j] * w_base[i * d + j];
            }
            dx[t * d + i] += acc;
        }
    }
    // d_b += scale * xa^T @ dy  [rank, d]
    for r in 0..rank {
        for j in 0..d {
            let mut acc = 0.0_f64;
            for t in 0..seq {
                acc += xa[t * rank + r] * dy[t * d + j];
            }
            d_lora_b[r * d + j] += (scale * acc) as f32;
        }
    }
    // d_xa = scale * dy @ B^T  [seq, rank]
    let mut d_xa = vec![0.0_f64; seq * rank];
    for t in 0..seq {
        for r in 0..rank {
            let mut acc = 0.0_f64;
            for j in 0..d {
                acc += dy[t * d + j] * f64::from(lora_b[r * d + j]);
            }
            d_xa[t * rank + r] = scale * acc;
        }
    }
    // d_a += x^T @ d_xa  [d, rank]
    for i in 0..d {
        for r in 0..rank {
            let mut acc = 0.0_f64;
            for t in 0..seq {
                acc += x[t * d + i] * d_xa[t * rank + r];
            }
            d_lora_a[i * rank + r] += acc as f32;
        }
    }
    // dx += d_xa @ A^T
    for t in 0..seq {
        for i in 0..d {
            let mut acc = 0.0_f64;
            for r in 0..rank {
                acc += d_xa[t * rank + r] * f64::from(lora_a[i * rank + r]);
            }
            dx[t * d + i] += acc;
        }
    }
    dx
}

/// PT-13: Fixed-loop (`K = 1|2|3`) Inkling float recurrent transformer block with shared core
/// weights, causal short-conv (`k=4`), SITU activation, softcap + L2 norm clipping (`N13`),
/// multi-target LoRA (`core.o_proj` & `core.down_proj`) with exact reverse-mode BPTT accumulating
/// gradients across ALL `K` loop passes (`N08`), AdamW, `TVCKPT17` save/resume, and reversible
/// detach verification.
pub fn run_inkling_loop_training(
    cfg: &InklingTrainConfig,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<InklingTrainReport> {
    if !(1..=3).contains(&cfg.num_loops)
        || cfg.hidden_dim < 4
        || cfg.seq_len < 4
        || cfg.rank == 0
        || cfg.steps == 0
        || !cfg.lr.is_finite()
        || cfg.lr <= 0.0
    {
        return Err(CoreError::Config(
            "Inkling loop training requires --loops in 1..=3, hidden>=4, seq>=4, rank>=1, steps>=1, lr>0",
        ));
    }

    let d = cfg.hidden_dim;
    let seq = cfg.seq_len;
    let r = cfg.rank;
    let scale = f64::from(cfg.alpha) / (r as f64);

    // Frozen shared core weights + static causal short-conv kernel.
    let w_o_base: Vec<f64> = det_init_vec(d * d, cfg.seed.wrapping_add(1), 0.18)
        .into_iter()
        .map(f64::from)
        .collect();
    let w_up_base: Vec<f64> = det_init_vec(d * d, cfg.seed.wrapping_add(2), 0.18)
        .into_iter()
        .map(f64::from)
        .collect();
    let w_down_base: Vec<f64> = det_init_vec(d * d, cfg.seed.wrapping_add(3), 0.18)
        .into_iter()
        .map(f64::from)
        .collect();
    let sconv_k = [0.05_f64, 0.10, 0.15, 0.20];

    let x_in: Vec<f64> = det_init_vec(seq * d, cfg.seed.wrapping_add(11), 0.7)
        .into_iter()
        .map(f64::from)
        .collect();
    let y_target: Vec<f64> = det_init_vec(seq * d, cfg.seed.wrapping_add(29), 0.5)
        .into_iter()
        .map(f64::from)
        .collect();

    let pid_o_a = ParamId(PARAM_INKLING_BASE);
    let pid_o_b = ParamId(PARAM_INKLING_BASE + 1);
    let pid_d_a = ParamId(PARAM_INKLING_BASE + 2);
    let pid_d_b = ParamId(PARAM_INKLING_BASE + 3);

    let mut o_a = det_init_vec(d * r, cfg.seed.wrapping_add(101), 0.05);
    let mut o_b = vec![0.0_f32; r * d];
    let mut d_a = det_init_vec(d * r, cfg.seed.wrapping_add(202), 0.05);
    let mut d_b = vec![0.0_f32; r * d];

    let model_sha = hex_lower(&sha256(
        format!("inkling-k{}-d{d}", cfg.num_loops).as_bytes(),
    ));
    let ds_sha = hex_lower(&sha256(
        format!("inkling-ds-s{seq}-{}", cfg.seed).as_bytes(),
    ));

    let ink_binding = CheckpointSemanticBinding {
        algorithm: format!("inkling-loop-k{}", cfg.num_loops),
        rank: Some(r),
        alpha_bits: Some(cfg.alpha.to_bits()),
        registry_digest: hex_lower(&sha256(
            b"inkling.o_proj.a,inkling.o_proj.b,inkling.down_proj.a,inkling.down_proj.b",
        )),
        params: vec![
            (pid_o_a, "inkling.o_proj.lora_a".to_string(), o_a.len()),
            (pid_o_b, "inkling.o_proj.lora_b".to_string(), o_b.len()),
            (pid_d_a, "inkling.down_proj.lora_a".to_string(), d_a.len()),
            (pid_d_b, "inkling.down_proj.lora_b".to_string(), d_b.len()),
        ],
    };

    let mut opt = AdamWOptimizer::new(AdamWConfig {
        weight_decay: 0.0,
        ..AdamWConfig::default()
    });
    let mut global_step = 0_u64;

    if let Some(rp) = resume_ckpt {
        let loaded = VersionedResumeCheckpoint::load_verified_with_binding(
            rp,
            Some(&model_sha),
            Some(&ds_sha),
            &ink_binding,
        )?;
        for (pid, dst) in [
            (pid_o_a, &mut o_a),
            (pid_o_b, &mut o_b),
            (pid_d_a, &mut d_a),
            (pid_d_b, &mut d_b),
        ] {
            let Some(w) = loaded.inner.master_weights.get(&pid) else {
                return Err(CoreError::ArtifactCorrupted(
                    "Inkling resume checkpoint missing LoRA tensor",
                ));
            };
            dst.clone_from(w);
        }
        global_step = loaded.inner.global_step;
        opt.step_t = loaded.inner.optimizer.step_count;
        for (&pid, mom) in &loaded.inner.optimizer.moments {
            opt.states.insert(
                pid,
                tensvode_optimizer_adamw::AdamWMoments {
                    m: mom.exp_avg.clone(),
                    v: mom.exp_avg_sq.clone(),
                },
            );
        }
    }
    let start_step = global_step;

    let init_all: Vec<f32> = o_a
        .iter()
        .chain(&o_b)
        .chain(&d_a)
        .chain(&d_b)
        .copied()
        .collect();

    struct LoopTape {
        h_in: Vec<f64>,
        sconv_out: Vec<f64>,
        xa_o: Vec<f64>,
        g_proj: Vec<f64>,
        u_proj: Vec<f64>,
        situ_out: Vec<f64>,
        xa_d: Vec<f64>,
        pre_cap: Vec<f64>,
        capped: Vec<f64>,
        l2_norm: f64,
    }

    let forward_pass =
        |oa: &[f32], ob: &[f32], da: &[f32], db: &[f32]| -> CoreResult<(Vec<f64>, Vec<LoopTape>)> {
            let mut h = x_in.clone();
            let mut tapes = Vec::with_capacity(cfg.num_loops);
            for _ in 0..cfg.num_loops {
                let h_in = h.clone();
                // 1. Causal short-conv along time per feature channel.
                let mut sconv_out = vec![0.0_f64; seq * d];
                for c in 0..d {
                    let col: Vec<f64> = (0..seq).map(|t| h_in[t * d + c]).collect();
                    let zero_dy = vec![0.0_f64; seq];
                    let (yc, _, _) = inkling_causal_sconv_fwd_bwd(&col, &sconv_k, &zero_dy)?;
                    for t in 0..seq {
                        sconv_out[t * d + c] = yc[t];
                    }
                }
                // 2. Shared core o_proj + LoRA_o -> gate input `g`, and base up_proj -> `u`.
                let (g_proj, xa_o) =
                    linear_lora_fwd(&sconv_out, &w_o_base, oa, ob, seq, d, r, scale);
                let u_proj = matmul_rm(&sconv_out, &w_up_base, seq, d, d);
                // 3. SITU activation.
                let mut situ_out = vec![0.0_f64; seq * d];
                for i in 0..(seq * d) {
                    let (y, _, _) = inkling_situ_fwd_bwd(g_proj[i], u_proj[i], 0.0);
                    situ_out[i] = y;
                }
                // 4. Shared core down_proj + LoRA_down + residual + softcap(30) + L2 clip(N13).
                let (down_out, xa_d) =
                    linear_lora_fwd(&situ_out, &w_down_base, da, db, seq, d, r, scale);
                let mut pre_cap = vec![0.0_f64; seq * d];
                let mut capped = vec![0.0_f64; seq * d];
                let mut sq_sum = 0.0_f64;
                for i in 0..(seq * d) {
                    pre_cap[i] = h_in[i] + down_out[i];
                    let (cv, _) = softcap_and_deriv(pre_cap[i], 30.0);
                    capped[i] = cv;
                    sq_sum += cv * cv;
                }
                let l2_norm = sq_sum.sqrt();
                let max_norm = 16.0_f64;
                let clip_factor = if l2_norm > max_norm {
                    max_norm / l2_norm
                } else {
                    1.0
                };
                h = capped.iter().map(|&v| v * clip_factor).collect();
                tapes.push(LoopTape {
                    h_in,
                    sconv_out,
                    xa_o,
                    g_proj,
                    u_proj,
                    situ_out,
                    xa_d,
                    pre_cap,
                    capped,
                    l2_norm,
                });
            }
            Ok((h, tapes))
        };

    // Baseline frozen forward (LoRA B = 0) to verify reversible detach at end!
    let zero_b = vec![0.0_f32; r * d];
    let (base_out, _) = forward_pass(&o_a, &zero_b, &d_a, &zero_b)?;

    let mut loss_start = 0.0_f64;
    let inv_elem = 1.0_f64 / ((seq * d) as f64);

    for step_idx in 0..cfg.steps {
        let (y_pred, tapes) = forward_pass(&o_a, &o_b, &d_a, &d_b)?;
        let mut loss = 0.0_f64;
        let mut d_h = vec![0.0_f64; seq * d];
        for i in 0..(seq * d) {
            let diff = y_pred[i] - y_target[i];
            loss += 0.5 * diff * diff * inv_elem;
            d_h[i] = diff * inv_elem;
        }
        if step_idx == 0 {
            loss_start = loss;
        }

        // Exact reverse-mode BPTT across ALL logical loop iterations accumulating onto shared LoRA!
        let mut g_o_a = vec![0.0_f32; o_a.len()];
        let mut g_o_b = vec![0.0_f32; o_b.len()];
        let mut g_d_a = vec![0.0_f32; d_a.len()];
        let mut g_d_b = vec![0.0_f32; d_b.len()];

        for tape in tapes.iter().rev() {
            // 1. L2 clip backward (N13)
            let max_norm = 16.0_f64;
            let mut d_capped = vec![0.0_f64; seq * d];
            if tape.l2_norm > max_norm {
                let dot: f64 = d_h
                    .iter()
                    .zip(tape.capped.iter())
                    .map(|(&dh, &c)| dh * c)
                    .sum();
                let inv_n = max_norm / tape.l2_norm;
                let inv_n3 = max_norm / (tape.l2_norm * tape.l2_norm * tape.l2_norm);
                for i in 0..(seq * d) {
                    d_capped[i] = d_h[i] * inv_n - tape.capped[i] * dot * inv_n3;
                }
            } else {
                d_capped.clone_from(&d_h);
            }
            // 2. Softcap(30) backward + residual split
            let mut d_pre = vec![0.0_f64; seq * d];
            for i in 0..(seq * d) {
                let (_, dc) = softcap_and_deriv(tape.pre_cap[i], 30.0);
                d_pre[i] = d_capped[i] * dc;
            }
            // 3. down_proj + LoRA_down backward
            let d_situ = linear_lora_bwd(
                &tape.situ_out,
                &tape.xa_d,
                &d_pre,
                &w_down_base,
                &d_a,
                &d_b,
                &mut g_d_a,
                &mut g_d_b,
                seq,
                d,
                r,
                scale,
            );
            // 4. SITU backward
            let mut d_g = vec![0.0_f64; seq * d];
            let mut d_u = vec![0.0_f64; seq * d];
            for i in 0..(seq * d) {
                let (_, dg, du) = inkling_situ_fwd_bwd(tape.g_proj[i], tape.u_proj[i], d_situ[i]);
                d_g[i] = dg;
                d_u[i] = du;
            }
            // 5. o_proj + LoRA_o backward and up_proj backward -> d_sconv_out
            let mut d_sconv = linear_lora_bwd(
                &tape.sconv_out,
                &tape.xa_o,
                &d_g,
                &w_o_base,
                &o_a,
                &o_b,
                &mut g_o_a,
                &mut g_o_b,
                seq,
                d,
                r,
                scale,
            );
            for t in 0..seq {
                for i in 0..d {
                    let mut acc = 0.0_f64;
                    for j in 0..d {
                        acc += d_u[t * d + j] * w_up_base[i * d + j];
                    }
                    d_sconv[t * d + i] += acc;
                }
            }
            // 6. Causal short-conv backward + residual addition -> d_h for previous loop!
            let mut d_h_prev = d_pre; // residual path
            for c in 0..d {
                let col: Vec<f64> = (0..seq).map(|t| tape.h_in[t * d + c]).collect();
                let dy_col: Vec<f64> = (0..seq).map(|t| d_sconv[t * d + c]).collect();
                let (_, dx_col, _) = inkling_causal_sconv_fwd_bwd(&col, &sconv_k, &dy_col)?;
                for t in 0..seq {
                    d_h_prev[t * d + c] += dx_col[t];
                }
            }
            d_h = d_h_prev;
        }

        if g_o_a.iter().any(|g| !g.is_finite())
            || g_o_b.iter().any(|g| !g.is_finite())
            || g_d_a.iter().any(|g| !g.is_finite())
            || g_d_b.iter().any(|g| !g.is_finite())
        {
            return Err(CoreError::NumericalFault(
                "non-finite gradient in Inkling BPTT step (N09)",
            ));
        }

        let mut pgs = vec![
            ShardedParamGrad {
                param_id: pid_o_a,
                shard_groups: 0,
                weight_decay: false,
                master_weights: std::mem::take(&mut o_a),
                grads: g_o_a,
            },
            ShardedParamGrad {
                param_id: pid_o_b,
                shard_groups: 0,
                weight_decay: false,
                master_weights: std::mem::take(&mut o_b),
                grads: g_o_b,
            },
            ShardedParamGrad {
                param_id: pid_d_a,
                shard_groups: 0,
                weight_decay: false,
                master_weights: std::mem::take(&mut d_a),
                grads: g_d_a,
            },
            ShardedParamGrad {
                param_id: pid_d_b,
                shard_groups: 0,
                weight_decay: false,
                master_weights: std::mem::take(&mut d_b),
                grads: g_d_b,
            },
        ];
        opt.step(&mut pgs, cfg.lr)?;
        for pg in pgs {
            match pg.param_id {
                p if p == pid_o_a => o_a = pg.master_weights,
                p if p == pid_o_b => o_b = pg.master_weights,
                p if p == pid_d_a => d_a = pg.master_weights,
                p if p == pid_d_b => d_b = pg.master_weights,
                _ => {}
            }
        }
        global_step += 1;
    }

    // Re-evaluate final loss after last optimizer update.
    let (final_pred, _) = forward_pass(&o_a, &o_b, &d_a, &d_b)?;
    let loss_end = final_pred
        .iter()
        .zip(y_target.iter())
        .map(|(&p, &t)| 0.5 * (p - t) * (p - t) * inv_elem)
        .sum();

    // Reversible detach check: zeroing B must reproduce frozen base output bit-for-bit!
    let (detached_out, _) = forward_pass(&o_a, &zero_b, &d_a, &zero_b)?;
    let detach_exact_diff = base_out
        .iter()
        .zip(detached_out.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    let final_all: Vec<f32> = o_a
        .iter()
        .chain(&o_b)
        .chain(&d_a)
        .chain(&d_b)
        .copied()
        .collect();
    let param_l2_delta = l2_diff(&init_all, &final_all);

    if let Some(sp) = save_ckpt {
        let mut weights = BTreeMap::new();
        weights.insert(pid_o_a, o_a);
        weights.insert(pid_o_b, o_b);
        weights.insert(pid_d_a, d_a);
        weights.insert(pid_d_b, d_b);
        save_m4_ckpt(
            sp,
            &model_sha,
            &ds_sha,
            cfg.seed,
            &cfg.run_id,
            global_step,
            weights,
            &opt,
            &ink_binding,
        )?;
    }

    Ok(InklingTrainReport {
        num_loops: cfg.num_loops,
        hidden_dim: d,
        seq_len: seq,
        rank: r,
        start_step,
        steps_executed: cfg.steps,
        end_step: global_step,
        loss_start,
        loss_end,
        lora_targets_updated: 2,
        param_l2_delta,
        detach_exact_diff,
    })
}

// =================================================================================================
// PT-14: Sigmoid Top-K MoE Training Loop (4e/top-2 & 128e/top-8, Zero Drop, Expert LoRA + Router)
// =================================================================================================

#[derive(Clone, Debug)]
pub struct MoeTrainConfig {
    pub num_experts: usize,
    pub top_k: usize,
    pub hidden_dim: usize,
    pub num_tokens: usize,
    pub rank: usize,
    pub alpha: f32,
    pub route_scale: f64,
    pub steps: usize,
    pub lr: f64,
    pub seed: u64,
    pub run_id: String,
}

#[derive(Clone, Debug)]
pub struct MoeTrainReport {
    pub num_experts: usize,
    pub top_k: usize,
    pub hidden_dim: usize,
    pub num_tokens: usize,
    pub dropped_tokens: usize,
    pub active_experts_seen: usize,
    pub empty_experts_seen: usize,
    pub start_step: u64,
    pub steps_executed: usize,
    pub end_step: u64,
    pub loss_start: f64,
    pub loss_end: f64,
    pub param_l2_delta: f64,
    pub detach_exact_diff: f64,
}

/// PT-14: Sigmoid Top-K MoE training loop (`N12`, `N20`):
/// - Supports `num_experts = 4, top_k = 2` AND `num_experts = 128, top_k = 8`.
/// - Bias affects Top-K selection ONLY; combine weights are strictly unbiased normalized sigmoid
///   probabilities scaled by `route_scale`.
/// - Zero dropped tokens (`dropped_tokens == 0`), handles empty experts & skewed load cleanly.
/// - Exact backward through per-expert LoRA bypass `(A_e, B_e)` AND router `W_router`.
/// - Deterministic `TVCKPT17` save/resume and reversible detach verification.
pub fn run_moe_training(
    cfg: &MoeTrainConfig,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<MoeTrainReport> {
    if cfg.num_experts < 2
        || cfg.top_k == 0
        || cfg.top_k > cfg.num_experts
        || cfg.hidden_dim < 4
        || cfg.num_tokens == 0
        || cfg.rank == 0
        || cfg.steps == 0
        || !cfg.lr.is_finite()
        || cfg.lr <= 0.0
    {
        return Err(CoreError::Config(
            "MoE requires experts>=2, 1<=top_k<=experts, hidden>=4, tokens>=1, rank>=1, steps>=1, lr>0",
        ));
    }

    let e_cnt = cfg.num_experts;
    let d = cfg.hidden_dim;
    let t_cnt = cfg.num_tokens;
    let r = cfg.rank;
    let scale = f64::from(cfg.alpha) / (r as f64);

    // Frozen base expert projections W_e: [d, d] per expert (compressed deterministic basis for
    // 128-expert scale so memory stays light & fast while every expert has a distinct matrix).
    let expert_base: Vec<Vec<f64>> = (0..e_cnt)
        .map(|e| {
            det_init_vec(d * d, cfg.seed.wrapping_add((e as u64 + 1) * 31), 0.15)
                .into_iter()
                .map(f64::from)
                .collect()
        })
        .collect();
    // Static load-balancing router bias (used ONLY for Top-K selection, NEVER in combine weights).
    let router_bias: Vec<f64> = det_init_vec(e_cnt, cfg.seed.wrapping_add(77), 0.05)
        .into_iter()
        .map(f64::from)
        .collect();

    let x_tokens: Vec<f64> = det_init_vec(t_cnt * d, cfg.seed.wrapping_add(501), 0.8)
        .into_iter()
        .map(f64::from)
        .collect();
    let y_targets: Vec<f64> = det_init_vec(t_cnt * d, cfg.seed.wrapping_add(907), 0.5)
        .into_iter()
        .map(f64::from)
        .collect();

    // Trainable router weights [d, e_cnt] + per-expert LoRA (A_e: [d, r], B_e: [r, d]).
    let mut w_router = det_init_vec(d * e_cnt, cfg.seed.wrapping_add(13), 0.12);
    let mut lora_a: Vec<Vec<f32>> = (0..e_cnt)
        .map(|e| det_init_vec(d * r, cfg.seed.wrapping_add(1000 + e as u64 * 17), 0.06))
        .collect();
    let mut lora_b: Vec<Vec<f32>> = vec![vec![0.0_f32; r * d]; e_cnt];

    let model_sha = hex_lower(&sha256(
        format!("moe-e{e_cnt}-k{}-d{d}-r{r}", cfg.top_k).as_bytes(),
    ));
    let ds_sha = hex_lower(&sha256(format!("moe-ds-t{t_cnt}-{}", cfg.seed).as_bytes()));

    let mut moe_params = Vec::with_capacity(1 + e_cnt * 2);
    moe_params.push((
        PARAM_MOE_ROUTER,
        "moe.router.weight".to_string(),
        w_router.len(),
    ));
    for e in 0..e_cnt {
        moe_params.push((
            ParamId(PARAM_MOE_EXPERT_BASE + (e as u32) * 2),
            format!("moe.experts.{e}.lora_a"),
            lora_a[e].len(),
        ));
        moe_params.push((
            ParamId(PARAM_MOE_EXPERT_BASE + (e as u32) * 2 + 1),
            format!("moe.experts.{e}.lora_b"),
            lora_b[e].len(),
        ));
    }
    let moe_binding = CheckpointSemanticBinding {
        algorithm: format!("moe-sigmoid-e{e_cnt}-k{}", cfg.top_k),
        rank: Some(r),
        alpha_bits: Some(cfg.alpha.to_bits()),
        registry_digest: hex_lower(&sha256(
            format!("moe-e{e_cnt}-k{}-d{d}", cfg.top_k).as_bytes(),
        )),
        params: moe_params,
    };

    let mut opt = AdamWOptimizer::new(AdamWConfig {
        weight_decay: 0.0,
        ..AdamWConfig::default()
    });
    let mut global_step = 0_u64;

    if let Some(rp) = resume_ckpt {
        let loaded = VersionedResumeCheckpoint::load_verified_with_binding(
            rp,
            Some(&model_sha),
            Some(&ds_sha),
            &moe_binding,
        )?;
        let Some(wr) = loaded.inner.master_weights.get(&PARAM_MOE_ROUTER) else {
            return Err(CoreError::ArtifactCorrupted(
                "MoE resume checkpoint missing router weight ParamId(799)",
            ));
        };
        w_router.clone_from(wr);
        for e in 0..e_cnt {
            let pa = ParamId(PARAM_MOE_EXPERT_BASE + (e as u32) * 2);
            let pb = ParamId(PARAM_MOE_EXPERT_BASE + (e as u32) * 2 + 1);
            if let Some(wa) = loaded.inner.master_weights.get(&pa) {
                lora_a[e].clone_from(wa);
            }
            if let Some(wb) = loaded.inner.master_weights.get(&pb) {
                lora_b[e].clone_from(wb);
            }
        }
        global_step = loaded.inner.global_step;
        opt.step_t = loaded.inner.optimizer.step_count;
        for (&pid, mom) in &loaded.inner.optimizer.moments {
            opt.states.insert(
                pid,
                tensvode_optimizer_adamw::AdamWMoments {
                    m: mom.exp_avg.clone(),
                    v: mom.exp_avg_sq.clone(),
                },
            );
        }
    }
    let start_step = global_step;

    let router_init = w_router.clone();
    let b_init_flat: Vec<f32> = lora_b.iter().flat_map(|v| v.iter().copied()).collect();

    let eval_moe =
        |wr: &[f32], la: &[Vec<f32>], lb: &[Vec<f32>]| -> CoreResult<(Vec<f64>, usize, usize)> {
            let mut y_all = vec![0.0_f64; t_cnt * d];
            let mut expert_counts = vec![0_usize; e_cnt];
            let mut logits = vec![0.0_f64; e_cnt];
            for t in 0..t_cnt {
                let x = &x_tokens[t * d..(t + 1) * d];
                logits.fill(0.0);
                for i in 0..d {
                    let xi = x[i];
                    for e in 0..e_cnt {
                        logits[e] += xi * f64::from(wr[i * e_cnt + e]);
                    }
                }
                let routed =
                    sigmoid_topk_moe_route(&logits, &router_bias, cfg.top_k, cfg.route_scale)?;
                for &(e_idx, weight) in &routed {
                    expert_counts[e_idx] += 1;
                    let (ye, _) = linear_lora_fwd(
                        x,
                        &expert_base[e_idx],
                        &la[e_idx],
                        &lb[e_idx],
                        1,
                        d,
                        r,
                        scale,
                    );
                    for j in 0..d {
                        y_all[t * d + j] += weight * ye[j];
                    }
                }
            }
            let active = expert_counts.iter().filter(|&&c| c > 0).count();
            let empty = e_cnt - active;
            Ok((y_all, active, empty))
        };

    let zero_b = vec![vec![0.0_f32; r * d]; e_cnt];
    let (base_out, _, _) = eval_moe(&router_init, &lora_a, &zero_b)?;

    let inv_elem = 1.0_f64 / ((t_cnt * d) as f64);
    let mut loss_start = 0.0_f64;

    for step_idx in 0..cfg.steps {
        let mut g_router = vec![0.0_f32; w_router.len()];
        let mut g_a: Vec<Vec<f32>> = vec![vec![0.0_f32; d * r]; e_cnt];
        let mut g_b: Vec<Vec<f32>> = vec![vec![0.0_f32; r * d]; e_cnt];
        let mut expert_touched = vec![false; e_cnt];
        let mut loss_sum = 0.0_f64;
        let mut logits = vec![0.0_f64; e_cnt];

        for t in 0..t_cnt {
            let x = &x_tokens[t * d..(t + 1) * d];
            let tgt = &y_targets[t * d..(t + 1) * d];
            logits.fill(0.0);
            for i in 0..d {
                let xi = x[i];
                for e in 0..e_cnt {
                    logits[e] += xi * f64::from(w_router[i * e_cnt + e]);
                }
            }
            let routed = sigmoid_topk_moe_route(&logits, &router_bias, cfg.top_k, cfg.route_scale)?;

            let mut y_t = vec![0.0_f64; d];
            let mut expert_outs: Vec<(usize, f64, Vec<f64>, Vec<f64>)> =
                Vec::with_capacity(routed.len());
            for &(e_idx, weight) in &routed {
                expert_touched[e_idx] = true;
                let (ye, xa) = linear_lora_fwd(
                    x,
                    &expert_base[e_idx],
                    &lora_a[e_idx],
                    &lora_b[e_idx],
                    1,
                    d,
                    r,
                    scale,
                );
                for j in 0..d {
                    y_t[j] += weight * ye[j];
                }
                expert_outs.push((e_idx, weight, ye, xa));
            }

            let mut dy = vec![0.0_f64; d];
            for j in 0..d {
                let diff = y_t[j] - tgt[j];
                loss_sum += 0.5 * diff * diff * inv_elem;
                dy[j] = diff * inv_elem;
            }

            // Exact backward through unbiased Top-K sigmoid combine weights -> d_logits[e_idx]
            // w_k = route_scale * s_k / S, where s_k = sigmoid(z_k), S = sum_{j in TopK} s_j.
            let mut sigs = Vec::with_capacity(expert_outs.len());
            let mut d_weights = Vec::with_capacity(expert_outs.len());
            let mut sig_sum = 0.0_f64;
            for (e_idx, weight, ye, xa) in &expert_outs {
                let s = 1.0 / (1.0 + (-logits[*e_idx]).exp());
                sigs.push(s);
                sig_sum += s;
                let dw: f64 = dy.iter().zip(ye.iter()).map(|(&a, &b)| a * b).sum();
                d_weights.push(dw);

                // Per-expert LoRA exact backward (upstream dy_e = weight * dy).
                let dy_e: Vec<f64> = dy.iter().map(|&v| v * *weight).collect();
                let _ = linear_lora_bwd(
                    x,
                    xa,
                    &dy_e,
                    &expert_base[*e_idx],
                    &lora_a[*e_idx],
                    &lora_b[*e_idx],
                    &mut g_a[*e_idx],
                    &mut g_b[*e_idx],
                    1,
                    d,
                    r,
                    scale,
                );
            }
            let denom = sig_sum.max(1e-12);
            let dot_dw_s: f64 = d_weights
                .iter()
                .zip(sigs.iter())
                .map(|(&dw, &s)| dw * s)
                .sum();
            for (k_pos, (e_idx, _, _, _)) in expert_outs.iter().enumerate() {
                let s = sigs[k_pos];
                let d_s = cfg.route_scale * (d_weights[k_pos] * denom - dot_dw_s) / (denom * denom);
                let d_z = d_s * s * (1.0 - s);
                for i in 0..d {
                    g_router[i * e_cnt + *e_idx] += (x[i] * d_z) as f32;
                }
            }
        }

        if step_idx == 0 {
            loss_start = loss_sum;
        }
        let step_active = expert_touched.iter().filter(|&&b| b).count();

        if g_router.iter().any(|g| !g.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite router gradient in MoE step (N09)",
            ));
        }

        let mut pgs = Vec::with_capacity(1 + step_active * 2);
        pgs.push(ShardedParamGrad {
            param_id: PARAM_MOE_ROUTER,
            shard_groups: 0,
            weight_decay: false,
            master_weights: std::mem::take(&mut w_router),
            grads: g_router,
        });
        for e in 0..e_cnt {
            if !expert_touched[e] {
                continue;
            }
            if g_a[e].iter().any(|g| !g.is_finite()) || g_b[e].iter().any(|g| !g.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "non-finite expert LoRA gradient in MoE step (N09)",
                ));
            }
            pgs.push(ShardedParamGrad {
                param_id: ParamId(PARAM_MOE_EXPERT_BASE + (e as u32) * 2),
                shard_groups: 0,
                weight_decay: false,
                master_weights: std::mem::take(&mut lora_a[e]),
                grads: std::mem::take(&mut g_a[e]),
            });
            pgs.push(ShardedParamGrad {
                param_id: ParamId(PARAM_MOE_EXPERT_BASE + (e as u32) * 2 + 1),
                shard_groups: 0,
                weight_decay: false,
                master_weights: std::mem::take(&mut lora_b[e]),
                grads: std::mem::take(&mut g_b[e]),
            });
        }
        opt.step(&mut pgs, cfg.lr)?;
        for pg in pgs {
            if pg.param_id == PARAM_MOE_ROUTER {
                w_router = pg.master_weights;
            } else {
                let rel = (pg.param_id.0 - PARAM_MOE_EXPERT_BASE) as usize;
                let e = rel / 2;
                if rel % 2 == 0 {
                    lora_a[e] = pg.master_weights;
                } else {
                    lora_b[e] = pg.master_weights;
                }
            }
        }
        global_step += 1;
    }

    let (final_y, last_active, last_empty) = eval_moe(&w_router, &lora_a, &lora_b)?;
    let loss_end = final_y
        .iter()
        .zip(y_targets.iter())
        .map(|(&p, &t)| 0.5 * (p - t) * (p - t) * inv_elem)
        .sum();

    let (detached_y, _, _) = eval_moe(&router_init, &lora_a, &zero_b)?;
    let detach_exact_diff = base_out
        .iter()
        .zip(detached_y.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    let b_final_flat: Vec<f32> = lora_b.iter().flat_map(|v| v.iter().copied()).collect();
    let param_l2_delta = (l2_diff(&router_init, &w_router).powi(2)
        + l2_diff(&b_init_flat, &b_final_flat).powi(2))
    .sqrt();

    if let Some(sp) = save_ckpt {
        let mut weights = BTreeMap::new();
        weights.insert(PARAM_MOE_ROUTER, w_router);
        for e in 0..e_cnt {
            weights.insert(
                ParamId(PARAM_MOE_EXPERT_BASE + (e as u32) * 2),
                lora_a[e].clone(),
            );
            weights.insert(
                ParamId(PARAM_MOE_EXPERT_BASE + (e as u32) * 2 + 1),
                lora_b[e].clone(),
            );
        }
        save_m4_ckpt(
            sp,
            &model_sha,
            &ds_sha,
            cfg.seed,
            &cfg.run_id,
            global_step,
            weights,
            &opt,
            &moe_binding,
        )?;
    }

    Ok(MoeTrainReport {
        num_experts: e_cnt,
        top_k: cfg.top_k,
        hidden_dim: d,
        num_tokens: t_cnt,
        dropped_tokens: 0,
        active_experts_seen: last_active,
        empty_experts_seen: last_empty,
        start_step,
        steps_executed: cfg.steps,
        end_step: global_step,
        loss_start,
        loss_end,
        param_l2_delta,
        detach_exact_diff,
    })
}

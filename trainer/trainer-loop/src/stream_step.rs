//! Transactional multi-task streaming optimizer (`D14` & `D19`, `§6.2`, `§8.2`, `V01–V03`, `V05`, `V08`, `V09`):
//! - Unified `UnifiedOptimizerSpec` (`AdamWConfig`) across CPU, Metal, CUDA, and ROCm.
//! - Per-task global denominators (`N_j = sum_{r,b,i} m_{j,rbi} w_{j,rbi}`) reduced once via
//!   `AllReduce(SUM)`, skipping zero-denominator tasks and preserving all state on empty windows (`V02`).
//! - Distinguishes sparse unhit parameters (`hit == false`: zero weight decay, zero moment update,
//!   zero `active_step` advance) from zero-valued hits (`hit == true, grad == 0`: advances
//!   `active_step`, decays `m`/`v`, applies decoupled weight decay) (`V01`).
//! - Accumulates multiple visits (including `Transpose2D` tied-head views) into canonical
//!   `ParamId` coordinates before a single update (`V03`).
//! - Deduplicated global L2 norm clipping (excluding shard tail padding `V09`), AMP unscale +
//!   bounded same-step overflow retry, owner candidate staging via `compute_adamw_param_candidate`
//!   with unanimous abort & `discard_candidates` if even the last shard fails (`V05`), atomic CAS
//!   version publish `v -> v + 1`, and strict exact-resume binding verification (`V08`).

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_distributed_core::CollectiveCommunicator;
use tensvode_distributed_ddp::{
    ReplicatedAdapterBucketInput, ShardedParamBucketInput, all_gather_updated_shards,
    allreduce_small_adapter_bucket_sum, reduce_per_task_denominators_sum,
    reduce_scatter_sharded_bucket_sum,
};
use tensvode_model_ir::{TaskObjectiveKind, TaskObjectiveWeights, UnifiedOptimizerSpec};
use tensvode_optimizer_adamw::{AdamWConfig, AdamWMoments, compute_adamw_param_candidate};
use tensvode_trainer_amp::DynamicLossScaler;
use tensvode_trainer_rng::{SplitMixStream, TrainerRngSuite};
use tensvode_trainer_store::{
    AliasLayoutTransform, CandidateBackendPolicy, CandidateStagingStore, PinnedSlabPool,
    VersionedHostStore,
};
use tensvode_trainer_stream::{HostUnpackedGradSlab, merge_hit_bitmap_across_ranks_or};

/// Converts [`UnifiedOptimizerSpec`] into a validated [`AdamWConfig`] (`§2.2` row 10, `§8.2`).
pub fn unified_spec_to_adamw_config(spec: &UnifiedOptimizerSpec) -> CoreResult<AdamWConfig> {
    spec.validate()?;
    let cfg = AdamWConfig {
        beta1: spec.betas[0],
        beta2: spec.betas[1],
        eps: spec.eps,
        weight_decay: spec.weight_decay,
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Distribution strategy for a canonical trainable parameter across homogeneous ranks (`D19`, `§8.2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamDistributionKind {
    ReplicatedAdapter,
    ShardedOwner,
}

/// One logical parameter gradient contribution produced by a visit (`§6.2`, `V01`, `V03`).
#[derive(Clone, Debug, PartialEq)]
pub struct LogicalVisitGrad {
    pub logical_param_id: ParamId,
    pub hit: bool,
    pub grad_numerator: Vec<f32>,
}

/// Per-task supervision numerator & valid-weight count for one microbatch (`§6.2`, `V02`).
#[derive(Clone, Debug, PartialEq)]
pub struct TaskMicrobatchContribution {
    pub task: TaskObjectiveKind,
    pub loss_numerator: f64,
    pub valid_weight_sum: f64,
    pub visit_grads: Vec<LogicalVisitGrad>,
}

impl TaskMicrobatchContribution {
    #[must_use]
    pub fn from_unpacked_slab(
        task: TaskObjectiveKind,
        loss_numerator: f64,
        valid_weight_sum: f64,
        slab: &HostUnpackedGradSlab,
    ) -> Self {
        let visit_grads = slab
            .entries
            .iter()
            .map(|e| LogicalVisitGrad {
                logical_param_id: e.param_id,
                hit: e.hit,
                grad_numerator: e.grad.clone(),
            })
            .collect();
        Self {
            task,
            loss_numerator,
            valid_weight_sum,
            visit_grads,
        }
    }
}

/// Outcome of [`TransactionalStreamOptimizer::step_window`] (`§6.2`, `§8.2`).
#[derive(Clone, Debug, PartialEq)]
pub enum StreamStepCommitOutcome {
    WindowSkippedEmpty {
        param_version: u64,
        global_step: u64,
    },
    AmpOverflowRetrySameStep {
        param_version: u64,
        global_step: u64,
        retry_attempt: u32,
        next_amp_scale: f64,
    },
    Committed {
        old_param_version: u64,
        new_param_version: u64,
        global_step: u64,
        global_loss: f64,
        pre_clip_grad_norm: f64,
        clip_coef: f64,
        global_task_denominators: BTreeMap<TaskObjectiveKind, f64>,
        updated_canonical_params: Vec<ParamId>,
        normalized_canonical_grads: BTreeMap<ParamId, Vec<f32>>,
    },
}

/// Layout & alias binding locked into [`StreamExactResumeBinding`] (`V08`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamParamLayoutBinding {
    pub shape: Vec<u64>,
    pub numel: usize,
    pub weight_decay: bool,
    pub dist_kind: ParamDistributionKind,
    pub member_transforms: Vec<(ParamId, AliasLayoutTransform)>,
}

/// Strict algorithm/hyperparameter/frozen/layout/denominator binding verified on `exact` resume (`§8.2`, `V08`).
#[derive(Clone, Debug, PartialEq)]
pub struct StreamExactResumeBinding {
    pub math_plan_digest: String,
    pub optimizer_spec: UnifiedOptimizerSpec,
    pub objective_weights: TaskObjectiveWeights,
    pub reduction_rule: String,
    pub frozen_fingerprints: BTreeMap<ParamId, String>,
    pub param_layouts: BTreeMap<ParamId, StreamParamLayoutBinding>,
    pub ema_decay: Option<f64>,
}

/// Self-contained checkpoint snapshot of [`TransactionalStreamOptimizer`] for `exact` resume (`V08`).
#[derive(Clone, Debug, PartialEq)]
pub struct StreamOptimizerCheckpoint {
    pub param_version: u64,
    pub global_step: u64,
    pub data_cursor: u64,
    pub committed_rng_states: [u64; 4],
    pub amp_enabled: bool,
    pub amp_scale: f64,
    pub amp_consecutive_finite: u64,
    pub binding: StreamExactResumeBinding,
    pub master_weights: BTreeMap<ParamId, Vec<f32>>,
    pub moments: BTreeMap<ParamId, AdamWMoments>,
    pub active_steps: BTreeMap<ParamId, u64>,
    pub target_ema_weights: Option<BTreeMap<ParamId, Vec<f32>>>,
}

fn capture_rng_raw(rng: &TrainerRngSuite) -> [u64; 4] {
    [
        rng.sampler.raw_state(),
        rng.dropout.raw_state(),
        rng.augment.raw_state(),
        rng.init.raw_state(),
    ]
}

fn restore_rng_raw(states: [u64; 4]) -> TrainerRngSuite {
    TrainerRngSuite {
        sampler: SplitMixStream::from_raw_state(states[0]),
        dropout: SplitMixStream::from_raw_state(states[1]),
        augment: SplitMixStream::from_raw_state(states[2]),
        init: SplitMixStream::from_raw_state(states[3]),
    }
}

/// Transactional multi-task streaming optimizer & single-version commit coordinator (`D14`, `D19`).
#[derive(Debug)]
pub struct TransactionalStreamOptimizer {
    math_plan_digest: String,
    optimizer_spec: UnifiedOptimizerSpec,
    adamw_cfg: AdamWConfig,
    objective_weights: TaskObjectiveWeights,
    reduction_rule: String,
    dist_modes: BTreeMap<ParamId, ParamDistributionKind>,
    frozen_weights_snapshot: BTreeMap<ParamId, Vec<f32>>,
    host_store: VersionedHostStore,
    candidate_store: CandidateStagingStore,
    moments: BTreeMap<ParamId, AdamWMoments>,
    active_steps: BTreeMap<ParamId, u64>,
    target_ema_decay: Option<f64>,
    target_ema_weights: Option<BTreeMap<ParamId, Vec<f32>>>,
    amp_enabled: bool,
    amp_scaler: DynamicLossScaler,
    same_step_amp_retries: u32,
    max_same_step_amp_retries: u32,
    param_version: u64,
    global_step: u64,
    data_cursor: u64,
    committed_rng: TrainerRngSuite,
}

impl TransactionalStreamOptimizer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        math_plan_digest: impl Into<String>,
        optimizer_spec: UnifiedOptimizerSpec,
        objective_weights: TaskObjectiveWeights,
        reduction_rule: impl Into<String>,
        dist_modes: BTreeMap<ParamId, ParamDistributionKind>,
        frozen_weights_snapshot: BTreeMap<ParamId, Vec<f32>>,
        host_store: VersionedHostStore,
        candidate_store: CandidateStagingStore,
        target_ema_decay: Option<f64>,
        amp_enabled: bool,
        max_same_step_amp_retries: u32,
        initial_data_cursor: u64,
        committed_rng: TrainerRngSuite,
    ) -> CoreResult<Self> {
        let adamw_cfg = unified_spec_to_adamw_config(&optimizer_spec)?;
        objective_weights.validate()?;
        let reduction_rule = reduction_rule.into();
        if reduction_rule != "per_task_global_valid" {
            return Err(CoreError::Config(
                "TransactionalStreamOptimizer requires reduction_rule == `per_task_global_valid`",
            ));
        }
        if let Some(d) = target_ema_decay
            && (!d.is_finite() || !(0.0..1.0).contains(&d))
        {
            return Err(CoreError::Config("target_ema_decay must lie in [0.0, 1.0)"));
        }

        let param_version = host_store.param_version();
        if candidate_store.active_version() != param_version {
            return Err(CoreError::Config(
                "host_store.param_version() and candidate_store.active_version() must match",
            ));
        }

        let catalog = host_store.catalog();
        for cid in catalog.canonical_frozen_ids() {
            let w = frozen_weights_snapshot.get(&cid).ok_or(CoreError::Config(
                "missing frozen_weights_snapshot for frozen canonical parameter",
            ))?;
            catalog.verify_frozen_weights(cid, w)?;
        }

        let mut resolved_dist = BTreeMap::new();
        let mut active_steps = BTreeMap::new();
        for cid in catalog.canonical_trainable_ids() {
            let mode = dist_modes
                .get(&cid)
                .copied()
                .unwrap_or(ParamDistributionKind::ReplicatedAdapter);
            resolved_dist.insert(cid, mode);
            active_steps.insert(cid, 0_u64);
        }

        let target_ema_weights =
            target_ema_decay.map(|_| host_store.all_trainable_master_weights().clone());
        let amp_scaler = if amp_enabled {
            DynamicLossScaler::default()
        } else {
            DynamicLossScaler {
                scale: 1.0,
                ..DynamicLossScaler::default()
            }
        };

        Ok(Self {
            math_plan_digest: math_plan_digest.into(),
            optimizer_spec,
            adamw_cfg,
            objective_weights,
            reduction_rule,
            dist_modes: resolved_dist,
            frozen_weights_snapshot,
            host_store,
            candidate_store,
            moments: BTreeMap::new(),
            active_steps,
            target_ema_decay,
            target_ema_weights,
            amp_enabled,
            amp_scaler,
            same_step_amp_retries: 0,
            max_same_step_amp_retries,
            param_version,
            global_step: 0,
            data_cursor: initial_data_cursor,
            committed_rng,
        })
    }

    #[must_use]
    pub const fn param_version(&self) -> u64 {
        self.param_version
    }

    #[must_use]
    pub const fn global_step(&self) -> u64 {
        self.global_step
    }

    #[must_use]
    pub const fn data_cursor(&self) -> u64 {
        self.data_cursor
    }

    #[must_use]
    pub const fn committed_rng(&self) -> &TrainerRngSuite {
        &self.committed_rng
    }

    #[must_use]
    pub const fn amp_scaler(&self) -> &DynamicLossScaler {
        &self.amp_scaler
    }

    #[must_use]
    pub const fn host_store(&self) -> &VersionedHostStore {
        &self.host_store
    }

    #[must_use]
    pub const fn moments(&self) -> &BTreeMap<ParamId, AdamWMoments> {
        &self.moments
    }

    #[must_use]
    pub fn active_step(&self, canonical_id: ParamId) -> u64 {
        self.active_steps.get(&canonical_id).copied().unwrap_or(0)
    }

    #[must_use]
    pub const fn target_ema_weights(&self) -> Option<&BTreeMap<ParamId, Vec<f32>>> {
        self.target_ema_weights.as_ref()
    }

    pub fn set_historical_moments_unchecked_for_test(
        &mut self,
        canonical_id: ParamId,
        moments: AdamWMoments,
    ) {
        self.moments.insert(canonical_id, moments);
    }

    fn verify_all_frozen_intact(&self) -> CoreResult<()> {
        let catalog = self.host_store.catalog();
        for (&cid, w) in &self.frozen_weights_snapshot {
            catalog.verify_frozen_weights(cid, w)?;
            if self.moments.contains_key(&cid)
                || self.active_steps.get(&cid).copied().unwrap_or(0) != 0
            {
                return Err(CoreError::NumericalFault(
                    "unexpected optimizer moments or active_step on frozen parameter",
                ));
            }
        }
        Ok(())
    }

    fn build_binding(&self) -> StreamExactResumeBinding {
        let catalog = self.host_store.catalog();
        let mut frozen_fingerprints = BTreeMap::new();
        let mut param_layouts = BTreeMap::new();
        for (&cid, entry) in catalog.canonical_entries() {
            if let Some(ref sha) = entry.frozen_sha256 {
                frozen_fingerprints.insert(cid, sha.clone());
            }
            if entry.trainable {
                let member_transforms = entry
                    .member_aliases
                    .iter()
                    .map(|m| (m.logical_param_id, m.transform))
                    .collect();
                param_layouts.insert(
                    cid,
                    StreamParamLayoutBinding {
                        shape: entry.source.shape.clone(),
                        numel: entry.numel,
                        weight_decay: entry.weight_decay,
                        dist_kind: self
                            .dist_modes
                            .get(&cid)
                            .copied()
                            .unwrap_or(ParamDistributionKind::ReplicatedAdapter),
                        member_transforms,
                    },
                );
            }
        }
        StreamExactResumeBinding {
            math_plan_digest: self.math_plan_digest.clone(),
            optimizer_spec: self.optimizer_spec.clone(),
            objective_weights: self.objective_weights,
            reduction_rule: self.reduction_rule.clone(),
            frozen_fingerprints,
            param_layouts,
            ema_decay: self.target_ema_decay,
        }
    }

    #[must_use]
    pub fn export_exact_checkpoint(&self) -> StreamOptimizerCheckpoint {
        StreamOptimizerCheckpoint {
            param_version: self.param_version,
            global_step: self.global_step,
            data_cursor: self.data_cursor,
            committed_rng_states: capture_rng_raw(&self.committed_rng),
            amp_enabled: self.amp_enabled,
            amp_scale: self.amp_scaler.scale,
            amp_consecutive_finite: self.amp_scaler.consecutive_finite_steps,
            binding: self.build_binding(),
            master_weights: self.host_store.all_trainable_master_weights().clone(),
            moments: self.moments.clone(),
            active_steps: self.active_steps.clone(),
            target_ema_weights: self.target_ema_weights.clone(),
        }
    }

    /// Restores an `exact` checkpoint fail-closed (`V08`), rejecting any drift in `beta2`,
    /// frozen parameter set/digests, layout/alias shapes, or denominator reduction rule BEFORE mutation.
    pub fn restore_exact_checkpoint(&mut self, ckpt: &StreamOptimizerCheckpoint) -> CoreResult<()> {
        let exp = self.build_binding();
        if ckpt.binding != exp
            || ckpt.amp_enabled != self.amp_enabled
            || !ckpt.amp_scale.is_finite()
            || ckpt.amp_scale <= 0.0
        {
            return Err(CoreError::ArtifactVerify(
                "exact resume rejected: algorithm, beta2, frozen set, layout, or reduction rule drifted",
            ));
        }

        for (&cid, layout) in &exp.param_layouts {
            let Some(w) = ckpt.master_weights.get(&cid) else {
                return Err(CoreError::ArtifactVerify("missing trainable master weight"));
            };
            if w.len() != layout.numel || w.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::ArtifactVerify("invalid master weight buffer"));
            }
            if let Some(mom) = ckpt.moments.get(&cid) {
                let exp_len = match layout.dist_kind {
                    ParamDistributionKind::ReplicatedAdapter => layout.numel,
                    ParamDistributionKind::ShardedOwner => mom.m.len(),
                };
                if mom.m.len() != exp_len
                    || mom.v.len() != exp_len
                    || mom.m.iter().any(|x| !x.is_finite())
                    || mom.v.iter().any(|x| !x.is_finite() || *x < 0.0)
                {
                    return Err(CoreError::ArtifactVerify("invalid optimizer moments"));
                }
            }
            if !ckpt.active_steps.contains_key(&cid) {
                return Err(CoreError::ArtifactVerify("missing active_step entry"));
            }
        }

        let cat = self
            .host_store
            .catalog()
            .clone_at_trainable_version(ckpt.param_version);
        let p = self.host_store.pinned_pool();
        let fresh_pool =
            PinnedSlabPool::new(p.num_pages(), p.page_capacity_bytes(), p.total_pool_bytes())?;
        let fresh_host = VersionedHostStore::new(
            cat,
            ckpt.master_weights.clone(),
            fresh_pool,
            ckpt.param_version,
        )?;
        let total_elems: u64 = ckpt.master_weights.values().map(|w| w.len() as u64).sum();
        let cand_pol = CandidateBackendPolicy::RamBounded {
            max_bytes: total_elems.saturating_mul(12).max(4_096),
        };
        self.host_store = fresh_host;
        self.candidate_store = CandidateStagingStore::new(ckpt.param_version, cand_pol)?;
        self.param_version = ckpt.param_version;
        self.global_step = ckpt.global_step;
        self.data_cursor = ckpt.data_cursor;
        self.committed_rng = restore_rng_raw(ckpt.committed_rng_states);
        self.amp_scaler.scale = ckpt.amp_scale;
        self.amp_scaler.consecutive_finite_steps = ckpt.amp_consecutive_finite;
        self.moments = ckpt.moments.clone();
        self.active_steps = ckpt.active_steps.clone();
        self.target_ema_weights = ckpt.target_ema_weights.clone();
        self.same_step_amp_retries = 0;
        Ok(())
    }

    /// Executes one full transactional window optimization step (`D14` & `D19`, `§6.2`, `§8.2`).
    pub fn step_window(
        &mut self,
        local_microbatches: &[TaskMicrobatchContribution],
        next_data_cursor: u64,
        lr_override: Option<f64>,
        comm: &dyn CollectiveCommunicator,
    ) -> CoreResult<StreamStepCommitOutcome> {
        let expected_v = self.param_version;
        if self.host_store.param_version() != expected_v
            || self.candidate_store.active_version() != expected_v
        {
            return Err(CoreError::InvalidLayout(
                "version desynchronization between optimizer, HostStore, and CandidateStore",
            ));
        }
        self.verify_all_frozen_intact()?;

        let lr = lr_override.unwrap_or(self.optimizer_spec.lr);
        if !lr.is_finite() || lr <= 0.0 {
            return Err(CoreError::Config("step_window lr must be finite > 0"));
        }
        let frozen_amp_scale = if self.amp_enabled {
            self.amp_scaler.scale
        } else {
            1.0
        };

        let trainable_ids = self.host_store.catalog().canonical_trainable_ids();
        if trainable_ids.is_empty() {
            return Err(CoreError::Config("no trainable canonical parameters"));
        }

        let mut local_task_denoms = [0.0_f64; 7];
        let mut local_task_loss_nums = [0.0_f64; 7];
        let mut task_grad_nums: Vec<BTreeMap<ParamId, Vec<f64>>> =
            (0..7).map(|_| BTreeMap::new()).collect();
        let mut local_hit_map: BTreeMap<ParamId, bool> =
            trainable_ids.iter().map(|&id| (id, false)).collect();

        for mb in local_microbatches {
            let task_idx = task_index(mb.task);
            local_task_denoms[task_idx] += mb.valid_weight_sum;
            local_task_loss_nums[task_idx] += mb.loss_numerator;
            let cat = self.host_store.catalog();
            for vg in &mb.visit_grads {
                let desc = cat
                    .resolve_logical(vg.logical_param_id)
                    .ok_or(CoreError::InvalidLayout("unregistered logical ParamId"))?;
                let cid = desc.canonical_param_id;
                let entry = cat
                    .canonical_entry(cid)
                    .ok_or(CoreError::InvalidLayout("missing canonical entry"))?;
                let mapped = desc
                    .transform
                    .project_grad_preserve_non_finite(&vg.grad_numerator, entry.numel)?;
                if !entry.trainable || !vg.hit {
                    continue;
                }
                if let Some(h) = local_hit_map.get_mut(&cid) {
                    *h = true;
                }
                let slot = task_grad_nums[task_idx]
                    .entry(cid)
                    .or_insert_with(|| vec![0.0_f64; entry.numel]);
                for (dst, &g) in slot.iter_mut().zip(mapped.iter()) {
                    *dst += f64::from(g);
                }
            }
        }

        let denom_sync = reduce_per_task_denominators_sum(&local_task_denoms, comm)?;
        if denom_sync.all_tasks_empty {
            return Ok(StreamStepCommitOutcome::WindowSkippedEmpty {
                param_version: self.param_version,
                global_step: self.global_step,
            });
        }

        let global_loss_nums = comm.all_reduce_sum_f64(&local_task_loss_nums)?;
        let loss_ok = global_loss_nums.iter().all(|v| v.is_finite());
        let _ = comm.all_reduce_min_u32(u32::from(loss_ok))?;

        let mut global_loss = 0.0_f64;
        let mut global_task_denominators = BTreeMap::new();
        for (idx, kind) in TaskObjectiveKind::ALL.into_iter().enumerate() {
            let n_j = denom_sync.global_denoms[idx];
            global_task_denominators.insert(kind, n_j);
            if n_j > 0.0 {
                global_loss +=
                    self.objective_weights.weight_for(kind) * (global_loss_nums[idx] / n_j);
            }
        }

        let local_hit_vec: Vec<bool> = trainable_ids
            .iter()
            .map(|id| local_hit_map.get(id).copied().unwrap_or(false))
            .collect();
        let global_hit_vec = merge_hit_bitmap_across_ranks_or(&local_hit_vec, comm)?;
        let active_set: BTreeSet<ParamId> = trainable_ids
            .iter()
            .copied()
            .zip(global_hit_vec)
            .filter_map(|(id, hit)| if hit { Some(id) } else { None })
            .collect();

        let mut rep_inputs = Vec::new();
        let mut shard_inputs = Vec::new();
        for &cid in &trainable_ids {
            let numel = self
                .host_store
                .catalog()
                .canonical_entry(cid)
                .map_or(0, |e| e.numel);
            let local_grad =
                if active_set.contains(&cid) && local_hit_map.get(&cid).copied().unwrap_or(false) {
                    let mut combined = vec![0.0_f64; numel];
                    for (idx, kind) in TaskObjectiveKind::ALL.into_iter().enumerate() {
                        let n_j = denom_sync.global_denoms[idx];
                        if n_j > 0.0
                            && let Some(num_vec) = task_grad_nums[idx].get(&cid)
                        {
                            let scale_j = self.objective_weights.weight_for(kind) / n_j;
                            for (dst, &g_num) in combined.iter_mut().zip(num_vec.iter()) {
                                *dst += scale_j * g_num;
                            }
                        }
                    }
                    Some(
                        combined
                            .into_iter()
                            .map(|v| (v * frozen_amp_scale) as f32)
                            .collect(),
                    )
                } else {
                    None
                };

            match self
                .dist_modes
                .get(&cid)
                .copied()
                .unwrap_or(ParamDistributionKind::ReplicatedAdapter)
            {
                ParamDistributionKind::ReplicatedAdapter => {
                    let ord = rep_inputs.len();
                    rep_inputs.push(ReplicatedAdapterBucketInput {
                        bucket_ordinal: ord,
                        param_id: cid,
                        expected_len: numel,
                        local_grad,
                    });
                }
                ParamDistributionKind::ShardedOwner => {
                    let ord = shard_inputs.len();
                    shard_inputs.push(ShardedParamBucketInput {
                        bucket_ordinal: ord,
                        param_id: cid,
                        true_param_len: numel,
                        local_full_grad: local_grad,
                    });
                }
            }
        }

        let rep_sync = allreduce_small_adapter_bucket_sum(&rep_inputs, comm)?;
        let shard_sync = reduce_scatter_sharded_bucket_sum(&shard_inputs, comm)?;

        let inv_scale = 1.0 / frozen_amp_scale;
        let mut local_unscaled_finite = rep_sync.global_all_finite && shard_sync.global_all_finite;
        let mut unscaled_rep: BTreeMap<ParamId, Vec<f32>> = BTreeMap::new();
        for (cid, reduced) in rep_sync.summed_buckets {
            if !active_set.contains(&cid) {
                continue;
            }
            let unscaled: Vec<f32> = reduced
                .into_iter()
                .map(|v| (f64::from(v) * inv_scale) as f32)
                .collect();
            if unscaled.iter().any(|x| !x.is_finite()) {
                local_unscaled_finite = false;
            }
            unscaled_rep.insert(cid, unscaled);
        }

        let mut unscaled_shards: BTreeMap<ParamId, (usize, usize, usize, Vec<f32>)> =
            BTreeMap::new();
        for mut sh in shard_sync.owned_shards {
            if !active_set.contains(&sh.param_id) {
                continue;
            }
            for x in &mut sh.owner_shard[..sh.owner_valid_len] {
                *x = (f64::from(*x) * inv_scale) as f32;
                if !x.is_finite() {
                    local_unscaled_finite = false;
                }
            }
            sh.owner_shard[sh.owner_valid_len..].fill(0.0_f32);
            unscaled_shards.insert(
                sh.param_id,
                (
                    sh.global_elem_start,
                    sh.owner_valid_len,
                    sh.shard_chunk_len,
                    sh.owner_shard,
                ),
            );
        }

        let _ = comm.all_reduce_sum_f64(&[0.0])?;
        if comm.all_reduce_min_u32(u32::from(local_unscaled_finite))? != 1 {
            self.candidate_store.discard_candidates(expected_v)?;
            if self.amp_enabled {
                if self.same_step_amp_retries >= self.max_same_step_amp_retries {
                    return Err(CoreError::NumericalFault(
                        "AMP gradient overflow exhausted max_same_step_amp_retries",
                    ));
                }
                self.same_step_amp_retries += 1;
                let _ = self.amp_scaler.observe_step(1, false);
                return Ok(StreamStepCommitOutcome::AmpOverflowRetrySameStep {
                    param_version: self.param_version,
                    global_step: self.global_step,
                    retry_attempt: self.same_step_amp_retries,
                    next_amp_scale: self.amp_scaler.scale,
                });
            }
            return Err(CoreError::NumericalFault(
                "non-finite FP32 post-reduction gradient aborted step atomically",
            ));
        }

        let rep_sq: f64 = unscaled_rep
            .values()
            .flat_map(|g| g.iter())
            .map(|&x| f64::from(x) * f64::from(x))
            .sum();
        let local_shard_sq: f64 = unscaled_shards
            .values()
            .flat_map(|&(_, valid_len, _, ref buf)| buf[..valid_len].iter())
            .map(|&x| f64::from(x) * f64::from(x))
            .sum();
        let global_shard_sq = comm.all_reduce_sum_f64(&[local_shard_sq])?[0];
        let pre_clip_grad_norm = (rep_sq + global_shard_sq).sqrt();
        if comm.all_reduce_min_u32(u32::from(pre_clip_grad_norm.is_finite()))? != 1 {
            self.candidate_store.discard_candidates(expected_v)?;
            return Err(CoreError::NumericalFault(
                "global gradient L2 norm overflow",
            ));
        }

        let clip_coef =
            if self.optimizer_spec.clip > 0.0 && pre_clip_grad_norm > self.optimizer_spec.clip {
                self.optimizer_spec.clip / pre_clip_grad_norm
            } else {
                1.0
            };
        if clip_coef < 1.0 {
            let c32 = clip_coef as f32;
            for g in unscaled_rep.values_mut() {
                for x in g {
                    *x *= c32;
                }
            }
            for &mut (_, valid_len, _, ref mut buf) in unscaled_shards.values_mut() {
                for x in &mut buf[..valid_len] {
                    *x *= c32;
                }
            }
        }

        let mut locally_staged_pids = Vec::new();
        let mut local_stage_error: Option<CoreError> = None;
        for &cid in &active_set {
            let Some(entry) = self.host_store.catalog().canonical_entry(cid) else {
                local_stage_error = Some(CoreError::InvalidLayout("missing canonical entry"));
                break;
            };
            let full_w = match self.host_store.trainable_master_slice(cid, expected_v) {
                Ok(s) => s,
                Err(e) => {
                    local_stage_error = Some(e);
                    break;
                }
            };
            let Some(next_t) = self.active_step(cid).checked_add(1) else {
                local_stage_error = Some(CoreError::NumericalFault("active_step u64 overflow"));
                break;
            };
            let mode = self
                .dist_modes
                .get(&cid)
                .copied()
                .unwrap_or(ParamDistributionKind::ReplicatedAdapter);
            let slice_pair: CoreResult<Option<(&[f32], &[f32])>> = match mode {
                ParamDistributionKind::ReplicatedAdapter => unscaled_rep
                    .get(&cid)
                    .map(|g| Some((full_w, g.as_slice())))
                    .ok_or(CoreError::InvalidLayout("missing replicated unscaled grad")),
                ParamDistributionKind::ShardedOwner => match unscaled_shards.get(&cid) {
                    Some(&(_, 0, _, _)) => Ok(None),
                    Some(&(st, vlen, _, ref sb)) => Ok(Some((&full_w[st..st + vlen], &sb[..vlen]))),
                    None => Err(CoreError::InvalidLayout("missing sharded unscaled grad")),
                },
            };
            let stage_res = slice_pair.and_then(|opt_pair| match opt_pair {
                None => Ok(false),
                Some((w_s, g_s)) => compute_adamw_param_candidate(
                    &self.adamw_cfg,
                    cid,
                    w_s,
                    g_s,
                    self.moments.get(&cid),
                    next_t,
                    lr,
                    entry.weight_decay,
                )
                .and_then(|c| self.candidate_store.stage_candidate(expected_v, c))
                .map(|_| true),
            });
            match stage_res {
                Ok(true) => locally_staged_pids.push(cid),
                Ok(false) => {}
                Err(e) => {
                    local_stage_error = Some(e);
                    break;
                }
            }
        }

        let _ = comm.all_reduce_sum_f64(&[locally_staged_pids.len() as f64])?;
        if comm.all_reduce_min_u32(u32::from(local_stage_error.is_none()))? != 1 {
            self.candidate_store.discard_candidates(expected_v)?;
            return Err(local_stage_error.unwrap_or(CoreError::NumericalFault(
                "peer rank candidate staging failed; entire step discarded atomically",
            )));
        }

        let committed = self.candidate_store.commit_candidate_batch(
            expected_v,
            Some(&locally_staged_pids),
            None,
        )?;
        let next_v = committed.committed_version;
        let mut full_published_weights: BTreeMap<ParamId, Vec<f32>> = BTreeMap::new();
        let mut normalized_canonical_grads: BTreeMap<ParamId, Vec<f32>> = BTreeMap::new();

        for &cid in &active_set {
            let entry = self
                .host_store
                .catalog()
                .canonical_entry(cid)
                .ok_or(CoreError::InvalidLayout("missing canonical entry"))?;
            let mode = self
                .dist_modes
                .get(&cid)
                .copied()
                .unwrap_or(ParamDistributionKind::ReplicatedAdapter);
            match mode {
                ParamDistributionKind::ReplicatedAdapter => {
                    let upd = committed
                        .updates
                        .get(&cid)
                        .ok_or(CoreError::ArtifactVerify("missing replicated update"))?;
                    full_published_weights.insert(cid, upd.next_weights.clone());
                    if let Some(g) = unscaled_rep.remove(&cid) {
                        normalized_canonical_grads.insert(cid, g);
                    }
                }
                ParamDistributionKind::ShardedOwner => {
                    let &(_, vlen, clen, ref g_shard) = unscaled_shards
                        .get(&cid)
                        .ok_or(CoreError::InvalidLayout("missing sharded grad"))?;
                    let mut padded_w_shard = vec![0.0_f32; clen];
                    if vlen > 0 {
                        let upd = committed
                            .updates
                            .get(&cid)
                            .ok_or(CoreError::ArtifactVerify("missing sharded update"))?;
                        padded_w_shard[..vlen].copy_from_slice(&upd.next_weights);
                    }
                    let full_w = all_gather_updated_shards(&padded_w_shard, entry.numel, comm)?;
                    let full_g = all_gather_updated_shards(g_shard, entry.numel, comm)?;
                    full_published_weights.insert(cid, full_w);
                    normalized_canonical_grads.insert(cid, full_g);
                }
            }
        }

        for &cid in &trainable_ids {
            if let std::collections::btree_map::Entry::Vacant(vac) =
                full_published_weights.entry(cid)
            {
                let untouched = self
                    .host_store
                    .trainable_master_slice(cid, expected_v)?
                    .to_vec();
                vac.insert(untouched);
            }
        }

        self.host_store
            .apply_committed_candidates(expected_v, next_v, &full_published_weights)?;
        for (cid, upd) in committed.updates {
            self.moments.insert(cid, upd.next_moments);
        }
        for &cid in &active_set {
            *self.active_steps.entry(cid).or_insert(0) += 1;
        }
        if self.amp_enabled {
            let _ = self.amp_scaler.observe_step(1, true);
        }
        if let (Some(decay), Some(ema_map)) =
            (self.target_ema_decay, self.target_ema_weights.as_mut())
        {
            let one_minus = 1.0 - decay;
            for (&cid, new_w) in &full_published_weights {
                if let Some(ema_w) = ema_map.get_mut(&cid) {
                    for (e, &w) in ema_w.iter_mut().zip(new_w.iter()) {
                        *e = (decay * f64::from(*e) + one_minus * f64::from(w)) as f32;
                    }
                }
            }
        }

        let _ = self.committed_rng.sampler.next_u64();
        let _ = self.committed_rng.dropout.next_u64();
        self.data_cursor = next_data_cursor;
        self.global_step = self
            .global_step
            .checked_add(1)
            .ok_or(CoreError::NumericalFault("global_step u64 overflow"))?;
        self.param_version = next_v;
        self.same_step_amp_retries = 0;

        let _ = comm.all_reduce_sum_f64(&[next_v as f64])?;
        if comm.all_reduce_min_u32(u32::from(self.param_version == next_v))? != 1 {
            return Err(CoreError::ArtifactVerify(
                "cross-rank param_version acknowledgment diverged after commit",
            ));
        }
        self.verify_all_frozen_intact()?;

        Ok(StreamStepCommitOutcome::Committed {
            old_param_version: expected_v,
            new_param_version: next_v,
            global_step: self.global_step,
            global_loss,
            pre_clip_grad_norm,
            clip_coef,
            global_task_denominators,
            updated_canonical_params: active_set.into_iter().collect(),
            normalized_canonical_grads,
        })
    }
}

const fn task_index(kind: TaskObjectiveKind) -> usize {
    match kind {
        TaskObjectiveKind::Lm => 0,
        TaskObjectiveKind::Choice => 1,
        TaskObjectiveKind::Successor => 2,
        TaskObjectiveKind::Value => 3,
        TaskObjectiveKind::Completion => 4,
        TaskObjectiveKind::Route => 5,
        TaskObjectiveKind::Retention => 6,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::thread;
    use tensvode_autodiff_tape::ParamAliasTable;
    use tensvode_core_types::DeviceId;
    use tensvode_distributed_core::SingleProcessComm;
    use tensvode_distributed_ddp::InMemoryBarrierComm;
    use tensvode_model_ir::DType;
    use tensvode_trainer_store::{
        LogicalParamRegistration, ParamCatalog, ParamSourceSlice, compute_f32_slice_sha256,
    };
    use tensvode_trainer_stream::{
        ControllableEventTracker, FixedOffsetGradSlab, TicketIssuer, TimelineId,
    };

    fn mk_src(name: &str, off: u64, shape: Vec<u64>) -> ParamSourceSlice {
        let n: u64 = shape.iter().product();
        ParamSourceSlice {
            shard_rel_path: "m.safetensors".into(),
            tensor_name: name.into(),
            byte_offset: off,
            byte_len: n * 4,
            wire_dtype: DType::FP32,
            shape,
        }
    }

    fn mk_vg(pid: ParamId, hit: bool, vals: Vec<f32>) -> LogicalVisitGrad {
        LogicalVisitGrad {
            logical_param_id: pid,
            hit,
            grad_numerator: vals,
        }
    }

    fn mk_lm_mb(
        loss_num: f64,
        valid_w: f64,
        visits: Vec<LogicalVisitGrad>,
    ) -> TaskMicrobatchContribution {
        TaskMicrobatchContribution {
            task: TaskObjectiveKind::Lm,
            loss_numerator: loss_num,
            valid_weight_sum: valid_w,
            visit_grads: visits,
        }
    }

    type TestParamSpec<'a> = (ParamId, &'a str, Vec<f32>, ParamDistributionKind);

    fn rep_p(id: ParamId, name: &str, w: Vec<f32>) -> TestParamSpec<'_> {
        (id, name, w, ParamDistributionKind::ReplicatedAdapter)
    }

    fn shard_p(id: ParamId, name: &str, w: Vec<f32>) -> TestParamSpec<'_> {
        (id, name, w, ParamDistributionKind::ShardedOwner)
    }

    fn w_vec(opt: &TransactionalStreamOptimizer, pid: ParamId, v: u64) -> Vec<f32> {
        opt.host_store()
            .trainable_master_slice(pid, v)
            .unwrap()
            .to_vec()
    }

    fn unwrap_committed(
        out: StreamStepCommitOutcome,
    ) -> (f64, Vec<ParamId>, BTreeMap<ParamId, Vec<f32>>) {
        match out {
            StreamStepCommitOutcome::Committed {
                pre_clip_grad_norm,
                updated_canonical_params,
                normalized_canonical_grads,
                ..
            } => (
                pre_clip_grad_norm,
                updated_canonical_params,
                normalized_canonical_grads,
            ),
            other => panic!("expected Committed, got {other:?}"),
        }
    }

    fn build_test_optimizer(
        world_size: usize,
        rank: usize,
        params: &[TestParamSpec<'_>],
        frozen: &[(ParamId, &str, Vec<f32>)],
        spec: UnifiedOptimizerSpec,
        amp_enabled: bool,
    ) -> TransactionalStreamOptimizer {
        let mut table = ParamAliasTable::new();
        let (mut regs, mut master, mut dist, mut frozen_map) = (
            Vec::new(),
            BTreeMap::new(),
            BTreeMap::new(),
            BTreeMap::new(),
        );
        let mut off = 0_u64;
        for (pid, name, init_w, dk) in params {
            table.register_owned(*pid, init_w.len()).unwrap();
            regs.push(LogicalParamRegistration {
                logical_param_id: *pid,
                logical_name: (*name).to_string(),
                declared_canonical_id: Some(*pid),
                declared_alias_group: None,
                transform: AliasLayoutTransform::Identity,
                trainable: true,
                weight_decay: true,
                explicitly_cloned_from: None,
                source: Some(mk_src(name, off, vec![init_w.len() as u64])),
                preferred_owner_rank: Some(0),
                frozen_sha256: None,
            });
            off += (init_w.len() as u64) * 4;
            master.insert(*pid, init_w.clone());
            dist.insert(*pid, *dk);
        }
        for (pid, name, fw) in frozen {
            table.register_frozen(*pid, fw, None).unwrap();
            regs.push(LogicalParamRegistration {
                logical_param_id: *pid,
                logical_name: (*name).to_string(),
                declared_canonical_id: Some(*pid),
                declared_alias_group: None,
                transform: AliasLayoutTransform::Identity,
                trainable: false,
                weight_decay: false,
                explicitly_cloned_from: None,
                source: Some(mk_src(name, off, vec![fw.len() as u64])),
                preferred_owner_rank: Some(0),
                frozen_sha256: Some(compute_f32_slice_sha256(fw)),
            });
            off += (fw.len() as u64) * 4;
            frozen_map.insert(*pid, fw.clone());
        }
        let catalog = ParamCatalog::build_from_alias_table(&table, &regs, world_size, 1).unwrap();
        let pool = PinnedSlabPool::new(2, 256, 512).unwrap();
        let host = VersionedHostStore::new(catalog, master, pool, 1).unwrap();
        let cand_pol = CandidateBackendPolicy::RamBounded {
            max_bytes: 1_048_576,
        };
        let cand = CandidateStagingStore::new(1, cand_pol).unwrap();
        TransactionalStreamOptimizer::new(
            "a".repeat(64),
            spec,
            TaskObjectiveWeights::default(),
            "per_task_global_valid",
            dist,
            frozen_map,
            host,
            cand,
            Some(0.99),
            amp_enabled,
            3,
            0,
            TrainerRngSuite::new(2026, rank),
        )
        .unwrap()
    }

    #[test]
    fn v01_end_to_end_sparse_slab_unhit_vs_zero_valued_hit_weight_decay_and_active_step() {
        let (pa, pb, pc) = (ParamId(1), ParamId(2), ParamId(3));
        let spec = UnifiedOptimizerSpec {
            lr: 0.1,
            weight_decay: 0.2,
            clip: 0.0,
            ..UnifiedOptimizerSpec::default()
        };
        let init_b = vec![2.0_f32, -3.0, 4.0];
        let ps = [
            rep_p(pa, "a", vec![1.0, -1.0]),
            rep_p(pb, "b", init_b.clone()),
            rep_p(pc, "c", vec![0.5]),
        ];
        let mut opt = build_test_optimizer(1, 0, &ps, &[], spec, false);

        let tracker = ControllableEventTracker::new();
        let tl = TimelineId {
            device: DeviceId(0),
            generation: 1,
            queue: 2,
        };
        let mut issuer = TicketIssuer::new(tl);
        let mut slab =
            FixedOffsetGradSlab::from_param_lengths(0, &[(pa, 2), (pb, 3), (pc, 1)], 1, 0).unwrap();
        slab.reserve(1).unwrap();
        slab.prefill_sentinel(99.0).unwrap();
        let hits = BTreeMap::from([(pa, vec![0.5_f32, -0.25]), (pc, vec![1.0_f32])]);
        slab.pack_sparse_slab(1, &hits).unwrap();
        let t = issuer.issue_next();
        slab.enqueue_d2h(t).unwrap();
        tracker.advance_completed(t);
        let unpacked = slab.read_to_host_after_d2h(&tracker).unwrap();
        assert_eq!(unpacked.raw_slab_values, [0.5, -0.25, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(unpacked.hit_bitstring(), "101");

        let mb = TaskMicrobatchContribution::from_unpacked_slab(
            TaskObjectiveKind::Lm,
            1.0,
            1.0,
            &unpacked,
        );
        opt.step_window(&[mb], 16, None, &SingleProcessComm)
            .unwrap();
        assert_eq!(w_vec(&opt, pb, 2), init_b);
        assert!(!opt.moments().contains_key(&pb));
        assert_eq!(opt.active_step(pb), 0);
        assert_eq!(opt.active_step(pa), 1);

        let mb2 = mk_lm_mb(0.5, 1.0, vec![mk_vg(pb, true, vec![0.0; 3])]);
        opt.step_window(&[mb2], 32, None, &SingleProcessComm)
            .unwrap();
        assert_eq!(opt.active_step(pb), 1);
        assert!(opt.moments().contains_key(&pb));
        let b_after = w_vec(&opt, pb, 3);
        for (got, exp) in b_after
            .iter()
            .zip([2.0 * 0.98_f32, -3.0 * 0.98, 4.0 * 0.98])
        {
            assert!((*got - exp).abs() < 1e-6);
        }
    }

    #[test]
    fn v02_per_task_global_denominators_3_5_parity_across_1_2_4_ranks_and_empty_window_noop() {
        let p = ParamId(1);
        let spec = UnifiedOptimizerSpec {
            lr: 0.05,
            clip: 0.0,
            ..UnifiedOptimizerSpec::default()
        };
        let mut opt_1r =
            build_test_optimizer(1, 0, &[rep_p(p, "w", vec![10.0])], &[], spec.clone(), false);

        let rng_before = opt_1r.committed_rng().clone();
        let empty_mbs = [mk_lm_mb(0.0, 0.0, Vec::new())];
        let empty = opt_1r
            .step_window(&empty_mbs, 999, None, &SingleProcessComm)
            .unwrap();
        assert_eq!(
            empty,
            StreamStepCommitOutcome::WindowSkippedEmpty {
                param_version: 1,
                global_step: 0
            }
        );
        assert_eq!(opt_1r.param_version(), 1);
        assert_eq!(opt_1r.global_step(), 0);
        assert_eq!(opt_1r.data_cursor(), 0);
        assert_eq!(opt_1r.committed_rng(), &rng_before);

        let mbs_1r = [
            mk_lm_mb(2.0, 1.0, vec![mk_vg(p, true, vec![2.0])]),
            mk_lm_mb(12.0, 3.0, vec![mk_vg(p, true, vec![12.0])]),
        ];
        let out_1r = opt_1r
            .step_window(&mbs_1r, 64, None, &SingleProcessComm)
            .unwrap();
        let (_, _, grads_1r) = unwrap_committed(out_1r);
        let w_1r = w_vec(&opt_1r, p, 2)[0];
        assert!((grads_1r[&p][0] - 3.5_f32).abs() < 1e-6);

        for world in [2_usize, 4_usize] {
            let comms = InMemoryBarrierComm::create_world(world);
            let mut handles = Vec::new();
            for (r, comm) in comms.into_iter().enumerate() {
                let sp = spec.clone();
                handles.push(thread::spawn(move || {
                    let ps = [rep_p(p, "w", vec![10.0])];
                    let mut opt = build_test_optimizer(world, r, &ps, &[], sp, false);
                    let mbs = match r {
                        0 => vec![mk_lm_mb(2.0, 1.0, vec![mk_vg(p, true, vec![2.0])])],
                        1 => vec![mk_lm_mb(12.0, 3.0, vec![mk_vg(p, true, vec![12.0])])],
                        _ => Vec::new(),
                    };
                    let (_, _, gs) =
                        unwrap_committed(opt.step_window(&mbs, 64, None, &comm).unwrap());
                    (gs[&p][0], w_vec(&opt, p, 2)[0])
                }));
            }
            for h in handles {
                let (g, w) = h.join().unwrap();
                assert!((g - 3.5_f32).abs() < 1e-6);
                assert_eq!(w.to_bits(), w_1r.to_bits());
            }
        }
    }

    #[test]
    fn v03_three_shared_visits_1_2_3_equal_6_updated_once_plus_transposed_2d_tied_head() {
        let mut table = ParamAliasTable::new();
        let (p_v1, p_v2, p_v3, p_emb, p_tied) =
            (ParamId(1), ParamId(2), ParamId(3), ParamId(10), ParamId(11));
        for p in [p_v1, p_v2, p_v3] {
            table.register_shared(p, "shared_loop_wq", 1).unwrap();
        }
        table.register_shared(p_emb, "tied_vocab", 6).unwrap();
        table.register_shared(p_tied, "tied_vocab", 6).unwrap();

        let mk_reg = |id, name: &str, canon, grp: &str, tr, src| LogicalParamRegistration {
            logical_param_id: id,
            logical_name: name.into(),
            declared_canonical_id: Some(canon),
            declared_alias_group: Some(grp.into()),
            transform: tr,
            trainable: true,
            weight_decay: false,
            explicitly_cloned_from: None,
            source: src,
            preferred_owner_rank: if id == canon { Some(0) } else { None },
            frozen_sha256: None,
        };
        let id_tr = AliasLayoutTransform::Identity;
        let tr_t = AliasLayoutTransform::Transpose2D {
            canonical_rows: 2,
            canonical_cols: 3,
        };
        let (s_wq, s_emb) = (
            Some(mk_src("wq", 0, vec![1])),
            Some(mk_src("emb", 4, vec![2, 3])),
        );
        let regs = vec![
            mk_reg(p_v1, "p0", p_v1, "shared_loop_wq", id_tr, s_wq),
            mk_reg(p_v2, "p1", p_v1, "shared_loop_wq", id_tr, None),
            mk_reg(p_v3, "p2", p_v1, "shared_loop_wq", id_tr, None),
            mk_reg(p_emb, "emb", p_emb, "tied_vocab", id_tr, s_emb),
            mk_reg(p_tied, "lm_t", p_emb, "tied_vocab", tr_t, None),
        ];

        let catalog = ParamCatalog::build_from_alias_table(&table, &regs, 1, 1).unwrap();
        let init_m = BTreeMap::from([
            (p_v1, vec![5.0]),
            (p_emb, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ]);
        let pool = PinnedSlabPool::new(2, 128, 256).unwrap();
        let host = VersionedHostStore::new(catalog, init_m, pool, 1).unwrap();
        let cand_pol = CandidateBackendPolicy::RamBounded { max_bytes: 65_536 };
        let cand = CandidateStagingStore::new(1, cand_pol).unwrap();
        let spec = UnifiedOptimizerSpec {
            lr: 0.1,
            weight_decay: 0.0,
            clip: 0.0,
            ..UnifiedOptimizerSpec::default()
        };
        let mut opt = TransactionalStreamOptimizer::new(
            "b".repeat(64),
            spec,
            TaskObjectiveWeights::default(),
            "per_task_global_valid",
            BTreeMap::new(),
            BTreeMap::new(),
            host,
            cand,
            None,
            false,
            0,
            0,
            TrainerRngSuite::new(7, 0),
        )
        .unwrap();

        let visits = vec![
            mk_vg(p_v1, true, vec![1.0]),
            mk_vg(p_v2, true, vec![2.0]),
            mk_vg(p_v3, true, vec![3.0]),
            mk_vg(p_emb, true, vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0]),
            mk_vg(p_tied, true, vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0]),
        ];
        let mb = [mk_lm_mb(1.0, 1.0, visits)];
        let (_, updated, grads) =
            unwrap_committed(opt.step_window(&mb, 1, None, &SingleProcessComm).unwrap());
        assert_eq!(updated, vec![p_v1, p_emb]);
        assert_eq!(grads[&p_v1], vec![6.0]);
        assert_eq!(grads[&p_emb], vec![11.0, 31.0, 51.0, 22.0, 42.0, 62.0]);
        assert_eq!((opt.active_step(p_v1), opt.active_step(p_emb)), (1, 1));
    }

    #[test]
    fn v05_last_shard_nan_inf_fp32_overflow_neg_v_and_1e20_unclipped_v_overflow_leave_all_shards_untouched()
     {
        let (p_first, p_last) = (ParamId(1), ParamId(2));
        let spec = UnifiedOptimizerSpec {
            lr: 0.1,
            betas: [0.9, 0.95],
            weight_decay: 0.0,
            clip: 0.0,
            ..UnifiedOptimizerSpec::default()
        };

        let run_fault = |last_w: f32, last_g: f32, lr_ov: Option<f64>, neg_v: bool| {
            let comms = InMemoryBarrierComm::create_world(2);
            let mut handles = Vec::new();
            for (r, comm) in comms.into_iter().enumerate() {
                let sp = spec.clone();
                handles.push(thread::spawn(move || {
                    let ps = [
                        shard_p(p_first, "s0", vec![1.0, 2.0, 3.0, 4.0]),
                        shard_p(p_last, "s_last", vec![0.5, last_w]),
                    ];
                    let mut opt = build_test_optimizer(2, r, &ps, &[], sp, false);
                    if neg_v && r == 1 {
                        let bad_m = AdamWMoments {
                            m: vec![0.0],
                            v: vec![-1e-5],
                        };
                        opt.set_historical_moments_unchecked_for_test(p_last, bad_m);
                    }
                    let (snap_w0, snap_w1) = (w_vec(&opt, p_first, 1), w_vec(&opt, p_last, 1));
                    let snap_rng = opt.committed_rng().clone();
                    let mbs = if r == 0 {
                        let vs = vec![
                            mk_vg(p_first, true, vec![0.2, 0.3, 0.4, 0.5]),
                            mk_vg(p_last, true, vec![0.1, last_g]),
                        ];
                        vec![mk_lm_mb(1.0, 1.0, vs)]
                    } else {
                        Vec::new()
                    };
                    assert!(opt.step_window(&mbs, 50, lr_ov, &comm).is_err());
                    assert_eq!(
                        (opt.param_version(), opt.global_step(), opt.data_cursor()),
                        (1, 0, 0)
                    );
                    assert_eq!((opt.active_step(p_first), opt.active_step(p_last)), (0, 0));
                    assert_eq!(opt.committed_rng(), &snap_rng);
                    assert_eq!(
                        (w_vec(&opt, p_first, 1), w_vec(&opt, p_last, 1)),
                        (snap_w0, snap_w1)
                    );
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        };

        run_fault(1.0, f32::NAN, None, false);
        run_fault(1.0, f32::INFINITY, None, false);
        run_fault(3.4e38_f32, -1.0, Some(1.0e37), false);
        run_fault(1.0, 0.25, None, true);
        run_fault(1.0, 1.0e20_f32, None, false);
    }

    #[test]
    fn v08_three_step_clipped_adamw_closed_form_parity_amp_retry_and_exact_resume_drift_rejection()
    {
        let (p_w, p_frozen) = (ParamId(1), ParamId(2));
        let spec = UnifiedOptimizerSpec {
            lr: 0.05,
            betas: [0.9, 0.95],
            eps: 1e-8,
            weight_decay: 0.02,
            clip: 1.0,
            ..UnifiedOptimizerSpec::default()
        };
        let (init_w, frozen_w) = (vec![1.5_f32, -0.75], vec![0.25_f32, -0.5, 1.25]);
        let (ps_init, fr_init) = (
            [rep_p(p_w, "w", init_w.clone())],
            [(p_frozen, "fnorm", frozen_w.clone())],
        );
        let mut opt_full = build_test_optimizer(1, 0, &ps_init, &fr_init, spec.clone(), true);

        let init_scale = opt_full.amp_scaler().scale;
        let ovf_mb = [mk_lm_mb(
            1.0,
            1.0,
            vec![mk_vg(p_w, true, vec![f32::INFINITY, 0.1])],
        )];
        let ovf = opt_full
            .step_window(&ovf_mb, 10, None, &SingleProcessComm)
            .unwrap();
        assert!(matches!(
            ovf,
            StreamStepCommitOutcome::AmpOverflowRetrySameStep {
                retry_attempt: 1,
                ..
            }
        ));
        assert_eq!(opt_full.amp_scaler().scale, init_scale * 0.5);

        let step_grads = [[3.0_f32, -4.0], [0.3, 0.4], [-1.2, 1.6]];
        let mut ref_w = init_w.clone();
        let (mut ref_m, mut ref_v) = ([0.0_f32; 2], [0.0_f32; 2]);
        let mut ckpt_after_1 = None;

        for (s_idx, raw_g) in step_grads.iter().enumerate() {
            let mb = [mk_lm_mb(2.0, 1.0, vec![mk_vg(p_w, true, raw_g.to_vec())])];
            let cursor = ((s_idx + 1) * 10) as u64;
            let (got_norm, _, _) = unwrap_committed(
                opt_full
                    .step_window(&mb, cursor, None, &SingleProcessComm)
                    .unwrap(),
            );
            let norm = (f64::from(raw_g[0]).powi(2) + f64::from(raw_g[1]).powi(2)).sqrt();
            let coef = if norm > 1.0 { 1.0 / norm } else { 1.0 };
            let t = (s_idx + 1) as f64;
            let (bc1, bc2) = (1.0 - 0.9_f64.powf(t), 1.0 - 0.95_f64.powf(t));
            for i in 0..2 {
                let gc = f64::from(raw_g[i] * (coef as f32));
                let m_new = 0.9 * f64::from(ref_m[i]) + 0.1 * gc;
                let v_new = 0.95 * f64::from(ref_v[i]) + 0.05 * gc * gc;
                ref_m[i] = m_new as f32;
                ref_v[i] = v_new as f32;
                let wd_w = f64::from(ref_w[i]) * (1.0 - 0.05 * 0.02);
                ref_w[i] = (wd_w - 0.05 * (m_new / bc1) / ((v_new / bc2).sqrt() + 1e-8)) as f32;
            }
            assert!((got_norm - norm).abs() < 1e-5);
            let cur_w = w_vec(&opt_full, p_w, (s_idx + 2) as u64);
            let cur_mom = &opt_full.moments()[&p_w];
            for i in 0..2 {
                assert!((cur_w[i] - ref_w[i]).abs() < 1e-6);
                assert!((cur_mom.m[i] - ref_m[i]).abs() < 1e-6);
                assert!((cur_mom.v[i] - ref_v[i]).abs() < 1e-6);
            }
            if s_idx == 0 {
                ckpt_after_1 = Some(opt_full.export_exact_checkpoint());
            }
        }

        let ckpt = ckpt_after_1.unwrap();
        let mut opt_resume = build_test_optimizer(1, 0, &ps_init, &fr_init, spec, true);

        let mut bad_beta2 = ckpt.clone();
        bad_beta2.binding.optimizer_spec.betas[1] = 0.999;
        assert!(opt_resume.restore_exact_checkpoint(&bad_beta2).is_err());

        let mut bad_frozen = ckpt.clone();
        bad_frozen.binding.frozen_fingerprints.clear();
        assert!(opt_resume.restore_exact_checkpoint(&bad_frozen).is_err());

        let mut bad_layout = ckpt.clone();
        bad_layout
            .binding
            .param_layouts
            .get_mut(&p_w)
            .unwrap()
            .shape = vec![1, 2];
        assert!(opt_resume.restore_exact_checkpoint(&bad_layout).is_err());

        let mut bad_denom = ckpt.clone();
        bad_denom.binding.reduction_rule = "microbatch_token_mean".into();
        assert!(opt_resume.restore_exact_checkpoint(&bad_denom).is_err());
        assert_eq!(opt_resume.param_version(), 1);

        opt_resume.restore_exact_checkpoint(&ckpt).unwrap();
        for (s_idx, raw_g) in step_grads.iter().enumerate().skip(1) {
            let mb = [mk_lm_mb(2.0, 1.0, vec![mk_vg(p_w, true, raw_g.to_vec())])];
            opt_resume
                .step_window(&mb, ((s_idx + 1) * 10) as u64, None, &SingleProcessComm)
                .unwrap();
        }
        assert_eq!(w_vec(&opt_resume, p_w, 4), w_vec(&opt_full, p_w, 4));
        assert_eq!(opt_resume.moments(), opt_full.moments());
        assert_eq!(opt_resume.committed_rng(), opt_full.committed_rng());
    }

    #[test]
    fn v09_sharded_len5_tail_padding_excluded_from_clip_norm_and_matches_single_rank_exact() {
        let p5 = ParamId(1);
        let init_w = vec![0.5_f32, -1.0, 1.5, -2.0, 2.5];
        let spec = UnifiedOptimizerSpec {
            lr: 0.05,
            clip: 1.0,
            ..UnifiedOptimizerSpec::default()
        };

        let ps_1r = [rep_p(p5, "p5", init_w.clone())];
        let mut opt_1r = build_test_optimizer(1, 0, &ps_1r, &[], spec.clone(), false);
        let mb_1r = [mk_lm_mb(
            15.0,
            5.0,
            vec![mk_vg(p5, true, vec![1.0, 2.0, 3.0, 4.0, 5.0])],
        )];
        let (norm_1r, _, _) = unwrap_committed(
            opt_1r
                .step_window(&mb_1r, 5, None, &SingleProcessComm)
                .unwrap(),
        );
        let w_1r = w_vec(&opt_1r, p5, 2);
        assert!((norm_1r - 2.2_f64.sqrt()).abs() < 1e-6);

        let comms = InMemoryBarrierComm::create_world(2);
        let mut handles = Vec::new();
        for (r, comm) in comms.into_iter().enumerate() {
            let (sp, iw) = (spec.clone(), init_w.clone());
            handles.push(thread::spawn(move || {
                let mut opt = build_test_optimizer(2, r, &[shard_p(p5, "p5", iw)], &[], sp, false);
                let mb = if r == 0 {
                    mk_lm_mb(
                        9.0,
                        3.0,
                        vec![mk_vg(p5, true, vec![0.6, 1.2, 1.8, 2.4, 3.0])],
                    )
                } else {
                    mk_lm_mb(
                        6.0,
                        2.0,
                        vec![mk_vg(p5, true, vec![0.4, 0.8, 1.2, 1.6, 2.0])],
                    )
                };
                let (norm, _, _) =
                    unwrap_committed(opt.step_window(&[mb], 5, None, &comm).unwrap());
                (norm, w_vec(&opt, p5, 2))
            }));
        }
        for h in handles {
            let (norm_2r, w_2r) = h.join().unwrap();
            assert!((norm_2r - norm_1r).abs() < 1e-12);
            for (a, b) in w_2r.iter().zip(w_1r.iter()) {
                assert!((a - b).abs() < 1e-6);
            }
        }
    }
}

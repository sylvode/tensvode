//! Joint Modular Supernet Optimization & Staged Snapshotting (`B1.06`):
//! stages `S0Check`, `S1Adapt`, `S2JointSubnets`, `S3Extract`; pre-update detached teacher targets;
//! independent-state evaluation of `full + min + sampled` legal subnets; single shared-`ParamId`
//! VJP accumulation; rank-sync & finiteness voting; active-step optimizer commit; and full sharded
//! supernet checkpoint save/restore parity.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_distributed_core::CollectiveCommunicator;
use tensvode_optimizer_adamw::AdamWConfig;
use tensvode_optimizer_state::ParamMomentState;
use tensvode_trainer_amp::{AmpStepAction, DynamicLossScaler};
use tensvode_trainer_checkpoint::{
    CheckpointRestoreBinding, CheckpointTopology, ShardedCheckpointManifest, ShardedCheckpointState,
};
use tensvode_trainer_rng::TrainerRngSuite;

use crate::amp_txn::{ActiveStepAdamW, PerParamActiveTracker, execute_amp_step_transaction};

/// Lifecycle stages of native modular supernet training (`B1.06`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModularStage {
    /// Structural verification only: zero parameter updates permitted.
    S0Check,
    /// Adaptation phase: router, bridge, and active experts trainable; shared stem frozen.
    S1Adapt,
    /// Joint full + min + sampled legal subnet optimization across all active modules.
    S2JointSubnets,
    /// Frozen extraction phase: weights locked for independent subnet extraction & unseen combo eval.
    S3Extract,
}

/// Role of each parameter tensor inside the modular supernet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SupernetParamRole {
    SharedStem,
    Router,
    Expert(usize),
    Bridge,
}

/// One legal subnet specification (weighted, canonical original expert IDs).
#[derive(Clone, Debug, PartialEq)]
pub struct ActiveSubnetConfig {
    pub subnet_id: String,
    pub expert_ids: Vec<usize>,
    pub loss_weight: f64,
}

/// Per-step telemetry produced by [`ModularSupernetTrainer::run_modular_step`].
#[derive(Clone, Debug, PartialEq)]
pub struct ModularStepReceipt {
    pub stage: ModularStage,
    pub step_after: u64,
    pub amp_action: AmpStepAction,
    pub full_loss: f64,
    pub joint_subnet_kd_loss: f64,
    pub teacher_snapshot_digest: u64,
    pub updated_param_ids: Vec<ParamId>,
    pub router_hit_counts: BTreeMap<usize, u64>,
}

/// Complete native modular supernet trainer uniting staged parameter unlocking, detached pre-update
/// teacher targeting, shared-`ParamId` VJP aggregation, active-step AdamW, and sharded snapshotting.
#[derive(Clone, Debug)]
pub struct ModularSupernetTrainer {
    pub stage: ModularStage,
    pub graph_digest: String,
    pub plan_digest: String,
    pub dataset_digest: String,
    pub topology: CheckpointTopology,
    pub roles: BTreeMap<ParamId, SupernetParamRole>,
    pub params: BTreeMap<ParamId, Vec<f32>>,
    pub weight_decay_flags: BTreeMap<ParamId, bool>,
    pub optimizer: ActiveStepAdamW,
    pub tracker: PerParamActiveTracker,
    pub scaler: DynamicLossScaler,
    pub rng: TrainerRngSuite,
    pub global_step: u64,
    pub sampler_epoch: u64,
    pub sampler_cursor: usize,
    pub sampler_permutation: Vec<usize>,
    pub router_hit_counts: BTreeMap<usize, u64>,
    pub subnet_masks_history: BTreeMap<String, Vec<bool>>,
    pub num_experts: usize,
    pub lr: f64,
    pub max_grad_norm: f64,
}

impl ModularSupernetTrainer {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        stage: ModularStage,
        num_experts: usize,
        dim: usize,
        seed: u64,
        topology: CheckpointTopology,
        graph_digest: impl Into<String>,
        plan_digest: impl Into<String>,
        dataset_digest: impl Into<String>,
    ) -> CoreResult<Self> {
        if num_experts < 2 || dim == 0 {
            return Err(CoreError::Config(
                "ModularSupernetTrainer requires num_experts >= 2 and dim >= 1",
            ));
        }
        let mut rng = TrainerRngSuite::new(seed, topology.rank);
        let mut roles = BTreeMap::new();
        let mut params = BTreeMap::new();
        let mut wd_flags = BTreeMap::new();
        let mut param_ids = Vec::new();

        // ParamId(0): SharedStem, ParamId(1): Router, ParamId(2): Bridge, ParamId(10 + e): Expert(e)
        let mut add = |pid: ParamId, role: SupernetParamRole, len: usize, wd: bool| {
            let vals: Vec<f32> = (0..len)
                .map(|_| (rng.init.next_f32_unit() * 2.0 - 1.0) * 0.25)
                .collect();
            roles.insert(pid, role);
            params.insert(pid, vals);
            wd_flags.insert(pid, wd);
            param_ids.push(pid);
        };
        add(ParamId(0), SupernetParamRole::SharedStem, dim, true);
        add(ParamId(1), SupernetParamRole::Router, num_experts, false);
        add(ParamId(2), SupernetParamRole::Bridge, dim, true);
        for e in 0..num_experts {
            add(ParamId(10 + e as u32), SupernetParamRole::Expert(e), dim, true);
        }

        let optimizer = ActiveStepAdamW::new(AdamWConfig {
            weight_decay: 0.05,
            ..AdamWConfig::default()
        });
        let tracker = PerParamActiveTracker::new(&param_ids);
        let mut trainer = Self {
            stage,
            graph_digest: graph_digest.into(),
            plan_digest: plan_digest.into(),
            dataset_digest: dataset_digest.into(),
            topology,
            roles,
            params,
            weight_decay_flags: wd_flags,
            optimizer,
            tracker,
            scaler: DynamicLossScaler::default(),
            rng,
            global_step: 0,
            sampler_epoch: 0,
            sampler_cursor: 0,
            sampler_permutation: (0..16).collect(),
            router_hit_counts: BTreeMap::new(),
            subnet_masks_history: BTreeMap::new(),
            num_experts,
            lr: 2e-2,
            max_grad_norm: 5.0,
        };
        trainer.apply_stage_freeze_policy()?;
        Ok(trainer)
    }

    /// Transitions to `new_stage` and re-locks the stage's frozen parameter fingerprints.
    pub fn set_stage(&mut self, new_stage: ModularStage) -> CoreResult<()> {
        self.stage = new_stage;
        self.apply_stage_freeze_policy()
    }

    fn apply_stage_freeze_policy(&mut self) -> CoreResult<()> {
        let all_pids: Vec<ParamId> = self.params.keys().copied().collect();
        for pid in all_pids {
            self.tracker.unfreeze(pid);
            let role = self.roles[&pid];
            let should_freeze = match self.stage {
                ModularStage::S0Check | ModularStage::S3Extract => true,
                ModularStage::S1Adapt => matches!(role, SupernetParamRole::SharedStem),
                ModularStage::S2JointSubnets => false,
            };
            if should_freeze {
                self.tracker
                    .mark_frozen(pid, &self.params[&pid], self.optimizer.moments.get(&pid))?;
            }
        }
        Ok(())
    }

    /// Verifies that all ranks agree on the exact subnet configuration hash (prevents rank split!).
    pub fn verify_rank_subnet_sync(
        subnets: &[ActiveSubnetConfig],
        comm: &dyn CollectiveCommunicator,
    ) -> CoreResult<()> {
        if subnets.is_empty() {
            return Err(CoreError::Config("subnets list cannot be empty"));
        }
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for s in subnets {
            for &eid in &s.expert_ids {
                h ^= eid as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        let tag_lo = (h & 0xffff_ffff) as u32;
        let tag_hi = (h >> 32) as u32;
        let min_lo = comm.all_reduce_min_u32(tag_lo)?;
        let min_hi = comm.all_reduce_min_u32(tag_hi)?;
        // Also check negative complement to detect both min and max divergence across ranks!
        let neg_lo = comm.all_reduce_min_u32(!tag_lo)?;
        let neg_hi = comm.all_reduce_min_u32(!tag_hi)?;
        if min_lo != tag_lo || min_hi != tag_hi || neg_lo != !tag_lo || neg_hi != !tag_hi {
            return Err(CoreError::Config(
                "rank split divergence detected: ranks disagreed on active subnet configuration",
            ));
        }
        Ok(())
    }

    /// Executes one staged joint supernet optimization step (`B1.06`):
    /// - Detached pre-update teacher snapshot evaluated on independent state BEFORE student update!
    /// - Evaluates every active subnet (`full`, `min`, `sampled`) on identical inputs with independent state.
    /// - Accumulates VJP into shared `ParamId`s ONCE, merges active bitmap, votes finite, unscales/clips once,
    ///   commits ONLY active trainable params, and leaves unhit & frozen params bit-identical!
    #[allow(clippy::too_many_arguments)]
    pub fn run_modular_step(
        &mut self,
        input_x: &[f32],
        target_y: &[f32],
        subnets: &[ActiveSubnetConfig],
        inject_grad_override: Option<f32>,
        comm: &dyn CollectiveCommunicator,
    ) -> CoreResult<ModularStepReceipt> {
        let dim = self.params[&ParamId(0)].len();
        if input_x.len() != dim || target_y.len() != dim {
            return Err(CoreError::InvalidLayout(
                "ModularSupernetTrainer input_x/target_y dimension mismatch",
            ));
        }
        Self::verify_rank_subnet_sync(subnets, comm)?;

        // 1. Capture detached teacher target BEFORE student update using independent frozen snapshot!
        let teacher_snapshot = self.params.clone();
        let full_experts: Vec<usize> = (0..self.num_experts).collect();
        let teacher_target = eval_subnet_independent_state(&teacher_snapshot, input_x, &full_experts)?;
        let teacher_digest = f32_slice_digest(&teacher_target);

        // 2. Stage S0Check / S3Extract: pure verification pass, ZERO updates!
        if matches!(self.stage, ModularStage::S0Check | ModularStage::S3Extract) {
            self.tracker
                .verify_no_frozen_drift(&self.params, &self.optimizer.moments)?;
            let full_loss = mse_f64(&teacher_target, target_y);
            return Ok(ModularStepReceipt {
                stage: self.stage,
                step_after: self.global_step,
                amp_action: AmpStepAction::ZeroDenominatorBypass,
                full_loss,
                joint_subnet_kd_loss: 0.0,
                teacher_snapshot_digest: teacher_digest,
                updated_param_ids: Vec::new(),
                router_hit_counts: self.router_hit_counts.clone(),
            });
        }

        // 3. Evaluate active subnets on identical inputs with independent states, accumulating
        //    VJP gradients into canonical shared ParamIds ONCE per step!
        self.tracker.begin_step();
        let mut accum_grads: BTreeMap<ParamId, Vec<f32>> = BTreeMap::new();
        let mut full_loss = 0.0_f64;
        let mut joint_kd = 0.0_f64;
        let mut staged_router_hits = self.router_hit_counts.clone();
        let mut staged_masks = self.subnet_masks_history.clone();

        for sub in subnets {
            if sub.expert_ids.is_empty() || !sub.loss_weight.is_finite() || sub.loss_weight <= 0.0 {
                return Err(CoreError::Config("invalid ActiveSubnetConfig"));
            }
            let pred = eval_subnet_independent_state(&self.params, input_x, &sub.expert_ids)?;
            let is_full = sub.expert_ids.len() == self.num_experts;
            let ref_vec = if is_full { target_y } else { &teacher_target };
            let sub_loss = mse_f64(&pred, ref_vec);
            if is_full {
                full_loss = sub_loss;
            } else {
                joint_kd += sub.loss_weight * sub_loss;
            }

            let mut mask = vec![false; self.num_experts];
            for &eid in &sub.expert_ids {
                if eid >= self.num_experts {
                    return Err(CoreError::InvalidLayout("subnet expert_id out of bounds"));
                }
                mask[eid] = true;
                *staged_router_hits.entry(eid).or_insert(0) += 1;
            }
            staged_masks.insert(sub.subnet_id.clone(), mask);

            // Analytical MSE VJP w.r.t. pred: dL/dpred_i = weight * (2 / D) * (pred_i - ref_i)
            let scale = (sub.loss_weight * 2.0 / (dim as f64)) as f32;
            let d_pred: Vec<f32> = pred
                .iter()
                .zip(ref_vec)
                .map(|(&p, &r)| scale * (p - r))
                .collect();

            // Shared stem & bridge always participate in every subnet (accumulated into shared ParamIds!)
            self.tracker.mark_hit(ParamId(0))?;
            self.tracker.mark_hit(ParamId(2))?;
            add_grad_vec(
                &mut accum_grads,
                ParamId(0),
                &d_pred
                    .iter()
                    .zip(input_x)
                    .map(|(&g, &x)| g * x)
                    .collect::<Vec<_>>(),
            );
            add_grad_vec(
                &mut accum_grads,
                ParamId(2),
                &d_pred
                    .iter()
                    .zip(input_x)
                    .map(|(&g, &x)| 0.5 * g * x)
                    .collect::<Vec<_>>(),
            );

            // Router & ONLY selected experts in this subnet are marked hit!
            // Unselected experts are NEVER marked hit -> ZERO weight decay & ZERO moment updates!
            let router_weights = softmax_over_experts(&self.params[&ParamId(1)], &sub.expert_ids);
            self.tracker.mark_hit(ParamId(1))?;
            let mut d_router = vec![0.0_f32; self.num_experts];
            for (&eid, &rw) in sub.expert_ids.iter().zip(&router_weights) {
                let ep = ParamId(10 + eid as u32);
                self.tracker.mark_hit(ep)?;
                let mut d_exp = vec![0.0_f32; dim];
                let mut dot_g_f = 0.0_f32;
                for i in 0..dim {
                    d_exp[i] = rw * d_pred[i] * input_x[i];
                    dot_g_f += d_pred[i] * self.params[&ep][i] * input_x[i];
                }
                add_grad_vec(&mut accum_grads, ep, &d_exp);
                d_router[eid] += rw * dot_g_f;
            }
            add_grad_vec(&mut accum_grads, ParamId(1), &d_router);
        }

        if let Some(bad_val) = inject_grad_override {
            if let Some(first_g) = accum_grads.values_mut().next() {
                first_g[0] = bad_val;
            }
        }

        // 4. Transactional AMP step: vote finite, unscale with step's frozen scale, clip once, commit active once!
        let next_cursor = (self.sampler_cursor + 1) % self.sampler_permutation.len().max(1);
        let outcome = execute_amp_step_transaction(
            dim,
            &accum_grads,
            &mut self.params,
            &self.weight_decay_flags,
            &mut self.optimizer,
            &mut self.tracker,
            &mut self.scaler,
            &mut self.rng,
            &mut self.global_step,
            &mut self.sampler_cursor,
            next_cursor,
            self.lr,
            self.max_grad_norm,
            comm,
        )?;

        // Only publish router stats & mask history when step actually committed (zero partial commit on overflow!)
        if outcome.action == AmpStepAction::CommitOptimizerStep {
            self.router_hit_counts = staged_router_hits;
            self.subnet_masks_history = staged_masks;
            if self.sampler_cursor == 0 {
                self.sampler_epoch += 1;
            }
        }

        Ok(ModularStepReceipt {
            stage: self.stage,
            step_after: outcome.step_after,
            amp_action: outcome.action,
            full_loss,
            joint_subnet_kd_loss: joint_kd,
            teacher_snapshot_digest: teacher_digest,
            updated_param_ids: outcome.updated_param_ids,
            router_hit_counts: self.router_hit_counts.clone(),
        })
    }

    /// Audits that unhit parameters remained bit-for-bit identical (catches unhit weight decay!).
    pub fn verify_unhit_params_immutable(
        before: &BTreeMap<ParamId, Vec<f32>>,
        after: &BTreeMap<ParamId, Vec<f32>>,
        updated_ids: &[ParamId],
    ) -> CoreResult<()> {
        let updated: BTreeSet<ParamId> = updated_ids.iter().copied().collect();
        for (&pid, orig) in before {
            if updated.contains(&pid) {
                continue;
            }
            let cur = after
                .get(&pid)
                .ok_or(CoreError::NumericalFault("unhit parameter disappeared"))?;
            let orig_bits: Vec<u32> = orig.iter().map(|v| v.to_bits()).collect();
            let cur_bits: Vec<u32> = cur.iter().map(|v| v.to_bits()).collect();
            if orig_bits != cur_bits {
                return Err(CoreError::NumericalFault(
                    "unhit parameter suffered illegal weight decay or mutation",
                ));
            }
        }
        Ok(())
    }

    /// Saves full supernet state (params, moments, active steps, scaler, sampler cursor,
    /// router stats/masks, ALL RNGs) atomically via [`ShardedCheckpointManifest`].
    pub fn save_supernet_snapshot(
        &self,
        dir: &Path,
        max_shard_bytes: usize,
    ) -> CoreResult<ShardedCheckpointManifest> {
        let mut alias_table = BTreeMap::new();
        for (&pid, role) in &self.roles {
            alias_table.insert(pid, (pid, format!("{role:?}")));
        }
        let mut adamw_moments = BTreeMap::new();
        for (&pid, mom) in &self.optimizer.moments {
            adamw_moments.insert(
                pid,
                ParamMomentState {
                    exp_avg: mom.m.clone(),
                    exp_avg_sq: mom.v.clone(),
                },
            );
        }
        let mut pb_weights = BTreeMap::new();
        pb_weights.insert(
            "router_hit_counts".to_string(),
            (0..self.num_experts)
                .map(|e| self.router_hit_counts.get(&e).copied().unwrap_or(0) as f32)
                .collect(),
        );
        let rng_streams = BTreeMap::from([
            ("sampler".to_string(), self.rng.sampler.raw_state()),
            ("dropout".to_string(), self.rng.dropout.raw_state()),
            ("augment".to_string(), self.rng.augment.raw_state()),
            ("init".to_string(), self.rng.init.raw_state()),
        ]);

        let state = ShardedCheckpointState {
            global_step: self.global_step,
            graph_digest: self.graph_digest.clone(),
            plan_digest: self.plan_digest.clone(),
            dataset_digest: self.dataset_digest.clone(),
            topology: self.topology,
            master_weights: self.params.clone(),
            alias_table,
            optimizer_global_step: self.global_step,
            adamw_moments,
            per_param_active_steps: self.tracker.active_steps_map().clone(),
            amp_scale: self.scaler.scale,
            amp_consecutive_finite: self.scaler.consecutive_finite_steps,
            amp_growth_interval: self.scaler.growth_interval,
            sampler_epoch: self.sampler_epoch,
            sampler_cursor: self.sampler_cursor,
            sampler_permutation: self.sampler_permutation.clone(),
            router_subnet_masks: self.subnet_masks_history.clone(),
            predictor_bridge_weights: pb_weights,
            rng_streams,
        };
        ShardedCheckpointManifest::save_sharded_atomic(&state, dir, max_shard_bytes)
    }

    /// Restores full supernet state from a verified sharded checkpoint directory!
    pub fn restore_supernet_snapshot(&mut self, dir: &Path) -> CoreResult<()> {
        let binding = CheckpointRestoreBinding::with_default_slots(
            &self.graph_digest,
            &self.plan_digest,
            &self.dataset_digest,
            self.topology,
        );
        let (_manifest, st) = ShardedCheckpointManifest::load_sharded_verified(dir, &binding)?;
        self.global_step = st.global_step;
        self.params = st.master_weights;
        self.optimizer.moments.clear();
        for (pid, mom) in st.adamw_moments {
            self.optimizer.moments.insert(
                pid,
                tensvode_optimizer_adamw::AdamWMoments {
                    m: mom.exp_avg,
                    v: mom.exp_avg_sq,
                },
            );
        }
        self.tracker.restore_active_steps(st.per_param_active_steps);
        self.scaler.scale = st.amp_scale;
        self.scaler.consecutive_finite_steps = st.amp_consecutive_finite;
        self.scaler.growth_interval = st.amp_growth_interval;
        self.sampler_epoch = st.sampler_epoch;
        self.sampler_cursor = st.sampler_cursor;
        self.sampler_permutation = st.sampler_permutation;
        self.subnet_masks_history = st.router_subnet_masks;
        if let Some(hits) = st.predictor_bridge_weights.get("router_hit_counts") {
            self.router_hit_counts.clear();
            for (e, &cnt) in hits.iter().enumerate() {
                if cnt > 0.0 {
                    self.router_hit_counts.insert(e, cnt.round() as u64);
                }
            }
        }
        self.rng = TrainerRngSuite {
            sampler: tensvode_trainer_rng::SplitMixStream::from_raw_state(
                *st.rng_streams
                    .get("sampler")
                    .ok_or(CoreError::ArtifactCorrupted("missing sampler rng"))?,
            ),
            dropout: tensvode_trainer_rng::SplitMixStream::from_raw_state(
                *st.rng_streams
                    .get("dropout")
                    .ok_or(CoreError::ArtifactCorrupted("missing dropout rng"))?,
            ),
            augment: tensvode_trainer_rng::SplitMixStream::from_raw_state(
                *st.rng_streams
                    .get("augment")
                    .ok_or(CoreError::ArtifactCorrupted("missing augment rng"))?,
            ),
            init: tensvode_trainer_rng::SplitMixStream::from_raw_state(
                *st.rng_streams
                    .get("init")
                    .ok_or(CoreError::ArtifactCorrupted("missing init rng"))?,
            ),
        };
        self.apply_stage_freeze_policy()?;
        Ok(())
    }
}

fn eval_subnet_independent_state(
    params: &BTreeMap<ParamId, Vec<f32>>,
    x: &[f32],
    expert_ids: &[usize],
) -> CoreResult<Vec<f32>> {
    let stem = &params[&ParamId(0)];
    let router = &params[&ParamId(1)];
    let bridge = &params[&ParamId(2)];
    let dim = stem.len();
    let rw = softmax_over_experts(router, expert_ids);
    let mut out = vec![0.0_f32; dim];
    for i in 0..dim {
        out[i] = stem[i] * x[i] + 0.5 * bridge[i] * x[i];
    }
    for (&eid, &w) in expert_ids.iter().zip(&rw) {
        let ep = params
            .get(&ParamId(10 + eid as u32))
            .ok_or(CoreError::InvalidLayout("expert ParamId missing"))?;
        for i in 0..dim {
            out[i] += w * ep[i] * x[i];
        }
    }
    Ok(out)
}

fn softmax_over_experts(router_logits: &[f32], expert_ids: &[usize]) -> Vec<f32> {
    let max_z = expert_ids
        .iter()
        .map(|&e| f64::from(router_logits[e]))
        .fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = expert_ids
        .iter()
        .map(|&e| (f64::from(router_logits[e]) - max_z).exp())
        .collect();
    let sum: f64 = exps.iter().sum::<f64>().max(1e-18);
    exps.into_iter().map(|v| (v / sum) as f32).collect()
}

fn add_grad_vec(map: &mut BTreeMap<ParamId, Vec<f32>>, pid: ParamId, delta: &[f32]) {
    let slot = map.entry(pid).or_insert_with(|| vec![0.0_f32; delta.len()]);
    for (dst, &d) in slot.iter_mut().zip(delta) {
        *dst += d;
    }
}

fn mse_f64(pred: &[f32], target: &[f32]) -> f64 {
    pred.iter()
        .zip(target)
        .map(|(&p, &t)| {
            let d = f64::from(p) - f64::from(t);
            d * d
        })
        .sum::<f64>()
        / (pred.len().max(1) as f64)
}

fn f32_slice_digest(vals: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &v in vals {
        for b in v.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_distributed_core::SingleProcessComm;

    struct DivergentMockComm;
    impl CollectiveCommunicator for DivergentMockComm {
        fn rank(&self) -> usize {
            0
        }
        fn world_size(&self) -> usize {
            2
        }
        fn all_reduce_sum_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
            Ok(local.to_vec())
        }
        fn all_reduce_sum_f64(&self, local: &[f64]) -> CoreResult<Vec<f64>> {
            Ok(local.to_vec())
        }
        fn all_reduce_min_u32(&self, local: u32) -> CoreResult<u32> {
            // Simulate peer rank holding a different subnet config hash!
            Ok(local.saturating_sub(1))
        }
        fn all_gather_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
            Ok(local.to_vec())
        }
        fn reduce_scatter_sum_f32(&self, full: &[f32]) -> CoreResult<Vec<f32>> {
            Ok(full.to_vec())
        }
    }

    #[test]
    fn t_b1_06_pos() {
        let topo = CheckpointTopology {
            dp_size: 1,
            tp_size: 1,
            cp_size: 1,
            rank: 0,
        };
        let mut tr = ModularSupernetTrainer::try_new(
            ModularStage::S0Check,
            4, // experts 0, 1, 2, 3
            4,
            1234,
            topo,
            "sha256:g-b106",
            "sha256:p-b106",
            "sha256:d-b106",
        )
        .unwrap();
        let x = [0.6_f32, -0.4, 0.8, -0.2];
        let y = [0.5_f32, 0.3, -0.7, 0.4];
        // Subnets touching experts {0, 1, 2} ONLY -> expert 3 (ParamId(13)) stays UNHIT!
        let subnets = vec![
            ActiveSubnetConfig {
                subnet_id: "sub_012".to_string(),
                expert_ids: vec![0, 1, 2],
                loss_weight: 0.5,
            },
            ActiveSubnetConfig {
                subnet_id: "sub_01".to_string(),
                expert_ids: vec![0, 1],
                loss_weight: 0.5,
            },
        ];

        // 1. S0Check does ZERO mutations!
        let before_s0 = tr.params.clone();
        let r0 = tr
            .run_modular_step(&x, &y, &subnets, None, &SingleProcessComm)
            .unwrap();
        assert_eq!(r0.step_after, 0);
        assert_eq!(tr.params, before_s0);

        // 2. S1Adapt updates router/bridge/hit experts while keeping SharedStem (ParamId(0)) & unhit expert 3 frozen!
        tr.set_stage(ModularStage::S1Adapt).unwrap();
        let before_s1 = tr.params.clone();
        let r1 = tr
            .run_modular_step(&x, &y, &subnets, None, &SingleProcessComm)
            .unwrap();
        assert_eq!(r1.amp_action, AmpStepAction::CommitOptimizerStep);
        assert_eq!(tr.params[&ParamId(0)], before_s1[&ParamId(0)]); // SharedStem frozen!
        assert_eq!(tr.params[&ParamId(13)], before_s1[&ParamId(13)]); // Expert 3 unhit!
        assert_eq!(tr.tracker.active_step(ParamId(13)), 0);
        ModularSupernetTrainer::verify_unhit_params_immutable(
            &before_s1,
            &tr.params,
            &r1.updated_param_ids,
        )
        .unwrap();

        // 3. S2JointSubnets: save full snapshot at step 3, resume in fresh trainer, verify exact parity!
        tr.set_stage(ModularStage::S2JointSubnets).unwrap();
        let full_and_min = vec![
            ActiveSubnetConfig {
                subnet_id: "full".to_string(),
                expert_ids: vec![0, 1, 2, 3],
                loss_weight: 0.5,
            },
            ActiveSubnetConfig {
                subnet_id: "min".to_string(),
                expert_ids: vec![0, 2],
                loss_weight: 0.5,
            },
        ];
        let dir = std::env::temp_dir().join(format!("tv_b1_06_pos_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let mut trace_a = Vec::new();
        for s in 0..6 {
            let rec = tr
                .run_modular_step(&x, &y, &full_and_min, None, &SingleProcessComm)
                .unwrap();
            trace_a.push(rec);
            if s == 2 {
                tr.save_supernet_snapshot(&dir, 256).unwrap();
            }
        }

        let mut resumed = ModularSupernetTrainer::try_new(
            ModularStage::S2JointSubnets,
            4,
            4,
            9999, // different initial seed — must be completely overwritten by snapshot!
            topo,
            "sha256:g-b106",
            "sha256:p-b106",
            "sha256:d-b106",
        )
        .unwrap();
        resumed.restore_supernet_snapshot(&dir).unwrap();
        let mut trace_b = Vec::new();
        for _ in 3..6 {
            trace_b.push(
                resumed
                    .run_modular_step(&x, &y, &full_and_min, None, &SingleProcessComm)
                    .unwrap(),
            );
        }
        assert_eq!(&trace_a[3..6], &trace_b[..]);
        assert_eq!(tr.params, resumed.params);
        assert_eq!(tr.optimizer.moments, resumed.optimizer.moments);
        assert_eq!(tr.tracker.active_steps_map(), resumed.tracker.active_steps_map());
        assert_eq!(tr.router_hit_counts, resumed.router_hit_counts);

        // 4. S3Extract freezes weights cleanly
        resumed.set_stage(ModularStage::S3Extract).unwrap();
        let before_s3 = resumed.params.clone();
        resumed
            .run_modular_step(&x, &y, &full_and_min, None, &SingleProcessComm)
            .unwrap();
        assert_eq!(resumed.params, before_s3);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn t_b1_06_neg() {
        let topo = CheckpointTopology {
            dp_size: 2,
            tp_size: 1,
            cp_size: 1,
            rank: 0,
        };
        let mut tr = ModularSupernetTrainer::try_new(
            ModularStage::S2JointSubnets,
            4,
            4,
            55,
            topo,
            "sha256:g-neg",
            "sha256:p-neg",
            "sha256:d-neg",
        )
        .unwrap();
        let x = [0.5_f32, -0.3, 0.7, 0.2];
        let y = [0.1_f32, 0.4, -0.2, 0.6];
        let subnets = vec![ActiveSubnetConfig {
            subnet_id: "sub_01".to_string(),
            expert_ids: vec![0, 1],
            loss_weight: 1.0,
        }];

        // 1. Rank split divergence MUST be rejected!
        assert!(tr
            .run_modular_step(&x, &y, &subnets, None, &DivergentMockComm)
            .is_err());

        // 2. Overflow / Inf gradient produces ZERO partial commit across params, moments, active steps, router stats!
        let before_params = tr.params.clone();
        let before_moments = tr.optimizer.moments.clone();
        let before_active = tr.tracker.active_steps_map().clone();
        let before_hits = tr.router_hit_counts.clone();
        let scale_before = tr.scaler.scale;

        let ovf = tr
            .run_modular_step(&x, &y, &subnets, Some(f32::INFINITY), &SingleProcessComm)
            .unwrap();
        assert_eq!(ovf.amp_action, AmpStepAction::SkipDueToOverflow);
        assert_eq!(tr.params, before_params);
        assert_eq!(tr.optimizer.moments, before_moments);
        assert_eq!(tr.tracker.active_steps_map(), &before_active);
        assert_eq!(tr.router_hit_counts, before_hits);
        assert_eq!(tr.scaler.scale, scale_before * 0.5);

        // 3. Unhit parameter decay audit rejects mutated unhit parameter!
        let mut illegally_decayed = before_params.clone();
        illegally_decayed.get_mut(&ParamId(13)).unwrap()[0] *= 0.99;
        assert!(ModularSupernetTrainer::verify_unhit_params_immutable(
            &before_params,
            &illegally_decayed,
            &[ParamId(0), ParamId(1), ParamId(2), ParamId(10), ParamId(11)],
        )
        .is_err());
    }
}

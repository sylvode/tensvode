//! Joint Modular Supernet Optimization & Staged Snapshotting (`B1.06`):
//! stages `S0Check`, `S1Adapt`, `S2JointSubnets`, `S3Extract`; pre-update detached teacher targets;
//! independent-state evaluation of `full + min + sampled` legal subnets; single shared-`ParamId`
//! VJP accumulation; rank-sync & finiteness voting; active-step optimizer commit; and full sharded
//! supernet checkpoint save/restore parity.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_distributed_core::CollectiveCommunicator;
use tensvode_distributed_ddp::ddp_allreduce_and_vote_finite;
use tensvode_optimizer_adamw::AdamWConfig;
use tensvode_optimizer_clip::{SingleRankAxisReducer, clip_grad_norm_orthogonal};
use tensvode_optimizer_core::{SHARD_AXIS_REPLICATED, ShardedParamGrad};
use tensvode_optimizer_state::ParamMomentState;
use tensvode_trainer_amp::{AmpStepAction, DynamicLossScaler};
use tensvode_trainer_checkpoint::sharded::{
    ROUTER_HIT_COUNTS_U64_SLOT, ShardedSaveFaultPoint, ShardedSaveOutcome,
};
use tensvode_trainer_checkpoint::{
    CheckpointRestoreBinding, CheckpointTopology, ShardedCheckpointManifest,
    ShardedCheckpointState, hex_lower, sha256_bytes,
};
use tensvode_trainer_rng::TrainerRngSuite;

use crate::amp_txn::{ActiveStepAdamW, PerParamActiveTracker};

pub const MODULAR_WEIGHTS_SNAPSHOT_MAGIC: &[u8; 8] = b"TVMODW01";
static SNAPSHOT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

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

/// Per-step telemetry produced by [`ModularSupernetTrainer::run_modular_step`] and
/// [`ModularSupernetTrainer::apply_reduced_gradients`].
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

/// Complete reloadable snapshot of trained supernet or extracted subnet weights,
/// router logits, roles, and identity metadata (`TV-09`).
#[derive(Clone, Debug, PartialEq)]
pub struct ModularWeightsSnapshot {
    pub stage: ModularStage,
    pub num_experts: usize,
    pub dim: usize,
    pub global_step: u64,
    pub graph_digest: String,
    pub plan_digest: String,
    pub dataset_digest: String,
    pub topology: CheckpointTopology,
    pub roles: BTreeMap<ParamId, SupernetParamRole>,
    pub params: BTreeMap<ParamId, Vec<f32>>,
    pub router_hit_counts: BTreeMap<usize, u64>,
    pub lr: f64,
    pub max_grad_norm: f64,
    /// `None` for a full supernet snapshot; `Some(sorted_unique_ids)` for an extracted subnet.
    pub active_expert_subset: Option<Vec<usize>>,
}

impl ModularWeightsSnapshot {
    #[must_use]
    pub fn router_logits(&self) -> Option<&[f32]> {
        self.params.get(&ParamId(1)).map(Vec::as_slice)
    }

    /// Extracts a self-contained subnet snapshot keeping shared tensors, active router logits,
    /// and ONLY the parameter tensors for `active_experts`.
    pub fn extract_subnet_snapshot(&self, active_experts: &[usize]) -> CoreResult<Self> {
        if active_experts.is_empty() {
            return Err(CoreError::Config(
                "extract_subnet_snapshot requires active_experts",
            ));
        }
        let mut sorted = active_experts.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        if sorted.iter().any(|&eid| eid >= self.num_experts) {
            return Err(CoreError::InvalidLayout(
                "extract_subnet_snapshot expert id out of bounds",
            ));
        }
        let mut sub_roles = BTreeMap::new();
        let mut sub_params = BTreeMap::new();
        for pid in [ParamId(0), ParamId(2)] {
            sub_roles.insert(
                pid,
                *self
                    .roles
                    .get(&pid)
                    .ok_or(CoreError::InvalidLayout("missing shared role"))?,
            );
            sub_params.insert(
                pid,
                self.params
                    .get(&pid)
                    .ok_or(CoreError::InvalidLayout("missing shared param"))?
                    .clone(),
            );
        }
        let orig_router = self
            .params
            .get(&ParamId(1))
            .ok_or(CoreError::InvalidLayout("missing router param"))?;
        let mut masked_router = vec![0.0_f32; self.num_experts];
        for &eid in &sorted {
            masked_router[eid] = orig_router[eid];
        }
        sub_roles.insert(ParamId(1), SupernetParamRole::Router);
        sub_params.insert(ParamId(1), masked_router);
        let mut sub_hits = BTreeMap::new();
        for &eid in &sorted {
            let pid = ParamId(10 + eid as u32);
            let vals = self
                .params
                .get(&pid)
                .ok_or(CoreError::InvalidLayout("missing active expert param"))?
                .clone();
            sub_roles.insert(pid, SupernetParamRole::Expert(eid));
            sub_params.insert(pid, vals);
            if let Some(&cnt) = self.router_hit_counts.get(&eid) {
                sub_hits.insert(eid, cnt);
            }
        }
        Ok(Self {
            stage: ModularStage::S3Extract,
            num_experts: self.num_experts,
            dim: self.dim,
            global_step: self.global_step,
            graph_digest: self.graph_digest.clone(),
            plan_digest: self.plan_digest.clone(),
            dataset_digest: self.dataset_digest.clone(),
            topology: self.topology,
            roles: sub_roles,
            params: sub_params,
            router_hit_counts: sub_hits,
            lr: self.lr,
            max_grad_norm: self.max_grad_norm,
            active_expert_subset: Some(sorted),
        })
    }

    /// Deterministically encodes weights, router logits, roles, and metadata with a trailing SHA-256 digest.
    pub fn encode_bytes(&self) -> CoreResult<Vec<u8>> {
        self.validate()?;
        let mut buf = Vec::new();
        buf.extend_from_slice(MODULAR_WEIGHTS_SNAPSHOT_MAGIC);
        buf.push(encode_stage(self.stage));
        push_u32(&mut buf, self.num_experts as u32);
        push_u32(&mut buf, self.dim as u32);
        buf.extend_from_slice(&self.global_step.to_le_bytes());
        write_snap_str(&mut buf, &self.graph_digest)?;
        write_snap_str(&mut buf, &self.plan_digest)?;
        write_snap_str(&mut buf, &self.dataset_digest)?;
        for v in [
            self.topology.dp_size,
            self.topology.tp_size,
            self.topology.cp_size,
            self.topology.rank,
        ] {
            push_u32(&mut buf, v as u32);
        }
        buf.extend_from_slice(&self.lr.to_bits().to_le_bytes());
        buf.extend_from_slice(&self.max_grad_norm.to_bits().to_le_bytes());
        match &self.active_expert_subset {
            None => buf.push(0),
            Some(ids) => {
                buf.push(1);
                push_u32(&mut buf, ids.len() as u32);
                for &eid in ids {
                    push_u32(&mut buf, eid as u32);
                }
            }
        }
        push_u32(&mut buf, self.params.len() as u32);
        for (&pid, vals) in &self.params {
            let role = *self
                .roles
                .get(&pid)
                .ok_or(CoreError::InvalidLayout("missing role for ParamId"))?;
            push_u32(&mut buf, pid.0);
            encode_role(&mut buf, role);
            push_u32(&mut buf, vals.len() as u32);
            for &v in vals {
                push_u32(&mut buf, v.to_bits());
            }
        }
        push_u32(&mut buf, self.router_hit_counts.len() as u32);
        for (&eid, &cnt) in &self.router_hit_counts {
            push_u32(&mut buf, eid as u32);
            buf.extend_from_slice(&cnt.to_le_bytes());
        }
        let digest = sha256_bytes(&buf);
        buf.extend_from_slice(&digest);
        Ok(buf)
    }

    /// Decodes and verifies a serialized [`ModularWeightsSnapshot`] (magic, SHA-256, finiteness, layout).
    pub fn decode_bytes(raw: &[u8]) -> CoreResult<Self> {
        if raw.len() < 40 || &raw[..8] != MODULAR_WEIGHTS_SNAPSHOT_MAGIC {
            return Err(CoreError::ArtifactCorrupted(
                "invalid TVMODW01 modular weights snapshot header",
            ));
        }
        let payload_end = raw.len() - 32;
        if &raw[payload_end..] != sha256_bytes(&raw[..payload_end]).as_slice() {
            return Err(CoreError::ArtifactVerify(
                "modular weights snapshot SHA-256 mismatch",
            ));
        }
        let p = &raw[..payload_end];
        let mut off = 8_usize;
        let stage = decode_stage(read_snap_u8(p, &mut off)?)?;
        let num_experts = read_snap_u32(p, &mut off)? as usize;
        let dim = read_snap_u32(p, &mut off)? as usize;
        let global_step = read_snap_u64(p, &mut off)?;
        let graph_digest = read_snap_str(p, &mut off)?;
        let plan_digest = read_snap_str(p, &mut off)?;
        let dataset_digest = read_snap_str(p, &mut off)?;
        let topology = CheckpointTopology {
            dp_size: read_snap_u32(p, &mut off)? as usize,
            tp_size: read_snap_u32(p, &mut off)? as usize,
            cp_size: read_snap_u32(p, &mut off)? as usize,
            rank: read_snap_u32(p, &mut off)? as usize,
        };
        let lr = f64::from_bits(read_snap_u64(p, &mut off)?);
        let max_grad_norm = f64::from_bits(read_snap_u64(p, &mut off)?);
        let active_expert_subset = match read_snap_u8(p, &mut off)? {
            0 => None,
            1 => {
                let n = read_snap_u32(p, &mut off)? as usize;
                let mut ids = Vec::with_capacity(n);
                for _ in 0..n {
                    ids.push(read_snap_u32(p, &mut off)? as usize);
                }
                Some(ids)
            }
            _ => {
                return Err(CoreError::ArtifactCorrupted(
                    "invalid subset flag in weights snapshot",
                ));
            }
        };
        let n_params = read_snap_u32(p, &mut off)? as usize;
        let mut roles = BTreeMap::new();
        let mut params = BTreeMap::new();
        for _ in 0..n_params {
            let pid = ParamId(read_snap_u32(p, &mut off)?);
            let role = decode_role(p, &mut off)?;
            let len = read_snap_u32(p, &mut off)? as usize;
            let bytes_needed = len
                .checked_mul(4)
                .ok_or(CoreError::ArtifactCorrupted("param len overflow"))?;
            if p.len() - off < bytes_needed {
                return Err(CoreError::ArtifactCorrupted(
                    "truncated tensor in weights snapshot",
                ));
            }
            let mut vals = Vec::with_capacity(len);
            for _ in 0..len {
                let v = f32::from_bits(read_snap_u32(p, &mut off)?);
                if !v.is_finite() {
                    return Err(CoreError::ArtifactCorrupted(
                        "non-finite weight in snapshot",
                    ));
                }
                vals.push(v);
            }
            if params.insert(pid, vals).is_some() {
                return Err(CoreError::ArtifactCorrupted(
                    "duplicate ParamId in weights snapshot",
                ));
            }
            roles.insert(pid, role);
        }
        let n_hits = read_snap_u32(p, &mut off)? as usize;
        let mut router_hit_counts = BTreeMap::new();
        for _ in 0..n_hits {
            router_hit_counts.insert(
                read_snap_u32(p, &mut off)? as usize,
                read_snap_u64(p, &mut off)?,
            );
        }
        if off != payload_end {
            return Err(CoreError::ArtifactCorrupted(
                "trailing bytes in weights snapshot",
            ));
        }
        let snap = Self {
            stage,
            num_experts,
            dim,
            global_step,
            graph_digest,
            plan_digest,
            dataset_digest,
            topology,
            roles,
            params,
            router_hit_counts,
            lr,
            max_grad_norm,
            active_expert_subset,
        };
        snap.validate()?;
        Ok(snap)
    }

    pub fn sha256_hex(&self) -> CoreResult<String> {
        Ok(hex_lower(&sha256_bytes(&self.encode_bytes()?)))
    }

    /// Durably writes this weights snapshot to `path` (temp + `sync_all` + rename) and returns its SHA-256 hex.
    pub fn save_to_path(&self, path: &Path) -> CoreResult<String> {
        let bytes = self.encode_bytes()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", parent.display())))?;
            }
        }
        let seq = SNAPSHOT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let base = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("modular_weights.bin");
        let tmp_name = format!(".{base}.{}.{seq}.tmp", std::process::id());
        let tmp_path = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
            _ => PathBuf::from(tmp_name),
        };
        {
            let mut file = fs::File::create(&tmp_path)
                .map_err(|e| CoreError::IoError(format!("create temp: {e}")))?;
            file.write_all(&bytes)
                .map_err(|e| CoreError::IoError(format!("write temp: {e}")))?;
            file.sync_all()
                .map_err(|e| CoreError::IoError(format!("sync temp: {e}")))?;
        }
        fs::rename(&tmp_path, path)
            .map_err(|e| CoreError::IoError(format!("rename {}: {e}", path.display())))?;
        sync_snapshot_parent_dir(path)?;
        Ok(hex_lower(&sha256_bytes(&bytes)))
    }

    pub fn load_from_path(path: &Path) -> CoreResult<Self> {
        let raw = fs::read(path)
            .map_err(|e| CoreError::IoError(format!("read {}: {e}", path.display())))?;
        Self::decode_bytes(&raw)
    }

    fn validate(&self) -> CoreResult<()> {
        if self.num_experts < 2
            || self.dim == 0
            || !self.lr.is_finite()
            || self.lr <= 0.0
            || !self.max_grad_norm.is_finite()
            || self.max_grad_norm <= 0.0
        {
            return Err(CoreError::Config(
                "invalid ModularWeightsSnapshot hyperparameters or dimensions",
            ));
        }
        if self.params.len() != self.roles.len()
            || !self.params.contains_key(&ParamId(0))
            || !self.params.contains_key(&ParamId(1))
            || !self.params.contains_key(&ParamId(2))
        {
            return Err(CoreError::InvalidLayout(
                "ModularWeightsSnapshot missing required tensors or role mismatch",
            ));
        }
        for (&pid, vals) in &self.params {
            let role = *self
                .roles
                .get(&pid)
                .ok_or(CoreError::InvalidLayout("missing role"))?;
            let expected = match role {
                SupernetParamRole::Router => self.num_experts,
                SupernetParamRole::SharedStem
                | SupernetParamRole::Bridge
                | SupernetParamRole::Expert(_) => self.dim,
            };
            if vals.len() != expected {
                return Err(CoreError::InvalidLayout(
                    "parameter tensor length mismatch in weights snapshot",
                ));
            }
            if vals.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "non-finite weight in weights snapshot",
                ));
            }
        }
        if let Some(subset) = &self.active_expert_subset {
            if subset.is_empty() {
                return Err(CoreError::Config("active_expert_subset cannot be empty"));
            }
            for &eid in subset {
                if eid >= self.num_experts || !self.params.contains_key(&ParamId(10 + eid as u32)) {
                    return Err(CoreError::InvalidLayout(
                        "active_expert_subset references missing expert",
                    ));
                }
            }
        } else {
            for e in 0..self.num_experts {
                if !self.params.contains_key(&ParamId(10 + e as u32)) {
                    return Err(CoreError::InvalidLayout(
                        "full supernet snapshot missing expert tensor",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Locally computed per-rank gradients and step metadata before collective reduction (`TV-21`).
#[derive(Clone, Debug, PartialEq)]
pub struct ModularStepGradients {
    pub stage: ModularStage,
    pub full_loss: f64,
    pub joint_subnet_kd_loss: f64,
    pub teacher_snapshot_digest: u64,
    /// Local valid element denominator contributing to global `D_global`.
    pub local_valid_denom: usize,
    /// Step's frozen AMP scale captured prior to backward.
    pub frozen_step_scale: f64,
    /// Unscaled local parameter gradients for hit parameters.
    pub raw_grads: BTreeMap<ParamId, Vec<f32>>,
    /// Parameters genuinely hit on this rank in this step.
    pub local_hit_params: BTreeSet<ParamId>,
    /// Staged router hit counts published ONLY if the step commits.
    pub staged_router_hits: BTreeMap<usize, u64>,
    /// Staged subnet masks published ONLY if the step commits.
    pub staged_masks: BTreeMap<String, Vec<bool>>,
}

/// Globally reduced gradients, exact `D_global`, and post-reduction finiteness vote
/// passed to [`ModularSupernetTrainer::apply_reduced_gradients`] (`TV-21`).
#[derive(Clone, Debug, PartialEq)]
pub struct ReducedModularStepGradients {
    pub stage: ModularStage,
    pub full_loss: f64,
    pub joint_subnet_kd_loss: f64,
    pub teacher_snapshot_digest: u64,
    /// Exact global valid denominator `D_global` summed across all ranks.
    pub d_global: usize,
    /// Unanimous post-reduction finiteness decision across all ranks.
    pub global_all_finite: bool,
    /// Frozen AMP scale used to scale gradients before reduction.
    pub frozen_step_scale: f64,
    /// Whether `reduced_grads` are still multiplied by `frozen_step_scale` and require unscaling.
    pub grads_are_amp_scaled: bool,
    /// Globally merged set of active (hit on >= 1 rank) parameter IDs.
    pub active_param_ids: BTreeSet<ParamId>,
    /// Globally reduced gradients per parameter ID.
    pub reduced_grads: BTreeMap<ParamId, Vec<f32>>,
    /// Staged router hit counts published ONLY on commit.
    pub staged_router_hits: BTreeMap<usize, u64>,
    /// Staged subnet masks published ONLY on commit.
    pub staged_masks: BTreeMap<String, Vec<bool>>,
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
            add(
                ParamId(10 + e as u32),
                SupernetParamRole::Expert(e),
                dim,
                true,
            );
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

    /// Exports the trained supernet weights, router logits, roles, and metadata (`TV-09`).
    #[must_use]
    pub fn export_weights_snapshot(&self) -> ModularWeightsSnapshot {
        ModularWeightsSnapshot {
            stage: self.stage,
            num_experts: self.num_experts,
            dim: self.params.get(&ParamId(0)).map_or(0, Vec::len),
            global_step: self.global_step,
            graph_digest: self.graph_digest.clone(),
            plan_digest: self.plan_digest.clone(),
            dataset_digest: self.dataset_digest.clone(),
            topology: self.topology,
            roles: self.roles.clone(),
            params: self.params.clone(),
            router_hit_counts: self.router_hit_counts.clone(),
            lr: self.lr,
            max_grad_norm: self.max_grad_norm,
            active_expert_subset: None,
        }
    }

    /// Exports an extracted subnet snapshot keeping ONLY shared tensors, active router logits,
    /// and the parameter tensors of `active_experts` (`TV-09`).
    pub fn export_subnet_weights_snapshot(
        &self,
        active_experts: &[usize],
    ) -> CoreResult<ModularWeightsSnapshot> {
        self.export_weights_snapshot()
            .extract_subnet_snapshot(active_experts)
    }

    /// Reconstructs a fresh [`ModularSupernetTrainer`] from a persisted [`ModularWeightsSnapshot`] (`TV-09`).
    pub fn from_weights_snapshot(snapshot: ModularWeightsSnapshot) -> CoreResult<Self> {
        snapshot.validate()?;
        let mut wd_flags = BTreeMap::new();
        let mut param_ids = Vec::with_capacity(snapshot.params.len());
        for (&pid, &role) in &snapshot.roles {
            wd_flags.insert(pid, !matches!(role, SupernetParamRole::Router));
            param_ids.push(pid);
        }
        let mut trainer = Self {
            stage: snapshot.stage,
            graph_digest: snapshot.graph_digest,
            plan_digest: snapshot.plan_digest,
            dataset_digest: snapshot.dataset_digest,
            topology: snapshot.topology,
            roles: snapshot.roles,
            params: snapshot.params,
            weight_decay_flags: wd_flags,
            optimizer: ActiveStepAdamW::new(AdamWConfig {
                weight_decay: 0.05,
                ..AdamWConfig::default()
            }),
            tracker: PerParamActiveTracker::new(&param_ids),
            scaler: DynamicLossScaler::default(),
            rng: TrainerRngSuite::new(0, snapshot.topology.rank),
            global_step: snapshot.global_step,
            sampler_epoch: 0,
            sampler_cursor: 0,
            sampler_permutation: (0..16).collect(),
            router_hit_counts: snapshot.router_hit_counts,
            subnet_masks_history: BTreeMap::new(),
            num_experts: snapshot.num_experts,
            lr: snapshot.lr,
            max_grad_norm: snapshot.max_grad_norm,
        };
        trainer.apply_stage_freeze_policy()?;
        Ok(trainer)
    }

    /// Deterministically evaluates the forward output of `active_experts` on `input` (`TV-09`).
    pub fn eval_subnet_output(
        &self,
        active_experts: &[usize],
        input: &[f32],
    ) -> CoreResult<Vec<f32>> {
        let dim = self
            .params
            .get(&ParamId(0))
            .ok_or(CoreError::InvalidLayout("missing stem"))?
            .len();
        if input.len() != dim {
            return Err(CoreError::InvalidLayout(
                "eval_subnet_output input dimension mismatch",
            ));
        }
        if active_experts.is_empty() {
            return Err(CoreError::Config(
                "eval_subnet_output requires non-empty active_experts",
            ));
        }
        if active_experts.iter().any(|&eid| eid >= self.num_experts) {
            return Err(CoreError::InvalidLayout(
                "eval_subnet_output expert_id out of bounds",
            ));
        }
        eval_subnet_independent_state(&self.params, input, active_experts)
    }

    #[must_use]
    pub fn ordered_param_ids(&self) -> Vec<ParamId> {
        self.params.keys().copied().collect()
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
                self.tracker.mark_frozen(
                    pid,
                    &self.params[&pid],
                    self.optimizer.moments.get(&pid),
                )?;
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

    /// Computes per-rank forward losses and exact analytical gradients (including the exact
    /// Softmax Jacobian for active router logits!) without mutating trainer state (`TV-10`, `TV-21`).
    pub fn compute_step_gradients(
        &self,
        input_x: &[f32],
        target_y: &[f32],
        subnets: &[ActiveSubnetConfig],
        inject_grad_override: Option<f32>,
    ) -> CoreResult<ModularStepGradients> {
        self.compute_batch_step_gradients(&[(input_x, target_y)], subnets, inject_grad_override)
    }

    /// Computes per-rank forward losses and exact analytical gradients over a local shard batch
    /// without mutating trainer state (`TV-10`, `TV-21`).
    pub fn compute_batch_step_gradients(
        &self,
        batch: &[(&[f32], &[f32])],
        subnets: &[ActiveSubnetConfig],
        inject_grad_override: Option<f32>,
    ) -> CoreResult<ModularStepGradients> {
        if subnets.is_empty() {
            return Err(CoreError::Config("subnets list cannot be empty"));
        }
        let dim = self
            .params
            .get(&ParamId(0))
            .ok_or(CoreError::InvalidLayout("missing stem"))?
            .len();
        if batch
            .iter()
            .any(|&(ix, ty)| ix.len() != dim || ty.len() != dim)
        {
            return Err(CoreError::InvalidLayout(
                "ModularSupernetTrainer input_x/target_y dimension mismatch",
            ));
        }
        for sub in subnets {
            if sub.expert_ids.is_empty() || !sub.loss_weight.is_finite() || sub.loss_weight <= 0.0 {
                return Err(CoreError::Config("invalid ActiveSubnetConfig"));
            }
            if sub.expert_ids.iter().any(|&eid| eid >= self.num_experts) {
                return Err(CoreError::InvalidLayout("subnet expert_id out of bounds"));
            }
        }

        let full_experts: Vec<usize> = (0..self.num_experts).collect();
        let teacher_snapshot = self.params.clone();
        let mut teacher_digest_acc = 0xcbf2_9ce4_8422_2325_u64;

        if batch.is_empty() || matches!(self.stage, ModularStage::S0Check | ModularStage::S3Extract)
        {
            let mut full_loss_sum = 0.0_f64;
            if !batch.is_empty() {
                self.tracker
                    .verify_no_frozen_drift(&self.params, &self.optimizer.moments)?;
                for &(input_x, target_y) in batch {
                    let t_out =
                        eval_subnet_independent_state(&teacher_snapshot, input_x, &full_experts)?;
                    teacher_digest_acc = if batch.len() == 1 {
                        f32_slice_digest(&t_out)
                    } else {
                        mix_u64(teacher_digest_acc, f32_slice_digest(&t_out))
                    };
                    full_loss_sum += mse_f64(&t_out, target_y);
                }
                full_loss_sum /= batch.len() as f64;
            }
            return Ok(ModularStepGradients {
                stage: self.stage,
                full_loss: full_loss_sum,
                joint_subnet_kd_loss: 0.0,
                teacher_snapshot_digest: teacher_digest_acc,
                local_valid_denom: 0,
                frozen_step_scale: self.scaler.scale,
                raw_grads: BTreeMap::new(),
                local_hit_params: BTreeSet::new(),
                staged_router_hits: self.router_hit_counts.clone(),
                staged_masks: self.subnet_masks_history.clone(),
            });
        }

        let mut accum_grads: BTreeMap<ParamId, Vec<f32>> = BTreeMap::new();
        let mut local_hit_params: BTreeSet<ParamId> = BTreeSet::new();
        let mut full_loss_sum = 0.0_f64;
        let mut joint_kd_sum = 0.0_f64;
        let mut staged_router_hits = self.router_hit_counts.clone();
        let mut staged_masks = self.subnet_masks_history.clone();
        let inv_batch = 1.0_f64 / (batch.len() as f64);

        for &(input_x, target_y) in batch {
            let teacher_target =
                eval_subnet_independent_state(&teacher_snapshot, input_x, &full_experts)?;
            teacher_digest_acc = if batch.len() == 1 {
                f32_slice_digest(&teacher_target)
            } else {
                mix_u64(teacher_digest_acc, f32_slice_digest(&teacher_target))
            };
            for sub in subnets {
                let pred = eval_subnet_independent_state(&self.params, input_x, &sub.expert_ids)?;
                let is_full = sub.expert_ids.len() == self.num_experts;
                let ref_vec = if is_full { target_y } else { &teacher_target };
                let sub_loss = mse_f64(&pred, ref_vec);
                if is_full {
                    full_loss_sum += sub_loss;
                } else {
                    joint_kd_sum += sub.loss_weight * sub_loss;
                }
                let mut mask = vec![false; self.num_experts];
                for &eid in &sub.expert_ids {
                    mask[eid] = true;
                    *staged_router_hits.entry(eid).or_insert(0) += 1;
                }
                staged_masks.insert(sub.subnet_id.clone(), mask);

                let scale = (inv_batch * sub.loss_weight * 2.0 / (dim as f64)) as f32;
                let d_pred: Vec<f32> = pred
                    .iter()
                    .zip(ref_vec)
                    .map(|(&p, &r)| scale * (p - r))
                    .collect();
                local_hit_params.insert(ParamId(0));
                local_hit_params.insert(ParamId(2));
                let g_stem: Vec<f32> = d_pred.iter().zip(input_x).map(|(&g, &x)| g * x).collect();
                let g_bridge: Vec<f32> = g_stem.iter().map(|&v| 0.5 * v).collect();
                add_grad_vec(&mut accum_grads, ParamId(0), &g_stem);
                add_grad_vec(&mut accum_grads, ParamId(2), &g_bridge);

                let rw_f64 = softmax_over_experts_f64(&self.params[&ParamId(1)], &sub.expert_ids)?;
                local_hit_params.insert(ParamId(1));
                let mut upstream_g = Vec::with_capacity(sub.expert_ids.len());
                for (&eid, &w) in sub.expert_ids.iter().zip(&rw_f64) {
                    let ep = ParamId(10 + eid as u32);
                    local_hit_params.insert(ep);
                    let mut d_exp = vec![0.0_f32; dim];
                    let mut g_i = 0.0_f64;
                    for i in 0..dim {
                        d_exp[i] = (w as f32) * d_pred[i] * input_x[i];
                        g_i += f64::from(d_pred[i])
                            * f64::from(self.params[&ep][i])
                            * f64::from(input_x[i]);
                    }
                    add_grad_vec(&mut accum_grads, ep, &d_exp);
                    upstream_g.push(g_i);
                }
                // Exact Softmax Jacobian (`TV-10`): grad_logit_i = w_i * (g_i - sum_j w_j * g_j)
                let dot: f64 = rw_f64.iter().zip(&upstream_g).map(|(&w, &g)| w * g).sum();
                let mut d_router = vec![0.0_f32; self.num_experts];
                for ((&eid, &w), &g_i) in sub.expert_ids.iter().zip(&rw_f64).zip(&upstream_g) {
                    d_router[eid] += (w * (g_i - dot)) as f32;
                }
                add_grad_vec(&mut accum_grads, ParamId(1), &d_router);
            }
        }
        if let Some(bad_val) = inject_grad_override {
            if let Some(first_g) = accum_grads.values_mut().next() {
                first_g[0] = bad_val;
            }
        }
        Ok(ModularStepGradients {
            stage: self.stage,
            full_loss: full_loss_sum * inv_batch,
            joint_subnet_kd_loss: joint_kd_sum * inv_batch,
            teacher_snapshot_digest: teacher_digest_acc,
            local_valid_denom: batch.len().saturating_mul(dim),
            frozen_step_scale: self.scaler.scale,
            raw_grads: accum_grads,
            local_hit_params,
            staged_router_hits,
            staged_masks,
        })
    }

    /// Flattens local step gradients in canonical [`Self::ordered_param_ids`] layout for external AllReduce (`TV-21`).
    pub fn flatten_grads_for_allreduce(
        &self,
        step_grads: &ModularStepGradients,
        denom_weight: f64,
        scale_by_amp: bool,
    ) -> CoreResult<Vec<f32>> {
        if !denom_weight.is_finite() || denom_weight < 0.0 {
            return Err(CoreError::Config(
                "flatten_grads_for_allreduce requires finite non-negative denom_weight",
            ));
        }
        let factor = if scale_by_amp {
            denom_weight * step_grads.frozen_step_scale
        } else {
            denom_weight
        };
        let mut flat = Vec::with_capacity(self.params.values().map(Vec::len).sum());
        for (&pid, param) in &self.params {
            if step_grads.local_hit_params.contains(&pid) && !self.tracker.is_frozen(pid) {
                let g = step_grads
                    .raw_grads
                    .get(&pid)
                    .ok_or(CoreError::InvalidLayout("missing local grad"))?;
                if g.len() != param.len() {
                    return Err(CoreError::InvalidLayout(
                        "local grad length mismatch during flatten",
                    ));
                }
                for &v in g {
                    flat.push((f64::from(v) * factor) as f32);
                }
            } else {
                flat.extend(std::iter::repeat_n(0.0_f32, param.len()));
            }
        }
        Ok(flat)
    }

    /// Unpacks a globally AllReduced flat gradient buffer back into per-`ParamId` vectors (`TV-21`).
    pub fn unflatten_reduced_grads(
        &self,
        flat_reduced: &[f32],
        divide_by: f64,
    ) -> CoreResult<(BTreeMap<ParamId, Vec<f32>>, bool)> {
        if !divide_by.is_finite() || divide_by <= 0.0 {
            return Err(CoreError::Config(
                "unflatten_reduced_grads requires finite positive divide_by",
            ));
        }
        if flat_reduced.len() != self.params.values().map(Vec::len).sum::<usize>() {
            return Err(CoreError::InvalidLayout(
                "unflatten_reduced_grads buffer length mismatch",
            ));
        }
        let inv_div = 1.0_f64 / divide_by;
        let mut out = BTreeMap::new();
        let mut all_finite = true;
        let mut off = 0_usize;
        for (&pid, param) in &self.params {
            let len = param.len();
            let mut vals = Vec::with_capacity(len);
            for &raw_v in &flat_reduced[off..off + len] {
                let scaled = if (divide_by - 1.0).abs() == 0.0 {
                    raw_v
                } else {
                    (f64::from(raw_v) * inv_div) as f32
                };
                if !scaled.is_finite() {
                    all_finite = false;
                }
                vals.push(scaled);
            }
            off += len;
            out.insert(pid, vals);
        }
        Ok((out, all_finite))
    }

    /// Reduces locally computed [`ModularStepGradients`] across ranks via `comm` with exact `D_global`
    /// and unanimous post-reduction finiteness voting (`TV-21`).
    pub fn reduce_step_gradients_with_comm(
        &self,
        step_grads: &ModularStepGradients,
        comm: &dyn CollectiveCommunicator,
    ) -> CoreResult<ReducedModularStepGradients> {
        let d_global =
            comm.all_reduce_sum_f64(&[step_grads.local_valid_denom as f64])?[0].round() as usize;
        if d_global == 0 {
            return Ok(ReducedModularStepGradients {
                stage: step_grads.stage,
                full_loss: step_grads.full_loss,
                joint_subnet_kd_loss: step_grads.joint_subnet_kd_loss,
                teacher_snapshot_digest: step_grads.teacher_snapshot_digest,
                d_global: 0,
                global_all_finite: true,
                frozen_step_scale: step_grads.frozen_step_scale,
                grads_are_amp_scaled: true,
                active_param_ids: BTreeSet::new(),
                reduced_grads: BTreeMap::new(),
                staged_router_hits: step_grads.staged_router_hits.clone(),
                staged_masks: step_grads.staged_masks.clone(),
            });
        }
        let ordered_ids = self.ordered_param_ids();
        let local_bits: Vec<f32> = ordered_ids
            .iter()
            .map(|pid| {
                if step_grads.local_hit_params.contains(pid) {
                    1.0_f32
                } else {
                    0.0_f32
                }
            })
            .collect();
        let merged_bits = comm.all_reduce_sum_f32(&local_bits)?;
        let active_param_ids: BTreeSet<ParamId> = ordered_ids
            .iter()
            .zip(&merged_bits)
            .filter_map(|(&pid, &hits)| (hits > 0.0 && !self.tracker.is_frozen(pid)).then_some(pid))
            .collect();

        let denom_weight = (step_grads.local_valid_denom as f64) / (d_global as f64);
        let grad_factor = denom_weight * step_grads.frozen_step_scale;
        let mut scaled_local = Vec::with_capacity(ordered_ids.len());
        for &pid in &ordered_ids {
            let len = self.params[&pid].len();
            if active_param_ids.contains(&pid) {
                if let Some(g) = step_grads.raw_grads.get(&pid) {
                    if g.len() != len {
                        return Err(CoreError::InvalidLayout(
                            "grad len mismatch in collective reduction",
                        ));
                    }
                    scaled_local.push(
                        g.iter()
                            .map(|&v| (f64::from(v) * grad_factor) as f32)
                            .collect(),
                    );
                } else {
                    scaled_local.push(vec![0.0_f32; len]);
                }
            } else {
                scaled_local.push(vec![0.0_f32; len]);
            }
        }
        let sync = ddp_allreduce_and_vote_finite(&scaled_local, true, comm)?;
        let global_losses = comm.all_reduce_sum_f64(&[
            step_grads.full_loss * denom_weight,
            step_grads.joint_subnet_kd_loss * denom_weight,
        ])?;
        let mut reduced_grads = BTreeMap::new();
        for (idx, &pid) in ordered_ids.iter().enumerate() {
            if active_param_ids.contains(&pid) {
                reduced_grads.insert(pid, sync.synced_grads[idx].clone());
            }
        }
        Ok(ReducedModularStepGradients {
            stage: step_grads.stage,
            full_loss: global_losses[0],
            joint_subnet_kd_loss: global_losses[1],
            teacher_snapshot_digest: step_grads.teacher_snapshot_digest,
            d_global,
            global_all_finite: sync.global_all_finite,
            frozen_step_scale: step_grads.frozen_step_scale,
            grads_are_amp_scaled: true,
            active_param_ids,
            reduced_grads,
            staged_router_hits: step_grads.staged_router_hits.clone(),
            staged_masks: step_grads.staged_masks.clone(),
        })
    }

    /// Applies globally reduced gradients, exact `D_global`, and global finiteness vote
    /// transactionally to the AMP scaler, orthogonal L2 clipper, and active-step AdamW (`TV-21`).
    pub fn apply_reduced_gradients(
        &mut self,
        reduced: &ReducedModularStepGradients,
    ) -> CoreResult<ModularStepReceipt> {
        self.tracker
            .verify_no_frozen_drift(&self.params, &self.optimizer.moments)?;
        let noop_receipt = |this: &Self, action: AmpStepAction| ModularStepReceipt {
            stage: this.stage,
            step_after: this.global_step,
            amp_action: action,
            full_loss: reduced.full_loss,
            joint_subnet_kd_loss: reduced.joint_subnet_kd_loss,
            teacher_snapshot_digest: reduced.teacher_snapshot_digest,
            updated_param_ids: Vec::new(),
            router_hit_counts: this.router_hit_counts.clone(),
        };
        if matches!(self.stage, ModularStage::S0Check | ModularStage::S3Extract)
            || reduced.d_global == 0
        {
            return Ok(noop_receipt(self, AmpStepAction::ZeroDenominatorBypass));
        }
        if reduced.grads_are_amp_scaled
            && (!reduced.frozen_step_scale.is_finite() || reduced.frozen_step_scale <= 0.0)
        {
            return Err(CoreError::NumericalFault(
                "invalid frozen_step_scale in apply_reduced_gradients",
            ));
        }

        let trainable_active: BTreeSet<ParamId> = reduced
            .active_param_ids
            .iter()
            .copied()
            .filter(|&pid| !self.tracker.is_frozen(pid))
            .collect();
        let mut effective_all_finite = reduced.global_all_finite;
        let inv_frozen = if reduced.grads_are_amp_scaled {
            1.0_f64 / reduced.frozen_step_scale
        } else {
            1.0_f64
        };
        let mut active_sharded = Vec::with_capacity(trainable_active.len());

        for &pid in &trainable_active {
            let w = self
                .params
                .get(&pid)
                .ok_or(CoreError::InvalidLayout("unknown active ParamId"))?;
            let g = reduced
                .reduced_grads
                .get(&pid)
                .ok_or(CoreError::InvalidLayout("missing reduced grad"))?;
            if g.len() != w.len() {
                return Err(CoreError::InvalidLayout("reduced grad length mismatch"));
            }
            let mut unscaled = Vec::with_capacity(g.len());
            for &v in g {
                let u = if reduced.grads_are_amp_scaled {
                    (f64::from(v) * inv_frozen) as f32
                } else {
                    v
                };
                if !v.is_finite() || !u.is_finite() {
                    effective_all_finite = false;
                }
                unscaled.push(u);
            }
            active_sharded.push(ShardedParamGrad {
                param_id: pid,
                shard_groups: SHARD_AXIS_REPLICATED,
                weight_decay: self.weight_decay_flags.get(&pid).copied().unwrap_or(true),
                master_weights: w.clone(),
                grads: unscaled,
            });
        }

        let mut next_scaler = self.scaler.clone();
        if next_scaler.observe_step(reduced.d_global, effective_all_finite)
            == AmpStepAction::SkipDueToOverflow
        {
            self.scaler = next_scaler;
            return Ok(noop_receipt(self, AmpStepAction::SkipDueToOverflow));
        }
        if !active_sharded.is_empty() {
            let _ = clip_grad_norm_orthogonal(
                &mut active_sharded,
                self.max_grad_norm,
                &SingleRankAxisReducer,
            )?;
        }
        let clipped_map: BTreeMap<ParamId, Vec<f32>> = active_sharded
            .into_iter()
            .map(|s| (s.param_id, s.grads))
            .collect();
        let mut staged_rng = self.rng.clone();
        self.tracker.begin_step();
        for &pid in &trainable_active {
            self.tracker.mark_hit(pid)?;
        }
        self.optimizer.commit_active_step(
            &mut self.params,
            &clipped_map,
            &self.weight_decay_flags,
            &trainable_active,
            &mut self.tracker,
            self.lr,
        )?;
        let _ = staged_rng.dropout.next_u64();
        self.scaler = next_scaler;
        self.rng = staged_rng;
        self.global_step += 1;
        self.sampler_cursor = (self.sampler_cursor + 1) % self.sampler_permutation.len().max(1);
        if self.sampler_cursor == 0 {
            self.sampler_epoch += 1;
        }
        self.router_hit_counts = reduced.staged_router_hits.clone();
        self.subnet_masks_history = reduced.staged_masks.clone();

        Ok(ModularStepReceipt {
            stage: self.stage,
            step_after: self.global_step,
            amp_action: AmpStepAction::CommitOptimizerStep,
            full_loss: reduced.full_loss,
            joint_subnet_kd_loss: reduced.joint_subnet_kd_loss,
            teacher_snapshot_digest: reduced.teacher_snapshot_digest,
            updated_param_ids: trainable_active.into_iter().collect(),
            router_hit_counts: self.router_hit_counts.clone(),
        })
    }

    /// Executes one staged joint supernet optimization step (`B1.06`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_modular_step(
        &mut self,
        input_x: &[f32],
        target_y: &[f32],
        subnets: &[ActiveSubnetConfig],
        inject_grad_override: Option<f32>,
        comm: &dyn CollectiveCommunicator,
    ) -> CoreResult<ModularStepReceipt> {
        Self::verify_rank_subnet_sync(subnets, comm)?;
        let step_grads =
            self.compute_step_gradients(input_x, target_y, subnets, inject_grad_override)?;
        if matches!(self.stage, ModularStage::S0Check | ModularStage::S3Extract) {
            return Ok(ModularStepReceipt {
                stage: self.stage,
                step_after: self.global_step,
                amp_action: AmpStepAction::ZeroDenominatorBypass,
                full_loss: step_grads.full_loss,
                joint_subnet_kd_loss: 0.0,
                teacher_snapshot_digest: step_grads.teacher_snapshot_digest,
                updated_param_ids: Vec::new(),
                router_hit_counts: self.router_hit_counts.clone(),
            });
        }
        let reduced = self.reduce_step_gradients_with_comm(&step_grads, comm)?;
        self.apply_reduced_gradients(&reduced)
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

    fn build_checkpoint_state(&self) -> ShardedCheckpointState {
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
        let rng_streams = BTreeMap::from([
            ("sampler".to_string(), self.rng.sampler.raw_state()),
            ("dropout".to_string(), self.rng.dropout.raw_state()),
            ("augment".to_string(), self.rng.augment.raw_state()),
            ("init".to_string(), self.rng.init.raw_state()),
        ]);

        ShardedCheckpointState {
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
            predictor_bridge_weights: BTreeMap::new(),
            rng_streams,
            router_hit_counts: self.router_hit_counts.clone(),
        }
    }

    /// Saves full supernet state (params, moments, active steps, scaler, sampler cursor,
    /// lossless `u64` router hit counts, masks, ALL RNGs) atomically via [`ShardedCheckpointManifest`].
    pub fn save_supernet_snapshot(
        &self,
        dir: &Path,
        max_shard_bytes: usize,
    ) -> CoreResult<ShardedCheckpointManifest> {
        let state = self.build_checkpoint_state();
        ShardedCheckpointManifest::save_sharded_atomic(&state, dir, max_shard_bytes)
    }

    /// Saves full supernet state atomically and returns a structured [`ShardedSaveOutcome`]
    /// distinguishing `CommittedDurable` from `PointerSwitchedDurabilityUnconfirmed` (`TV-02`).
    pub fn save_supernet_snapshot_detailed(
        &self,
        dir: &Path,
        max_shard_bytes: usize,
    ) -> CoreResult<ShardedSaveOutcome> {
        let state = self.build_checkpoint_state();
        ShardedCheckpointManifest::save_sharded_atomic_detailed(&state, dir, max_shard_bytes)
    }

    /// Fault-injectable supernet snapshot save for crash-consistency and durability verification (`TV-02`).
    pub fn save_supernet_snapshot_with_fault(
        &self,
        dir: &Path,
        max_shard_bytes: usize,
        fault: Option<&ShardedSaveFaultPoint>,
    ) -> CoreResult<ShardedSaveOutcome> {
        let state = self.build_checkpoint_state();
        ShardedCheckpointManifest::save_sharded_atomic_detailed_with_fault(
            &state,
            dir,
            max_shard_bytes,
            fault,
        )
    }

    /// Restores full supernet state from a verified sharded checkpoint directory!
    pub fn restore_supernet_snapshot(&mut self, dir: &Path) -> CoreResult<()> {
        let binding = CheckpointRestoreBinding::with_default_slots(
            &self.graph_digest,
            &self.plan_digest,
            &self.dataset_digest,
            self.topology,
        );
        let (manifest, st) = ShardedCheckpointManifest::load_sharded_verified(dir, &binding)?;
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
        self.router_hit_counts.clear();
        if manifest
            .present_slots
            .iter()
            .any(|s| s == ROUTER_HIT_COUNTS_U64_SLOT)
            || !st.router_hit_counts.is_empty()
        {
            for (e, cnt) in st.router_hit_counts {
                if cnt > 0 {
                    self.router_hit_counts.insert(e, cnt);
                }
            }
        } else if let Some(legacy_hits) = st.predictor_bridge_weights.get("router_hit_counts") {
            for (e, &cnt) in legacy_hits.iter().enumerate() {
                if cnt > 0.0 {
                    self.router_hit_counts
                        .insert(e, f64::from(cnt).round() as u64);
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
    let stem = params
        .get(&ParamId(0))
        .ok_or(CoreError::InvalidLayout("shared stem ParamId missing"))?;
    let router = params
        .get(&ParamId(1))
        .ok_or(CoreError::InvalidLayout("router ParamId missing"))?;
    let bridge = params
        .get(&ParamId(2))
        .ok_or(CoreError::InvalidLayout("bridge ParamId missing"))?;
    let dim = stem.len();
    if x.len() != dim || bridge.len() != dim {
        return Err(CoreError::InvalidLayout(
            "subnet evaluation dimension mismatch",
        ));
    }
    let rw = softmax_over_experts_f64(router, expert_ids)?;
    let mut out = vec![0.0_f32; dim];
    for i in 0..dim {
        out[i] = stem[i] * x[i] + 0.5 * bridge[i] * x[i];
    }
    for (&eid, &w_f64) in expert_ids.iter().zip(&rw) {
        let w = w_f64 as f32;
        let ep = params
            .get(&ParamId(10 + eid as u32))
            .ok_or(CoreError::InvalidLayout("expert ParamId missing"))?;
        if ep.len() != dim {
            return Err(CoreError::InvalidLayout("expert tensor length mismatch"));
        }
        for i in 0..dim {
            out[i] += w * ep[i] * x[i];
        }
    }
    Ok(out)
}

fn softmax_over_experts_f64(router_logits: &[f32], expert_ids: &[usize]) -> CoreResult<Vec<f64>> {
    if expert_ids.is_empty() {
        return Err(CoreError::Config(
            "softmax_over_experts requires non-empty expert_ids",
        ));
    }
    let mut max_z = f64::NEG_INFINITY;
    for &e in expert_ids {
        let z = *router_logits
            .get(e)
            .ok_or(CoreError::InvalidLayout("router expert_id out of bounds"))?;
        if !z.is_finite() {
            return Err(CoreError::NumericalFault("non-finite router logit"));
        }
        max_z = max_z.max(f64::from(z));
    }
    let exps: Vec<f64> = expert_ids
        .iter()
        .map(|&e| (f64::from(router_logits[e]) - max_z).exp())
        .collect();
    let sum: f64 = exps.iter().sum::<f64>().max(1e-18);
    Ok(exps.into_iter().map(|v| v / sum).collect())
}

fn mix_u64(acc: u64, v: u64) -> u64 {
    (acc ^ v).wrapping_mul(0x0100_0000_01b3)
}
fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn encode_stage(stage: ModularStage) -> u8 {
    match stage {
        ModularStage::S0Check => 0,
        ModularStage::S1Adapt => 1,
        ModularStage::S2JointSubnets => 2,
        ModularStage::S3Extract => 3,
    }
}

fn decode_stage(raw: u8) -> CoreResult<ModularStage> {
    match raw {
        0 => Ok(ModularStage::S0Check),
        1 => Ok(ModularStage::S1Adapt),
        2 => Ok(ModularStage::S2JointSubnets),
        3 => Ok(ModularStage::S3Extract),
        _ => Err(CoreError::ArtifactCorrupted(
            "unknown ModularStage in snapshot",
        )),
    }
}

fn encode_role(buf: &mut Vec<u8>, role: SupernetParamRole) {
    match role {
        SupernetParamRole::SharedStem => buf.push(0),
        SupernetParamRole::Router => buf.push(1),
        SupernetParamRole::Bridge => buf.push(2),
        SupernetParamRole::Expert(eid) => {
            buf.push(3);
            push_u32(buf, eid as u32);
        }
    }
}

fn decode_role(raw: &[u8], off: &mut usize) -> CoreResult<SupernetParamRole> {
    match read_snap_u8(raw, off)? {
        0 => Ok(SupernetParamRole::SharedStem),
        1 => Ok(SupernetParamRole::Router),
        2 => Ok(SupernetParamRole::Bridge),
        3 => Ok(SupernetParamRole::Expert(read_snap_u32(raw, off)? as usize)),
        _ => Err(CoreError::ArtifactCorrupted(
            "unknown SupernetParamRole in snapshot",
        )),
    }
}

fn write_snap_str(buf: &mut Vec<u8>, s: &str) -> CoreResult<()> {
    let len =
        u32::try_from(s.len()).map_err(|_| CoreError::InvalidLayout("snapshot str too long"))?;
    push_u32(buf, len);
    buf.extend_from_slice(s.as_bytes());
    Ok(())
}

fn read_snap_u8(raw: &[u8], off: &mut usize) -> CoreResult<u8> {
    let &v = raw
        .get(*off)
        .ok_or(CoreError::ArtifactCorrupted("truncated u8 in snapshot"))?;
    *off += 1;
    Ok(v)
}

fn read_snap_u32(raw: &[u8], off: &mut usize) -> CoreResult<u32> {
    let s = raw
        .get(*off..*off + 4)
        .ok_or(CoreError::ArtifactCorrupted("truncated u32 in snapshot"))?;
    *off += 4;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_snap_u64(raw: &[u8], off: &mut usize) -> CoreResult<u64> {
    let s = raw
        .get(*off..*off + 8)
        .ok_or(CoreError::ArtifactCorrupted("truncated u64 in snapshot"))?;
    *off += 8;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn read_snap_str(raw: &[u8], off: &mut usize) -> CoreResult<String> {
    let len = read_snap_u32(raw, off)? as usize;
    let s = raw
        .get(*off..*off + len)
        .ok_or(CoreError::ArtifactCorrupted("truncated str in snapshot"))?;
    *off += len;
    std::str::from_utf8(s)
        .map(str::to_string)
        .map_err(|_| CoreError::ArtifactCorrupted("invalid UTF-8 in snapshot"))
}

#[cfg(unix)]
fn sync_snapshot_parent_dir(path: &Path) -> CoreResult<()> {
    if let Some(parent) = path.parent() {
        let dp = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        fs::File::open(dp)
            .and_then(|d| d.sync_all())
            .map_err(|e| CoreError::IoError(format!("fsync snapshot dir: {e}")))?;
    }
    Ok(())
}

#[cfg(not(unix))]
fn sync_snapshot_parent_dir(_path: &Path) -> CoreResult<()> {
    Ok(())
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
#[path = "modular_loop_tests.rs"]
mod tests;

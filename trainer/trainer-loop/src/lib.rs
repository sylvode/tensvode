//! `tensvode-trainer-loop` — Complete differentiable hybrid training step uniting `AutodiffTape`,
//! global-denominator additive loss, DDP post-reduction finiteness voting, Zero-Denominator Bypass,
//! orthogonal `shard_groups` L2 clipping, FP32 master-weight AdamW (`N+10` deterministic resume!),
//! transactional active-step AMP (`A4.04`), recovery-and-reload loops (`A4.09`), and native
//! modular supernet joint optimization (`B1.06`).

pub mod amp_txn;
#[allow(clippy::collapsible_if)]
pub mod modular_loop;
pub mod native_bptt;
pub mod native_joint;
pub mod quant_recovery_driver;
#[allow(clippy::collapsible_if)]
pub mod recovery_loop;
pub mod stream_step;

pub use amp_txn::{
    ActiveStepAdamW, AmpTxnStepOutcome, PerParamActiveTracker, execute_amp_step_transaction,
};
pub use modular_loop::{
    ActiveSubnetConfig, ModularStage, ModularStepReceipt, ModularSupernetTrainer, SupernetParamRole,
};
pub use native_bptt::{
    ActivationTapCoord, BpttNumericPrecision, BpttParamGradMap, DenseMicroGraphConfig,
    DenseTransformerLayer, DenseTransformerMicroGraph, DifferentiableLinearProj,
    FiniteDiffCheckReport, FrozenQuantView, GradientConfluenceAccumulator, Inkling2ForwardTaps,
    Inkling2LoopedBpttConfig, Inkling2LoopedMicroGraph, InklingTrainingPathKind, LinearBaseStorage,
    LoraAdapterPair, NativeCompositeHeads, PostCommitTargetStateEncoder, RmsNormParam, SwiGluMlp,
    TapSiteKind, c0_choice_loss_and_grads, central_fd_step,
    run_simplified_wq_tanh_wo_control_baseline_only, sharded_global_lse_cross_entropy_fwd_bwd,
    verify_analytic_vs_numeric_slice,
};
pub use native_joint::{
    BehaviorPolicyOrigin, ChoiceSupervision, DisjointSplitManifest,
    ExactSamplingEnumerationReceipt, GradientConfluenceAuditReport, GrpoActionRecord, GrpoGroup,
    GrpoStepTelemetry, GrpoSubchoiceRecord, GrpoSubsamplingMode, GrpoTrajectoryRecord,
    NativeJamWindowSupervision, NativeJointStageRunner, NativeMultitaskWindowEval,
    NativeWindowSample, Rational128, SuccessorCollapseAuditReport, SuccessorEvalRecord,
    audit_gradient_confluence, audit_successor_representation, canonical_s2_jam_lora_layers,
    compute_action_level_grpo_step, evaluate_native_multitask_window, validate_joint_claim,
    verify_exact_inverse_inclusion_enumeration,
};
pub use quant_recovery_driver::{
    MAX_V100_RECOVERY_SECS, QuantRecoveryTrainConfig, QuantRecoveryTrainOutcome,
    RecoveryTimeoutCleanupGuard, SupernetHandoffDriver, run_four_arm_recovery_comparison,
    run_quant_recovery_qat_training,
};
pub use recovery_loop::{
    DeliveryQuantFormat, RecoveryEvalReceipt, RecoveryRunOutcome, RecoveryStage,
    RecoveryTensorRole, RecoveryTrainer, RecoveryWhitelist, RepackedDeliveryArtifact,
    repack_and_reload_delivery, select_recovery_candidate_on_delivery,
};
pub use stream_step::{
    LogicalVisitGrad, ParamDistributionKind, StreamExactResumeBinding, StreamOptimizerCheckpoint,
    StreamParamLayoutBinding, StreamStepCommitOutcome, TaskMicrobatchContribution,
    TransactionalStreamOptimizer, unified_spec_to_adamw_config,
};

use std::collections::BTreeMap;
use tensvode_autodiff_core::{
    AutodiffMode, AutodiffTape, backward, var_add, var_global_cross_entropy,
    var_linear_recurrent_scan, var_matmul, var_mul, var_rmsnorm, var_scale, var_sum_all,
};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_distributed_core::CollectiveCommunicator;
use tensvode_distributed_ddp::ddp_allreduce_and_vote_finite;
use tensvode_optimizer_adamw::{AdamWConfig, AdamWMoments, AdamWOptimizer};
use tensvode_optimizer_clip::{SingleRankAxisReducer, clip_grad_norm_orthogonal};
use tensvode_optimizer_core::{SHARD_AXIS_REPLICATED, ShardedParamGrad};
use tensvode_optimizer_schedule::CosineWarmupSchedule;
use tensvode_optimizer_state::{OptimizerStateSnapshot, ParamMomentState};
use tensvode_trainer_amp::{AmpStepAction, DynamicLossScaler};
use tensvode_trainer_checkpoint::TrainingCheckpoint;
use tensvode_trainer_config::TrainerConfig;
use tensvode_trainer_metrics::TrainerStepRecord;
use tensvode_trainer_rng::TrainerRngSuite;

/// Trainable micro hybrid model (`Embedding -> RMSNorm -> LinearRecurrent -> ClassifierHead`)
/// used for training convergence and `N+10` byte-exact checkpoint resume verification.
#[derive(Clone, Debug)]
pub struct TrainableMicroHybrid {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub emb_table: Vec<f32>, // ParamId(0): [vocab, dim]
    pub norm_w: Vec<f32>,    // ParamId(1): [dim]
    pub rec_decay: Vec<f32>, // ParamId(2): [dim]
    pub lm_head: Vec<f32>,   // ParamId(3): [dim, vocab]
}

impl TrainableMicroHybrid {
    #[must_use]
    pub fn new_seeded(vocab_size: usize, hidden_dim: usize, rng: &mut TrainerRngSuite) -> Self {
        let mut gen_vec = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| (rng.init.next_f32_unit() * 2.0 - 1.0) * scale)
                .collect()
        };
        Self {
            vocab_size,
            hidden_dim,
            emb_table: gen_vec(vocab_size * hidden_dim, 0.15),
            norm_w: vec![1.0_f32; hidden_dim],
            rec_decay: vec![0.80_f32; hidden_dim],
            lm_head: gen_vec(hidden_dim * vocab_size, 0.15),
        }
    }

    pub fn export_weights_map(&self) -> BTreeMap<ParamId, Vec<f32>> {
        let mut m = BTreeMap::new();
        m.insert(ParamId(0), self.emb_table.clone());
        m.insert(ParamId(1), self.norm_w.clone());
        m.insert(ParamId(2), self.rec_decay.clone());
        m.insert(ParamId(3), self.lm_head.clone());
        m
    }

    pub fn import_weights_map(&mut self, m: &BTreeMap<ParamId, Vec<f32>>) {
        if let Some(v) = m.get(&ParamId(0)) {
            self.emb_table.clone_from(v);
        }
        if let Some(v) = m.get(&ParamId(1)) {
            self.norm_w.clone_from(v);
        }
        if let Some(v) = m.get(&ParamId(2)) {
            self.rec_decay.clone_from(v);
        }
        if let Some(v) = m.get(&ParamId(3)) {
            self.lm_head.clone_from(v);
        }
    }
}

pub struct HybridTrainerDriver {
    pub config: TrainerConfig,
    pub model: TrainableMicroHybrid,
    pub optimizer: AdamWOptimizer,
    pub scaler: DynamicLossScaler,
    pub rng: TrainerRngSuite,
    pub global_step: u64,
}

impl HybridTrainerDriver {
    #[must_use]
    pub fn new(config: TrainerConfig, vocab_size: usize, hidden_dim: usize, rank: usize) -> Self {
        let mut rng = TrainerRngSuite::new(config.master_seed, rank);
        let model = TrainableMicroHybrid::new_seeded(vocab_size, hidden_dim, &mut rng);
        let opt = AdamWOptimizer::new(AdamWConfig {
            weight_decay: config.weight_decay,
            ..AdamWConfig::default()
        });
        Self {
            config,
            model,
            optimizer: opt,
            scaler: DynamicLossScaler::default(),
            rng,
            global_step: 0,
        }
    }

    pub fn run_step(
        &mut self,
        input_tokens: &[u32],
        targets: &[Option<usize>],
        comm: &dyn CollectiveCommunicator,
    ) -> CoreResult<TrainerStepRecord> {
        let seq_len = input_tokens.len();
        let local_valid = targets.iter().filter(|t| t.is_some()).count();
        let d_glob_vec = comm.all_reduce_sum_f64(&[local_valid as f64])?;
        let d_global = d_glob_vec[0].round() as usize;

        if d_global == 0 {
            let _ = self.scaler.observe_step(0, true);
            return Ok(TrainerStepRecord {
                step: self.global_step,
                loss: 0.0,
                grad_norm: 0.0,
                lr: 0.0,
                skipped_overflow: false,
                zero_denom_bypassed: true,
            });
        }

        // Build forward tape
        let dim = self.model.hidden_dim;
        let vocab = self.model.vocab_size;
        let mut tape = AutodiffTape::new();
        let mut x_emb = Vec::with_capacity(seq_len * dim);
        for &tok in input_tokens {
            let idx = (tok as usize) % vocab;
            for d in 0..dim {
                x_emb.push(f64::from(self.model.emb_table[idx * dim + d]));
            }
        }
        let vx = tape.leaf(x_emb, true);
        let vnorm = tape.leaf(
            self.model.norm_w.iter().map(|&v| f64::from(v)).collect(),
            true,
        );
        let vh0 = tape.leaf(vec![0.0_f64; dim], false);
        let vdec = tape.leaf(
            self.model.rec_decay.iter().map(|&v| f64::from(v)).collect(),
            true,
        );
        let vhead = tape.leaf(
            self.model.lm_head.iter().map(|&v| f64::from(v)).collect(),
            true,
        );

        let normed = var_rmsnorm(&mut tape, vx, vnorm, 1e-5, dim)?;
        let scanned = var_linear_recurrent_scan(&mut tape, vh0, normed, vdec, seq_len, dim)?;
        let logits = var_matmul(&mut tape, scanned, vhead, seq_len, dim, vocab)?;
        let loss_var =
            var_global_cross_entropy(&mut tape, logits, targets.to_vec(), vocab, d_global)?;
        let local_weighted_loss = tape.node(loss_var)?.values[0];
        let global_loss = comm.all_reduce_sum_f64(&[local_weighted_loss])?[0];

        let gs = backward(&tape, loss_var)?;
        // Scatter embedding gradient back into `[vocab, dim]`
        let gx = gs
            .get(vx)
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![0.0; seq_len * dim]);
        let mut g_emb = vec![0.0_f32; vocab * dim];
        for (t, &tok) in input_tokens.iter().enumerate() {
            let idx = (tok as usize) % vocab;
            for d in 0..dim {
                g_emb[idx * dim + d] += (gx[t * dim + d] * self.scaler.scale) as f32;
            }
        }
        let scale_vec = |opt: Option<&[f64]>, n: usize| -> Vec<f32> {
            match opt {
                Some(s) => s.iter().map(|&v| (v * self.scaler.scale) as f32).collect(),
                None => vec![0.0_f32; n],
            }
        };
        let g_norm = scale_vec(gs.get(vnorm), dim);
        let g_dec = scale_vec(gs.get(vdec), dim);
        let g_head = scale_vec(gs.get(vhead), dim * vocab);

        // DDP AllReduce + Post-Reduction Global Finiteness Vote!
        let sync = ddp_allreduce_and_vote_finite(&[g_emb, g_norm, g_dec, g_head], true, comm)?;
        // This step must divide by the same scale that multiplied its gradients.
        // Publish the next scale on overflow or after a successful optimizer step.
        let mut next_scaler = self.scaler.clone();
        let action = next_scaler.observe_step(d_global, sync.global_all_finite);
        if action == AmpStepAction::SkipDueToOverflow {
            self.scaler = next_scaler;
            return Ok(TrainerStepRecord {
                step: self.global_step,
                loss: global_loss,
                grad_norm: f64::INFINITY,
                lr: 0.0,
                skipped_overflow: true,
                zero_denom_bypassed: false,
            });
        }

        // Unscale post-reduction finite gradients
        let inv_scale = (1.0 / self.scaler.scale) as f32;
        let unscale = |mut v: Vec<f32>| -> Vec<f32> {
            for x in &mut v {
                *x *= inv_scale;
            }
            v
        };

        let mut sharded_params = vec![
            ShardedParamGrad {
                param_id: ParamId(0),
                shard_groups: SHARD_AXIS_REPLICATED,
                weight_decay: true,
                master_weights: self.model.emb_table.clone(),
                grads: unscale(sync.synced_grads[0].clone()),
            },
            ShardedParamGrad {
                param_id: ParamId(1),
                shard_groups: SHARD_AXIS_REPLICATED,
                weight_decay: false,
                master_weights: self.model.norm_w.clone(),
                grads: unscale(sync.synced_grads[1].clone()),
            },
            ShardedParamGrad {
                param_id: ParamId(2),
                shard_groups: SHARD_AXIS_REPLICATED,
                weight_decay: false,
                master_weights: self.model.rec_decay.clone(),
                grads: unscale(sync.synced_grads[2].clone()),
            },
            ShardedParamGrad {
                param_id: ParamId(3),
                shard_groups: SHARD_AXIS_REPLICATED,
                weight_decay: true,
                master_weights: self.model.lm_head.clone(),
                grads: unscale(sync.synced_grads[3].clone()),
            },
        ];

        let (grad_norm, _) = clip_grad_norm_orthogonal(
            &mut sharded_params,
            self.config.max_grad_norm,
            &SingleRankAxisReducer,
        )?;
        let sched = CosineWarmupSchedule {
            peak_lr: self.config.peak_lr,
            min_lr: self.config.min_lr,
            warmup_steps: self.config.warmup_steps,
            total_steps: self.config.total_steps,
        };
        let lr = sched.lr_at_step(self.global_step);
        self.optimizer.step(&mut sharded_params, lr)?;
        self.scaler = next_scaler;

        self.model
            .emb_table
            .clone_from(&sharded_params[0].master_weights);
        self.model
            .norm_w
            .clone_from(&sharded_params[1].master_weights);
        self.model
            .rec_decay
            .clone_from(&sharded_params[2].master_weights);
        self.model
            .lm_head
            .clone_from(&sharded_params[3].master_weights);
        self.global_step += 1;
        let _ = self.rng.dropout.next_u64(); // Advance step RNG deterministically

        Ok(TrainerStepRecord {
            step: self.global_step,
            loss: global_loss,
            grad_norm,
            lr,
            skipped_overflow: false,
            zero_denom_bypassed: false,
        })
    }

    #[must_use]
    pub fn to_checkpoint(&self, epoch: u64, sampler_cursor: usize) -> TrainingCheckpoint {
        let mut moments = BTreeMap::new();
        for (&pid, mom) in &self.optimizer.states {
            moments.insert(
                pid,
                ParamMomentState {
                    exp_avg: mom.m.clone(),
                    exp_avg_sq: mom.v.clone(),
                },
            );
        }
        TrainingCheckpoint {
            global_step: self.global_step,
            epoch,
            sampler_cursor,
            loss_scaler_scale: self.scaler.scale,
            loss_scaler_consecutive_finite: self.scaler.consecutive_finite_steps,
            rng_states: TrainingCheckpoint::capture_rng(&self.rng),
            master_weights: self.model.export_weights_map(),
            optimizer: OptimizerStateSnapshot {
                step_count: self.optimizer.step_t,
                moments,
            },
        }
    }

    pub fn restore_from_checkpoint(&mut self, ckpt: &TrainingCheckpoint) {
        self.global_step = ckpt.global_step;
        self.scaler.scale = ckpt.loss_scaler_scale;
        self.scaler.consecutive_finite_steps = ckpt.loss_scaler_consecutive_finite;
        self.rng = ckpt.restore_rng();
        self.model.import_weights_map(&ckpt.master_weights);
        self.optimizer.step_t = ckpt.optimizer.step_count;
        self.optimizer.states.clear();
        for (&pid, mom) in &ckpt.optimizer.moments {
            self.optimizer.states.insert(
                pid,
                AdamWMoments {
                    m: mom.exp_avg.clone(),
                    v: mom.exp_avg_sq.clone(),
                },
            );
        }
    }
}

/// Per-step telemetry produced by [`AutodiffLinearTrainer`].
#[derive(Clone, Debug, PartialEq)]
pub struct AutodiffLinearStepReport {
    pub step: u64,
    pub loss: f64,
    pub grad_norm: f64,
    pub lr: f64,
}

/// End-to-end reverse-mode autodiff linear trainer (`Y = X W + b`, MSE loss) backed by
/// `tensvode_autodiff_core::AutodiffTape` and FP32 master-weight [`AdamWOptimizer`].
#[derive(Clone, Debug)]
pub struct AutodiffLinearTrainer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weights: Vec<f32>, // Row-major [in_dim, out_dim]
    pub bias: Vec<f32>,    // [out_dim]
    pub optimizer: AdamWOptimizer,
    pub mode: AutodiffMode,
    pub global_step: u64,
}

impl AutodiffLinearTrainer {
    pub fn new(
        in_dim: usize,
        out_dim: usize,
        weights: Vec<f32>,
        bias: Vec<f32>,
        adamw_cfg: AdamWConfig,
    ) -> CoreResult<Self> {
        if in_dim == 0 || out_dim == 0 {
            return Err(CoreError::Config(
                "AutodiffLinearTrainer dimensions must be non-zero",
            ));
        }
        if weights.len() != in_dim * out_dim {
            return Err(CoreError::InvalidLayout(
                "AutodiffLinearTrainer weight buffer length must equal in_dim * out_dim",
            ));
        }
        if bias.len() != out_dim {
            return Err(CoreError::InvalidLayout(
                "AutodiffLinearTrainer bias buffer length must equal out_dim",
            ));
        }
        Ok(Self {
            in_dim,
            out_dim,
            weights,
            bias,
            optimizer: AdamWOptimizer::new(adamw_cfg),
            mode: AutodiffMode::RecordReverseTape,
            global_step: 0,
        })
    }

    #[must_use]
    pub const fn mode(&self) -> AutodiffMode {
        self.mode
    }

    pub fn set_mode(&mut self, mode: AutodiffMode) {
        self.mode = mode;
    }

    /// Evaluates MSE loss for `Y = X W + b` in `f64` precision without recording gradients.
    pub fn eval_mse_loss_f64(
        in_dim: usize,
        out_dim: usize,
        weights: &[f64],
        bias: &[f64],
        inputs: &[f64],
        targets: &[f64],
        batch: usize,
    ) -> CoreResult<f64> {
        if batch == 0 || in_dim == 0 || out_dim == 0 {
            return Err(CoreError::Config("batch, in_dim, and out_dim must be >= 1"));
        }
        if weights.len() != in_dim * out_dim || bias.len() != out_dim {
            return Err(CoreError::InvalidLayout("linear parameter shape mismatch"));
        }
        if inputs.len() != batch * in_dim || targets.len() != batch * out_dim {
            return Err(CoreError::InvalidLayout("linear batch shape mismatch"));
        }
        let mut tape = AutodiffTape::new();
        let v_x = tape.leaf(inputs.to_vec(), false);
        let v_w = tape.leaf(weights.to_vec(), false);
        let v_ones = tape.leaf(vec![1.0_f64; batch], false);
        let v_b = tape.leaf(bias.to_vec(), false);
        let v_t = tape.leaf(targets.to_vec(), false);

        let xw = var_matmul(&mut tape, v_x, v_w, batch, in_dim, out_dim)?;
        let b_broad = var_matmul(&mut tape, v_ones, v_b, batch, 1, out_dim)?;
        let pred = var_add(&mut tape, xw, b_broad)?;
        let neg_t = var_scale(&mut tape, v_t, -1.0)?;
        let diff = var_add(&mut tape, pred, neg_t)?;
        let sq = var_mul(&mut tape, diff, diff)?;
        let sum_sq = var_sum_all(&mut tape, sq)?;
        let loss_var = var_scale(&mut tape, sum_sq, 1.0 / ((batch * out_dim) as f64))?;
        Ok(tape.node(loss_var)?.values[0])
    }

    /// Runs forward and reverse-mode autodiff on `AutodiffTape`, returning `(loss, d_weights, d_bias)`.
    pub fn compute_gradients(
        &self,
        inputs: &[f64],
        targets: &[f64],
        batch: usize,
    ) -> CoreResult<(f64, Vec<f64>, Vec<f64>)> {
        if batch == 0 {
            return Err(CoreError::Config("batch size must be >= 1"));
        }
        if inputs.len() != batch * self.in_dim || targets.len() != batch * self.out_dim {
            return Err(CoreError::InvalidLayout(
                "inputs/targets length mismatch for AutodiffLinearTrainer",
            ));
        }

        let record_grad = matches!(self.mode, AutodiffMode::RecordReverseTape);
        let mut tape = AutodiffTape::new();
        let v_x = tape.leaf(inputs.to_vec(), false);
        let v_w = tape.leaf(
            self.weights.iter().map(|&v| f64::from(v)).collect(),
            record_grad,
        );
        let v_ones = tape.leaf(vec![1.0_f64; batch], false);
        let v_b = tape.leaf(
            self.bias.iter().map(|&v| f64::from(v)).collect(),
            record_grad,
        );
        let v_t = tape.leaf(targets.to_vec(), false);

        let xw = var_matmul(&mut tape, v_x, v_w, batch, self.in_dim, self.out_dim)?;
        let b_broad = var_matmul(&mut tape, v_ones, v_b, batch, 1, self.out_dim)?;
        let pred = var_add(&mut tape, xw, b_broad)?;
        let neg_t = var_scale(&mut tape, v_t, -1.0)?;
        let diff = var_add(&mut tape, pred, neg_t)?;
        let sq = var_mul(&mut tape, diff, diff)?;
        let sum_sq = var_sum_all(&mut tape, sq)?;
        let loss_var = var_scale(&mut tape, sum_sq, 1.0 / ((batch * self.out_dim) as f64))?;
        let loss = tape.node(loss_var)?.values[0];

        if !record_grad {
            return Ok((
                loss,
                vec![0.0_f64; self.weights.len()],
                vec![0.0_f64; self.bias.len()],
            ));
        }

        let grads = backward(&tape, loss_var)?;
        let g_w = grads
            .get(v_w)
            .map(<[f64]>::to_vec)
            .unwrap_or_else(|| vec![0.0_f64; self.weights.len()]);
        let g_b = grads
            .get(v_b)
            .map(<[f64]>::to_vec)
            .unwrap_or_else(|| vec![0.0_f64; self.bias.len()]);
        Ok((loss, g_w, g_b))
    }

    /// Executes one forward -> backward -> AdamW parameter update step.
    pub fn train_step(
        &mut self,
        inputs: &[f64],
        targets: &[f64],
        batch: usize,
        lr: f64,
    ) -> CoreResult<AutodiffLinearStepReport> {
        if !matches!(self.mode, AutodiffMode::RecordReverseTape) {
            return Err(CoreError::Config(
                "train_step requires AutodiffMode::RecordReverseTape",
            ));
        }
        if !lr.is_finite() || lr <= 0.0 {
            return Err(CoreError::Config("learning rate must be finite and > 0"));
        }
        let (loss, g_w, g_b) = self.compute_gradients(inputs, targets, batch)?;
        let grad_norm_sq: f64 = g_w.iter().chain(g_b.iter()).map(|&v| v * v).sum();
        let grad_norm = grad_norm_sq.sqrt();

        let mut sharded_params = vec![
            ShardedParamGrad {
                param_id: ParamId(0),
                shard_groups: SHARD_AXIS_REPLICATED,
                weight_decay: true,
                master_weights: self.weights.clone(),
                grads: g_w.iter().map(|&v| v as f32).collect(),
            },
            ShardedParamGrad {
                param_id: ParamId(1),
                shard_groups: SHARD_AXIS_REPLICATED,
                weight_decay: false,
                master_weights: self.bias.clone(),
                grads: g_b.iter().map(|&v| v as f32).collect(),
            },
        ];

        self.optimizer.step(&mut sharded_params, lr)?;
        self.weights.clone_from(&sharded_params[0].master_weights);
        self.bias.clone_from(&sharded_params[1].master_weights);
        self.global_step += 1;

        Ok(AutodiffLinearStepReport {
            step: self.global_step,
            loss,
            grad_norm,
            lr,
        })
    }

    /// Executes `steps` sequential autodiff training steps on the given batch.
    pub fn run_steps(
        &mut self,
        inputs: &[f64],
        targets: &[f64],
        batch: usize,
        steps: usize,
        lr: f64,
    ) -> CoreResult<Vec<AutodiffLinearStepReport>> {
        let mut history = Vec::with_capacity(steps);
        for _ in 0..steps {
            history.push(self.train_step(inputs, targets, batch, lr)?);
        }
        Ok(history)
    }
}

/// Convenience driver executing multi-step autodiff training with [`AutodiffLinearTrainer`].
pub fn run_autodiff_training_steps(
    trainer: &mut AutodiffLinearTrainer,
    inputs: &[f64],
    targets: &[f64],
    batch: usize,
    steps: usize,
    lr: f64,
) -> CoreResult<Vec<AutodiffLinearStepReport>> {
    trainer.run_steps(inputs, targets, batch, steps, lr)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_distributed_core::SingleProcessComm;

    #[test]
    fn growth_boundary_preserves_unscaled_gradient_and_resume() {
        let cfg = TrainerConfig {
            total_steps: 256,
            warmup_steps: 2,
            peak_lr: 1e-3,
            min_lr: 1e-4,
            max_grad_norm: 1e6,
            ..TrainerConfig::default()
        };
        let make = || HybridTrainerDriver::new(cfg.clone(), 16, 8, 0);
        let x = [1_u32, 4, 2, 7, 3, 5];
        let y = [Some(4), Some(2), Some(7), Some(3), Some(5), Some(1)];
        let mut running = make();
        for _ in 0..199 {
            running.run_step(&x, &y, &SingleProcessComm).unwrap();
        }
        let snap = running.to_checkpoint(0, 199);
        let mut resumed = make();
        resumed.restore_from_checkpoint(&snap);
        let mut control = make();
        control.restore_from_checkpoint(&snap);
        control.scaler.growth_interval = 201;
        let before = running.scaler.scale;
        for step in [200, 201] {
            let a = running.run_step(&x, &y, &SingleProcessComm).unwrap();
            let b = resumed.run_step(&x, &y, &SingleProcessComm).unwrap();
            let c = control.run_step(&x, &y, &SingleProcessComm).unwrap();
            assert_eq!(a.step, step);
            assert!(a.grad_norm > 0.0 && a.grad_norm.is_finite());
            assert_eq!(a.grad_norm, b.grad_norm);
            assert_eq!(a.grad_norm, c.grad_norm);
            assert_eq!(
                running.model.export_weights_map(),
                resumed.model.export_weights_map()
            );
            assert_eq!(
                running.model.export_weights_map(),
                control.model.export_weights_map()
            );
            assert_eq!(running.scaler.scale, 2.0 * before);
            assert_eq!(
                control.scaler.scale,
                if step == 200 { before } else { 2.0 * before }
            );
        }
    }

    #[test]
    fn continuous_20_steps_loss_converges_and_n_plus_10_resume_is_byte_exact() {
        let cfg = TrainerConfig {
            total_steps: 30,
            warmup_steps: 2,
            peak_lr: 2e-2,
            min_lr: 2e-3,
            ..TrainerConfig::default()
        };
        let tokens = [1_u32, 4, 2, 7, 3, 5];
        let targets = [Some(4), Some(2), Some(7), Some(3), Some(5), Some(1)];

        // Run A: uninterrupted 20 steps, saving checkpoint at step N = 10
        let mut driver_a = HybridTrainerDriver::new(cfg.clone(), 16, 8, 0);
        let mut first_loss = 0.0;
        let mut ckpt_at_10 = None;
        let mut final_loss_a = 0.0;

        for s in 0..20 {
            let rec = driver_a
                .run_step(&tokens, &targets, &SingleProcessComm)
                .unwrap();
            if s == 0 {
                first_loss = rec.loss;
            }
            if s == 9 {
                ckpt_at_10 = Some(driver_a.to_checkpoint(0, 10));
            }
            if s == 19 {
                final_loss_a = rec.loss;
            }
        }
        assert!(
            final_loss_a < first_loss,
            "expected training loss to decrease: {first_loss} -> {final_loss_a}"
        );

        // Save checkpoint N=10 to disk and reload in fresh driver B, then run 10 more steps (N+10 = 20)!
        let dir = std::env::temp_dir().join(format!("tv_ckpt_n10_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let ckpt_path = dir.join("step_10.ckpt");
        ckpt_at_10.unwrap().save_atomic(&ckpt_path).unwrap();

        let loaded = TrainingCheckpoint::load_readonly(&ckpt_path).unwrap();
        let mut driver_b = HybridTrainerDriver::new(cfg, 16, 8, 0);
        driver_b.restore_from_checkpoint(&loaded);

        let mut final_loss_b = 0.0;
        for s in 10..20 {
            let rec = driver_b
                .run_step(&tokens, &targets, &SingleProcessComm)
                .unwrap();
            if s == 19 {
                final_loss_b = rec.loss;
            }
        }
        let _ = std::fs::remove_dir_all(&dir);

        // Byte-exact FP32 weight, optimizer moment, RNG state, and step-20 loss equality!
        assert_eq!(final_loss_a.to_bits(), final_loss_b.to_bits());
        assert_eq!(
            driver_a.model.export_weights_map(),
            driver_b.model.export_weights_map()
        );
        assert_eq!(driver_a.optimizer.states, driver_b.optimizer.states);
        assert_eq!(
            TrainingCheckpoint::capture_rng(&driver_a.rng),
            TrainingCheckpoint::capture_rng(&driver_b.rng)
        );
    }

    #[test]
    fn autodiff_linear_trainer_decreases_loss_monotonically_and_matches_finite_differences() {
        let in_dim = 3;
        let out_dim = 2;
        let batch = 4;
        let inputs = vec![
            1.0_f64, -0.5, 0.25, // row 0
            -0.75, 1.2, 0.5, // row 1
            0.3, 0.8, -1.1, // row 2
            -0.2, -0.9, 0.6, // row 3
        ];
        // Ground-truth linear mapping Y = X * W_true + b_true
        let w_true = [0.8_f64, -0.4, -0.6, 1.1, 0.5, 0.7];
        let b_true = [0.25_f64, -0.35];
        let mut targets = vec![0.0_f64; batch * out_dim];
        for r in 0..batch {
            for c in 0..out_dim {
                let mut sum = b_true[c];
                for k in 0..in_dim {
                    sum += inputs[r * in_dim + k] * w_true[k * out_dim + c];
                }
                targets[r * out_dim + c] = sum;
            }
        }

        let init_w = vec![0.1_f32, -0.2, 0.05, 0.15, -0.1, 0.2];
        let init_b = vec![0.0_f32, 0.0];
        let mut trainer = AutodiffLinearTrainer::new(
            in_dim,
            out_dim,
            init_w.clone(),
            init_b.clone(),
            AdamWConfig {
                weight_decay: 0.0,
                ..AdamWConfig::default()
            },
        )
        .unwrap();

        // 1. Verify analytical reverse-mode gradients against central finite differences (< 1e-3).
        let (loss0, grad_w, grad_b) = trainer.compute_gradients(&inputs, &targets, batch).unwrap();
        let w_f64: Vec<f64> = init_w.iter().map(|&v| f64::from(v)).collect();
        let b_f64: Vec<f64> = init_b.iter().map(|&v| f64::from(v)).collect();
        let eval_loss0 = AutodiffLinearTrainer::eval_mse_loss_f64(
            in_dim, out_dim, &w_f64, &b_f64, &inputs, &targets, batch,
        )
        .unwrap();
        assert!((loss0 - eval_loss0).abs() < 1e-12);

        let eps = 1e-5_f64;
        for i in 0..w_f64.len() {
            let mut wp = w_f64.clone();
            let mut wm = w_f64.clone();
            wp[i] += eps;
            wm[i] -= eps;
            let lp = AutodiffLinearTrainer::eval_mse_loss_f64(
                in_dim, out_dim, &wp, &b_f64, &inputs, &targets, batch,
            )
            .unwrap();
            let lm = AutodiffLinearTrainer::eval_mse_loss_f64(
                in_dim, out_dim, &wm, &b_f64, &inputs, &targets, batch,
            )
            .unwrap();
            let num_grad = (lp - lm) / (2.0 * eps);
            assert!(
                (grad_w[i] - num_grad).abs() < 1e-3,
                "weight grad[{i}] mismatch: analytical={} numerical={}",
                grad_w[i],
                num_grad
            );
        }
        for i in 0..b_f64.len() {
            let mut bp = b_f64.clone();
            let mut bm = b_f64.clone();
            bp[i] += eps;
            bm[i] -= eps;
            let lp = AutodiffLinearTrainer::eval_mse_loss_f64(
                in_dim, out_dim, &w_f64, &bp, &inputs, &targets, batch,
            )
            .unwrap();
            let lm = AutodiffLinearTrainer::eval_mse_loss_f64(
                in_dim, out_dim, &w_f64, &bm, &inputs, &targets, batch,
            )
            .unwrap();
            let num_grad = (lp - lm) / (2.0 * eps);
            assert!(
                (grad_b[i] - num_grad).abs() < 1e-3,
                "bias grad[{i}] mismatch: analytical={} numerical={}",
                grad_b[i],
                num_grad
            );
        }

        // 2. Verify multi-step training decreases loss strictly monotonically.
        let reports =
            run_autodiff_training_steps(&mut trainer, &inputs, &targets, batch, 15, 5e-2).unwrap();
        assert_eq!(reports.len(), 15);
        for idx in 1..reports.len() {
            assert!(
                reports[idx].loss < reports[idx - 1].loss,
                "expected strictly decreasing loss at step {}: {} -> {}",
                idx,
                reports[idx - 1].loss,
                reports[idx].loss
            );
        }
        assert!(reports[14].loss < reports[0].loss * 0.5);
    }
}

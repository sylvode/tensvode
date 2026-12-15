//! Transactional AMP step executor and active-step per-parameter AdamW optimizer (`A4.04`):
//! - Tracks hit parameters via a per-step active bitmap merged across DDP ranks.
//! - Guarantees unhit and frozen parameters receive ZERO weight decay, ZERO Adam moment updates,
//!   and ZERO active-step advancement.
//! - Freezes step scale & RNG prior to forward/backward so scale-growth boundaries (step 200)
//!   always unscale with the exact scale that multiplied the step's gradients.
//! - On overflow or empty batch (`D_global == 0`), keeps weights and moments bit-identical.

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_distributed_core::CollectiveCommunicator;
use tensvode_distributed_ddp::ddp_allreduce_and_vote_finite;
use tensvode_optimizer_adamw::{AdamWConfig, AdamWMoments};
use tensvode_optimizer_clip::{SingleRankAxisReducer, clip_grad_norm_orthogonal};
use tensvode_optimizer_core::{SHARD_AXIS_REPLICATED, ShardedParamGrad};
use tensvode_trainer_amp::{AmpStepAction, DynamicLossScaler};
use tensvode_trainer_rng::TrainerRngSuite;

/// Deterministic 64-bit IEEE-754 bit-exact digest helper for frozen-drift checks.
fn bits_digest_f32(vals: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &v in vals {
        for b in v.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Bitmap tracker recording which parameters were genuinely hit in the current step
/// (distinguished from zero-gradient unhit slots), merged across ranks, with per-parameter
/// active step counters and frozen-parameter drift guards (`A4.04`).
#[derive(Clone, Debug, Default)]
pub struct PerParamActiveTracker {
    param_order: Vec<ParamId>,
    local_hits: BTreeMap<ParamId, bool>,
    frozen_weight_digests: BTreeMap<ParamId, u64>,
    frozen_moment_digests: BTreeMap<ParamId, Option<(u64, u64)>>,
    active_steps: BTreeMap<ParamId, u64>,
}

impl PerParamActiveTracker {
    #[must_use]
    pub fn new(param_ids: &[ParamId]) -> Self {
        let mut local_hits = BTreeMap::new();
        let mut active_steps = BTreeMap::new();
        for &pid in param_ids {
            local_hits.insert(pid, false);
            active_steps.insert(pid, 0);
        }
        Self {
            param_order: param_ids.to_vec(),
            local_hits,
            frozen_weight_digests: BTreeMap::new(),
            frozen_moment_digests: BTreeMap::new(),
            active_steps,
        }
    }

    pub fn begin_step(&mut self) {
        for hit in self.local_hits.values_mut() {
            *hit = false;
        }
    }

    /// Marks `pid` as genuinely hit in this step's forward/backward pass.
    pub fn mark_hit(&mut self, pid: ParamId) -> CoreResult<()> {
        let slot = self
            .local_hits
            .get_mut(&pid)
            .ok_or(CoreError::InvalidLayout(
                "unregistered ParamId in PerParamActiveTracker",
            ))?;
        *slot = true;
        Ok(())
    }

    /// Freezes `pid` and snapshots exact bit digests of its weights and optional Adam moments.
    pub fn mark_frozen(
        &mut self,
        pid: ParamId,
        weights: &[f32],
        moments: Option<&AdamWMoments>,
    ) -> CoreResult<()> {
        if !self.local_hits.contains_key(&pid) {
            return Err(CoreError::InvalidLayout(
                "cannot freeze unregistered ParamId",
            ));
        }
        self.frozen_weight_digests
            .insert(pid, bits_digest_f32(weights));
        self.frozen_moment_digests.insert(
            pid,
            moments.map(|m| (bits_digest_f32(&m.m), bits_digest_f32(&m.v))),
        );
        Ok(())
    }

    pub fn unfreeze(&mut self, pid: ParamId) {
        self.frozen_weight_digests.remove(&pid);
        self.frozen_moment_digests.remove(&pid);
    }

    #[must_use]
    pub fn is_frozen(&self, pid: ParamId) -> bool {
        self.frozen_weight_digests.contains_key(&pid)
    }

    #[must_use]
    pub fn active_step(&self, pid: ParamId) -> u64 {
        self.active_steps.get(&pid).copied().unwrap_or(0)
    }

    #[must_use]
    pub fn active_steps_map(&self) -> &BTreeMap<ParamId, u64> {
        &self.active_steps
    }

    pub fn restore_active_steps(&mut self, map: BTreeMap<ParamId, u64>) {
        self.active_steps = map;
    }

    /// Merges the per-step local hit bitmap across all cooperating ranks via `AllReduce`.
    /// Returns the global set of hit, non-frozen `ParamId`s eligible for optimizer update.
    pub fn merge_active_across_ranks(
        &self,
        comm: &dyn CollectiveCommunicator,
    ) -> CoreResult<BTreeSet<ParamId>> {
        let local_bits: Vec<f32> = self
            .param_order
            .iter()
            .map(|pid| {
                if self.local_hits.get(pid).copied().unwrap_or(false) {
                    1.0_f32
                } else {
                    0.0_f32
                }
            })
            .collect();
        let merged = comm.all_reduce_sum_f32(&local_bits)?;
        let mut active = BTreeSet::new();
        for (&pid, &hits) in self.param_order.iter().zip(&merged) {
            if hits > 0.0 && !self.is_frozen(pid) {
                active.insert(pid);
            }
        }
        Ok(active)
    }

    /// Advances active step counters ONLY for parameters in `committed_active`.
    pub fn advance_active_steps(&mut self, committed_active: &BTreeSet<ParamId>) {
        for &pid in committed_active {
            *self.active_steps.entry(pid).or_insert(0) += 1;
        }
    }

    /// Verifies every frozen parameter's weights and moments remain bit-for-bit identical.
    pub fn verify_no_frozen_drift(
        &self,
        weights: &BTreeMap<ParamId, Vec<f32>>,
        moments: &BTreeMap<ParamId, AdamWMoments>,
    ) -> CoreResult<()> {
        for (&pid, &expected_w) in &self.frozen_weight_digests {
            let cur_w = weights.get(&pid).ok_or(CoreError::NumericalFault(
                "frozen parameter missing from weights table",
            ))?;
            if bits_digest_f32(cur_w) != expected_w {
                return Err(CoreError::NumericalFault(
                    "frozen parameter weight drift detected",
                ));
            }
            let expected_m = self.frozen_moment_digests.get(&pid).copied().flatten();
            let actual_m = moments
                .get(&pid)
                .map(|m| (bits_digest_f32(&m.m), bits_digest_f32(&m.v)));
            if actual_m != expected_m {
                return Err(CoreError::NumericalFault(
                    "frozen parameter optimizer moment drift detected",
                ));
            }
        }
        Ok(())
    }
}

/// Active-step decoupled AdamW optimizer (`A4.04`):
/// updates ONLY globally active, non-frozen parameters using each parameter's own `active_step`
/// for bias correction. Unhit parameters suffer ZERO weight decay and ZERO moment changes!
#[derive(Clone, Debug)]
pub struct ActiveStepAdamW {
    pub config: AdamWConfig,
    pub moments: BTreeMap<ParamId, AdamWMoments>,
}

impl ActiveStepAdamW {
    #[must_use]
    pub fn new(config: AdamWConfig) -> Self {
        Self {
            config,
            moments: BTreeMap::new(),
        }
    }

    /// Commits one decoupled AdamW step for `active_params` ONLY, using `tracker.active_step(pid) + 1`.
    pub fn commit_active_step(
        &mut self,
        params: &mut BTreeMap<ParamId, Vec<f32>>,
        grads: &BTreeMap<ParamId, Vec<f32>>,
        weight_decay_flags: &BTreeMap<ParamId, bool>,
        active_set: &BTreeSet<ParamId>,
        tracker: &mut PerParamActiveTracker,
        lr: f64,
    ) -> CoreResult<usize> {
        if !lr.is_finite() || lr <= 0.0 {
            return Err(CoreError::Config("ActiveStepAdamW lr must be finite > 0"));
        }
        // Pre-check frozen drift and finiteness of ALL active grads before ANY mutation!
        tracker.verify_no_frozen_drift(params, &self.moments)?;
        for &pid in active_set {
            if tracker.is_frozen(pid) {
                return Err(CoreError::NumericalFault(
                    "refusing optimizer commit on frozen parameter",
                ));
            }
            let w = params
                .get(&pid)
                .ok_or(CoreError::InvalidLayout("missing active parameter weight"))?;
            let g = grads
                .get(&pid)
                .ok_or(CoreError::InvalidLayout("missing active parameter grad"))?;
            if w.len() != g.len() {
                return Err(CoreError::InvalidLayout(
                    "active weight/grad length mismatch",
                ));
            }
            if g.iter().any(|x| !x.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "non-finite gradient reached ActiveStepAdamW commit",
                ));
            }
        }

        let b1 = self.config.beta1;
        let b2 = self.config.beta2;
        let mut committed = 0_usize;

        for &pid in active_set {
            let next_t = tracker.active_step(pid) + 1;
            let t_i32 = i32::try_from(next_t).unwrap_or(i32::MAX);
            let bias_corr1 = 1.0 - b1.powi(t_i32);
            let bias_corr2 = 1.0 - b2.powi(t_i32);
            let apply_wd = weight_decay_flags.get(&pid).copied().unwrap_or(true);

            let w = params
                .get_mut(&pid)
                .ok_or(CoreError::InvalidLayout("missing active weight"))?;
            let g = grads
                .get(&pid)
                .ok_or(CoreError::InvalidLayout("missing active grad"))?;
            let st = self.moments.entry(pid).or_insert_with(|| AdamWMoments {
                m: vec![0.0_f32; w.len()],
                v: vec![0.0_f32; w.len()],
            });
            for i in 0..w.len() {
                let gv = f64::from(g[i]);
                let wv = f64::from(w[i]);
                let m_new = b1 * f64::from(st.m[i]) + (1.0 - b1) * gv;
                let v_new = b2 * f64::from(st.v[i]) + (1.0 - b2) * gv * gv;
                st.m[i] = m_new as f32;
                st.v[i] = v_new as f32;
                let m_hat = m_new / bias_corr1;
                let v_hat = v_new / bias_corr2;
                let decayed = if apply_wd {
                    wv * (1.0 - lr * self.config.weight_decay)
                } else {
                    wv
                };
                w[i] = (decayed - lr * m_hat / (v_hat.sqrt() + self.config.eps)) as f32;
            }
            committed += 1;
        }

        tracker.advance_active_steps(active_set);
        tracker.verify_no_frozen_drift(params, &self.moments)?;
        Ok(committed)
    }
}

/// Receipt emitted by [`execute_amp_step_transaction`].
#[derive(Clone, Debug, PartialEq)]
pub struct AmpTxnStepOutcome {
    pub action: AmpStepAction,
    pub step_after: u64,
    pub frozen_step_scale: f64,
    pub published_next_scale: f64,
    pub global_valid_denom: usize,
    pub clipped_grad_norm: f64,
    pub updated_param_ids: Vec<ParamId>,
}

/// Full transactional AMP step (`A4.04`):
/// freeze step scale & RNG -> check global valid denom -> merge active bitmap ->
/// allreduce + global finite vote -> unscale with step's FROZEN scale -> clip once ->
/// commit active trainable groups once -> publish next scale/cursor/step.
/// On overflow: drop grads, backoff scale, keep params & moments bit-identical!
/// On `D_global == 0`: keep params, moments, active steps, scaler, cursor, and step untouched!
#[allow(clippy::too_many_arguments)]
pub fn execute_amp_step_transaction(
    local_valid_denom: usize,
    raw_unscaled_grads: &BTreeMap<ParamId, Vec<f32>>,
    params: &mut BTreeMap<ParamId, Vec<f32>>,
    weight_decay_flags: &BTreeMap<ParamId, bool>,
    optimizer: &mut ActiveStepAdamW,
    tracker: &mut PerParamActiveTracker,
    scaler: &mut DynamicLossScaler,
    rng: &mut TrainerRngSuite,
    global_step: &mut u64,
    sampler_cursor: &mut usize,
    next_cursor: usize,
    lr: f64,
    max_grad_norm: f64,
    comm: &dyn CollectiveCommunicator,
) -> CoreResult<AmpTxnStepOutcome> {
    // 1. Freeze this step's scale & RNG before any work; verify frozen params untouched at entry!
    let frozen_scale = scaler.scale;
    let mut staged_rng = rng.clone();
    tracker.verify_no_frozen_drift(params, &optimizer.moments)?;

    // 2. Global valid denominator check.
    let d_global = comm.all_reduce_sum_f64(&[local_valid_denom as f64])?[0].round() as usize;
    if d_global == 0 {
        // Zero-denominator bypass: ZERO mutations to scaler, params, moments, step, cursor, RNG!
        return Ok(AmpTxnStepOutcome {
            action: AmpStepAction::ZeroDenominatorBypass,
            step_after: *global_step,
            frozen_step_scale: frozen_scale,
            published_next_scale: scaler.scale,
            global_valid_denom: 0,
            clipped_grad_norm: 0.0,
            updated_param_ids: Vec::new(),
        });
    }

    // 3. Merge per-parameter active bitmap across ranks.
    let active_set = tracker.merge_active_across_ranks(comm)?;
    let ordered_ids: Vec<ParamId> = params.keys().copied().collect();

    // 4. Scale local gradients by frozen_scale and run AllReduce + global post-reduction finite vote.
    let mut scaled_local: Vec<Vec<f32>> = Vec::with_capacity(ordered_ids.len());
    for &pid in &ordered_ids {
        let len = params[&pid].len();
        if active_set.contains(&pid) {
            let g = raw_unscaled_grads
                .get(&pid)
                .ok_or(CoreError::InvalidLayout("missing grad for active ParamId"))?;
            if g.len() != len {
                return Err(CoreError::InvalidLayout("grad len mismatch in AMP txn"));
            }
            scaled_local.push(
                g.iter()
                    .map(|&v| (f64::from(v) * frozen_scale) as f32)
                    .collect(),
            );
        } else {
            scaled_local.push(vec![0.0_f32; len]);
        }
    }

    let sync = ddp_allreduce_and_vote_finite(&scaled_local, true, comm)?;
    let mut next_scaler = scaler.clone();
    let action = next_scaler.observe_step(d_global, sync.global_all_finite);

    if action == AmpStepAction::SkipDueToOverflow {
        // Overflow: drop grads, publish backoff scale ONLY; keep params, moments, active steps, step, cursor identical!
        *scaler = next_scaler;
        return Ok(AmpTxnStepOutcome {
            action: AmpStepAction::SkipDueToOverflow,
            step_after: *global_step,
            frozen_step_scale: frozen_scale,
            published_next_scale: scaler.scale,
            global_valid_denom: d_global,
            clipped_grad_norm: f64::INFINITY,
            updated_param_ids: Vec::new(),
        });
    }

    // 5. Unscale with THIS STEP'S frozen_scale (NEVER next_scaler.scale — preserves step-200 parity!).
    let inv_frozen = 1.0 / frozen_scale;
    let mut active_sharded = Vec::new();
    for (idx, &pid) in ordered_ids.iter().enumerate() {
        if !active_set.contains(&pid) {
            continue;
        }
        let unscaled: Vec<f32> = sync.synced_grads[idx]
            .iter()
            .map(|&v| (f64::from(v) * inv_frozen) as f32)
            .collect();
        active_sharded.push(ShardedParamGrad {
            param_id: pid,
            shard_groups: SHARD_AXIS_REPLICATED,
            weight_decay: weight_decay_flags.get(&pid).copied().unwrap_or(true),
            master_weights: params[&pid].clone(),
            grads: unscaled,
        });
    }

    // 6. Clip once across active trainable groups.
    let (grad_norm, _) = if active_sharded.is_empty() {
        (0.0, 1.0)
    } else {
        clip_grad_norm_orthogonal(&mut active_sharded, max_grad_norm, &SingleRankAxisReducer)?
    };
    let clipped_map: BTreeMap<ParamId, Vec<f32>> = active_sharded
        .into_iter()
        .map(|s| (s.param_id, s.grads))
        .collect();

    // 7. Commit active trainable groups once (unhit & frozen untouched!).
    optimizer.commit_active_step(
        params,
        &clipped_map,
        weight_decay_flags,
        &active_set,
        tracker,
        lr,
    )?;

    // 8. Publish next scaler, step, cursor, and stepped RNG atomically at end of transaction.
    let _ = staged_rng.dropout.next_u64();
    *scaler = next_scaler;
    *rng = staged_rng;
    *global_step += 1;
    *sampler_cursor = next_cursor;

    Ok(AmpTxnStepOutcome {
        action: AmpStepAction::CommitOptimizerStep,
        step_after: *global_step,
        frozen_step_scale: frozen_scale,
        published_next_scale: scaler.scale,
        global_valid_denom: d_global,
        clipped_grad_norm: grad_norm,
        updated_param_ids: active_set.into_iter().collect(),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_distributed_core::SingleProcessComm;

    #[test]
    fn t_a4_04_pos() {
        let p_active = ParamId(1);
        let p_unhit = ParamId(2);
        let p_frozen = ParamId(3);

        let init_params = BTreeMap::from([
            (p_active, vec![0.5_f32, -0.4, 0.8, -0.2]),
            (p_unhit, vec![1.25_f32, -0.75, 0.5, 2.0]),
            (p_frozen, vec![-0.3_f32, 0.9, -0.6, 0.4]),
        ]);
        let wd_flags = BTreeMap::from([(p_active, true), (p_unhit, true), (p_frozen, true)]);
        let grads = BTreeMap::from([(p_active, vec![0.12_f32, -0.08, 0.05, -0.15])]);

        let make_state = |growth_interval: u64| {
            let params = init_params.clone();
            let opt = ActiveStepAdamW::new(AdamWConfig {
                weight_decay: 0.1, // high WD to prove unhit expert gets ZERO decay!
                ..AdamWConfig::default()
            });
            let mut tracker = PerParamActiveTracker::new(&[p_active, p_unhit, p_frozen]);
            tracker
                .mark_frozen(p_frozen, &params[&p_frozen], None)
                .unwrap();
            let scaler = DynamicLossScaler {
                scale: 65_536.0,
                growth_interval,
                consecutive_finite_steps: 199, // Next finite step is step 200 growth boundary!
                ..DynamicLossScaler::default()
            };
            (
                params,
                opt,
                tracker,
                scaler,
                TrainerRngSuite::new(77, 0),
                199_u64,
                199_usize,
            )
        };

        // Branch A: grows scale at step 200; Branch B: delayed growth control (interval = 201).
        let (mut pa, mut opt_a, mut tr_a, mut sc_a, mut rng_a, mut st_a, mut cur_a) =
            make_state(200);
        let (mut pb, mut opt_b, mut tr_b, mut sc_b, mut rng_b, mut st_b, mut cur_b) =
            make_state(201);

        tr_a.begin_step();
        tr_a.mark_hit(p_active).unwrap();
        tr_b.begin_step();
        tr_b.mark_hit(p_active).unwrap();

        let out_a = execute_amp_step_transaction(
            16,
            &grads,
            &mut pa,
            &wd_flags,
            &mut opt_a,
            &mut tr_a,
            &mut sc_a,
            &mut rng_a,
            &mut st_a,
            &mut cur_a,
            200,
            1e-2,
            100.0,
            &SingleProcessComm,
        )
        .unwrap();
        let out_b = execute_amp_step_transaction(
            16,
            &grads,
            &mut pb,
            &wd_flags,
            &mut opt_b,
            &mut tr_b,
            &mut sc_b,
            &mut rng_b,
            &mut st_b,
            &mut cur_b,
            200,
            1e-2,
            100.0,
            &SingleProcessComm,
        )
        .unwrap();

        // Exact step-200 norm & weight parity between growing branch and delayed-growth control!
        assert_eq!(out_a.action, AmpStepAction::CommitOptimizerStep);
        assert_eq!(
            out_a.clipped_grad_norm.to_bits(),
            out_b.clipped_grad_norm.to_bits()
        );
        assert_eq!(pa, pb);
        assert_eq!(out_a.published_next_scale, 131_072.0);
        assert_eq!(out_b.published_next_scale, 65_536.0);

        // Unhit expert has ZERO weight decay, ZERO Adam m/v state, active_step == 0!
        assert_eq!(
            pa[&p_unhit].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            init_params[&p_unhit]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert!(!opt_a.moments.contains_key(&p_unhit));
        assert_eq!(tr_a.active_step(p_unhit), 0);
        assert_eq!(tr_a.active_step(p_active), 1);
        assert_eq!(tr_a.active_step(p_frozen), 0);
        assert_eq!(pa[&p_frozen], init_params[&p_frozen]);
    }

    #[test]
    fn t_a4_04_neg() {
        let p_active = ParamId(1);
        let p_frozen = ParamId(2);
        let orig_params = BTreeMap::from([
            (p_active, vec![0.5_f32, -0.4, 0.8, -0.2]),
            (p_frozen, vec![1.0_f32, 2.0, 3.0, 4.0]),
        ]);
        let wd_flags = BTreeMap::from([(p_active, true), (p_frozen, true)]);
        let mut params = orig_params.clone();
        let mut opt = ActiveStepAdamW::new(AdamWConfig::default());
        let mut tracker = PerParamActiveTracker::new(&[p_active, p_frozen]);
        tracker
            .mark_frozen(p_frozen, &params[&p_frozen], None)
            .unwrap();
        let mut scaler = DynamicLossScaler::default();
        let mut rng = TrainerRngSuite::new(9, 0);
        let mut step = 10_u64;
        let mut cursor = 40_usize;

        // 1. Overflow / NaN gradient backs off scaler while leaving params, moments, step bit-identical!
        tracker.begin_step();
        tracker.mark_hit(p_active).unwrap();
        let nan_grads = BTreeMap::from([(p_active, vec![f32::NAN, 0.1, 0.2, 0.3])]);
        let ovf = execute_amp_step_transaction(
            8,
            &nan_grads,
            &mut params,
            &wd_flags,
            &mut opt,
            &mut tracker,
            &mut scaler,
            &mut rng,
            &mut step,
            &mut cursor,
            44,
            1e-2,
            1.0,
            &SingleProcessComm,
        )
        .unwrap();
        assert_eq!(ovf.action, AmpStepAction::SkipDueToOverflow);
        assert_eq!(scaler.scale, 32_768.0);
        assert_eq!(params, orig_params);
        assert!(opt.moments.is_empty());
        assert_eq!(step, 10);
        assert_eq!(cursor, 40);
        assert_eq!(tracker.active_step(p_active), 0);

        // 2. Empty batch (D_global == 0) leaves scaler, step, cursor, params, moments completely unchanged!
        let scale_before_empty = scaler.scale;
        let good_grads = BTreeMap::from([(p_active, vec![0.1_f32; 4])]);
        let empty = execute_amp_step_transaction(
            0,
            &good_grads,
            &mut params,
            &wd_flags,
            &mut opt,
            &mut tracker,
            &mut scaler,
            &mut rng,
            &mut step,
            &mut cursor,
            48,
            1e-2,
            1.0,
            &SingleProcessComm,
        )
        .unwrap();
        assert_eq!(empty.action, AmpStepAction::ZeroDenominatorBypass);
        assert_eq!(scaler.scale, scale_before_empty);
        assert_eq!(params, orig_params);
        assert_eq!(step, 10);
        assert_eq!(cursor, 40);

        // 3. Frozen parameter drift is immediately blocked!
        params.get_mut(&p_frozen).unwrap()[0] += 1e-5;
        assert!(
            execute_amp_step_transaction(
                8,
                &good_grads,
                &mut params,
                &wd_flags,
                &mut opt,
                &mut tracker,
                &mut scaler,
                &mut rng,
                &mut step,
                &mut cursor,
                48,
                1e-2,
                1.0,
                &SingleProcessComm,
            )
            .is_err()
        );
    }
}

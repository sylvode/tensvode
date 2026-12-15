//! Strict Inkling-2 Fixed-Depth & VarLoop state binding, cold-replay depth transitions,
//! and atomic tap-overflow rollback (`A1.09`, `C03`, `C04`, `S11`).
//!
//! Unifies execution onto [`LoopExecutionSchedule`] / [`LoopDepthPolicy`], keys EVERY KV,
//! SWA, and short-conv slot by `(physical_layer, pass, state_kind, depth_cfg)` via
//! [`LoopStateSlotKey`] (preventing S11 visit-index aliasing across depths/layers), executes
//! isolated cold prefix replay on legal VarLoop depth switches, and rolls back KV + collector
//! state atomically on tap budget overflow while returning step-delta tensors only.

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_model_config::loop_models::{
    LoopDepthPolicy, LoopExecutionSchedule, LoopStateKind, LoopStateSlotKey,
};
use tensvode_model_ir::ObservedTensor;

use crate::inkling2_tap::Inkling2HostTapCollector;
use crate::inkling2_varloop::{Inkling2VarLoopConfig, Inkling2VarLoopRuntime, VarLoopStepOutput};

/// Result of one strictly validated Inkling-2 step including step-delta observed tensors ONLY
/// (never cumulative tensors leaked from earlier steps).
#[derive(Clone, Debug)]
pub struct Inkling2StrictStepOutput {
    pub step: VarLoopStepOutput,
    pub observed_step_delta: Vec<ObservedTensor>,
    pub state_fingerprint: String,
    pub depth_cfg: usize,
}

/// Receipt emitted by [`Inkling2StrictSession::switch_depth_with_cold_replay`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Inkling2ColdReplayReceipt {
    pub old_depth: usize,
    pub new_depth: usize,
    pub replayed_tokens: usize,
    pub replay_epoch: u64,
    pub state_fingerprint: String,
}

/// Session-locked strict Inkling-2 runtime enforcing [`LoopDepthPolicy`], collision-free
/// [`LoopStateSlotKey`] slot binding, isolated cold replay on depth switches, and atomic
/// tap-overflow rollback.
#[derive(Clone, Debug)]
pub struct Inkling2StrictSession {
    runtime: Inkling2VarLoopRuntime,
    policy: LoopDepthPolicy,
    locked_depth: usize,
    replay_epoch: u64,
}

impl Inkling2StrictSession {
    /// Opens a strict session at `initial_depth`, strictly rejecting illegal depths on fixed
    /// Inkling-2-Mini (`is_varloop == false`) or out-of-policy VarLoop requests.
    pub fn open(config: Inkling2VarLoopConfig, initial_depth: usize) -> CoreResult<Self> {
        let policy = config.depth_policy();
        let _ = config.resolve_checked_schedule(initial_depth)?;
        let runtime = Inkling2VarLoopRuntime::new(config)?;
        Ok(Self {
            runtime,
            policy,
            locked_depth: initial_depth,
            replay_epoch: 0,
        })
    }

    #[must_use]
    pub fn policy(&self) -> &LoopDepthPolicy {
        &self.policy
    }

    #[must_use]
    pub const fn locked_depth(&self) -> usize {
        self.locked_depth
    }

    #[must_use]
    pub const fn replay_epoch(&self) -> u64 {
        self.replay_epoch
    }

    #[must_use]
    pub fn committed_prefix(&self) -> &[u32] {
        self.runtime.committed_prefix()
    }

    #[must_use]
    pub fn state_fingerprint(&self) -> String {
        self.runtime.state_fingerprint()
    }

    #[must_use]
    pub fn active_state_slot_keys(&self) -> Vec<LoopStateSlotKey> {
        self.runtime.active_state_slot_keys()
    }

    /// Resolves the checked [`LoopExecutionSchedule`] for this session's current `locked_depth`.
    pub fn active_schedule(&self) -> CoreResult<LoopExecutionSchedule> {
        self.runtime
            .config()
            .resolve_checked_schedule(self.locked_depth)
    }

    /// Verifies that an incoming state-slot access matches `expected` on all 4 coordinates
    /// `(physical_layer, pass, state_kind, depth_cfg)` and rejects S11 cross-layer/cross-depth
    /// reuse at the same virtual visit index.
    pub fn assert_slot_compatible(
        &self,
        expected: LoopStateSlotKey,
        incoming: LoopStateSlotKey,
    ) -> CoreResult<()> {
        self.runtime.validate_slot_access(expected, incoming)
    }

    /// Executes one token step at `self.locked_depth` with optional host tap collector.
    ///
    /// Guarantees:
    /// - Atomic rollback of KV / SWA / short-conv / prefix / collector state if ANY tap overflows.
    /// - Returns step-delta observed tensors ONLY (no cumulative leakage across steps).
    pub fn step_token(
        &mut self,
        token_id: u32,
        mut collector: Option<&mut Inkling2HostTapCollector>,
    ) -> CoreResult<Inkling2StrictStepOutput> {
        let start_len = collector.as_deref().map_or(0, |c| c.captured().len());
        let step = self.runtime.forward_fixed_passes_with_taps(
            token_id,
            self.locked_depth,
            collector.as_deref_mut(),
        )?;
        let observed_step_delta = collector.map_or_else(Vec::new, |c| c.step_delta(start_len));
        Ok(Inkling2StrictStepOutput {
            step,
            observed_step_delta,
            state_fingerprint: self.runtime.state_fingerprint(),
            depth_cfg: self.locked_depth,
        })
    }

    /// Rejects executing a token at `requested_depth != self.locked_depth` without cold replay.
    pub fn step_token_at_depth(
        &mut self,
        token_id: u32,
        requested_depth: usize,
        collector: Option<&mut Inkling2HostTapCollector>,
    ) -> CoreResult<Inkling2StrictStepOutput> {
        self.policy.validate_depth(requested_depth)?;
        if requested_depth != self.locked_depth {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StateIncompatible,
                "",
                Some("inkling2_strict_session".to_string()),
                Some("depth_cfg".to_string()),
                format!("locked depth {}", self.locked_depth),
                requested_depth.to_string(),
                "call switch_depth_with_cold_replay() before switching depth",
            )));
        }
        self.step_token(token_id, collector)
    }

    /// Atomically switches a VarLoop session to `new_depth` via isolated cold prefix replay so
    /// post-switch KV/SWA/short-conv state and subsequent logits match a brand-new fresh session
    /// at `new_depth` bit-for-bit. Fixed-depth Mini rejects any `new_depth != locked_depth`.
    pub fn switch_depth_with_cold_replay(
        &mut self,
        new_depth: usize,
    ) -> CoreResult<Inkling2ColdReplayReceipt> {
        self.policy.validate_depth(new_depth)?;
        let old_depth = self.locked_depth;
        let replayed_tokens = self.runtime.committed_prefix().len();
        self.runtime.switch_depth_cold_replay(new_depth)?;
        self.locked_depth = new_depth;
        self.replay_epoch = self.replay_epoch.saturating_add(1);
        Ok(Inkling2ColdReplayReceipt {
            old_depth,
            new_depth,
            replayed_tokens,
            replay_epoch: self.replay_epoch,
            state_fingerprint: self.runtime.state_fingerprint(),
        })
    }
}

/// Verifies S11 visit-coordinate isolation between two checked schedules at the same `visit_index`:
/// returns `Err(E_STATE_INCOMPATIBLE)` if a caller attempts to reuse a state slot key from
/// `sched_a` at `visit_index` when executing `sched_b` at the same `visit_index`.
pub fn assert_visit_slot_no_aliasing(
    sched_a: &LoopExecutionSchedule,
    sched_b: &LoopExecutionSchedule,
    visit_index: usize,
    state_kind: LoopStateKind,
) -> CoreResult<()> {
    let key_a = sched_a.state_slot_key(visit_index, state_kind)?;
    let key_b = sched_b.state_slot_key(visit_index, state_kind)?;
    LoopStateSlotKey::assert_compatible(key_a, key_b)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_backend_core::DType;
    use tensvode_model_ir::{MissingPolicy, ObserverSpec, TokenSelector};

    use crate::inkling2_tap::{SITE_EPILOGUE_POST_MIX_NORM, SITE_LOOP_PASS_END, SITE_PRELUDE_OUT};

    fn make_observer(id: &str, site: &str, max_single: usize, max_total: usize) -> ObserverSpec {
        ObserverSpec {
            id: id.to_string(),
            site_selector: site.to_string(),
            port: site.to_string(),
            channels: Vec::new(),
            token_selector: TokenSelector::LastValid,
            dtype: DType::FP32,
            retention: "step".to_string(),
            max_single_bytes: max_single,
            max_total_bytes: max_total,
            on_missing: MissingPolicy::Error,
        }
    }

    #[test]
    fn t_a1_09_pos() {
        let cfg = Inkling2VarLoopConfig::compact_fixture(16, 64, 32);
        let prefix = [11_u32, 27, 45];
        let next_tok = 53_u32;

        // 1. Every legal VarLoop depth (1..=5) matches an independent fresh session identically.
        for depth in 1..=5 {
            let mut s_a = Inkling2StrictSession::open(cfg.clone(), depth).unwrap();
            let mut s_b = Inkling2StrictSession::open(cfg.clone(), depth).unwrap();
            for &t in &prefix {
                let oa = s_a.step_token(t, None).unwrap();
                let ob = s_b.step_token(t, None).unwrap();
                assert_eq!(oa.step.logits, ob.step.logits);
                assert_eq!(oa.state_fingerprint, ob.state_fingerprint);
                assert_eq!(oa.depth_cfg, depth);
            }
            // All bound state keys strictly match depth_cfg == depth.
            let keys = s_a.active_state_slot_keys();
            assert!(!keys.is_empty());
            assert!(keys.iter().all(|k| k.depth_cfg == depth));
        }

        // 2. Depth switch 1 -> 2 -> 1 executes isolated cold replay and matches fresh sessions
        //    bit-for-bit on BOTH state fingerprint and next-token logits!
        let mut sess = Inkling2StrictSession::open(cfg.clone(), 1).unwrap();
        for &t in &prefix {
            let _ = sess.step_token(t, None).unwrap();
        }
        let fp_d1_before = sess.state_fingerprint();

        let rec_1_to_2 = sess.switch_depth_with_cold_replay(2).unwrap();
        assert_eq!(rec_1_to_2.old_depth, 1);
        assert_eq!(rec_1_to_2.new_depth, 2);
        assert_eq!(rec_1_to_2.replayed_tokens, prefix.len());

        let mut fresh_d2 = Inkling2StrictSession::open(cfg.clone(), 2).unwrap();
        for &t in &prefix {
            let _ = fresh_d2.step_token(t, None).unwrap();
        }
        assert_eq!(sess.state_fingerprint(), fresh_d2.state_fingerprint());

        let out_switched_d2 = sess.clone().step_token(next_tok, None).unwrap();
        let out_fresh_d2 = fresh_d2.step_token(next_tok, None).unwrap();
        assert_eq!(out_switched_d2.step.logits, out_fresh_d2.step.logits);
        assert_eq!(
            out_switched_d2.state_fingerprint,
            out_fresh_d2.state_fingerprint
        );

        let rec_2_to_1 = sess.switch_depth_with_cold_replay(1).unwrap();
        assert_eq!(rec_2_to_1.old_depth, 2);
        assert_eq!(rec_2_to_1.new_depth, 1);
        assert_eq!(sess.state_fingerprint(), fp_d1_before);

        let mut fresh_d1 = Inkling2StrictSession::open(cfg.clone(), 1).unwrap();
        for &t in &prefix {
            let _ = fresh_d1.step_token(t, None).unwrap();
        }
        let out_back_d1 = sess.step_token(next_tok, None).unwrap();
        let out_fresh_d1 = fresh_d1.step_token(next_tok, None).unwrap();
        assert_eq!(out_back_d1.step.logits, out_fresh_d1.step.logits);
        assert_eq!(
            out_back_d1.state_fingerprint,
            out_fresh_d1.state_fingerprint
        );

        // 3. Atomic tap overflow rollback at final layer + step-delta (no cumulative leakage!).
        // hidden_dim = 16 -> 64 bytes per tap. At depth=1 we have:
        // prelude.out (64B) + loop.pass_end (64B) + epilogue.post_mix_norm (64B) = 192B.
        // Set max_total_bytes = 128 so the first 2 taps succeed and the FINAL epilogue tap overflows!
        let observers = vec![
            make_observer("obs_pre", SITE_PRELUDE_OUT, 256, 4096),
            make_observer("obs_pass", SITE_LOOP_PASS_END, 256, 4096),
            make_observer("obs_epi", SITE_EPILOGUE_POST_MIX_NORM, 256, 4096),
        ];
        let mut s_tap = Inkling2StrictSession::open(cfg.clone(), 1).unwrap();
        let _ = s_tap.step_token(11, None).unwrap();
        let clean_fp_before = s_tap.state_fingerprint();

        let mut tight_col = Inkling2HostTapCollector::new(observers.clone(), "g_a109", 128);
        let err = s_tap.step_token(27, Some(&mut tight_col)).unwrap_err();
        assert_eq!(err.compose_code(), Some(ComposeErrorCode::TapLimit));
        // KV / SWA / short-conv state AND collector state must be 100% untouched!
        assert_eq!(s_tap.state_fingerprint(), clean_fp_before);
        assert_eq!(s_tap.committed_prefix(), &[11]);
        assert_eq!(tight_col.captured().len(), 0);
        assert_eq!(tight_col.total_bytes_captured(), 0);

        // Retry with ample budget -> slot-for-slot identical state & logits to a clean session!
        let mut wide_col = Inkling2HostTapCollector::new(observers, "g_a109", 4096);
        let retry_out = s_tap.step_token(27, Some(&mut wide_col)).unwrap();
        assert_eq!(retry_out.observed_step_delta.len(), 3);

        let mut clean_ref = Inkling2StrictSession::open(cfg, 1).unwrap();
        let _ = clean_ref.step_token(11, None).unwrap();
        let clean_out = clean_ref.step_token(27, None).unwrap();
        assert_eq!(retry_out.step.logits, clean_out.step.logits);
        assert_eq!(retry_out.state_fingerprint, clean_out.state_fingerprint);

        // Next step returns ONLY step-delta (3 tensors, NOT 6 cumulative!).
        let step3_out = s_tap.step_token(45, Some(&mut wide_col)).unwrap();
        assert_eq!(step3_out.observed_step_delta.len(), 3);
        assert_eq!(wide_col.captured().len(), 6);
    }

    #[test]
    fn t_a1_09_neg() {
        // 1. Fixed Inkling-2-Mini strictly rejects illegal depths (0, 1, 2, 4, 5) and adaptive mode!
        let mini_cfg = Inkling2VarLoopConfig::compact_fixed_fixture(16, 64, 32);
        assert_eq!(
            mini_cfg.depth_policy(),
            LoopDepthPolicy::FixedDepth { declared_passes: 3 }
        );
        for illegal in [0, 1, 2, 4, 5] {
            let err = Inkling2StrictSession::open(mini_cfg.clone(), illegal).unwrap_err();
            assert_eq!(err.compose_code(), Some(ComposeErrorCode::DepthUnsupported));
        }
        let mut mini_sess = Inkling2StrictSession::open(mini_cfg.clone(), 3).unwrap();
        let _ = mini_sess.step_token(7, None).unwrap();
        assert_eq!(
            mini_sess
                .switch_depth_with_cold_replay(2)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::DepthUnsupported)
        );
        let mut mini_rt = Inkling2VarLoopRuntime::new(mini_cfg).unwrap();
        assert_eq!(
            mini_rt
                .forward_adaptive(
                    7,
                    &crate::inkling2_varloop::VarLoopAdaptivePolicy::default()
                )
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::DepthUnsupported)
        );

        // 2. S11 cross-layer same-visit reuse strictly rejected:
        //    Visit 18 at depth 1 is (physical_layer=18, pass=0, depth=1) (coda);
        //    Visit 18 at depth 2 is (physical_layer=6, pass=1, depth=2) (loop pass 2).
        let var_cfg = Inkling2VarLoopConfig::compact_fixture(16, 64, 32);
        let sched_d1 = var_cfg.resolve_checked_schedule(1).unwrap();
        let sched_d2 = var_cfg.resolve_checked_schedule(2).unwrap();
        let k1 = sched_d1.state_slot_key(18, LoopStateKind::KvCache).unwrap();
        let k2 = sched_d2.state_slot_key(18, LoopStateKind::KvCache).unwrap();
        assert_eq!((k1.physical_layer, k1.pass, k1.depth_cfg), (18, 0, 1));
        assert_eq!((k2.physical_layer, k2.pass, k2.depth_cfg), (6, 1, 2));
        let alias_err =
            assert_visit_slot_no_aliasing(&sched_d1, &sched_d2, 18, LoopStateKind::KvCache)
                .unwrap_err();
        assert_eq!(
            alias_err.compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );

        // 3. Direct mid-session depth mutation without cold replay is rejected.
        let mut var_sess = Inkling2StrictSession::open(var_cfg, 1).unwrap();
        let _ = var_sess.step_token(9, None).unwrap();
        let mid_err = var_sess.step_token_at_depth(10, 2, None).unwrap_err();
        assert_eq!(
            mid_err.compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );
        // Cross-layer slot check on live session also rejects S11 key collision.
        assert_eq!(
            var_sess
                .assert_slot_compatible(k1, k2)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );
    }
}

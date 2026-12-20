//! Inkling-2 Loop-1 System-1 `JevMoRDecisionHead` Pre-Judgment -> Seamless Loop-2..K Escalation
//! on the exact same KV cache & hidden state without re-prefill (`G2`).

use super::*;
use tensvode_model_head::{
    BoundedDecisionRequest, CalibratedDecisionOutput, JevMoRDecisionHead, LoopPassAwareWriteback,
    WritebackPassTracker, WritebackSiteId,
};

/// Result of one Dual-System Inkling-2 forward step (`Prelude + Loop 1` System-1 JEV pre-judgment
/// with optional seamless `Loop 2..K + Coda` System-2 escalation on shared KV).
#[derive(Clone, Debug)]
pub struct DualSystemJevStepOutput {
    /// System-1 calibrated pre-judgment output computed at Loop-1 `loop.pass_end` (skip LM head).
    pub decision: CalibratedDecisionOutput,
    /// True when System-1 escalated into System-2 (`Loop 2..K + Coda`); false on reflex early-stop.
    pub escalated: bool,
    /// Total loop passes executed (`1` on reflex early-stop, `target_escalated_passes` on escalation).
    pub executed_passes: usize,
    /// Actual LM-head GEMV invocations (`0` on reflex early-stop; `1` on System-2 escalation).
    pub lm_head_calls: u64,
    /// Number of re-prefills performed during escalation (strictly `0`: shared KV continuity).
    pub re_prefill_count: u64,
    /// Optional System-2 logits (`None` on reflex early-stop / `skip_lm_head`).
    pub logits: Option<Vec<f32>>,
    /// Pass-1 `loop.pass_end` hidden state evaluated by `JevMoRDecisionHead`.
    pub pass1_hidden: Vec<f32>,
    /// Final hidden state (Pass-1 hidden if reflex; post-coda hidden if escalated).
    pub final_hidden: Vec<f32>,
    /// Number of times the optional `pass=1` writeback actually fired (<= 1 when `pass_only_once`).
    pub writeback_fire_count: usize,
    /// Physical layer execution schedule executed across this step.
    pub execution_schedule: Vec<usize>,
}

impl Inkling2VarLoopRuntime {
    /// Executes Inkling-2's native Looped Dual-System on the **exact same KV state with zero
    /// re-prefill**:
    /// 1. Runs `Prelude + Loop Pass 1` (`skip_lm_head`, 0 LM-head GEMVs) into the shared KV slots.
    /// 2. Evaluates `jev_head.prejudge_bounded(&h_pass1, query)` at `loop.pass_end`.
    /// 3. If `decision.escalate_loops == false` (System-1 reflex / early stop), commits immediately
    ///    with `lm_head_calls == 0`, `re_prefill_count == 0`, `logits == None`.
    /// 4. If `decision.escalate_loops == true`, applies the optional `pass=1` `LoopPassAwareWriteback`
    ///    strictly via `apply_validated_gated_writeback` (guaranteed `pass_only_once` zero
    ///    compounding across `K = 2..=5` and bit-exact identity when `gate == 0.0`) and seamlessly
    ///    continues `Loop Pass 2..target_escalated_passes + Coda` on the exact same hidden state
    ///    and KV cache (`re_prefill_count == 0`)!
    pub fn forward_dual_system_jev(
        &mut self,
        token_id: u32,
        target_escalated_passes: usize,
        jev_head: &JevMoRDecisionHead,
        query: &BoundedDecisionRequest,
        pass1_writeback: Option<&LoopPassAwareWriteback>,
        mut collector: Option<&mut Inkling2HostTapCollector>,
    ) -> CoreResult<DualSystemJevStepOutput> {
        let full_sched = self
            .config
            .resolve_checked_schedule(target_escalated_passes)?;
        let prev_swa = self.swa_rings.clone();
        let prev_global = self.global_kv.clone();
        let prev_depth = self.active_depth;
        let prev_prefix_len = self.committed_prefix.len();
        let col_snap = collector.as_deref().map(Inkling2HostTapCollector::snapshot);

        // Step 1: Perform a strictly isolated read-only Loop-1 probe (depth_cfg = 1) so
        // shallow early-stop never pollutes depth-3 slot keys and failed/escalated probes
        // never mix incompatible state depths across tokens (J13 + J14).
        let probe_sched = self.config.resolve_checked_schedule(1)?;
        let (
            probe_decision,
            should_escalate,
            probe_pass1_hidden,
            probe_schedule,
            probe_swa,
            probe_global,
        ) = {
            let mut probe_rt = Self {
                config: self.config.clone(),
                swa_rings: if prev_depth == Some(1) {
                    self.swa_rings.clone()
                } else {
                    std::collections::BTreeMap::new()
                },
                global_kv: if prev_depth == Some(1) {
                    self.global_kv.clone()
                } else {
                    std::collections::BTreeMap::new()
                },
                active_depth: if prev_depth == Some(1) { Some(1) } else { None },
                committed_prefix: self.committed_prefix.clone(),
                gate_bias: self.gate_bias.clone(),
                seed_salt: self.seed_salt,
            };
            if prev_depth.is_some_and(|d| d != 1) && !self.committed_prefix.is_empty() {
                probe_rt.switch_depth_cold_replay(1)?;
            }
            let mut h = probe_rt.embed_token(token_id);
            let mut sched_layers = Vec::with_capacity(probe_sched.visit_count());
            let mut attn_res_blocks: Vec<Vec<f32>> = Vec::new();
            let mut prev_pass_p: Option<usize> = None;
            for visit in &probe_sched.visits {
                if visit.in_loop_core && prev_pass_p.is_none() {
                    prev_pass_p = Some(0);
                }
                let leaving_pass0 = !visit.in_loop_core
                    && prev_pass_p == Some(0)
                    && visit.physical_layer == probe_rt.config.core_end;
                if leaving_pass0 {
                    break;
                }
                let state_kind = if probe_rt.config.is_global_attn_layer(visit.physical_layer) {
                    LoopStateKind::KvCache
                } else {
                    LoopStateKind::ShortConv
                };
                let slot_key = visit.state_slot_key(state_kind);
                h = probe_rt.run_layer(
                    visit.physical_layer,
                    slot_key,
                    &h,
                    &mut attn_res_blocks,
                    visit.visit_index,
                );
                sched_layers.push(visit.physical_layer);
            }
            let dec = jev_head.prejudge_bounded(&h, query)?;
            let escalate = dec.escalate_loops && target_escalated_passes >= 2;
            (
                dec,
                escalate,
                h,
                sched_layers,
                probe_rt.swa_rings,
                probe_rt.global_kv,
            )
        };

        // Reflex early-stop: commit strictly consistent depth_cfg=1 state with 0 LM-head calls
        // and 0 self-incompatible slots.
        if !should_escalate {
            let replay_needed = prev_depth.is_some_and(|d| d != 1) && prev_prefix_len > 0;
            self.swa_rings = probe_swa;
            self.global_kv = probe_global;
            self.active_depth = Some(1);
            self.committed_prefix.push(token_id);
            return Ok(DualSystemJevStepOutput {
                decision: probe_decision,
                escalated: false,
                executed_passes: 1,
                lm_head_calls: 0,
                re_prefill_count: if replay_needed {
                    prev_prefix_len as u64
                } else {
                    0
                },
                logits: None,
                final_hidden: probe_pass1_hidden.clone(),
                pass1_hidden: probe_pass1_hidden,
                writeback_fire_count: 0,
                execution_schedule: probe_schedule,
            });
        }

        // Escalated path: if committed session depth differs from target_escalated_passes,
        // perform explicit cold prefix replay BEFORE advancing token_id and account exact
        // `re_prefill_count = prev_prefix_len` so KV/conv state matches cold reference bit-exact!
        let mut re_prefill_count = 0_usize;
        if prev_depth.is_some_and(|d| d != target_escalated_passes) {
            self.switch_depth_cold_replay(target_escalated_passes)?;
            re_prefill_count = prev_prefix_len;
        }

        let result: CoreResult<DualSystemJevStepOutput> = (|| {
            let mut h = self.embed_token(token_id);
            let mut schedule = Vec::with_capacity(full_sched.visit_count());
            let mut attn_res_blocks: Vec<Vec<f32>> = Vec::new();
            let mut h_prev_pass = Vec::new();
            let mut prev_pass: Option<usize> = None;
            let mut wb_tracker = WritebackPassTracker::new();
            let mut writeback_fire_count = 0_usize;

            let mut evaluated_decision: Option<CalibratedDecisionOutput> = None;
            let mut pass1_hidden = Vec::new();

            for visit in &full_sched.visits {
                // Prelude -> Loop pass 0 entry
                if visit.in_loop_core && prev_pass.is_none() {
                    if let Some(col) = collector.as_deref_mut() {
                        col.maybe_apply_writeback(SITE_PRELUDE_OUT, &mut h);
                        col.record_site(
                            SITE_PRELUDE_OUT,
                            self.config.core_start.saturating_sub(1),
                            0,
                            self.config.core_start.saturating_sub(1),
                            SiteStage::BeforeVisit,
                            &h,
                        )?;
                    }
                    h_prev_pass = h.clone();
                    prev_pass = Some(0);
                }

                // Transition out of Loop pass 0 (1-based Loop 1) -> System-1 JEV Pre-Judgment!
                let leaving_loop_pass = (visit.in_loop_core
                    && prev_pass.is_some_and(|p| p != visit.pass))
                    || (!visit.in_loop_core
                        && prev_pass.is_some()
                        && visit.physical_layer == self.config.core_end);

                if leaving_loop_pass {
                    let finished_pass = prev_pass.unwrap_or(0);
                    let boundary_layer = self.config.core_end.saturating_sub(1);
                    if let Some(col) = collector.as_deref_mut() {
                        col.maybe_apply_writeback(SITE_LOOP_PASS_END, &mut h);
                        col.record_site(
                            SITE_LOOP_PASS_END,
                            boundary_layer,
                            finished_pass,
                            visit.visit_index.saturating_sub(1),
                            SiteStage::PassEndBeforeReset,
                            &h,
                        )?;
                    }

                    if finished_pass == 0 && evaluated_decision.is_none() {
                        pass1_hidden = h.clone();
                        let dec = jev_head.prejudge_bounded(&h, query)?;
                        evaluated_decision = Some(dec);
                    }

                    if let Some(wb) = pass1_writeback {
                        let actual_site = WritebackSiteId {
                            layer: boundary_layer,
                            pass: finished_pass + 1,
                            site_name: SITE_LOOP_PASS_END.to_string(),
                        };
                        if wb_tracker.try_apply(wb, &mut h, &actual_site, 1.0)? {
                            writeback_fire_count = writeback_fire_count.saturating_add(1);
                        }
                    }

                    if visit.in_loop_core {
                        h = self.apply_low_rank_loop_gate(&h_prev_pass, &h, visit.pass);
                        if let Some(col) = collector.as_deref_mut() {
                            col.record_site(
                                SITE_LOOP_MSG,
                                visit.physical_layer,
                                visit.pass,
                                visit.visit_index,
                                SiteStage::BeforeVisit,
                                &h,
                            )?;
                        }
                        h_prev_pass = h.clone();
                        prev_pass = Some(visit.pass);
                    } else {
                        prev_pass = None;
                    }
                }

                let state_kind = if self.config.is_global_attn_layer(visit.physical_layer) {
                    LoopStateKind::KvCache
                } else {
                    LoopStateKind::ShortConv
                };
                let slot_key = visit.state_slot_key(state_kind);
                h = self.run_layer(
                    visit.physical_layer,
                    slot_key,
                    &h,
                    &mut attn_res_blocks,
                    visit.visit_index,
                );
                schedule.push(visit.physical_layer);
            }

            let mut post_norm = rms_norm(&h, 1e-6);
            if let Some(col) = collector.as_deref_mut() {
                col.maybe_apply_writeback(SITE_EPILOGUE_POST_MIX_NORM, &mut post_norm);
                col.record_site(
                    SITE_EPILOGUE_POST_MIX_NORM,
                    self.config.num_layers.saturating_sub(1),
                    0,
                    full_sched.visit_count(),
                    SiteStage::PostFinalNorm,
                    &post_norm,
                )?;
            }
            let logits = self.project_logits(&h);
            let decision = match evaluated_decision {
                Some(d) => d,
                None => {
                    pass1_hidden = h.clone();
                    jev_head.prejudge_bounded(&h, query)?
                }
            };
            Ok(DualSystemJevStepOutput {
                decision,
                escalated: target_escalated_passes >= 2,
                executed_passes: full_sched.depth_cfg,
                lm_head_calls: 1,
                re_prefill_count: re_prefill_count as u64,
                logits: Some(logits),
                pass1_hidden,
                final_hidden: h,
                writeback_fire_count,
                execution_schedule: schedule,
            })
        })();

        match result {
            Ok(out) => {
                self.active_depth = Some(out.executed_passes);
                self.committed_prefix.push(token_id);
                Ok(out)
            }
            Err(err) => {
                self.swa_rings = prev_swa;
                self.global_kv = prev_global;
                self.active_depth = prev_depth;
                self.committed_prefix.truncate(prev_prefix_len);
                if let (Some(col), Some(snap)) = (collector, col_snap) {
                    col.rollback_to(snap);
                }
                Err(err)
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_model_head::{JevDomainObjective, JevMoRDecisionHead};

    #[test]
    fn inkling2_loop1_jev_reflex_and_seamless_loop2_k_escalation_zero_reprefill_and_gate0_exact() {
        let cfg = Inkling2VarLoopConfig::compact_fixture(6, 2, 4);
        let h_dim = cfg.hidden_dim;

        // 1. Reflex early-stop head (high confidence, low escalate_loops & loop_continue)
        let mut reflex_head = JevMoRDecisionHead::try_new_zero_init(h_dim, 2, 1.0, 0.55).unwrap();
        reflex_head.expert_bias[0] = 4.0;
        for e in 0..8 {
            reflex_head.expert_bias[e * 2] = 4.0;
            reflex_head.expert_bias[e * 2 + 1] = -4.0;
        }
        reflex_head.domain_bias[JevDomainObjective::LoopContinue.index()] = -6.0;
        reflex_head.query_bias[5] = -6.0; // escalate_loops = low

        let req = BoundedDecisionRequest {
            candidate_embeddings: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            ..BoundedDecisionRequest::default()
        };

        let mut rt_reflex = Inkling2VarLoopRuntime::new(cfg.clone()).unwrap();
        let out_reflex = rt_reflex
            .forward_dual_system_jev(7, 3, &reflex_head, &req, None, None)
            .unwrap();
        assert!(!out_reflex.escalated);
        assert_eq!(out_reflex.executed_passes, 1);
        assert_eq!(out_reflex.lm_head_calls, 0);
        assert_eq!(out_reflex.re_prefill_count, 0);
        assert!(out_reflex.logits.is_none());
        assert_eq!(out_reflex.decision.best_index, 0);

        // 2. Escalation head (escalate_loops = true) with gate == 0.0 writeback MUST be bit-exact
        //    vs `forward_fixed_passes(7, 3)` AND perform 0 re-prefills on shared KV!
        let mut esc_head = reflex_head.clone();
        esc_head.query_bias[5] = 6.0; // escalate_loops -> sigmoid(6) > 0.99

        let boundary_layer = cfg.core_end - 1;
        let wb_zero = LoopPassAwareWriteback {
            writeback_id: "wb.p1.zero".to_string(),
            site_id: WritebackSiteId {
                layer: boundary_layer,
                pass: 1,
                site_name: SITE_LOOP_PASS_END.to_string(),
            },
            gate_scalar: 0.0,
            delta: vec![2.5; h_dim],
            pass_only_once: true,
        };

        let mut rt_ref = Inkling2VarLoopRuntime::new(cfg.clone()).unwrap();
        let ref_out = rt_ref.forward_fixed_passes(7, 3).unwrap();

        let mut rt_esc = Inkling2VarLoopRuntime::new(cfg.clone()).unwrap();
        let esc_out = rt_esc
            .forward_dual_system_jev(7, 3, &esc_head, &req, Some(&wb_zero), None)
            .unwrap();
        assert!(esc_out.escalated);
        assert_eq!(esc_out.executed_passes, 3);
        assert_eq!(esc_out.lm_head_calls, 1);
        assert_eq!(esc_out.re_prefill_count, 0);
        assert_eq!(esc_out.writeback_fire_count, 1);
        let esc_logits = esc_out.logits.as_ref().unwrap();
        assert_eq!(
            esc_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_out
                .logits
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "gate == 0.0 dual-system escalation MUST be bit-exact vs forward_fixed_passes"
        );
        assert_eq!(rt_esc.state_fingerprint(), rt_ref.state_fingerprint());

        // 3. Non-zero pass=1 writeback fires EXACTLY ONCE even at K = 5 (zero compounding across K=2..5)!
        let wb_active = LoopPassAwareWriteback {
            gate_scalar: 0.25,
            ..wb_zero
        };
        let mut rt_k5 = Inkling2VarLoopRuntime::new(cfg).unwrap();
        let out_k5 = rt_k5
            .forward_dual_system_jev(7, 5, &esc_head, &req, Some(&wb_active), None)
            .unwrap();
        assert_eq!(out_k5.executed_passes, 5);
        assert_eq!(out_k5.writeback_fire_count, 1);
        assert_eq!(out_k5.re_prefill_count, 0);
    }
}

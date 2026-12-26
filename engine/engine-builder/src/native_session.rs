//! Stateful resumable `NativeSession`, one-shot tickets, and copy-on-write rollback (`D08`).

use super::*;

/// Prefix depth execution policy (`§4.2.3–§4.2.4`, `C06`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativePrefixDepthMode {
    FullDepthPrefixChoiceLoop1Probe,
    ShallowH1FullSequence { replay_token_budget: usize },
}

/// Predictor mode evaluated during [`NativeSession::forecast`] (`§3.3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativePredictorMode {
    LinearOnly,
    JamResidual,
}

/// Structured step input delivered to [`NativeSession::stage`].
#[derive(Clone, Debug)]
pub struct NativeSessionInput {
    pub request_id: String,
    pub goal: String,
    pub observation: String,
    pub candidates: Vec<ActionCandidateV1>,
    pub max_new_tokens: usize,
    pub prefix_mode: NativePrefixDepthMode,
    pub deadline_timeout: Option<Duration>,
    pub shadow_mode: bool,
}

impl NativeSessionInput {
    #[must_use]
    pub fn from_action_request(req: &ActionRequestV1) -> Self {
        Self {
            request_id: req.request_id.clone(),
            goal: req.goal.clone(),
            observation: req.observation.clone(),
            candidates: req.candidates.clone(),
            max_new_tokens: 0,
            prefix_mode: NativePrefixDepthMode::FullDepthPrefixChoiceLoop1Probe,
            deadline_timeout: None,
            shadow_mode: req.mode == ActionRequestMode::Shadow,
        }
    }

    #[must_use]
    pub fn from_native_request(req: &NativeRequestV1, max_new_tokens: usize) -> Self {
        match &req.input {
            NativeRequestInput::Action { action } => {
                let mut s = Self::from_action_request(action);
                s.max_new_tokens = max_new_tokens;
                s.shadow_mode |= req.mode == NativeRequestMode::Shadow;
                s
            }
            NativeRequestInput::Messages { messages } => {
                let joined = messages
                    .iter()
                    .map(|m| format!("{}: {}", m.role, m.content))
                    .collect::<Vec<_>>()
                    .join("\n");
                Self {
                    request_id: req.request_id.clone(),
                    goal: joined,
                    observation: "chat".to_string(),
                    candidates: Vec::new(),
                    max_new_tokens: max_new_tokens.max(1),
                    prefix_mode: NativePrefixDepthMode::FullDepthPrefixChoiceLoop1Probe,
                    deadline_timeout: None,
                    shadow_mode: req.mode == NativeRequestMode::Shadow,
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
struct NativeSessionCowDelta {
    prior_pos: usize,
    prior_rng_state: u64,
    prior_cache_namespace: ComposeCacheNamespace,
    prior_loop_residual_bank: Vec<Vec<f32>>,
    dirty_inkling_slots: Vec<(usize, Inkling2CausalKvConvSlot)>,
    prior_qwen4_state: Option<Qwen4HybridStreamState>,
}

#[derive(Debug)]
enum StagedTrunkContinuation {
    Inkling2 {
        post_state_slots: Vec<Inkling2CausalKvConvSlot>,
        post_state_pos: usize,
        choice_staged_session: Inkling2CausalDecodeSession,
        choice_loop1_probe: Option<Inkling2Loop1Probe>,
        choice_epilogue_hidden: Option<Vec<f32>>,
    },
    Qwen4 {
        post_state_qwen: Qwen4HybridStreamState,
        post_state_pos: usize,
        post_choice_qwen: Qwen4HybridStreamState,
        post_choice_pos: usize,
    },
}

/// Non-`Clone`, one-shot continuation ticket returned by [`NativeSession::stage`] (`§4.2.2`, `C06`).
#[derive(Debug)]
pub struct StagedNativeStep {
    pub ticket_id: u64,
    pub generation_id: u64,
    pub activation_epoch: u64,
    pub session_id: u64,
    pub expected_pos: usize,
    pub session_epoch: u64,
    pub invalidation_flag: Arc<AtomicBool>,
    abandoned_flag: Arc<AtomicBool>,
    disarmed: bool,
    created_at: Instant,
    deadline_timeout: Option<Duration>,
    req: NativeSessionInput,
    caps: RouteCaps,
    pub rendered: NativeRenderedInput,
    pub h_state: Vec<f32>,
    pub h_choice: Vec<f32>,
    pub candidate_bindings: Vec<CandidateBinding>,
    pub direct_scores: Vec<ActionScoreRowV1>,
    pub direct_status: ActionDecisionStatus,
    pub direct_selected_id: Option<String>,
    pub direct_p_correct: Option<f64>,
    pub recommended_plan: RoutePlan,
    pub legal_routes: Vec<ComputeRoute>,
    pub rejected_routes: BTreeMap<String, String>,
    pub forecast_set: Option<ForecastSet>,
    pub forecast_mode_used: Option<NativePredictorMode>,
    pub forecast_signal_16d: Option<[f32; 16]>,
    pub missing_deep_prefix_tokens: usize,
    stage_visit_histogram: BTreeMap<usize, usize>,
    cow_delta: NativeSessionCowDelta,
    trunk_state: StagedTrunkContinuation,
}

impl Drop for StagedNativeStep {
    fn drop(&mut self) {
        if !self.disarmed {
            self.abandoned_flag.store(true, Ordering::Release);
        }
    }
}

/// Non-`Clone`, one-shot two-phase commit handle (`§4.2`).
#[derive(Debug)]
pub struct PendingNativeStep {
    pub ticket_id: u64,
    pub generation_id: u64,
    pub activation_epoch: u64,
    pub session_id: u64,
    pub expected_pos: usize,
    pub session_epoch: u64,
    pub invalidation_flag: Arc<AtomicBool>,
    abandoned_flag: Arc<AtomicBool>,
    disarmed: bool,
    cow_delta: NativeSessionCowDelta,
    next_inkling_session: Option<Inkling2CausalDecodeSession>,
    next_qwen4_state: Option<Qwen4HybridStreamState>,
    next_loop_residual_bank: Vec<Vec<f32>>,
    next_pos: usize,
    next_rng_state: u64,
    next_cache_namespace: ComposeCacheNamespace,
    pub(super) output: NativeStepOutput,
}

impl Drop for PendingNativeStep {
    fn drop(&mut self) {
        if !self.disarmed {
            self.abandoned_flag.store(true, Ordering::Release);
        }
    }
}

/// Committed output of one [`NativeSession`] step (`§4.2`, `§5.3`).
#[derive(Clone, Debug)]
pub struct NativeStepOutput {
    pub h_state: Vec<f32>,
    pub h_choice: Vec<f32>,
    pub final_hidden: Option<Vec<f32>>,
    pub logits: Option<Vec<f32>>,
    pub generated_tokens: Vec<u32>,
    pub selected_action_id: Option<String>,
    pub decision_status: ActionDecisionStatus,
    pub scores: Vec<ActionScoreRowV1>,
    pub forecast: Option<ForecastSet>,
    pub action_response: Option<ActionResponseV1>,
    pub receipt: RouteReceipt,
}

/// Stateful two-phase native session contract (`§4.2`).
pub trait NativeSession {
    fn stage(&mut self, req: &NativeSessionInput, caps: &RouteCaps)
    -> CoreResult<StagedNativeStep>;
    fn forecast(
        &mut self,
        step: &mut StagedNativeStep,
        mode: NativePredictorMode,
    ) -> CoreResult<ForecastSet>;
    fn resume(&mut self, step: StagedNativeStep, plan: RoutePlan) -> CoreResult<PendingNativeStep>;
    fn finish_choice(
        &mut self,
        step: StagedNativeStep,
        action_id: Option<String>,
    ) -> CoreResult<PendingNativeStep>;
    fn commit(&mut self, pending: PendingNativeStep) -> CoreResult<NativeStepOutput>;
    fn reject(&mut self, pending: PendingNativeStep) -> CoreResult<()>;
}

/// Concrete stateful [`NativeSession`] supporting `Inkling-2` and `Qwen4` trunks (`D08`).
#[derive(Debug)]
pub struct CausalNativeSession {
    session_id: u64,
    generation: Arc<NativeGeneration>,
    inkling_session: Option<Inkling2CausalDecodeSession>,
    qwen4_state: Option<Qwen4HybridStreamState>,
    loop_residual_bank: Vec<Vec<f32>>,
    committed_pos: usize,
    context_limit: usize,
    epoch: u64,
    rng_state: u64,
    cache_namespace: ComposeCacheNamespace,
    reconciled_history: Vec<String>,
    executed_action_history: Vec<String>,
    active_ticket_id: Option<u64>,
    active_abandoned_flag: Option<Arc<AtomicBool>>,
}

impl CausalNativeSession {
    pub fn try_new(
        generation: Arc<NativeGeneration>,
        tenant_domain_hash: u64,
        context_limit: usize,
    ) -> CoreResult<Self> {
        if context_limit == 0 {
            return Err(CoreError::Config(
                "CausalNativeSession context_limit must be >= 1",
            ));
        }
        let (inkling_session, qwen4_state) = match &generation.trunk {
            NativeTrunkBackend::Inkling2(w) => (
                Some(Inkling2CausalDecodeSession::new_with_limit(
                    w,
                    context_limit,
                )),
                None,
            ),
            NativeTrunkBackend::Qwen4(q) => (
                None,
                Some(Qwen4HybridStreamState::new(
                    q.num_layers,
                    q.hidden_dim,
                    q.hc_streams,
                )),
            ),
        };
        let default_passes = generation
            .graph_meta
            .allowed_depths
            .iter()
            .copied()
            .max()
            .unwrap_or(1) as u16;
        let sem128 = digest_hex_to_128(generation.graph.semantic_digest()).unwrap_or([0; 16]);
        let rng_seed = 0x5456_2026_0000_0000 ^ tenant_domain_hash ^ generation.generation_id;
        let sid = next_native_uid();
        Ok(Self {
            session_id: sid,
            generation,
            inkling_session,
            qwen4_state,
            loop_residual_bank: Vec::new(),
            committed_pos: 0,
            context_limit,
            epoch: 1,
            rng_state: rng_seed,
            cache_namespace: ComposeCacheNamespace {
                semantic_digest_128: sem128,
                plan_digest_128: sem128,
                overlay_digest_128: [0; 16],
                loop_passes: default_passes,
                tenant_domain_hash,
            },
            reconciled_history: Vec::new(),
            executed_action_history: Vec::new(),
            active_ticket_id: None,
            active_abandoned_flag: None,
        })
    }

    #[must_use]
    pub const fn session_id(&self) -> u64 {
        self.session_id
    }
    #[must_use]
    pub const fn committed_pos(&self) -> usize {
        self.committed_pos
    }
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }
    #[must_use]
    pub const fn rng_state(&self) -> u64 {
        self.rng_state
    }
    #[must_use]
    pub fn cache_namespace(&self) -> &ComposeCacheNamespace {
        &self.cache_namespace
    }
    #[must_use]
    pub fn executed_action_history(&self) -> &[String] {
        &self.executed_action_history
    }

    pub fn record_reconciled_execution(
        &mut self,
        executed_action_id: impl Into<String>,
        reconciled_summary: impl Into<String>,
    ) {
        self.executed_action_history.push(executed_action_id.into());
        self.reconciled_history.push(reconciled_summary.into());
    }

    #[must_use]
    pub fn state_sha256(&self) -> String {
        let mut buf = Vec::with_capacity(512);
        for v in [
            self.generation.generation_id,
            self.generation.activation_epoch,
            self.committed_pos as u64,
            self.rng_state,
            self.cache_namespace.tenant_domain_hash,
        ] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&self.cache_namespace.semantic_digest_128);
        buf.extend_from_slice(&self.cache_namespace.loop_passes.to_le_bytes());
        for bank in &self.loop_residual_bank {
            for &v in bank {
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        if let Some(ref ink) = self.inkling_session {
            buf.extend_from_slice(&(ink.pos as u64).to_le_bytes());
            for slot in &ink.slots {
                append_inkling_slot_bytes(slot, &mut buf);
            }
        }
        if let Some(ref qw) = self.qwen4_state {
            qw.append_digest_bytes(&mut buf);
        }
        sha256_hex(&buf)
    }

    fn reclaim_abandoned_ticket_if_any(&mut self) {
        if self
            .active_abandoned_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Acquire))
        {
            self.active_ticket_id = None;
            self.active_abandoned_flag = None;
            self.epoch = self.epoch.saturating_add(1);
        }
    }

    fn validate_staged(&self, s: &StagedNativeStep) -> CoreResult<()> {
        let expired = s
            .deadline_timeout
            .is_some_and(|d| s.created_at.elapsed() > d);
        self.validate_ticket(
            s.ticket_id,
            s.generation_id,
            s.activation_epoch,
            s.session_id,
            s.expected_pos,
            s.session_epoch,
            &s.invalidation_flag,
            expired,
        )
    }

    fn validate_pending(&self, p: &PendingNativeStep) -> CoreResult<()> {
        self.validate_ticket(
            p.ticket_id,
            p.generation_id,
            p.activation_epoch,
            p.session_id,
            p.expected_pos,
            p.session_epoch,
            &p.invalidation_flag,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_ticket(
        &self,
        tid: u64,
        gid: u64,
        aep: u64,
        sid: u64,
        epos: usize,
        sep: u64,
        inv: &AtomicBool,
        expired: bool,
    ) -> CoreResult<()> {
        let g = self.generation.graph.semantic_digest();
        if inv.load(Ordering::Acquire) {
            return Err(CoreError::Cancelled("StagedNativeStep ticket invalidated"));
        }
        if expired {
            return Err(diag_err(
                ComposeErrorCode::BudgetExceeded,
                g,
                "NativeSession",
                "ticket_deadline",
                "non-expired",
                "expired",
                "abort expired ticket (C06)",
            ));
        }
        if gid != self.generation.generation_id || aep != self.generation.activation_epoch {
            return Err(diag_err(
                ComposeErrorCode::StaleSnapshot,
                g,
                "NativeSession",
                "generation_id",
                format!(
                    "{}/{}",
                    self.generation.generation_id, self.generation.activation_epoch
                ),
                format!("{gid}/{aep}"),
                "reject stale-generation ticket (C06)",
            ));
        }
        if sid != self.session_id {
            return Err(diag_err(
                ComposeErrorCode::StateIncompatible,
                g,
                "NativeSession",
                "session_id",
                self.session_id.to_string(),
                sid.to_string(),
                "reject cross-session ticket (C06)",
            ));
        }
        if sep != self.epoch || self.active_ticket_id != Some(tid) {
            return Err(diag_err(
                ComposeErrorCode::StaleSnapshot,
                g,
                "NativeSession",
                "ticket_epoch",
                format!("{}/{:?}", self.epoch, self.active_ticket_id),
                format!("{sep}/{tid}"),
                "reject double-consumed ticket (C06)",
            ));
        }
        if epos != self.committed_pos {
            return Err(diag_err(
                ComposeErrorCode::StateIncompatible,
                g,
                "NativeSession",
                "expected_pos",
                self.committed_pos.to_string(),
                epos.to_string(),
                "reject position-conflicting ticket (C06)",
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_staged_to_pending(
        &mut self,
        mut step: StagedNativeStep,
        next_inkling: Option<Inkling2CausalDecodeSession>,
        next_qwen: Option<Qwen4HybridStreamState>,
        next_residual_bank: Vec<Vec<f32>>,
        next_pos: usize,
        next_ns: ComposeCacheNamespace,
        output: NativeStepOutput,
    ) -> PendingNativeStep {
        step.disarmed = true;
        let next_rng = self
            .rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1);
        let pending_abandoned = Arc::new(AtomicBool::new(false));
        self.active_abandoned_flag = Some(Arc::clone(&pending_abandoned));
        PendingNativeStep {
            ticket_id: step.ticket_id,
            generation_id: step.generation_id,
            activation_epoch: step.activation_epoch,
            session_id: step.session_id,
            expected_pos: step.expected_pos,
            session_epoch: step.session_epoch,
            invalidation_flag: Arc::clone(&step.invalidation_flag),
            abandoned_flag: pending_abandoned,
            disarmed: false,
            cow_delta: step.cow_delta.clone(),
            next_inkling_session: next_inkling,
            next_qwen4_state: next_qwen,
            next_loop_residual_bank: next_residual_bank,
            next_pos,
            next_rng_state: next_rng,
            next_cache_namespace: next_ns,
            output,
        }
    }

    pub fn stage_rendered_with_accel(
        &mut self,
        req: &NativeSessionInput,
        rendered: NativeRenderedInput,
        caps: &RouteCaps,
        accel: Option<&mut dyn Inkling2CausalComputeAccel>,
    ) -> CoreResult<StagedNativeStep> {
        let mut fwd = accel.map(AccelForwarder);
        self.reclaim_abandoned_ticket_if_any();
        if self.active_ticket_id.is_some() {
            return Err(diag_err(
                ComposeErrorCode::StateIncompatible,
                self.generation.graph.semantic_digest(),
                "NativeSession",
                "active_ticket",
                "no in-flight staged step",
                "active ticket pending",
                "commit or reject active staged step first",
            ));
        }
        if caps.allow_remote {
            return Err(CoreError::Config(
                "RouteCaps.allow_remote=true is forbidden",
            ));
        }
        if rendered.valid_len == 0
            || rendered.state_boundary_pos >= rendered.choice_boundary_pos
            || rendered.choice_boundary_pos >= rendered.valid_len
        {
            return Err(CoreError::InvalidLayout(
                "invalid boundary positions in NativeRenderedInput",
            ));
        }
        if self.committed_pos.saturating_add(rendered.valid_len) > self.context_limit {
            return Err(CoreError::InputLengthExceeded {
                actual_tokens: self.committed_pos + rendered.valid_len,
                max_window: self.context_limit,
            });
        }

        let candidate_bindings = self
            .generation
            .encode_candidate_bindings(&rendered, &req.candidates)?;
        let state_tap = self
            .generation
            .graph_meta
            .readout_sites
            .get("state")
            .map_or("loop1.raw_h1", |b| b.tap_site.as_str());
        let choice_tap = self
            .generation
            .graph_meta
            .readout_sites
            .get("choice")
            .map_or("loop1.raw_h1", |b| b.tap_site.as_str());
        let (mut visit_hist, mut h_state, mut h_choice, mut missing_deep_prefix_tokens) =
            (BTreeMap::new(), Vec::new(), Vec::new(), 0_usize);

        let (cow_delta, trunk_state) = match &self.generation.trunk {
            NativeTrunkBackend::Inkling2(weights) => {
                let base_sess = self
                    .inkling_session
                    .as_ref()
                    .ok_or(CoreError::Config("missing Inkling2 session"))?;
                let cow = NativeSessionCowDelta {
                    prior_pos: self.committed_pos,
                    prior_rng_state: self.rng_state,
                    prior_cache_namespace: self.cache_namespace.clone(),
                    prior_loop_residual_bank: self.loop_residual_bank.clone(),
                    dirty_inkling_slots: base_sess.slots.iter().cloned().enumerate().collect(),
                    prior_qwen4_state: None,
                };
                let (mut work, mut post_state_slots, mut post_state_pos) =
                    (base_sess.clone(), Vec::new(), base_sess.pos());
                let (mut choice_probe_holder, mut choice_epilogue_hidden) = (None, None);
                let (state_needs_ep, choice_needs_ep) = (
                    state_tap == OBS_SITE_EPILOGUE_POST_MIX_NORM,
                    choice_tap == OBS_SITE_EPILOGUE_POST_MIX_NORM,
                );
                let loop1_visits = weights.spec.loop_end.min(weights.layers.len());
                let full_visits = weights
                    .spec
                    .effective_layer_count(weights.spec.num_passes.max(1));

                for idx in 0..=rendered.choice_boundary_pos {
                    if !rendered.valid_mask[idx] {
                        return Err(CoreError::InvalidLayout(
                            "padding token inside active causal prefix",
                        ));
                    }
                    let tok = rendered.token_ids[idx];
                    match req.prefix_mode {
                        NativePrefixDepthMode::ShallowH1FullSequence { .. } => {
                            if state_needs_ep || choice_needs_ep {
                                return Err(CoreError::Config(
                                    "ShallowH1FullSequence requires Loop-1 taps",
                                ));
                            }
                            let h1 = work.step_token_loop1_only_with_accel(
                                weights,
                                tok,
                                fwd.as_mut()
                                    .map(|f| f as &mut dyn Inkling2CausalComputeAccel),
                            )?;
                            *visit_hist.entry(idx).or_insert(0) += loop1_visits;
                            missing_deep_prefix_tokens += 1;
                            if idx == rendered.state_boundary_pos {
                                h_state = h1.clone();
                                post_state_slots = work.slots.clone();
                                post_state_pos = work.pos();
                            }
                            if idx == rendered.choice_boundary_pos {
                                h_choice = h1;
                            }
                        }
                        NativePrefixDepthMode::FullDepthPrefixChoiceLoop1Probe => {
                            let (mut ps, probe) = work.probe_token_loop1_with_accel(
                                weights,
                                tok,
                                self.generation.direct_c0.as_ref(),
                                fwd.as_mut()
                                    .map(|f| f as &mut dyn Inkling2CausalComputeAccel),
                            )?;
                            if idx < rendered.choice_boundary_pos {
                                let need_ep = idx == rendered.state_boundary_pos && state_needs_ep;
                                let cont = ps.continue_from_loop1_probe_with_options(
                                    weights,
                                    probe,
                                    Inkling2WritebackEvalMode::AblateAlphaZero,
                                    None,
                                    need_ep,
                                    false,
                                    None,
                                    None,
                                    fwd.as_mut()
                                        .map(|f| f as &mut dyn Inkling2CausalComputeAccel),
                                )?;
                                *visit_hist.entry(idx).or_insert(0) += full_visits;
                                if idx == rendered.state_boundary_pos {
                                    h_state = if state_needs_ep {
                                        cont.step.final_hidden
                                    } else {
                                        cont.step.loop1_hidden
                                    };
                                    post_state_slots = ps.slots.clone();
                                    post_state_pos = ps.pos();
                                }
                                work = ps;
                            } else if choice_needs_ep {
                                let cont = ps.continue_from_loop1_probe_with_options(
                                    weights,
                                    probe,
                                    Inkling2WritebackEvalMode::AblateAlphaZero,
                                    None,
                                    true,
                                    false,
                                    None,
                                    None,
                                    fwd.as_mut()
                                        .map(|f| f as &mut dyn Inkling2CausalComputeAccel),
                                )?;
                                *visit_hist.entry(idx).or_insert(0) += full_visits;
                                h_choice = cont.step.final_hidden.clone();
                                choice_epilogue_hidden = Some(cont.step.final_hidden);
                                work = ps;
                            } else {
                                *visit_hist.entry(idx).or_insert(0) += loop1_visits;
                                h_choice = probe.loop1_hidden.clone();
                                choice_probe_holder = Some((ps, probe));
                            }
                        }
                    }
                }
                let (choice_staged_session, choice_loop1_probe) = match choice_probe_holder {
                    Some((s, p)) => (s, Some(p)),
                    None => (work, None),
                };
                (
                    cow,
                    StagedTrunkContinuation::Inkling2 {
                        post_state_slots,
                        post_state_pos,
                        choice_staged_session,
                        choice_loop1_probe,
                        choice_epilogue_hidden,
                    },
                )
            }
            NativeTrunkBackend::Qwen4(qcfg) => {
                let base_qw = self
                    .qwen4_state
                    .as_ref()
                    .ok_or(CoreError::Config("missing Qwen4 state"))?;
                let cow = NativeSessionCowDelta {
                    prior_pos: self.committed_pos,
                    prior_rng_state: self.rng_state,
                    prior_cache_namespace: self.cache_namespace.clone(),
                    prior_loop_residual_bank: self.loop_residual_bank.clone(),
                    dirty_inkling_slots: Vec::new(),
                    prior_qwen4_state: Some(base_qw.clone()),
                };
                let (mut work_qw, mut cur_pos) = (base_qw.clone(), self.committed_pos);
                let (mut post_state_qwen, mut post_state_pos) = (work_qw.clone(), cur_pos);
                for idx in 0..=rendered.choice_boundary_pos {
                    let tok = rendered.token_ids[idx];
                    let out_h = work_qw.step_token(tok, self.generation.trunk.embed_row(tok));
                    cur_pos += 1;
                    *visit_hist.entry(idx).or_insert(0) += qcfg.num_layers;
                    if idx == rendered.state_boundary_pos {
                        h_state = out_h.clone();
                        post_state_qwen = work_qw.clone();
                        post_state_pos = cur_pos;
                    }
                    if idx == rendered.choice_boundary_pos {
                        h_choice = out_h;
                    }
                }
                (
                    cow,
                    StagedTrunkContinuation::Qwen4 {
                        post_state_qwen,
                        post_state_pos,
                        post_choice_qwen: work_qw,
                        post_choice_pos: cur_pos,
                    },
                )
            }
        };

        let (direct_scores, direct_status, direct_selected_id, direct_p_correct) = self
            .generation
            .direct_c1
            .score_candidates(&h_choice, &req.candidates)?;
        let baseline_passes = self
            .generation
            .graph_meta
            .allowed_depths
            .iter()
            .copied()
            .max()
            .unwrap_or(1);
        let (recommended_plan, legal_routes, rejected_routes) =
            self.generation.router.select_route_plan(
                &h_state,
                &h_choice,
                &direct_scores,
                &self.generation.graph_meta.legal_routes,
                &self.generation.graph_meta.allowed_depths,
                baseline_passes,
                caps,
            )?;
        let ticket_id = next_native_uid();
        let (invalidation_flag, abandoned_flag) = (
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        );
        self.active_ticket_id = Some(ticket_id);
        self.active_abandoned_flag = Some(Arc::clone(&abandoned_flag));

        Ok(StagedNativeStep {
            ticket_id,
            generation_id: self.generation.generation_id,
            activation_epoch: self.generation.activation_epoch,
            session_id: self.session_id,
            expected_pos: self.committed_pos,
            session_epoch: self.epoch,
            invalidation_flag,
            abandoned_flag,
            disarmed: false,
            created_at: Instant::now(),
            deadline_timeout: req.deadline_timeout,
            req: req.clone(),
            caps: caps.clone(),
            rendered,
            h_state,
            h_choice,
            candidate_bindings,
            direct_scores,
            direct_status,
            direct_selected_id,
            direct_p_correct,
            recommended_plan,
            legal_routes,
            rejected_routes,
            forecast_set: None,
            forecast_mode_used: None,
            forecast_signal_16d: None,
            missing_deep_prefix_tokens,
            stage_visit_histogram: visit_hist,
            cow_delta,
            trunk_state,
        })
    }
}

impl NativeSession for CausalNativeSession {
    fn stage(
        &mut self,
        req: &NativeSessionInput,
        caps: &RouteCaps,
    ) -> CoreResult<StagedNativeStep> {
        self.reclaim_abandoned_ticket_if_any();
        let avail_window = self.context_limit.saturating_sub(self.committed_pos);
        let rendered = self.generation.template.render_structured(
            &req.goal,
            &self.reconciled_history,
            &req.observation,
            &req.candidates,
            None,
            avail_window,
        )?;
        self.stage_rendered_with_accel(req, rendered, caps, None)
    }

    fn forecast(
        &mut self,
        step: &mut StagedNativeStep,
        mode: NativePredictorMode,
    ) -> CoreResult<ForecastSet> {
        self.validate_staged(step)?;
        if step.forecast_set.is_some() && step.caps.max_predictions <= 1 {
            return Err(diag_err(
                ComposeErrorCode::BudgetExceeded,
                self.generation.graph.semantic_digest(),
                "NativeSession::forecast",
                "max_predictions",
                format!("<= {}", step.caps.max_predictions),
                "second forecast escalation",
                "at most one forecast escalation per snapshot (§3.1)",
            ));
        }
        if step.candidate_bindings.is_empty() {
            return Err(CoreError::InvalidLayout(
                "forecast requires non-empty bound candidates",
            ));
        }
        let cost_w = self.generation.cost_spec.lambda_action as f32;
        let mut fset = self.generation.forecast_v3.forecast_open(
            &step.h_state,
            None,
            &step.candidate_bindings,
            cost_w,
            None,
        )?;
        if mode == NativePredictorMode::JamResidual
            && let Some(ref bridge) = self.generation.jam_bridge
        {
            for fc in &mut fset.candidates {
                if let Some(cb) = step
                    .candidate_bindings
                    .iter()
                    .find(|b| b.action_id == fc.action_id)
                {
                    let bridged =
                        bridge.forward_infer(&fc.predicted_successor, &cb.semantic_vector)?;
                    let delta_norm: f64 = bridged
                        .iter()
                        .zip(&fc.predicted_successor)
                        .map(|(&a, &b)| f64::from(a - b).abs())
                        .sum();
                    fc.predicted_successor = bridged;
                    fc.rank_score += delta_norm * 0.05;
                }
            }
            if let Some(best) = fset
                .candidates
                .iter()
                .max_by(|a, b| a.rank_score.total_cmp(&b.rank_score))
            {
                fset.best_action_id = Some(best.action_id.clone());
            }
        }
        let z_t = self
            .generation
            .forecast_v3
            .encode_online_state(&step.h_state)?;
        let sig_16d = self.generation.forecast_v3.wb_encoder.encode_t_observable(
            &z_t,
            &step.candidate_bindings,
            &fset,
        )?;
        step.forecast_set = Some(fset.clone());
        step.forecast_mode_used = Some(mode);
        step.forecast_signal_16d = Some(sig_16d);
        Ok(fset)
    }

    fn finish_choice(
        &mut self,
        step: StagedNativeStep,
        action_id: Option<String>,
    ) -> CoreResult<PendingNativeStep> {
        self.validate_staged(&step)?;
        let (mut scores, mut executed_route) = (step.direct_scores.clone(), ComputeRoute::Direct);
        if let Some(ref fset) = step.forecast_set {
            let by_id: BTreeMap<&str, f64> = fset
                .candidates
                .iter()
                .map(|c| (c.action_id.as_str(), c.rank_score))
                .collect();
            for row in &mut scores {
                if let Some(&fs) = by_id.get(row.action_id.as_str()) {
                    row.rank_score = fs;
                    row.choice_prob = None;
                }
            }
            executed_route = if step.forecast_mode_used == Some(NativePredictorMode::JamResidual) {
                ComputeRoute::Jam
            } else {
                ComputeRoute::Linear
            };
        }
        let (decision_status, final_selected) = match action_id {
            None => {
                executed_route = ComputeRoute::Abstain;
                (
                    if step.req.candidates.is_empty() {
                        ActionDecisionStatus::NeedsCandidates
                    } else {
                        ActionDecisionStatus::Abstain
                    },
                    None,
                )
            }
            Some(ref id) => {
                let Some(cand) = step.req.candidates.iter().find(|c| c.action_id == *id) else {
                    return Err(CoreError::Config(
                        "finish_choice action_id not in staged candidates",
                    ));
                };
                if step.req.candidates.len() <= 1 || cand.kind == ActionCandidateKind::NeedsArgs {
                    (ActionDecisionStatus::Abstain, None)
                } else {
                    (ActionDecisionStatus::Selected, Some(id.clone()))
                }
            }
        };
        let (next_inkling, next_qwen, next_pos) = match &step.trunk_state {
            StagedTrunkContinuation::Inkling2 {
                post_state_slots,
                post_state_pos,
                choice_staged_session,
                ..
            } => {
                let mut trimmed = choice_staged_session.clone();
                trimmed.slots = post_state_slots.clone();
                trimmed.pos = *post_state_pos;
                (Some(trimmed), None, *post_state_pos)
            }
            StagedTrunkContinuation::Qwen4 {
                post_state_qwen,
                post_state_pos,
                ..
            } => (None, Some(post_state_qwen.clone()), *post_state_pos),
        };
        let receipt = build_step_receipt(
            &self.generation,
            &step,
            executed_route,
            step.recommended_plan.baseline_passes,
            1,
            1,
            1,
            step.stage_visit_histogram.clone(),
            0,
            None,
            0,
            0,
            WritebackConsumptionStatus::Disabled,
            None,
            None,
            None,
        );
        let output = NativeStepOutput {
            h_state: step.h_state.clone(),
            h_choice: step.h_choice.clone(),
            final_hidden: None,
            logits: None,
            generated_tokens: Vec::new(),
            selected_action_id: final_selected,
            decision_status,
            scores,
            forecast: step.forecast_set.clone(),
            action_response: None,
            receipt,
        };
        let (ns, bank) = (
            self.cache_namespace.clone(),
            self.loop_residual_bank.clone(),
        );
        Ok(self.finalize_staged_to_pending(
            step,
            next_inkling,
            next_qwen,
            bank,
            next_pos,
            ns,
            output,
        ))
    }

    fn resume(&mut self, step: StagedNativeStep, plan: RoutePlan) -> CoreResult<PendingNativeStep> {
        self.validate_staged(&step)?;
        let lattice = LegalActionLattice {
            allowed_actions: Vec::new(),
            allowed_depths: self.generation.graph_meta.allowed_depths.clone(),
        };
        lattice.validate_compute_route(
            plan.selected_route,
            &step.legal_routes,
            Some(plan.scheduled_passes),
            self.generation.graph.semantic_digest(),
        )?;

        let (mut visit_hist, mut replay_tokens, mut replay_reason, mut lm_head_calls) =
            (step.stage_visit_histogram.clone(), 0_usize, None, 0_usize);
        let (mut wb_status, mut wb_alpha_used, mut wb_pre, mut wb_post) =
            (WritebackConsumptionStatus::Disabled, None, None, None);
        let (mut final_hidden_out, mut logits_out, mut generated_tokens) = (None, None, Vec::new());
        let mut next_residual_bank = self.loop_residual_bank.clone();

        let mut capture_cont = |cont: Inkling2ContinuationReceipt, has_wb: bool| {
            lm_head_calls += cont.lm_head_calls;
            wb_status = cont.writeback_status;
            wb_pre = cont.writeback_pre_digest;
            wb_post = cont.writeback_post_digest;
            if has_wb {
                wb_alpha_used = Some(cont.step.writeback_gate_alpha);
            }
            if plan.need_final_hidden {
                next_residual_bank = vec![cont.step.final_hidden.clone()];
                final_hidden_out = Some(cont.step.final_hidden);
            }
            if plan.need_logits {
                if let Some(best_tok) = greedy_argmax(&cont.step.logits) {
                    generated_tokens.push(best_tok);
                }
                logits_out = Some(cont.step.logits);
            }
        };

        let (next_inkling, next_qwen, next_pos) = match (&self.generation.trunk, &step.trunk_state)
        {
            (
                NativeTrunkBackend::Inkling2(weights),
                StagedTrunkContinuation::Inkling2 {
                    choice_staged_session,
                    choice_loop1_probe,
                    choice_epilogue_hidden,
                    ..
                },
            ) => {
                let wb_opt = (plan.schedule_writeback && step.caps.allow_writeback)
                    .then_some(self.generation.writeback.as_ref())
                    .flatten();
                let wb_mode = Inkling2WritebackEvalMode::TrainedEmbedded;

                if let NativePrefixDepthMode::ShallowH1FullSequence {
                    replay_token_budget,
                } = step.req.prefix_mode
                {
                    let missing = step.missing_deep_prefix_tokens;
                    if missing == 0 || replay_token_budget < missing {
                        return Err(diag_err(
                            ComposeErrorCode::BudgetExceeded,
                            self.generation.graph.semantic_digest(),
                            "NativeSession::resume",
                            "shallow_h1_cold_replay_budget",
                            format!(">= {missing}"),
                            replay_token_budget.to_string(),
                            "refusing to fabricate deep prefix KV from last H1 (C06)",
                        ));
                    }
                    let mut cold = self
                        .inkling_session
                        .as_ref()
                        .ok_or(CoreError::Config("missing base Inkling2 session"))?
                        .clone();
                    let (full_v, last_idx) = (
                        weights.spec.effective_layer_count(plan.scheduled_passes),
                        step.rendered.choice_boundary_pos,
                    );
                    for idx in 0..=last_idx {
                        let (mut ps, pr) = cold.probe_token_loop1(
                            weights,
                            step.rendered.token_ids[idx],
                            self.generation.direct_c0.as_ref(),
                        )?;
                        let is_last = idx == last_idx;
                        let cont = ps.continue_from_loop1_probe_with_options(
                            weights,
                            pr,
                            wb_mode,
                            if is_last { wb_opt } else { None },
                            is_last && plan.need_final_hidden,
                            is_last && plan.need_logits,
                            Some(plan.scheduled_passes),
                            if is_last {
                                step.forecast_signal_16d.as_ref()
                            } else {
                                None
                            },
                            None,
                        )?;
                        *visit_hist.entry(idx).or_insert(0) += full_v;
                        if is_last {
                            capture_cont(cont, wb_opt.is_some());
                        }
                        cold = ps;
                    }
                    replay_tokens = missing;
                    replay_reason = Some("shallow_h1_prefix_cold_replay_to_full_depth".to_string());
                    let p_after = cold.pos();
                    (Some(cold), None, p_after)
                } else if let Some(probe) = choice_loop1_probe.clone() {
                    let mut cont_sess = choice_staged_session.clone();
                    let rem_visits = weights
                        .spec
                        .effective_layer_count(plan.scheduled_passes)
                        .saturating_sub(probe.layers_executed);
                    let cont = cont_sess.continue_from_loop1_probe_with_options(
                        weights,
                        probe,
                        wb_mode,
                        wb_opt,
                        plan.need_final_hidden,
                        plan.need_logits,
                        Some(plan.scheduled_passes),
                        step.forecast_signal_16d.as_ref(),
                        None,
                    )?;
                    *visit_hist
                        .entry(step.rendered.choice_boundary_pos)
                        .or_insert(0) += rem_visits;
                    capture_cont(cont, wb_opt.is_some());
                    let p_after = cont_sess.pos();
                    (Some(cont_sess), None, p_after)
                } else {
                    let ep_h = choice_epilogue_hidden
                        .clone()
                        .unwrap_or_else(|| step.h_choice.clone());
                    if plan.need_final_hidden {
                        next_residual_bank = vec![ep_h.clone()];
                        final_hidden_out = Some(ep_h.clone());
                    }
                    if plan.need_logits {
                        let mut lgs = crate::inkling2_fused_math::parallel_matvec_f32(
                            &weights.lm_head,
                            &ep_h,
                            weights.spec.vocab_size,
                            weights.spec.hidden_size,
                        );
                        let unp = weights.spec.effective_unpadded_vocab();
                        if unp < lgs.len() {
                            lgs[unp..].fill(f32::NEG_INFINITY);
                        }
                        lm_head_calls += 1;
                        if let Some(best_tok) = greedy_argmax(&lgs) {
                            generated_tokens.push(best_tok);
                        }
                        logits_out = Some(lgs);
                    }
                    let s = choice_staged_session.clone();
                    let p_after = s.pos();
                    (Some(s), None, p_after)
                }
            }
            (
                NativeTrunkBackend::Qwen4(qcfg),
                StagedTrunkContinuation::Qwen4 {
                    post_choice_qwen,
                    post_choice_pos,
                    ..
                },
            ) => {
                if plan.need_final_hidden {
                    next_residual_bank = vec![step.h_choice.clone()];
                    final_hidden_out = Some(step.h_choice.clone());
                }
                if plan.need_logits {
                    let lgs = crate::inkling2_fused_math::parallel_matvec_f32(
                        &qcfg.lm_head,
                        &step.h_choice,
                        qcfg.vocab_size,
                        qcfg.hidden_dim,
                    );
                    lm_head_calls += 1;
                    if let Some(best_tok) = greedy_argmax(&lgs) {
                        generated_tokens.push(best_tok);
                    }
                    logits_out = Some(lgs);
                }
                (None, Some(post_choice_qwen.clone()), *post_choice_pos)
            }
            _ => {
                return Err(CoreError::InvalidLayout(
                    "mismatched trunk backend and continuation",
                ));
            }
        };

        let mut next_ns = self.cache_namespace.clone();
        next_ns.loop_passes = plan.scheduled_passes as u16;
        let receipt = build_step_receipt(
            &self.generation,
            &step,
            plan.selected_route,
            plan.baseline_passes,
            plan.recommended_passes,
            plan.scheduled_passes,
            plan.scheduled_passes,
            visit_hist,
            replay_tokens,
            replay_reason,
            generated_tokens.len(),
            lm_head_calls,
            wb_status,
            wb_alpha_used,
            wb_pre,
            wb_post,
        );
        let output = NativeStepOutput {
            h_state: step.h_state.clone(),
            h_choice: step.h_choice.clone(),
            final_hidden: final_hidden_out,
            logits: logits_out,
            generated_tokens,
            selected_action_id: None,
            decision_status: ActionDecisionStatus::Abstain,
            scores: step.direct_scores.clone(),
            forecast: step.forecast_set.clone(),
            action_response: None,
            receipt,
        };
        Ok(self.finalize_staged_to_pending(
            step,
            next_inkling,
            next_qwen,
            next_residual_bank,
            next_pos,
            next_ns,
            output,
        ))
    }

    fn commit(&mut self, mut pending: PendingNativeStep) -> CoreResult<NativeStepOutput> {
        self.validate_pending(&pending)?;
        pending.disarmed = true;
        if let Some(ink) = pending.next_inkling_session.take() {
            self.inkling_session = Some(ink);
        }
        if let Some(qw) = pending.next_qwen4_state.take() {
            self.qwen4_state = Some(qw);
        }
        self.loop_residual_bank = pending.next_loop_residual_bank.clone();
        self.committed_pos = pending.next_pos;
        self.rng_state = pending.next_rng_state;
        self.cache_namespace = pending.next_cache_namespace.clone();
        self.active_ticket_id = None;
        self.active_abandoned_flag = None;
        self.epoch = self.epoch.saturating_add(1);
        Ok(pending.output.clone())
    }

    fn reject(&mut self, mut pending: PendingNativeStep) -> CoreResult<()> {
        self.validate_pending(&pending)?;
        pending.disarmed = true;
        if let Some(ref mut ink) = self.inkling_session {
            ink.pos = pending.cow_delta.prior_pos;
            for (slot_idx, saved_slot) in &pending.cow_delta.dirty_inkling_slots {
                if let Some(dst) = ink.slots.get_mut(*slot_idx) {
                    *dst = saved_slot.clone();
                }
            }
        }
        if let Some(ref prior_qw) = pending.cow_delta.prior_qwen4_state {
            self.qwen4_state = Some(prior_qw.clone());
        }
        self.loop_residual_bank = pending.cow_delta.prior_loop_residual_bank.clone();
        self.committed_pos = pending.cow_delta.prior_pos;
        self.rng_state = pending.cow_delta.prior_rng_state;
        self.cache_namespace = pending.cow_delta.prior_cache_namespace.clone();
        self.active_ticket_id = None;
        self.active_abandoned_flag = None;
        self.epoch = self.epoch.saturating_add(1);
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn build_step_receipt(
    generation: &NativeGeneration,
    step: &StagedNativeStep,
    executed_route: ComputeRoute,
    baseline_passes: usize,
    recommended_passes: usize,
    scheduled_passes: usize,
    executed_passes: usize,
    visit_histogram: BTreeMap<usize, usize>,
    replay_tokens: usize,
    replay_reason: Option<String>,
    decode_tokens: usize,
    lm_head_calls: usize,
    writeback_status: WritebackConsumptionStatus,
    writeback_gate_alpha: Option<f32>,
    writeback_pre_digest: Option<String>,
    writeback_post_digest: Option<String>,
) -> RouteReceipt {
    let elapsed_ms = step.created_at.elapsed().as_secs_f64() * 1000.0;
    RouteReceipt {
        receipt_id: format!("rcpt-{}", step.ticket_id),
        request_id: step.req.request_id.clone(),
        release_id: generation.release_id.clone(),
        generation_id: generation.generation_id,
        activation_epoch: generation.activation_epoch,
        legal_routes: step.legal_routes.clone(),
        rejected_routes: step.rejected_routes.clone(),
        executed_route,
        budget_ms: step.caps.budget_ms,
        reserve_ms: step.caps.reserve_ms,
        elapsed_ms,
        baseline_passes,
        recommended_passes,
        scheduled_passes,
        executed_passes,
        visit_histogram,
        state_boundary_pos: Some(step.rendered.state_boundary_pos),
        choice_boundary_pos: Some(step.rendered.choice_boundary_pos),
        prefill_tokens: step.rendered.choice_boundary_pos + 1,
        replay_tokens,
        replay_reason,
        decode_tokens,
        lm_head_calls,
        predictor_batches: usize::from(step.forecast_set.is_some()),
        predicted_candidates: if step.forecast_set.is_some() {
            step.req.candidates.len()
        } else {
            0
        },
        writeback_status,
        writeback_gate_alpha,
        writeback_pre_digest,
        writeback_post_digest,
        peak_device_bytes: None,
        device: "cpu".to_string(),
        fallback_reason: None,
        shadow_overhead_ms: step.req.shadow_mode.then_some(elapsed_ms),
    }
}

/// Converts a committed [`NativeStepOutput`] into a wire-validated [`ActionResponseV1`].
pub fn build_action_response_from_step(
    req: &ActionRequestV1,
    generation: &NativeGeneration,
    step: &NativeStepOutput,
) -> CoreResult<ActionResponseV1> {
    let backend = match step.receipt.executed_route {
        ComputeRoute::Direct => ActionBackendUsed::Direct,
        ComputeRoute::Linear => ActionBackendUsed::Linear,
        ComputeRoute::Jam => ActionBackendUsed::Jam,
        _ => ActionBackendUsed::None,
    };
    let scores = if backend == ActionBackendUsed::None {
        Vec::new()
    } else {
        step.scores.clone()
    };
    let (p_correct, calibrator_digest) = if step.decision_status == ActionDecisionStatus::Selected {
        if let Some(ref cal) = generation.direct_c1.calibrator_digest {
            let best_p = scores
                .iter()
                .find(|s| Some(s.action_id.as_str()) == step.selected_action_id.as_deref())
                .and_then(|s| s.choice_prob)
                .unwrap_or(0.75);
            (Some(best_p), Some(cal.clone()))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };
    let resp = ActionResponseV1 {
        schema: TV_ACTION_RESPONSE_SCHEMA_V1.to_string(),
        request_id: req.request_id.clone(),
        question_id: req.question_id.clone(),
        step_id: req.step_id.clone(),
        revision: req.revision,
        catalog_generation: req.catalog_generation.clone(),
        policy_version: req.policy_version.clone(),
        profile_digest: req.profile_digest.clone(),
        expected_release: req.expected_release.clone(),
        request_digest: req.request_digest.clone(),
        generation_id: generation.generation_id,
        executed_release: generation.release_id.clone(),
        backend,
        status: step.decision_status,
        reason: step.receipt.executed_route.as_str().to_string(),
        selected_id: step.selected_action_id.clone(),
        scores,
        p_correct,
        calibrator_digest,
        fallback_reason: step.receipt.fallback_reason.clone(),
    };
    resp.validate_against_request(req, Some(generation.generation_id))?;
    Ok(resp)
}

fn greedy_argmax(logits: &[f32]) -> Option<u32> {
    logits
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
}

fn append_inkling_slot_bytes(slot: &Inkling2CausalKvConvSlot, buf: &mut Vec<u8>) {
    for &v in slot.k_flat.iter().chain(&slot.v_flat) {
        buf.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    for &p in &slot.pos_cache {
        buf.extend_from_slice(&(p as u64).to_le_bytes());
    }
    for conv in [
        &slot.k_conv.buf,
        &slot.v_conv.buf,
        &slot.attn_post_conv.buf,
        &slot.ffn_post_conv.buf,
    ] {
        for &v in conv {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
}

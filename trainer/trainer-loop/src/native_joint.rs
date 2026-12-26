//! Staged `S0–S4` native joint training, `(sample, token, site, pass, visit)` multi-task gradient
//! confluence (`C03`, `C04`), collapse audit (`C05`), and action-level grouped GRPO (`D15`, `A-N4-02`).

use crate::native_bptt::{Inkling2LoopedMicroGraph as Trunk, NativeCompositeHeads as Heads, *};
pub use crate::native_bptt::{
    SuccessorCollapseAuditReport, SuccessorEvalRecord, audit_successor_representation,
};
use crate::stream_step::{
    ParamDistributionKind as PDist, StreamStepCommitOutcome as CommitOut,
    TaskMicrobatchContribution as TaskMb, TransactionalStreamOptimizer as Tso,
};
use std::collections::{BTreeMap, BTreeSet};
use tensvode_autodiff_tape::ParamAliasTable;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{DeviceId, ParamId};
use tensvode_distributed_core::CollectiveCommunicator;
use tensvode_model_head::*;
use tensvode_model_ir::{TaskObjectiveKind as TK, *};
use tensvode_model_jam::{
    JamAttentionLora, JamResidualPredictor as JamPred, JamWindowBackwardInput,
    JamWindowBackwardOutput as JamOut,
};
use tensvode_optimizer_adamw::AdamWMoments;
use tensvode_optimizer_state::ParamMomentState;
use tensvode_trainer_checkpoint::{
    CheckpointTopology, NativeStreamCheckpointRoot as CkRoot, ShardedCheckpointState as ShSt,
};
use tensvode_trainer_rng::{SplitMixStream, TrainerRngSuite};
use tensvode_trainer_store::*;
use tensvode_trainer_stream::{ControllableEventTracker as EvTrk, VisitComputeOutcome as VcOut, *};

type Res<T> = CoreResult<T>;
type TgtEnc = PostCommitTargetStateEncoder;
type PMan = BTreeMap<ParamId, String>;
type CkPair = (CkRoot, ShSt);
type CalE = CalibratedSliceEntry;
type S4CalibOut = (CascadeChoiceCalibrator, CalE, CalE);
type Rpb = RoutePolicyPureBackward;
type JamSup = NativeJamWindowSupervision;
const TOPO_1: CheckpointTopology = CheckpointTopology {
    dp_size: 1,
    tp_size: 1,
    cp_size: 1,
    rank: 0,
};
const fn tk_i(k: TK) -> usize {
    match k {
        TK::Lm => 0,
        TK::Choice => 1,
        TK::Successor => 2,
        TK::Value => 3,
        TK::Completion => 4,
        TK::Route => 5,
        TK::Retention => 6,
    }
}

pub fn validate_joint_claim(claim_joint: bool, active_trunk_params: usize) -> Res<()> {
    req! { !claim_joint || active_trunk_params > 0, Unsupported, "V12: frozen trunk is not joint" }
    Ok(())
}
pub fn canonical_s2_jam_lora_layers(depth: usize) -> Res<Vec<usize>> {
    req! { depth >= 2, Config, "JAM depth must be >= 2" }
    Ok(vec![depth - 2, depth - 1])
}

#[derive(Clone, Debug)]
pub struct NativeJamWindowSupervision {
    pub state_token_positions: Vec<usize>,
    pub past_actions: Vec<PastExecutedAction>,
    pub state_times: Vec<f32>,
    pub state_valid: Vec<bool>,
    pub episode_ids: Vec<i64>,
    pub clock_profile: ClockProfileSpec,
    pub window_max_steps: usize,
    pub candidate: CandidateBinding,
    pub target_next_latent: Vec<f32>,
}
pub type ChoiceSupervision = (usize, Vec<bool>, Vec<usize>, Option<Vec<Vec<f32>>>);
#[derive(Clone, Debug)]
pub struct NativeWindowSample {
    pub tokens: Vec<u32>,
    pub lm_targets: Vec<Option<(usize, f64)>>,
    pub retention_kl_targets: Vec<(usize, Vec<f32>, f64)>,
    pub choice_tap_site: TapSiteKind,
    pub choice_supervision: Option<ChoiceSupervision>,
    pub state_boundary_pos: Option<usize>,
    pub jam_supervision: Option<NativeJamWindowSupervision>,
    pub value_targets: Option<ForecastSupervisionTargets>,
    pub route_supervision: Option<(PairedRouteSupervision, usize)>,
}
#[derive(Clone, Debug)]
pub struct NativeMultitaskWindowEval {
    pub all_tasks_empty: bool,
    pub weighted_total_loss: f64,
    pub task_denominators: BTreeMap<TK, f64>,
    pub task_loss_numerators: BTreeMap<TK, f64>,
    pub single_pass_trunk_grads: BTreeMap<ParamId, Vec<f64>>,
    pub microbatches: Vec<TaskMb>,
    pub bridge_gate_grad_sum: f64,
    pub historical_jam_h_state_grad_l2: f64,
}
fn jam_bwd(p: &JamPred, hh: &[Vec<f32>], j: &JamSup, dn: &[f32]) -> Res<JamOut> {
    p.forward_backward_window_full(&JamWindowBackwardInput {
        h_state_full_history: hh,
        past_executed_actions_full: &j.past_actions,
        state_times_full: &j.state_times,
        state_valid_full: &j.state_valid,
        episode_ids_full: &j.episode_ids,
        clock_profile: j.clock_profile.clone(),
        window_max_steps: j.window_max_steps,
        candidate: &j.candidate,
        d_next_jev: dn,
    })
}

struct TaskBucket {
    den: f64,
    num: f64,
    hg: BTreeMap<ParamId, Vec<f64>>,
    conf: GradientConfluenceAccumulator,
}
impl TaskBucket {
    fn new(b_sz: usize, seq: usize, h: usize) -> Self {
        Self {
            den: 0.0,
            num: 0.0,
            hg: BTreeMap::new(),
            conf: GradientConfluenceAccumulator::new(b_sz, seq, h),
        }
    }
    fn add(&mut self, dn: f64, ln: f64) {
        self.den += dn;
        self.num += ln;
    }
    fn hg(&mut self, id: u32, g: &[f32]) {
        push_f32_grad(&mut self.hg, ParamId(id), g);
    }
    fn hg2(&mut self, i0: u32, g0: &[f32], i1: u32, g1: &[f32]) {
        self.hg(i0, g0);
        self.hg(i1, g1);
    }
    fn inj(&mut self, c: ActivationTapCoord, d: &[f64]) -> Res<()> {
        self.conf.inject(c, d)
    }
    fn inj32(&mut self, c: ActivationTapCoord, d: &[f32]) -> Res<()> {
        self.conf.inject_f32(c, d, 1.0)
    }
    fn state_bwd(&mut self, w: &[f32], h_s: &[f32], dz: &[f32], sc: ActivationTapCoord) -> Res<()> {
        let (d_lat, h) = (dz.len(), h_s.len());
        let (mut dps, mut dhs) = (vec![0.0_f32; d_lat * h], vec![0.0_f64; h]);
        for r in 0..d_lat {
            let g = f64::from(dz[r]);
            for c in 0..h {
                dps[r * h + c] = (g * f64::from(h_s[c])) as f32;
                dhs[c] += f64::from(w[r * h + c]) * g;
            }
        }
        self.hg2(7010, &dps, 7011, dz);
        self.inj(sc, &dhs)
    }
}
pub fn evaluate_native_multitask_window(
    trunk: &Trunk,
    heads: &Heads,
    samples: &[NativeWindowSample],
    weights: &TaskObjectiveWeights,
    trainable_ids: &BTreeSet<ParamId>,
) -> Res<NativeMultitaskWindowEval> {
    weights.validate()?;
    req! { !samples.is_empty(), Config, "empty window samples" }
    let (b_sz, seq, tc) = (samples.len(), samples[0].tokens.len(), &trunk.cfg);
    let (h, lp, v_sz) = (tc.hidden_dim, tc.loop_passes, tc.vocab_size);
    let (mut toks, mut flm) = (Vec::new(), Vec::new());
    for s in samples {
        req! { s.tokens.len() == seq && s.lm_targets.len() == seq, InvalidLayout, "inhomogeneous seq_len" }
        toks.extend_from_slice(&s.tokens);
        flm.extend_from_slice(&s.lm_targets);
    }
    let taps = trunk.eval_taps(&toks, b_sz, seq, &flm)?;
    let mut bks: [TaskBucket; 7] = std::array::from_fn(|_| TaskBucket::new(b_sz, seq, h));
    let (ep_h, lm_w) = (&taps.epilogue_post_mix_norm, &trunk.lm_head_weights);
    let (lm_num, lm_den, dh_lm, _) = sharded_ce(ep_h, lm_w, &flm, tc.vocab_shards, false)?;
    if lm_den > 0.0 && weights.lm > 0.0 {
        bks[0].add(lm_den, lm_num);
        for (row, _) in flm.iter().enumerate().filter(|(_, t)| t.is_some()) {
            let crd = TapSiteKind::EpiloguePostMixNorm.coord(row / seq, row % seq, lp, 0);
            bks[0].inj(crd, &dh_lm[row * h..(row + 1) * h])?;
        }
    }
    let (mut gate_grad, mut hist_l2_sq) = (0.0_f64, 0.0_f64);
    for (b, s) in samples.iter().enumerate() {
        if let Some((c_pos, ref mask, ref ok_i, ref c0_e)) = s.choice_supervision
            && weights.choice > 0.0
        {
            let h_c = taps.slice_f32(s.choice_tap_site, b * seq + c_pos, h);
            let crd = s.choice_tap_site.coord(b, c_pos, 1, 0);
            if let (Some(c0), Some(embs)) = (&heads.c0_head, c0_e) {
                let (ln, vc, dw, db, dh) = c0_choice_loss_and_grads(c0, &h_c, embs, mask, ok_i)?;
                if vc > 0 {
                    bks[1].add(vc as f64, ln);
                    bks[1].hg2(7002, &dw, 7003, &db);
                    bks[1].inj32(crd, &dh)?;
                }
            } else {
                let bw = heads.c1_head.loss_and_grads(&h_c, mask, ok_i)?;
                if bw.valid_count > 0 {
                    bks[1].add(bw.valid_count as f64, bw.loss_numerator);
                    bks[1].hg(7001, &bw.d_w_choice);
                    bks[1].inj32(crd, &bw.d_h_choice)?;
                }
            }
        }
        if let Some(ref js) = s.jam_supervision
            && weights.successor > 0.0
        {
            req! { js.state_token_positions.iter().all(|&p| p < seq), InvalidLayout, "JAM state pos OOB" }
            let mut h_hist = Vec::with_capacity(js.state_token_positions.len());
            for &p in &js.state_token_positions {
                h_hist.push(taps.slice_f32(TapSiteKind::Loop1RawH1, b * seq + p, h));
            }
            let jp = &heads.jam_predictor;
            let d_lat = jp.jev_head.latent_dim;
            req! { js.target_next_latent.len() == d_lat, InvalidLayout, "JAM target_next_latent" }
            let fwd0 = jam_bwd(jp, &h_hist, js, &vec![0.0_f32; d_lat])?;
            let (inv_d, mut mse, mut d_next) = (1.0 / (d_lat as f64), 0.0, vec![0.0_f32; d_lat]);
            for i in 0..d_lat {
                let df = f64::from(fwd0.next_jev[i]) - f64::from(js.target_next_latent[i]);
                (mse, d_next[i]) = (mse + 0.5 * df * df * inv_d, (df * inv_d) as f32);
            }
            let bwd = jam_bwd(jp, &h_hist, js, &d_next)?;
            let bb = &bwd.bridge_bwd;
            gate_grad += f64::from(bb.d_gate);
            bks[2].add(1.0, mse);
            bks[2].hg2(7010, &bwd.d_p_s, 7011, &bwd.d_b_s);
            bks[2].hg2(7012, &bwd.d_w_z, 7013, &bwd.d_w_a);
            bks[2].hg(7014, &bwd.d_b_linear);
            bks[2].hg2(7030, &bwd.d_p_in_weight, 7031, &bwd.d_p_in_bias);
            bks[2].hg2(7032, &bwd.d_p_cond_weight, 7033, &bwd.d_p_cond_bias);
            bks[2].hg2(7034, &bb.d_u_mat, 7035, &bb.d_v_mat);
            bks[2].hg2(7036, &bb.d_bias, 7037, &[bb.d_gate]);
            accumulate_jam_lora_grads(&mut bks[2].hg, &bwd.lora_grads);
            let n_st = js.state_token_positions.len();
            for (tau, &pos) in js.state_token_positions.iter().enumerate() {
                let dh = &bwd.d_h_state_full[tau];
                if tau + 1 < n_st {
                    hist_l2_sq += dh.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
                }
                bks[2].inj32(TapSiteKind::Loop1RawH1.coord(b, pos, 1, 0), dh)?;
            }
        }
        if let (Some(s_pos), Some(vt)) = (s.state_boundary_pos, &s.value_targets) {
            let h_s = taps.slice_f32(TapSiteKind::Loop1RawH1, b * seq + s_pos, h);
            let jh = &heads.jam_predictor.jev_head;
            let z_t = jh.encode_online_state(&h_s)?;
            let sc = TapSiteKind::Loop1RawH1.coord(b, s_pos, 1, 0);
            if (vt.task_value.is_some() || vt.compute_gain.is_some()) && weights.value > 0.0 {
                let ov = ForecastSupervisionTargets {
                    task_value: vt.task_value,
                    compute_gain: vt.compute_gain,
                    ..Default::default()
                };
                let bw = jh.compute_value.loss_and_grads_pure(&z_t, &ov, None)?;
                let cnt = bw.value_term.valid_count + bw.compute_gain_term.valid_count;
                if cnt > 0 {
                    let vn = bw.value_term.numerator + bw.compute_gain_term.numerator;
                    bks[3].add(cnt as f64, vn);
                    bks[3].hg2(7015, &bw.d_w_value, 7016, &[bw.d_b_value]);
                    bks[3].hg2(7019, &bw.d_w_gain, 7020, &[bw.d_b_gain]);
                    bks[3].hg2(7021, &bw.d_w_uncertainty, 7022, &[bw.d_b_uncertainty]);
                    bks[3].state_bwd(&jh.state_proj, &h_s, &bw.d_z_t, sc)?;
                }
            }
            if vt.completion.is_some() && weights.completion > 0.0 {
                let oc = ForecastSupervisionTargets {
                    completion: vt.completion,
                    ..Default::default()
                };
                let bw = jh.compute_value.loss_and_grads_pure(&z_t, &oc, None)?;
                let ct = &bw.completion_term;
                if ct.valid_count > 0 {
                    bks[4].add(ct.valid_count as f64, ct.numerator);
                    bks[4].hg2(7017, &bw.d_w_completion, 7018, &[bw.d_b_completion]);
                    bks[4].state_bwd(&jh.state_proj, &h_s, &bw.d_z_t, sc)?;
                }
            }
        }
        if let (Some(s_pos), Some((r_sup, ck))) = (s.state_boundary_pos, &s.route_supervision)
            && weights.route > 0.0
        {
            let c_pos = s.choice_supervision.as_ref().map_or(s_pos, |cs| cs.0);
            let h_s = taps.slice_f32(TapSiteKind::Loop1RawH1, b * seq + s_pos, h);
            let h_c = taps.slice_f32(s.choice_tap_site, b * seq + c_pos, h);
            let bw = eval_route(heads, &h_s, &h_c, *ck, r_sup)?;
            let cnt = bw.valid_gain_pairs + bw.valid_route_ce_count;
            if cnt > 0 {
                let g = &bw.grads;
                let rn = bw.huber_loss_numerator + bw.route_ce_loss_numerator;
                bks[5].add(cnt as f64, rn);
                bks[5].hg2(7040, &g.d_state_proj, 7041, &g.d_choice_proj);
                bks[5].hg2(7042, &g.d_head_weight, 7043, &g.d_head_bias);
                bks[5].inj32(TapSiteKind::Loop1RawH1.coord(b, s_pos, 1, 0), &bw.d_h_state)?;
                bks[5].inj32(s.choice_tap_site.coord(b, c_pos, 1, 0), &bw.d_h_choice)?;
            }
        }
        if !s.retention_kl_targets.is_empty() && weights.retention > 0.0 {
            for &(t_pos, ref t_probs, w_kl) in &s.retention_kl_targets {
                req! { t_pos < seq && t_probs.len() == v_sz && w_kl.is_finite() && w_kl > 0.0, InvalidLayout, "retention_kl" }
                let hr = &ep_h[(b * seq + t_pos) * h..][..h];
                let (kl, d_hr) = retention_kl_row(hr, lm_w, t_probs, w_kl);
                let crd = TapSiteKind::EpiloguePostMixNorm.coord(b, t_pos, lp, 0);
                bks[6].add(w_kl, w_kl * kl);
                bks[6].inj(crd, &d_hr)?;
            }
        }
    }
    let denoms: BTreeMap<TK, f64> = TK::ALL.into_iter().map(|k| (k, bks[tk_i(k)].den)).collect();
    let nums: BTreeMap<TK, f64> = TK::ALL.into_iter().map(|k| (k, bks[tk_i(k)].num)).collect();
    let mut joint_conf = GradientConfluenceAccumulator::new(b_sz, seq, h);
    let (mut tot_loss, mut mbs) = (0.0_f64, Vec::new());
    let decl_tr: Vec<ParamId> = trainable_ids.iter().copied().collect();
    for kind in TK::ALL {
        let (bk, lam_j) = (&bks[tk_i(kind)], weights.weight_for(kind));
        if bk.den > 0.0 && lam_j != 0.0 {
            tot_loss += lam_j * (bk.num / bk.den);
            joint_conf.merge_scaled(&bk.conf, lam_j / bk.den);
            let mut t_bptt = trunk.bptt_conf(&toks, b_sz, seq, &bk.conf)?;
            for (&pid, gv) in &bk.hg {
                if trainable_ids.contains(&pid) {
                    t_bptt.accumulate(pid, gv)?;
                }
            }
            mbs.push(TaskMb {
                task: kind,
                loss_numerator: bk.num,
                valid_weight_sum: bk.den,
                visit_grads: t_bptt.to_logical_visit_grads(&decl_tr),
            });
        }
    }
    let all_empty = denoms.values().all(|&n| n == 0.0);
    let mut t_grads = BTreeMap::new();
    if !all_empty {
        t_grads = trunk.bptt_conf(&toks, b_sz, seq, &joint_conf)?.grads;
    }
    Ok(NativeMultitaskWindowEval {
        all_tasks_empty: all_empty,
        weighted_total_loss: tot_loss,
        task_denominators: denoms,
        task_loss_numerators: nums,
        single_pass_trunk_grads: t_grads,
        microbatches: mbs,
        bridge_gate_grad_sum: if all_empty { 0.0 } else { gate_grad },
        historical_jam_h_state_grad_l2: if all_empty { 0.0 } else { hist_l2_sq.sqrt() },
    })
}
fn eval_route(h: &Heads, hs: &[f32], hc: &[f32], k: usize, s: &PairedRouteSupervision) -> Res<Rpb> {
    let obs = RouteObservationFeatures {
        h_state: hs,
        h_choice: hc,
        candidate_count: k,
        bound_ratio: 1.0,
        needs_args_count: 0,
        direct_entropy_nats: 0.5,
        top1_prob: 0.6,
        top2_margin: 0.2,
        direct_calibrated_supported: true,
        risk_level: 0.1,
        history_progress: 0.5,
        remaining_budget_ms: 500,
        queue_wait_ms: 10,
        action_only_request: false,
        snapshot_valid: true,
        cancelled: false,
    };
    let acc = RouteUtilityAccounting::NetUtilityComputeAlreadyDeducted;
    h.route_head
        .loss_and_grads_paired_pure(&obs, &h.route_cost_table, acc, s, 1.0)
}
fn retention_kl_row(hr: &[f64], lm_w: &[f64], t_probs: &[f32], w_kl: f64) -> (f64, Vec<f64>) {
    let (h, v_sz) = (hr.len(), t_probs.len());
    let logits: Vec<f64> = (0..v_sz)
        .map(|v| (0..h).map(|d| lm_w[v * h + d] * hr[d]).sum())
        .collect();
    let lse = lse_iter(logits.iter().copied());
    let (mut kl, mut d_hr) = (0.0_f64, vec![0.0_f64; h]);
    for v in 0..v_sz {
        let (pt, lps) = (f64::from(t_probs[v]).max(0.0), logits[v] - lse);
        if pt > 0.0 {
            kl += pt * (pt.ln() - lps);
        }
        let gl = w_kl * (lps.exp() - pt);
        for d in 0..h {
            d_hr[d] += gl * lm_w[v * h + d];
        }
    }
    (kl, d_hr)
}
#[derive(Clone, Debug, PartialEq)]
pub struct GradientConfluenceAuditReport {
    pub max_inf_error: f64,
    pub per_branch_inf_norms: BTreeMap<TK, f64>,
    pub disconnect_sensitivity_verified: bool,
}
pub fn audit_gradient_confluence(
    trunk: &Trunk,
    heads: &Heads,
    samples: &[NativeWindowSample],
    weights: &TaskObjectiveWeights,
    trainable_ids: &BTreeSet<ParamId>,
) -> Res<GradientConfluenceAuditReport> {
    let joint = evaluate_native_multitask_window(trunk, heads, samples, weights, trainable_ids)?;
    let (mut summed, mut norms) = (BTreeMap::<ParamId, Vec<f64>>::new(), BTreeMap::new());
    for mb in &joint.microbatches {
        let (lam, inv_n) = (weights.weight_for(mb.task), 1.0 / mb.valid_weight_sum);
        let mut bi = 0.0_f64;
        for vg in &mb.visit_grads {
            let (pid, n) = (vg.logical_param_id, vg.grad_numerator.len());
            if joint.single_pass_trunk_grads.contains_key(&pid) {
                let dst = summed.entry(pid).or_insert_with(|| vec![0.0; n]);
                for (d, &gn) in dst.iter_mut().zip(&vg.grad_numerator) {
                    let g_j = f64::from(gn) * inv_n;
                    bi = bi.max(g_j.abs());
                    *d += lam * g_j;
                }
            }
        }
        norms.insert(mb.task, bi);
    }
    let mut max_err = 0.0_f64;
    for (&pid, jg) in &joint.single_pass_trunk_grads {
        let Some(sg) = summed.get(&pid) else {
            return Err(CoreError::ArtifactVerify("missing branch grad"));
        };
        for (&a, &b) in jg.iter().zip(sg) {
            max_err = max_err.max((a - b).abs());
        }
    }
    req! { max_err <= 1e-5, ArtifactVerify, "C03: confluence L_inf > 1e-5" }
    let mut no_ch_w = *weights;
    no_ch_w.choice = 0.0;
    let no_ch = evaluate_native_multitask_window(trunk, heads, samples, &no_ch_w, trainable_ids)?;
    let mut diff_ch = 0.0_f64;
    for (&pid, jg) in &joint.single_pass_trunk_grads {
        let z = vec![0.0; jg.len()];
        let og = no_ch.single_pass_trunk_grads.get(&pid).unwrap_or(&z);
        for (&a, &b) in jg.iter().zip(og) {
            diff_ch = diff_ch.max((a - b).abs());
        }
    }
    req! { norms.get(&TK::Choice).copied().unwrap_or(0.0) == 0.0 || diff_ch > 1e-9, ArtifactVerify, "C03: choice disconnect" }
    Ok(GradientConfluenceAuditReport {
        max_inf_error: max_err,
        per_branch_inf_norms: norms,
        disconnect_sensitivity_verified: true,
    })
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BehaviorPolicyOrigin {
    SampledOnPolicy,
    GreedyArgmax,
    HumanEdited,
    FallbackRule,
    ApprovalSubstituted,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrpoSubsamplingMode {
    Full100,
    Uniform25,
    Importance25,
}
#[derive(Clone, Debug)]
pub struct GrpoSubchoiceRecord {
    pub behavior_logp: Option<f64>,
    pub current_logp: f64,
    pub ref_logp: Option<f64>,
    pub selected_prob: f64,
    pub d_logp_d_param: BTreeMap<ParamId, Vec<f64>>,
}
#[derive(Clone, Debug)]
pub struct GrpoActionRecord {
    pub origin: BehaviorPolicyOrigin,
    pub subchoices: Vec<GrpoSubchoiceRecord>,
}
#[derive(Clone, Debug)]
pub struct GrpoTrajectoryRecord {
    pub episode_id: String,
    pub terminal_return: f64,
    pub actions: Vec<GrpoActionRecord>,
}
#[derive(Clone, Debug)]
pub struct GrpoGroup {
    pub group_id: String,
    pub trajectories: Vec<GrpoTrajectoryRecord>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct GrpoStepTelemetry {
    pub mode: GrpoSubsamplingMode,
    pub total_groups: usize,
    pub skipped_zero_advantage_groups: usize,
    pub total_actions: usize,
    pub sampled_actions: usize,
    pub updated_subchoices: usize,
    pub surrogate_loss: f64,
    pub mean_kl: f64,
    pub effective_sample_size: f64,
    pub grad_variance_estimate: f64,
    pub relative_update_cost: f64,
}
fn validate_grpo_group(grp: &GrpoGroup) -> Res<()> {
    req! { grp.trajectories.len() >= 2, Config, "GRPO group requires G >= 2" }
    for tr in &grp.trajectories {
        req! { !tr.actions.is_empty() && tr.terminal_return.is_finite(), InvalidLayout, "invalid GRPO traj" }
        for act in &tr.actions {
            req! { act.origin == BehaviorPolicyOrigin::SampledOnPolicy, ArtifactVerify, "A-N4-02: non-sampled" }
            req! { !act.subchoices.is_empty(), InvalidLayout, "empty subchoices in GRPO" }
            for sc in &act.subchoices {
                req! { sc.behavior_logp.is_some(), ArtifactVerify, "A-N4-02: missing behavior_logp" }
                let beh = sc.behavior_logp.unwrap_or(0.0);
                req! { beh.is_finite() && sc.current_logp.is_finite() && (0.0..=1.0).contains(&sc.selected_prob), NumericalFault, "GRPO logp" }
            }
        }
    }
    Ok(())
}
pub fn compute_action_level_grpo_step(
    groups: &[GrpoGroup],
    mode: GrpoSubsamplingMode,
    clip_eps: f64,
    kl_beta: f64,
    rng: &mut SplitMixStream,
) -> Res<(GrpoStepTelemetry, BTreeMap<ParamId, Vec<f64>>)> {
    req! { !groups.is_empty() && clip_eps.is_finite() && clip_eps > 0.0 && kl_beta.is_finite() && kl_beta >= 0.0, Config, "GRPO hp" }
    let (mut sk_z, mut t_act, mut s_act, mut t_sub, mut u_sub) = (0, 0, 0, 0, 0);
    let (mut l_acc, mut kl_s, mut kl_c, mut ws, mut wss) = (0.0, 0.0, 0_usize, 0.0, 0.0);
    let (mut anorms, mut pgrads) = (Vec::new(), BTreeMap::<ParamId, Vec<f64>>::new());
    for grp in groups {
        validate_grpo_group(grp)?;
        let rets: Vec<f64> = grp.trajectories.iter().map(|t| t.terminal_return).collect();
        let gf = rets.len() as f64;
        let mr = rets.iter().sum::<f64>() / gf;
        let sr = (rets.iter().map(|&r| (r - mr).powi(2)).sum::<f64>() / gf).sqrt();
        if sr <= 1e-12 {
            sk_z += 1;
            continue;
        }
        let mut items = Vec::new();
        for tr in &grp.trajectories {
            let (adv, ef) = ((tr.terminal_return - mr) / sr, tr.actions.len() as f64);
            for act in &tr.actions {
                let ns = act.subchoices.len();
                (t_act, t_sub) = (t_act + 1, t_sub + ns);
                let mp = act.subchoices.iter().map(|s| s.selected_prob).sum::<f64>() / (ns as f64);
                items.push((act, adv, ef, (adv.abs() * (1.0 - mp) / ef).max(0.0)));
            }
        }
        let (naf, sum_i) = (items.len() as f64, items.iter().map(|x| x.3).sum::<f64>());
        let (lo, hi) = (1.0 - clip_eps, 1.0 + clip_eps);
        for (act, adv, ef, sci) in items {
            if adv.abs() <= 1e-15 {
                continue;
            }
            let p_imp = (0.25 * naf * sci / sum_i.max(1e-30)).clamp(0.05, 1.0);
            let p_in = match mode {
                GrpoSubsamplingMode::Full100 => 1.0,
                GrpoSubsamplingMode::Uniform25 => 0.25,
                GrpoSubsamplingMode::Importance25 if sum_i > 0.0 => p_imp,
                GrpoSubsamplingMode::Importance25 => 0.25,
            };
            if mode != GrpoSubsamplingMode::Full100 && f64::from(rng.next_f32_unit()) >= p_in {
                continue;
            }
            (s_act, u_sub) = (s_act + 1, u_sub + act.subchoices.len());
            let ip = 1.0 / p_in;
            (ws, wss) = (ws + ip, wss + ip * ip);
            let (dsc, mut asq) = (ip / (gf * ef * (act.subchoices.len() as f64)), 0.0_f64);
            for sub in &act.subchoices {
                let clp = sub.current_logp;
                let rho = (clp - sub.behavior_logp.unwrap_or(0.0)).exp();
                let obj = (rho * adv).min(rho.clamp(lo, hi) * adv);
                let dr = sub.ref_logp.map(|rl| rl - clp);
                let kl = dr.map_or(0.0, |d| d.exp() - d - 1.0);
                if dr.is_some() {
                    (kl_s, kl_c) = (kl_s + kl, kl_c + 1);
                }
                l_acc += dsc * (-obj + kl_beta * kl);
                let uncl = (adv > 0.0 && rho <= hi) || (adv < 0.0 && rho >= lo);
                let kg = dr.map_or(0.0, |d| kl_beta * (1.0 - d.exp()));
                let d_cur = if uncl { kg - rho * adv } else { kg };
                for (&pid, dlogp) in &sub.d_logp_d_param {
                    let slot = pgrads.entry(pid).or_insert_with(|| vec![0.0; dlogp.len()]);
                    for (dst, &dl) in slot.iter_mut().zip(dlogp) {
                        let c = dsc * d_cur * dl;
                        (*dst, asq) = (*dst + c, asq + c * c);
                    }
                }
            }
            anorms.push(asq.sqrt());
        }
    }
    let nan = (anorms.len().max(1)) as f64;
    let mgn = anorms.iter().sum::<f64>() / nan;
    let mut vgn = 0.0;
    if anorms.len() > 1 {
        vgn = anorms.iter().map(|&x| (x - mgn).powi(2)).sum::<f64>() / nan;
    }
    let mut rel_c = 0.0;
    if t_sub > 0 {
        rel_c = (u_sub as f64) / (t_sub as f64);
    }
    Ok((
        GrpoStepTelemetry {
            mode,
            total_groups: groups.len(),
            skipped_zero_advantage_groups: sk_z,
            total_actions: t_act,
            sampled_actions: s_act,
            updated_subchoices: u_sub,
            surrogate_loss: l_acc,
            mean_kl: if kl_c > 0 { kl_s / (kl_c as f64) } else { 0.0 },
            effective_sample_size: if wss > 0.0 { (ws * ws) / wss } else { 0.0 },
            grad_variance_estimate: vgn,
            relative_update_cost: rel_c,
        },
        pgrads,
    ))
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rational128 {
    pub num: i128,
    pub den: i128,
}
fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
    (a, b) = (a.abs(), b.abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}
impl Rational128 {
    pub fn new(num: i128, den: i128) -> Res<Self> {
        req! { den != 0, NumericalFault, "zero denominator in Rational128" }
        let (sign, g) = (if den < 0 { -1 } else { 1 }, gcd_i128(num, den));
        Ok(Self {
            num: sign * (num / g),
            den: den.abs() / g,
        })
    }
    #[must_use]
    pub const fn zero() -> Self {
        Self { num: 0, den: 1 }
    }
    #[must_use]
    pub const fn one() -> Self {
        Self { num: 1, den: 1 }
    }
    pub fn checked_add(self, r: Self) -> Res<Self> {
        Self::new(self.num * r.den + r.num * self.den, self.den * r.den)
    }
    pub fn checked_sub(self, r: Self) -> Res<Self> {
        Self::new(self.num * r.den - r.num * self.den, self.den * r.den)
    }
    pub fn checked_mul(self, r: Self) -> Res<Self> {
        Self::new(self.num * r.num, self.den * r.den)
    }
    pub fn checked_div(self, r: Self) -> Res<Self> {
        Self::new(self.num * r.den, self.den * r.num)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactSamplingEnumerationReceipt {
    pub masks_enumerated: usize,
    pub full_gradient: Rational128,
    pub expected_corrected: Rational128,
    pub expected_uncorrected: Rational128,
}
pub fn verify_exact_inverse_inclusion_enumeration(
    episodes: &[Vec<Vec<i128>>],
    ps: &[Rational128],
) -> Res<ExactSamplingEnumerationReceipt> {
    req! { !episodes.is_empty() && episodes.iter().all(|e| !e.is_empty() && e.iter().all(|a| !a.is_empty())), Config, "empty ep" }
    let (g, mut terms) = (episodes.len() as i128, Vec::new());
    for ep in episodes {
        for act in ep {
            let s: i128 = act.iter().copied().sum();
            if s != 0 {
                let d = (act.len() as i128) * (ep.len() as i128) * g;
                terms.push(Rational128::new(s, d)?);
            }
        }
    }
    req! { terms.len() == ps.len() && !ps.is_empty() && ps.len() <= 16 && ps.iter().all(|p| p.num > 0 && p.num <= p.den), Config, "ps" }
    let (r0, r1, masks) = (Rational128::zero(), Rational128::one(), 1_usize << ps.len());
    let mut full = r0;
    for &t in &terms {
        full = full.checked_add(t)?;
    }
    let (mut est, mut wrong) = (r0, r0);
    for mask in 0..masks {
        let (mut w, mut sc, mut su) = (r1, r0, r0);
        for (bit, &p) in ps.iter().enumerate() {
            if (mask & (1 << bit)) != 0 {
                w = w.checked_mul(p)?;
                sc = sc.checked_add(terms[bit].checked_div(p)?)?;
                su = su.checked_add(terms[bit])?;
            } else {
                w = w.checked_mul(r1.checked_sub(p)?)?;
            }
        }
        est = est.checked_add(w.checked_mul(sc)?)?;
        wrong = wrong.checked_add(w.checked_mul(su)?)?;
    }
    req! { est == full && wrong != full, ArtifactVerify, "inverse-inclusion exactness failed" }
    Ok(ExactSamplingEnumerationReceipt {
        masks_enumerated: masks,
        full_gradient: full,
        expected_corrected: est,
        expected_uncorrected: wrong,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisjointSplitManifest {
    pub train_trajectories: BTreeSet<String>,
    pub val_trajectories: BTreeSet<String>,
    pub calibrate_stage1_trajectories: BTreeSet<String>,
    pub calibrate_stage2_trajectories: BTreeSet<String>,
    pub test_trajectories: BTreeSet<String>,
}
impl DisjointSplitManifest {
    pub fn validate_strict_disjoint(&self) -> Res<()> {
        let sets = [
            &self.train_trajectories,
            &self.val_trajectories,
            &self.calibrate_stage1_trajectories,
            &self.calibrate_stage2_trajectories,
            &self.test_trajectories,
        ];
        req! { sets.iter().all(|s| !s.is_empty()), Config, "A-N3-02: empty split" }
        for i in 0..sets.len() {
            req! { sets[(i + 1)..].iter().all(|o| sets[i].is_disjoint(o)), ArtifactVerify, "A-N3-02: split leakage" }
        }
        Ok(())
    }
}

fn head_allowed(st: TrainingStageId, id: ParamId) -> bool {
    let s1 = matches!(id.0, 7010..=7011 | 7030..=7037);
    match st {
        TrainingStageId::S0 => matches!(id.0, 7001..=7003 | 7010..=7022),
        TrainingStageId::S1 => s1,
        TrainingStageId::S2 => s1 || id.0 >= PID_JAM_LORA_BASE,
        TrainingStageId::S3 => true,
        TrainingStageId::S4 => matches!(id.0, 7040..=7043),
    }
}
fn to_pms(m: &AdamWMoments) -> ParamMomentState {
    ParamMomentState {
        exp_avg: m.m.clone(),
        exp_avg_sq: m.v.clone(),
    }
}
fn to_adm(m: ParamMomentState) -> AdamWMoments {
    AdamWMoments {
        m: m.exp_avg,
        v: m.exp_avg_sq,
    }
}

#[derive(Debug)]
pub struct NativeJointStageRunner {
    pub run_id: String,
    pub stage: TrainingStageId,
    pub trunk: Trunk,
    pub heads: Heads,
    pub target_encoder: TgtEnc,
    pub optimizer: Tso,
    pub math_plan: NativeTrainPlan,
    pub trainable_manifest: PMan,
    pub frozen_digests: PMan,
    pub locked_cost_spec: CostNormalizationSpec,
    pub s0_base_temperature: f64,
}
impl NativeJointStageRunner {
    #[allow(clippy::too_many_arguments)]
    pub fn build_for_stage(
        run_id: impl Into<String>,
        stage: TrainingStageId,
        mut trunk: Trunk,
        mut heads: Heads,
        explicit_trunk_manifest: Option<PMan>,
        claim_joint: bool,
        opt_spec: UnifiedOptimizerSpec,
        obj_weights: TaskObjectiveWeights,
        cost_spec: CostNormalizationSpec,
        target_warmup_steps: u64,
        target_ema_decay: Option<f32>,
        seed: u64,
    ) -> Res<Self> {
        cost_spec.validate()?;
        opt_spec.validate()?;
        obj_weights.validate()?;
        let run_id = run_id.into();
        if stage == TrainingStageId::S2 && heads.jam_predictor.lora.is_none() {
            let jr = &heads.jam_predictor.jam;
            let ls = canonical_s2_jam_lora_layers(jr.config.depth)?;
            heads.jam_predictor.lora = Some(JamAttentionLora::try_new_for_predictor(
                jr, 8, 16.0, &ls, seed,
            )?);
        }
        let trunk_man = explicit_trunk_manifest.unwrap_or_default();
        req! { stage != TrainingStageId::S3 || !trunk_man.is_empty(), Unsupported, "V12: S3 needs trunk manifest" }
        req! { stage == TrainingStageId::S3 || trunk_man.is_empty(), Config, "trunk frozen outside S3" }
        validate_joint_claim(claim_joint || stage == TrainingStageId::S3, trunk_man.len())?;
        trunk.configure_trunk_trainable_manifest(&trunk_man)?;
        let (mut table, mut regs) = (ParamAliasTable::new(), Vec::new());
        let (mut master, mut di) = (BTreeMap::new(), BTreeMap::new());
        let (mut fm, mut fdig, mut tman) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
        let mut items = Vec::new();
        for (i, n, w) in trunk.frozen_base_tensors() {
            items.push((i, n, w, false));
        }
        items.extend(trunk.all_trunk_adapter_params());
        for (i, n, w) in heads.all_head_params() {
            items.push((i, n, w, head_allowed(stage, i)));
        }
        let mut off = 0_u64;
        for (pid, name, w, tr) in items {
            let bl = (w.len() as u64) * 4;
            let src = ParamSourceSlice {
                shard_rel_path: "native_composite.safetensors".into(),
                tensor_name: name.clone(),
                byte_offset: off,
                byte_len: bl,
                wire_dtype: DType::FP32,
                shape: vec![w.len() as u64],
            };
            off += bl;
            let f_sha = (!tr).then(|| compute_f32_slice_sha256(&w));
            if tr {
                table.register_owned(pid, w.len())?;
                master.insert(pid, w);
                di.insert(pid, PDist::ReplicatedAdapter);
                tman.insert(pid, name.clone());
            } else {
                table.register_frozen(pid, &w, None)?;
                fm.insert(pid, w);
                fdig.insert(pid, f_sha.clone().unwrap_or_default());
            }
            regs.push(LogicalParamRegistration {
                logical_param_id: pid,
                logical_name: name,
                declared_canonical_id: Some(pid),
                declared_alias_group: None,
                transform: AliasLayoutTransform::Identity,
                trainable: tr,
                weight_decay: tr && pid != PID_BRIDGE_GATE,
                explicitly_cloned_from: None,
                source: Some(src),
                preferred_owner_rank: Some(0),
                frozen_sha256: f_sha,
            });
        }
        let scope = if stage == TrainingStageId::S3 {
            TrainableScopeKind::JointLora
        } else {
            TrainableScopeKind::HeadsOnly
        };
        let obs_c = BTreeMap::from([("loop1_h1".into(), sha256_hex(b"loop1_raw_h1"))]);
        let mut math_plan = NativeTrainPlan {
            schema: TV_NATIVE_TRAIN_PLAN_SCHEMA_V1.into(),
            graph_semantic_digest: sha256_hex(b"inkling2-composite-graph-v1"),
            base_weights_sha256: sha256_hex(b"inkling2-base-weights-v1"),
            template_sha256: sha256_hex(b"tv-native-template-v1"),
            observation_contracts: obs_c,
            stage,
            scope_kind: scope,
            trainable_param_ids: tman.values().cloned().collect(),
            frozen_param_ids: fdig.keys().map(|k| k.0.to_string()).collect(),
            canonical_alias_groups: BTreeMap::new(),
            objective_weights: obj_weights,
            reduction_rule: "per_task_global_valid".into(),
            cost_spec,
            optimizer: opt_spec.clone(),
            compute_dtype: "fp32".into(),
            seed,
            math_plan_digest: String::new(),
        };
        let d = math_plan.seal_math_digest()?;
        let cat = ParamCatalog::build_from_alias_table(&table, &regs, 1, 1)?;
        let h = VersionedHostStore::new(cat, master, PinnedSlabPool::new(4, 65_536, 262_144)?, 1)?;
        let cb = CandidateBackendPolicy::RamBounded {
            max_bytes: 32 << 20,
        };
        let c = CandidateStagingStore::new(1, cb)?;
        let e = target_ema_decay.map(f64::from);
        let (s, r) = (TrainerRngSuite::new(seed, 0), "per_task_global_valid");
        let (os, ow) = (opt_spec, obj_weights);
        let optimizer = Tso::new(d, os, ow, r, di, fm, h, c, e, false, 2, 0, s)?;
        let jh = &heads.jam_predictor.jev_head;
        let (sp, sb) = (jh.state_proj.clone(), jh.state_bias.clone());
        let (hd, ld, wu) = (jh.hidden_dim, jh.latent_dim, target_warmup_steps);
        let target_encoder = TgtEnc::new(hd, ld, sp, sb, wu, target_ema_decay, 1)?;
        Ok(Self {
            run_id,
            stage,
            trunk,
            heads,
            target_encoder,
            optimizer,
            math_plan,
            trainable_manifest: tman,
            frozen_digests: fdig,
            locked_cost_spec: cost_spec,
            s0_base_temperature: 1.0,
        })
    }
    #[must_use]
    pub fn model_content_digest(&self) -> String {
        let mut raw = Vec::new();
        let mut pw = |id: ParamId, w: &[f32]| {
            raw.extend_from_slice(&id.0.to_le_bytes());
            for v in w {
                raw.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        };
        for (id, _, w) in self.trunk.frozen_base_tensors() {
            pw(id, &w);
        }
        for (id, _, w, _) in self.trunk.all_trunk_adapter_params() {
            pw(id, &w);
        }
        for (id, _, w) in self.heads.all_head_params() {
            if !matches!(id.0, 7040..=7043) {
                pw(id, &w);
            }
        }
        sha256_hex(&raw)
    }
    pub fn step_window_streamed(
        &mut self,
        samples: &[NativeWindowSample],
        mode: StreamExecutionMode,
        cursor: u64,
        comm: &dyn CollectiveCommunicator,
    ) -> Res<(NativeMultitaskWindowEval, CommitOut)> {
        let tr_set: BTreeSet<ParamId> = self.trainable_manifest.keys().copied().collect();
        let ow = &self.math_plan.objective_weights;
        let eval =
            evaluate_native_multitask_window(&self.trunk, &self.heads, samples, ow, &tr_set)?;
        if eval.all_tasks_empty {
            return Ok((eval, self.optimizer.step_window(&[], cursor, None, comm)?));
        }
        let routed = self.route_stream(mode, cursor, &eval.microbatches)?;
        let commit = self.optimizer.step_window(&routed, cursor, None, comm)?;
        if let CommitOut::Committed {
            new_param_version: nv,
            global_step: gs,
            ..
        } = &commit
        {
            let cw = self.optimizer.host_store().all_trainable_master_weights();
            self.trunk.sync_trainable_from_fp32(cw)?;
            self.heads.sync_from_fp32(cw);
            let jh = &self.heads.jam_predictor.jev_head;
            let _ =
                self.target_encoder
                    .update_post_commit(*gs, *nv, &jh.state_proj, &jh.state_bias)?;
        }
        Ok((eval, commit))
    }
    pub fn export_checkpoint_bundle(&self, m: &str, s: &str, p: &str, ok: bool) -> Res<CkPair> {
        let sn = self.optimizer.export_exact_checkpoint();
        let tm_ref = &self.trainable_manifest;
        let at = tm_ref.iter().map(|(&i, n)| (i, (i, n.clone()))).collect();
        let sh = ShSt {
            global_step: sn.global_step,
            graph_digest: m.into(),
            plan_digest: self.math_plan.math_plan_digest.clone(),
            dataset_digest: s.into(),
            topology: TOPO_1,
            master_weights: sn.master_weights.clone(),
            alias_table: at,
            optimizer_global_step: sn.global_step,
            adamw_moments: sn.moments.iter().map(|(&id, v)| (id, to_pms(v))).collect(),
            per_param_active_steps: sn.active_steps.clone(),
            amp_scale: sn.amp_scale,
            amp_consecutive_finite: sn.amp_consecutive_finite,
            amp_growth_interval: 2,
            sampler_epoch: 0,
            sampler_cursor: sn.data_cursor as usize,
            sampler_permutation: vec![0, 1],
            router_subnet_masks: BTreeMap::new(),
            predictor_bridge_weights: BTreeMap::new(),
            rng_streams: BTreeMap::from([("s0".into(), sn.committed_rng_states[0])]),
            router_hit_counts: BTreeMap::new(),
        };
        let (tm, fd) = (self.trainable_manifest.clone(), self.frozen_digests.clone());
        let (ri, mp, ac) = (&self.run_id, &self.math_plan, sn.active_steps);
        let (g, v, c) = (sn.global_step, sn.param_version, sn.data_cursor);
        let (rs, sc) = (sn.committed_rng_states, sn.amp_scale);
        let mut r = CkRoot::from_train_plan(ri, mp, g, v, c, ok, m, s, p, rs, sc, tm, fd, ac)?;
        r.ema_decay = self.target_encoder.ema_decay.unwrap_or(0.0);
        let ew = &mut r.ema_target_weights;
        ew.insert(PID_STATE_PROJ_W, self.target_encoder.proj.clone());
        ew.insert(PID_STATE_PROJ_B, self.target_encoder.bias.clone());
        for (k, val) in sn.target_ema_weights.unwrap_or_default() {
            ew.entry(k).or_insert(val);
        }
        Ok((r, sh))
    }
    pub fn restore_exact_checkpoint_bundle(&mut self, r: &CkRoot, s: ShSt) -> Res<()> {
        let mut ck = self.optimizer.export_exact_checkpoint();
        ck.param_version = r.param_version;
        (ck.global_step, ck.data_cursor) = (r.global_step, r.window_cursor);
        (ck.committed_rng_states, ck.amp_scale) = (r.rng_states, s.amp_scale);
        (ck.amp_consecutive_finite, ck.master_weights) =
            (s.amp_consecutive_finite, s.master_weights);
        let it = s.adamw_moments.into_iter();
        ck.moments = it.map(|(id, m)| (id, to_adm(m))).collect();
        ck.active_steps = s.per_param_active_steps;
        for (&k, val) in ck.target_ema_weights.iter_mut().flatten() {
            if let Some(rv) = r.ema_target_weights.get(&k) {
                val.clone_from(rv);
            }
        }
        self.optimizer.restore_exact_checkpoint(&ck)?;
        let cw = self.optimizer.host_store().all_trainable_master_weights();
        self.trunk.sync_trainable_from_fp32(cw)?;
        self.heads.sync_from_fp32(cw);
        if let Some(p) = r.ema_target_weights.get(&PID_STATE_PROJ_W) {
            self.target_encoder.proj.clone_from(p);
        }
        if let Some(b) = r.ema_target_weights.get(&PID_STATE_PROJ_B) {
            self.target_encoder.bias.clone_from(b);
        }
        self.target_encoder.last_param_version = r.param_version;
        Ok(())
    }
    pub fn fit_s4_disjoint_cascade_calibrator(
        &self,
        splits: &DisjointSplitManifest,
        s1_key: CalibrationSliceKey,
        s1_samples: &[CalibrationFitSample],
        s2_key: CalibrationSliceKey,
        s2_samples: &[CalibrationFitSample],
        min_req: usize,
    ) -> Res<S4CalibOut> {
        req! { self.stage == TrainingStageId::S4, Config, "calibrator requires S4" }
        splits.validate_strict_disjoint()?;
        req! { s1_samples.iter().all(|s| splits.calibrate_stage1_trajectories.contains(&s.trajectory_id)), ArtifactVerify, "A-N3-02: s1" }
        req! { s2_samples.iter().all(|s| splits.calibrate_stage2_trajectories.contains(&s.trajectory_id)), ArtifactVerify, "A-N3-02: s2" }
        let mut cal =
            CascadeChoiceCalibrator::try_new(self.model_content_digest(), min_req, false)?;
        let e1 = cal.fit_stage1_direct(s1_key, s1_samples)?;
        let e2 = cal.fit_stage2_cascade(s2_key, s2_samples)?;
        Ok((cal, e1, e2))
    }
    fn route_stream(&self, md: StreamExecutionMode, cur: u64, mbs: &[TaskMb]) -> Res<Vec<TaskMb>> {
        let step = self.optimizer.global_step() + 1;
        let (pv, mp, tman) = (
            self.optimizer.param_version(),
            &self.math_plan,
            &self.trainable_manifest,
        );
        let slots = 1 + usize::from(md == StreamExecutionMode::StreamAsync);
        let (fw, bw) = (VisitPhase::Forward, VisitPhase::RecomputeAndBackward);
        let visits: Vec<VisitPlanSpec> = (0..4_usize)
            .map(|ord| {
                let p = usize::from(ord == 1 || ord == 2);
                let ph = if ord < 2 { fw } else { bw };
                let mut b_ids = Vec::new();
                if ord == 3 {
                    b_ids.extend(tman.values().cloned());
                }
                VisitPlanSpec {
                    visit_ordinal: ord,
                    graph_node: format!("p{p}"),
                    physical_layer: Some(0),
                    pass: p,
                    visit: p,
                    phase: ph,
                    slot_index: if ord % 2 == 1 { slots - 1 } else { 0 },
                    input_deps: Vec::new(),
                    state_reads: Vec::new(),
                    state_writes: Vec::new(),
                    save_boundary: ph == fw,
                    recompute_segment_id: p as u32,
                    backward_param_ids: b_ids,
                }
            })
            .collect();
        let mut sp = StreamPlan {
            schema: TV_STREAM_PLAN_SCHEMA_V1.into(),
            math_plan_digest: mp.math_plan_digest.clone(),
            stream_plan_digest: String::new(),
            mode: md,
            backend: "cpu".into(),
            devices: vec![0],
            limits_mib: MemoryBudgetLimitsMib {
                host_total: 4096,
                pinned_subset: 512,
                device_each: 2048,
                device_reserve: 256,
            },
            queue_spec: StreamQueueSpec {
                weight_slots: slots,
                grad_slabs: 2,
                bucket_mib: 16,
                prefetch_visits: slots - 1,
                replay: "budgeted".into(),
                candidate: "ram".into(),
                timeout_ms: 5_000,
            },
            visits,
            checkpointed_layers: vec![true, true],
            estimated_peak_host_bytes: 65_536,
            estimated_peak_device_bytes: 65_536,
        };
        sp.seal_stream_digest()?;
        let cat = self.optimizer.host_store().catalog();
        let mut lens = Vec::with_capacity(tman.len());
        for &id in tman.keys() {
            if let Some(e) = cat.canonical_entry(id) {
                lens.push((id, e.numel));
            }
        }
        let exec = StreamStepExecutor::new(&self.run_id, 4 << 20, 1)?;
        let mut out = Vec::with_capacity(mbs.len());
        for (mi, mb) in mbs.iter().enumerate() {
            let trk = EvTrk::new();
            let mut bg = BTreeMap::new();
            for g in mb.visit_grads.iter().filter(|g| g.hit) {
                bg.insert(g.logical_param_id, g.grad_numerator.clone());
            }
            let (mut q, mut cs) = (LocalXfer::new(&trk), LocalCons(Vec::new()));
            let mut cp = LocalComp(&trk, TicketIssuer::new(tl(0)), 0, step, mp.seed, bg);
            let st_u = step as usize;
            let mut sl = vec![FixedOffsetGradSlab::from_param_lengths(0, &lens, pv, st_u)?];
            let _ = exec.execute_step(
                step, mi, pv, cur, mp, &sp, &mut sl, None, &mut q, &mut cp, &mut cs, &trk,
            )?;
            let mut vgs = Vec::new();
            for s in &cs.0 {
                let u = TaskMb::from_unpacked_slab(mb.task, 0.0, 0.0, s).visit_grads;
                vgs.extend(u.into_iter().filter(|g| g.hit));
            }
            out.push(TaskMb {
                task: mb.task,
                loss_numerator: mb.loss_numerator,
                valid_weight_sum: mb.valid_weight_sum,
                visit_grads: vgs,
            });
        }
        Ok(out)
    }
}

const fn tl(q: u16) -> TimelineId {
    TimelineId {
        device: DeviceId(0),
        generation: 1,
        queue: q,
    }
}
type XferOut = Res<(SubmissionTicket, u64, TimeIntervalNs)>;
type GradF32Map = BTreeMap<ParamId, Vec<f32>>;
struct LocalXfer<'a>(&'a EvTrk, [TicketIssuer; 2], Vec<SubmissionTicket>, u64);
impl<'a> LocalXfer<'a> {
    fn new(t: &'a EvTrk) -> Self {
        let ti = [TicketIssuer::new(tl(1)), TicketIssuer::new(tl(2))];
        Self(t, ti, Vec::new(), 0)
    }
    fn push_t(&mut self, q: usize, b: u64, dt: u64, dur: u64) -> XferOut {
        let (t, s) = (self.1[q].issue_next(), self.3);
        self.2.push(t);
        self.3 += dt;
        Ok((t, b, TimeIntervalNs::new(s, s + dur)?))
    }
}
impl StreamTransferQueue for LocalXfer<'_> {
    fn queue_capacity(&self) -> usize {
        8
    }
    fn in_flight_count(&self) -> usize {
        self.2.len()
    }
    fn h2d_timeline(&self) -> TimelineId {
        tl(1)
    }
    fn d2h_timeline(&self) -> TimelineId {
        tl(2)
    }
    fn submit_h2d_weight(&mut self, _: usize, _: &VisitPlanSpec, _: u64) -> XferOut {
        self.push_t(0, 1024, 40, 80)
    }
    fn submit_d2h_grad(&mut self, _: usize, n: usize, _: u64) -> XferOut {
        self.push_t(1, (n as u64) * 4, 50, 50)
    }
    fn cancel_pending_prefetches(&mut self) -> usize {
        0
    }
    fn drain_submitted(&mut self, _: &dyn EventTracker) -> Res<usize> {
        let n = self.2.len();
        for t in self.2.drain(..) {
            self.0.advance_completed(t);
        }
        Ok(n)
    }
}
struct LocalComp<'a>(&'a EvTrk, TicketIssuer, u64, u64, u64, GradF32Map);
impl StreamVisitCompute for LocalComp<'_> {
    fn compute_timeline(&self) -> TimelineId {
        tl(0)
    }
    fn execute_visit(&mut self, v: &VisitPlanSpec, _: &WeightLease, _: u64) -> Res<VcOut> {
        let (t, s, seg) = (self.1.issue_next(), self.2 + 15, v.recompute_segment_id);
        self.0.advance_completed(t);
        self.2 = s + 70;
        let d_sha = compute_dropout_mask_digest(self.4, self.3, seg, 8, 0.0)?;
        let replay_entry = VisitReplayEntry {
            visit_ordinal: v.visit_ordinal,
            graph_node: v.graph_node.clone(),
            physical_layer: v.physical_layer,
            pass: v.pass,
            visit: v.visit,
            seq_valid_len: 8,
            causal_mask_sha256: compute_causal_mask_digest(8, &[true; 8]),
            dropout_seed_step_segment: (self.4, self.3, seg),
            dropout_len: 8,
            dropout_prob_bits: 0.0_f64.to_bits(),
            dropout_mask_sha256: d_sha,
            topk_expert_ids: vec![0, 1],
            compute_route: None,
            loop_bank_boundary_sha256: Some(sha256_hex(b"lb")),
            short_conv_boundary_sha256: Some(sha256_hex(b"sc")),
            recurrent_state_sha256: None,
            activation_boundary_sha256: sha256_hex(v.graph_node.as_bytes()),
        };
        let b0 = v.phase == VisitPhase::RecomputeAndBackward && v.pass == 0;
        let hit_g = if b0 { self.5.clone() } else { BTreeMap::new() };
        Ok(VcOut {
            compute_ticket: t,
            compute_interval: TimeIntervalNs::new(s, s + 70)?,
            activation_buffer_id: 500 + (v.visit_ordinal as u64),
            replay_entry,
            backward_hit_grads: hit_g,
        })
    }
}
struct LocalCons(Vec<HostUnpackedGradSlab>);
impl HostGradConsumer for LocalCons {
    fn is_consumer_alive(&self) -> bool {
        true
    }
    fn accumulate_host_slab(&mut self, slab: HostUnpackedGradSlab) -> Res<()> {
        self.0.push(slab);
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use GrpoSubsamplingMode::*;
    use StreamExecutionMode::*;
    use TrainingStageId::*;
    use std::sync::Arc;
    use tensvode_distributed_core::SingleProcessComm;
    use tensvode_model_jam::{
        JamCompositeAdapterWeights as JamAd, JamLayerWeights, JamPredictorConfig as JamCfg,
        JamSharedCausalPredictor as JamCore,
    };
    use tensvode_trainer_checkpoint::{
        NativeExactResumeExpectation, NativeResumeMode, NativeResumeOutcome,
        resume_native_stream_checkpoint, save_native_stream_checkpoint,
    };

    fn build_jam(seed: u64) -> Arc<JamCore> {
        let mut cfg = JamCfg::jam_libero_small();
        (cfg.dim, cfg.depth, cfg.heads, cfg.dim_head) = (8, 4, 2, 4);
        (cfg.mlp_dim, cfg.delta_hidden_dim, cfg.context_length) = (16, 16, 6);
        let mut rng = seed ^ 0x5152_5354_5556_5758;
        let mut g = |b: f32, sc: f32, n: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                v.push(b + (((rng >> 33) as f32 / (u32::MAX >> 1) as f32) - 1.0) * sc);
            }
            v
        };
        let (d, mlp, act_e) = (8, 16, cfg.action_entity_dim);
        let layers = (0..cfg.depth)
            .map(|_| JamLayerWeights {
                norm_self_w: g(1.0, 0.05, d),
                norm_self_b: g(0.0, 0.35, d),
                self_qkv_w: g(0.0, 0.35, d * 3 * d),
                self_out_w: g(0.0, 0.35, d * d),
                self_out_b: g(0.0, 0.35, d),
                norm_cross_w: g(1.0, 0.05, d),
                norm_cross_b: g(0.0, 0.35, d),
                cross_norm_kv_w: g(1.0, 0.05, d),
                cross_norm_kv_b: g(0.0, 0.35, d),
                cross_q_w: g(0.0, 0.35, d * d),
                cross_kv_w: g(0.0, 0.35, d * 2 * d),
                cross_out_w: g(0.0, 0.35, d * d),
                cross_out_b: g(0.0, 0.35, d),
                norm_ff_w: g(1.0, 0.05, d),
                norm_ff_b: g(0.0, 0.35, d),
                ffn_0_w: g(0.0, 0.35, mlp * d),
                ffn_0_b: g(0.0, 0.35, mlp),
                ffn_3_w: g(0.0, 0.35, d * mlp),
                ffn_3_b: g(0.0, 0.35, d),
            })
            .collect();
        Arc::new(JamCore {
            config: cfg,
            container_sha256: "b".repeat(64),
            action_norm_bounds: None,
            layers,
            final_norm_w: g(1.0, 0.05, d),
            final_norm_b: g(0.0, 0.35, d),
            time_net_0_w: g(0.0, 0.35, 128),
            time_net_0_b: g(0.0, 0.35, 64),
            time_net_2_w: g(0.0, 0.35, d * 64),
            time_net_2_b: g(0.0, 0.35, d),
            rate_0_w: g(0.0, 0.35, mlp * d),
            rate_0_b: g(0.0, 0.35, mlp),
            rate_1_w: g(0.0, 0.35, mlp * mlp),
            rate_1_b: g(0.0, 0.35, mlp),
            rate_3_w: g(0.0, 0.35, d * mlp),
            rate_3_b: g(0.0, 0.35, d),
            action_proj_w: g(0.0, 0.35, d * act_e),
            action_proj_b: g(0.0, 0.35, d),
            action_entity_pos: None,
            condition_type_w: g(0.0, 0.35, 2 * d),
            backend: None,
        })
    }
    fn make_fixture(seed: u64) -> (Trunk, Heads, Vec<NativeWindowSample>) {
        let mut tc = Inkling2LoopedBpttConfig::micro_default();
        (tc.vocab_size, tc.hidden_dim, tc.expert_ffn_dim) = (32, 16, 32);
        (tc.lora_rank, tc.lora_alpha) = (4, 8.0);
        let trunk = Trunk::new_seeded_shared_lora(tc, seed, &[0, 1]).unwrap();
        let jev = ForecastHeadV3::try_new(16, 4, 3, TargetEncoderMode::Frozen, seed + 20).unwrap();
        let ad = JamAd::try_new_seeded_with_jam_dim(4, 3, 8, 3, seed + 30).unwrap();
        let (g9, fm) = ("9".repeat(64), "causal_h1");
        let ct =
            ObservationSiteContract::from_runtime_feature_mode(g9, fm, 16, 12, 1, "cpu").unwrap();
        let jp = JamPred::try_new(jev, build_jam(seed + 10), ad, None, "dig", ct).unwrap();
        let c0 = SpanPooledSemanticHeadC0::try_new_seeded(16, 8, 3, "enc0", seed + 45).unwrap();
        let heads = Heads {
            c1_head: JointChoiceHeadC1::try_new_seeded(4, 16, seed + 40).unwrap(),
            c0_head: Some(c0),
            jam_predictor: jp,
            route_head: RoutePolicyHead::try_new_seeded(16, 4, seed + 50).unwrap(),
            route_cost_table: FrozenRouteCostTable::default(),
            frozen_teacher_lm_head: None,
        };
        let pa = |id: &str, v: [f32; 3]| PastExecutedAction {
            action_id: id.into(),
            semantic_vector: v.to_vec(),
            planned_duration_s: 0.05,
        };
        let jam_sup = NativeJamWindowSupervision {
            state_token_positions: vec![1, 3, 5],
            past_actions: vec![pa("a0", [0.3, -0.2, 0.4]), pa("a1", [-0.4, 0.5, 0.1])],
            state_times: vec![0.0, 0.05, 0.10],
            state_valid: vec![true; 3],
            episode_ids: vec![1; 3],
            clock_profile: ClockProfileSpec::default(),
            window_max_steps: 3,
            candidate: CandidateBinding::try_new("cand0", vec![0.25, -0.5, 0.35], 0.1).unwrap(),
            target_next_latent: vec![0.4, -0.3, 0.2, 0.5],
        };
        let (mut rm, mut rg, mut rd) = ([false; 7], [0.0_f32; 7], [0.0_f32; 7]);
        (rm[0], rm[2], rm[6]) = (true, true, true);
        (rg[2], rg[6], rd[2], rd[0]) = (0.45, -0.1, 0.7, 0.3);
        let r_sup = PairedRouteSupervision {
            measured_mask: rm,
            measured_net_gains: rg,
            optimal_route_target_dist: Some(rd),
        };
        let mut vt = ForecastSupervisionTargets::default();
        (vt.task_value, vt.completion, vt.compute_gain) = (Some(0.65), Some(0.8), Some(0.15));
        let mut lmt = vec![None; 6];
        (lmt[0], lmt[2], lmt[4]) = (Some((4, 1.0)), Some((2, 1.0)), Some((5, 1.0)));
        let s0 = NativeWindowSample {
            tokens: vec![1, 4, 7, 2, 9, 5],
            lm_targets: lmt,
            retention_kl_targets: vec![(4, vec![1.0_f32 / 32.0; 32], 1.0)],
            choice_tap_site: TapSiteKind::Loop1RmsNorm,
            choice_supervision: Some((4, vec![true, true, true, false], vec![1], None)),
            state_boundary_pos: Some(5),
            jam_supervision: Some(jam_sup),
            value_targets: Some(vt),
            route_supervision: Some((r_sup, 3)),
        };
        let mut s1 = s0.clone();
        s1.tokens = vec![3, 8, 3, 11, 6, 14];
        s1.choice_supervision = Some((3, vec![true, true, false, true], vec![0, 3], None));
        (trunk, heads, vec![s0, s1])
    }
    type R = NativeJointStageRunner;
    fn mk_st(st: TrainingStageId, tr: &Trunk, hd: &Heads, m: Option<PMan>, j: bool) -> Res<R> {
        let os = UnifiedOptimizerSpec {
            lr: 4e-3,
            ..Default::default()
        };
        let (t, h) = (tr.clone(), hd.clone());
        let ow = TaskObjectiveWeights::default();
        let cs = CostNormalizationSpec::default();
        R::build_for_stage("run-tv26", st, t, h, m, j, os, ow, cs, 1, Some(0.92), 7)
    }
    fn step1(r: &mut R, s: &[NativeWindowSample], m: StreamExecutionMode, c: u64) -> CommitOut {
        let (_, co) = r.step_window_streamed(s, m, c, &SingleProcessComm).unwrap();
        co
    }
    fn trunk_man5(tr: &Trunk) -> PMan {
        let it = tr.all_trunk_adapter_params().into_iter().take(5);
        it.map(|t| (t.0, t.1)).collect()
    }

    #[test]
    fn c03_c04_gradient_confluence_branch_disconnect_jam_window_gate_and_empty_noop() {
        let (trunk, mut heads, samples) = make_fixture(77);
        let ap = trunk.all_trunk_adapter_params();
        let tr_ids: BTreeSet<_> = ap.into_iter().map(|t| t.0).collect();
        let w = TaskObjectiveWeights::default();
        assert_eq!(heads.jam_predictor.adapters.bridge.gate, 0.0);
        let ev0 = evaluate_native_multitask_window(&trunk, &heads, &samples, &w, &tr_ids).unwrap();
        assert!(ev0.bridge_gate_grad_sum.abs() > 1e-6 && ev0.historical_jam_h_state_grad_l2 == 0.0);
        heads.jam_predictor.adapters.bridge.gate = 0.4;
        let ev1 = evaluate_native_multitask_window(&trunk, &heads, &samples, &w, &tr_ids).unwrap();
        assert!(ev1.historical_jam_h_state_grad_l2 > 1e-6);
        let audit = audit_gradient_confluence(&trunk, &heads, &samples, &w, &tr_ids).unwrap();
        assert!(audit.max_inf_error <= 1e-5 && audit.disconnect_sensitivity_verified);
        for k in [TK::Lm, TK::Choice, TK::Successor] {
            assert!(audit.per_branch_inf_norms[&k] > 1e-6);
        }
        let mut no_lm = samples;
        for s in &mut no_lm {
            s.lm_targets.fill(None);
            s.retention_kl_targets.clear();
        }
        let ev_nl = evaluate_native_multitask_window(&trunk, &heads, &no_lm, &w, &tr_ids).unwrap();
        assert_eq!(ev_nl.task_denominators[&TK::Lm], 0.0);
        let mut gs = ev_nl.single_pass_trunk_grads.values();
        assert!(gs.any(|g| g.iter().any(|&x| x.abs() > 1e-6)));
    }
    #[test]
    fn c05_target_encoder_post_commit_ema_and_collapse_copy_shuffle_audit() {
        let mut enc = TgtEnc::new(4, 2, vec![0.5; 8], vec![0.1; 2], 2, Some(0.9), 1).unwrap();
        let z0 = enc.encode_stop_grad(&[1.0, -0.5, 0.25, 0.75]).unwrap();
        assert_eq!(z0.len(), 2);
        assert!(enc.update_post_commit(1, 1, &[0.8; 8], &[0.2; 2]).is_err());
        assert!(!enc.update_post_commit(2, 2, &[0.8; 8], &[0.2; 2]).unwrap());
        assert!(enc.update_post_commit(3, 3, &[1.0; 8], &[0.5; 2]).unwrap());
        assert!((enc.proj[0] - 0.55).abs() < 1e-6);
        let mut good = Vec::with_capacity(6);
        for i in 0..6_usize {
            let f = (i as f32) * 1.1 + 0.3;
            let z_t = vec![f.sin(), f.cos(), (f * 1.7).sin()];
            let (z0, z1) = ((f * 2.1).cos() * 0.9, -(f * 1.3).sin() * 0.8);
            let zn = vec![z0, z1, (f * 0.7 + 0.5).cos()];
            good.push(SuccessorEvalRecord {
                z_t,
                pred_true_action: zn.iter().map(|&v| v * 0.97 + 0.01).collect(),
                pred_shuffled_action: vec![-zn[1], zn[2], -zn[0]],
                z_next_target: zn,
            });
        }
        let rep = audit_successor_representation(&good, 0.1, 1.5).unwrap();
        assert!(rep.passed && rep.copy_state_mse_ratio < 0.1);
        assert!(rep.action_shuffle_mse_margin > 0.2);
        let mut cb = good.clone();
        for r in &mut cb {
            r.pred_true_action.clone_from(&r.z_t);
        }
        assert!(audit_successor_representation(&cb, 0.1, 1.5).is_err());
        let mut col = good;
        for r in &mut col {
            r.z_next_target = vec![0.5; 3];
        }
        assert!(audit_successor_representation(&col, 0.1, 1.5).is_err());
    }
    #[test]
    fn a_n4_02_exact_8mask_enumeration_and_action_grpo_modes_plus_origin_refusal() {
        let r = |n, d| Rational128::new(n, d).unwrap();
        let ps = vec![r(1, 5), r(3, 10), r(1, 2)];
        let ep1 = [vec![vec![2, 4], vec![-1]], vec![vec![5]], vec![vec![0]]];
        let rc1 = verify_exact_inverse_inclusion_enumeration(&ep1, &ps).unwrap();
        assert!(rc1.masks_enumerated == 8 && rc1.full_gradient == r(2, 1));
        assert!(rc1.expected_corrected == r(2, 1) && rc1.expected_uncorrected == r(53, 60));
        let ep2 = [vec![vec![1, 2], vec![-1]], vec![vec![3]], vec![vec![0]]];
        let rc2 = verify_exact_inverse_inclusion_enumeration(&ep2, &ps).unwrap();
        assert!(rc2.full_gradient == r(13, 12) && rc2.expected_corrected == r(13, 12));
        let sc = |lp: Option<f64>, p: f64, g: f64| GrpoSubchoiceRecord {
            behavior_logp: lp,
            current_logp: -0.6,
            ref_logp: Some(-0.55),
            selected_prob: p,
            d_logp_d_param: BTreeMap::from([(ParamId(1), vec![g, -0.5 * g])]),
        };
        let sp = BehaviorPolicyOrigin::SampledOnPolicy;
        let act = |subchoices| GrpoActionRecord {
            origin: sp,
            subchoices,
        };
        let tr = |id: &str, ret, actions| GrpoTrajectoryRecord {
            episode_id: id.into(),
            terminal_return: ret,
            actions,
        };
        let gg = |id: &str, trajectories| GrpoGroup {
            group_id: id.into(),
            trajectories,
        };
        let a00 = act(vec![sc(Some(-0.65), 0.3, 0.8), sc(Some(-0.55), 0.4, 0.6)]);
        let a01 = act(vec![sc(Some(-0.7), 0.25, -0.4)]);
        let t0 = tr("e0", 1.0, vec![a00, a01]);
        let t1 = tr("e1", -0.5, vec![act(vec![sc(Some(-0.5), 0.6, 0.5)])]);
        let g0 = gg("g0", vec![t0, t1]);
        let zt = tr("z", 0.5, vec![act(vec![sc(Some(-0.6), 0.5, 1.0)])]);
        let groups = vec![g0.clone(), gg("gt", vec![zt.clone(), zt])];
        let run_g = |gs: &[GrpoGroup], m| {
            let mut rng = SplitMixStream::from_key(99, 1, 7);
            compute_action_level_grpo_step(gs, m, 0.2, 0.01, &mut rng)
        };
        for m in [Full100, Uniform25, Importance25] {
            let (tel, grads) = run_g(&groups, m).unwrap();
            assert_eq!(tel.skipped_zero_advantage_groups, 1);
            if m == Full100 {
                assert!(tel.sampled_actions == 3 && (tel.relative_update_cost - 1.0).abs() < 1e-12);
                assert!(grads[&ParamId(1)].iter().any(|&v| v.abs() > 1e-6));
            }
        }
        let mut bg = g0.clone();
        bg.trajectories[0].actions[0].origin = BehaviorPolicyOrigin::GreedyArgmax;
        let mut bn = g0;
        bn.trajectories[0].actions[0].subchoices[0].behavior_logp = None;
        assert!(run_g(&[bg], Full100).is_err() && run_g(&[bn], Full100).is_err());
    }
    #[test]
    fn s0_to_s4_progression_v12_frozen_joint_refusal_a_n3_02_split_guard_and_stream_mode_parity() {
        let dl = JamCfg::jam_libero_small().depth;
        let dr = JamCfg::jam_robotwin_base().depth;
        assert_eq!(canonical_s2_jam_lora_layers(dl).unwrap(), vec![4, 5]);
        assert_eq!(canonical_s2_jam_lora_layers(dr).unwrap(), vec![10, 11]);
        let (trunk, heads, samples) = make_fixture(2026);
        assert!(mk_st(S0, &trunk, &heads, None, true).is_err());
        let wild = BTreeMap::from([(ParamId(5000), "loop.*.a".into())]);
        assert!(mk_st(S3, &trunk, &heads, Some(wild), true).is_err());
        let mut s0 = mk_st(S0, &trunk, &heads, None, false).unwrap();
        let _ = step1(&mut s0, &samples, Resident, 1);
        let mut s1 = mk_st(S1, &s0.trunk, &s0.heads, None, false).unwrap();
        assert_eq!(s1.heads.jam_predictor.adapters.bridge.gate, 0.0);
        let _ = step1(&mut s1, &samples, Resident, 1);
        assert!(s1.heads.jam_predictor.adapters.bridge.gate.abs() > 1e-6);
        let mut s2 = mk_st(S2, &s1.trunk, &s1.heads, None, false).unwrap();
        let tl2 = &s2.heads.jam_predictor.lora.as_ref().unwrap().target_layers;
        assert_eq!(tl2, &[2, 3]);
        let _ = step1(&mut s2, &samples, Resident, 1);
        let exp_tr = trunk_man5(&s2.trunk);
        let (mut mw, mut md) = (Vec::new(), Vec::new());
        for mode in [Resident, StreamSync, StreamAsync] {
            let mut r = mk_st(S3, &s2.trunk, &s2.heads, Some(exp_tr.clone()), true).unwrap();
            md.push(r.math_plan.math_plan_digest.clone());
            let mut es = samples.clone();
            for x in &mut es {
                x.lm_targets.fill(None);
                x.retention_kl_targets.clear();
                (x.choice_supervision, x.jam_supervision) = (None, None);
                (x.value_targets, x.route_supervision) = (None, None);
            }
            let rng0 = r.optimizer.export_exact_checkpoint().committed_rng_states;
            let co_e = step1(&mut r, &es, mode, 99);
            assert!(matches!(co_e, CommitOut::WindowSkippedEmpty { .. }));
            assert!(r.optimizer.moments().is_empty());
            let rng1 = r.optimizer.export_exact_checkpoint().committed_rng_states;
            assert_eq!(rng1, rng0);
            let _ = step1(&mut r, &samples, mode, 1);
            let w = r.optimizer.host_store().all_trainable_master_weights();
            mw.push(w.clone());
        }
        assert!(md[0] == md[1] && md[1] == md[2] && mw[0] == mw[1] && mw[1] == mw[2]);
        let mut s4 = mk_st(S4, &s2.trunk, &s2.heads, None, false).unwrap();
        let dig0 = s4.model_content_digest();
        let _ = step1(&mut s4, &samples, Resident, 1);
        assert_eq!(s4.model_content_digest(), dig0);
        let splits = DisjointSplitManifest {
            train_trajectories: BTreeSet::from(["tr0".into()]),
            val_trajectories: BTreeSet::from(["val0".into()]),
            calibrate_stage1_trajectories: BTreeSet::from(["c1a".into(), "c1b".into()]),
            calibrate_stage2_trajectories: BTreeSet::from(["c2a".into(), "c2b".into()]),
            test_trajectories: BTreeSet::from(["test0".into()]),
        };
        let csd = compute_cost_spec_digest(&CostNormalizationSpec::default(), false).unwrap();
        let k1 = CalibrationSliceKey {
            model_content_digest: dig0.clone(),
            device: "cpu".into(),
            quant: "fp32".into(),
            tap_site: "loop1_rmsnorm".into(),
            domain: "prx".into(),
            k_bucket: "k2_4".into(),
            predictor_kind: PredictorCalibrationKind::DirectOnly,
            goal_mode: GoalCalibrationMode::DirectPolicy,
            cost_spec_digest: csd,
        };
        let mut k2 = k1.clone();
        k2.predictor_kind = PredictorCalibrationKind::JamLiberoSmall;
        k2.goal_mode = GoalCalibrationMode::GoalFreeValue;
        let f = |tid: &str, sc: [f64; 3], a| CalibrationFitSample {
            trajectory_id: tid.into(),
            scores: UncalibratedStageScores::try_new(sc.to_vec(), vec![true; 3]).unwrap(),
            acceptable_indices: vec![a],
        };
        let c1 = vec![f("c1a", [2.2, 0.4, -0.5], 0), f("c1b", [0.1, 1.9, -0.3], 1)];
        let c2 = vec![f("c2a", [1.8, 0.2, -0.4], 0), f("c2b", [-0.2, 2.1, 0.3], 1)];
        let (k1c, k2c) = (k1.clone(), k2.clone());
        let r_cal = s4.fit_s4_disjoint_cascade_calibrator(&splits, k1c, &c1, k2c, &c2, 2);
        let (cal, _, _) = r_cal.unwrap();
        let ao = cal.apply_stage1_direct(&dig0, &k1, &c1[0].scores);
        assert!(matches!(ao, CalibrationApplyOutcome::Calibrated { .. }));
        let mut lk = splits;
        lk.calibrate_stage1_trajectories.insert("test0".into());
        let bad = s4.fit_s4_disjoint_cascade_calibrator(&lk, k1, &c1, k2, &c2, 2);
        assert!(bad.is_err());
    }
    #[test]
    fn d20_v10_twenty_uninterrupted_steps_vs_7_plus_13_exact_checkpoint_resume_bit_equality() {
        let (trunk, heads, samples) = make_fixture(4242);
        let exp_tr = trunk_man5(&trunk);
        let dir = std::env::temp_dir().join(format!("tv_native_joint_7_13_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut run_a = mk_st(S3, &trunk, &heads, Some(exp_tr.clone()), true).unwrap();
        let (idig, sdig, pdig) = (run_a.model_content_digest(), "c".repeat(64), "d".repeat(64));
        let mut loss_a = 0.0;
        for s_i in 0..20_u64 {
            let co = step1(&mut run_a, &samples, StreamAsync, s_i + 1);
            if let CommitOut::Committed { global_loss, .. } = co {
                loss_a = global_loss;
            }
            if s_i == 6 {
                let (rt, sh) = run_a
                    .export_checkpoint_bundle(&idig, &sdig, &pdig, true)
                    .unwrap();
                save_native_stream_checkpoint(&dir, &rt, &sh, 4096).unwrap();
            }
        }
        let mut run_b = mk_st(S3, &trunk, &heads, Some(exp_tr), true).unwrap();
        let exp = NativeExactResumeExpectation {
            math_plan_digest: run_b.math_plan.math_plan_digest.clone(),
            model_content_digest: idig,
            split_lock_digest: sdig,
            stage: S3,
            cost_spec: CostNormalizationSpec::default(),
            preprocess_sha256: pdig,
            trainable_param_manifest: run_b.trainable_manifest.clone(),
            frozen_param_digests: run_b.frozen_digests.clone(),
            expected_topology: TOPO_1,
        };
        let md = NativeResumeMode::Exact;
        let res = resume_native_stream_checkpoint(&dir, &md, Some(&exp), None, None).unwrap();
        let NativeResumeOutcome::Exact { root, state, .. } = res else {
            panic!("expected Exact resume");
        };
        run_b.restore_exact_checkpoint_bundle(&root, state).unwrap();
        let mut loss_b = 0.0;
        for s_i in 7..20_u64 {
            let co = step1(&mut run_b, &samples, StreamAsync, s_i + 1);
            if let CommitOut::Committed { global_loss, .. } = co {
                loss_b = global_loss;
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        let sa = run_a.optimizer.export_exact_checkpoint();
        let sb = run_b.optimizer.export_exact_checkpoint();
        assert_eq!(loss_a.to_bits(), loss_b.to_bits());
        assert!(sa.master_weights == sb.master_weights && sa.moments == sb.moments);
        assert_eq!(sa.active_steps, sb.active_steps);
        assert_eq!(sa.committed_rng_states, sb.committed_rng_states);
        assert_eq!(run_a.target_encoder, run_b.target_encoder);
    }
}

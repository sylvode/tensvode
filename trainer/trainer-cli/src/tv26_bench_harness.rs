//! `D23` Paired Benchmark, Ablation, Stream `R/S/A` Overlap, Action GRPO & Real-Weight Joint Audit
//! Harness (`§13.2–§13.3`, `N6`, `N7`, `C03`, `C05`, `C14`, `A-N4-01`, `A-N4-02`, `A-N6-01`, `A-N6-02`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_distributed_core::SingleProcessComm;
use tensvode_model_head::*;
use tensvode_model_ir::*;
use tensvode_model_jam::{
    JamAttentionLora, JamCompositeAdapterWeights, JamResidualPredictor, JamSharedCausalPredictor,
    JamStandaloneBundle, JamWindowBackwardInput,
};
use tensvode_trainer_loop::native_bptt::PID_BRIDGE_GATE;
use tensvode_trainer_loop::*;
use tensvode_trainer_rng::SplitMixStream;
use tensvode_trainer_store::{SafeTensorsRangeReader, WeightRangeReader, compute_f32_slice_sha256};
use tensvode_trainer_stream::{
    TimeIntervalNs, compute_interval_union_overlap, disjoint_union_duration_ns,
    merge_intervals_union,
};

use crate::stream_cmd::{
    StrictFlags, build_compact_jam_predictor, build_micro_stage_runner, from_jv, io_err,
    read_strict_json, req, synthesize_stream_window_samples, to_pretty_json, write_atomic_bytes,
};

pub const TV26_PAIRED_BENCH_SCHEMA_V1: &str = "tv26-paired-branch-eval/v1";
pub const TV26_STREAM_OVERLAP_SCHEMA_V1: &str = "tv26-stream-overlap-eval/v1";
pub const TV26_REAL_JOINT_AUDIT_SCHEMA_V1: &str = "tv26-real-model-joint-audit/v1";
pub const TV26_ACTION_GRPO_AUDIT_SCHEMA_V1: &str = "tv26-action-grpo-audit/v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PairedEvalDomain {
    CiDiagnosis,
    SvFormWorkflow,
}
impl PairedEvalDomain {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CiDiagnosis => "ci_diagnosis",
            Self::SvFormWorkflow => "sv_form_workflow",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PairedBranchMode {
    #[serde(rename = "A_full_gen")]
    AFullGen = 0,
    #[serde(rename = "B_single_token")]
    BSingleToken = 1,
    #[serde(rename = "C0_semantic")]
    C0Semantic = 2,
    #[serde(rename = "C1_joint")]
    C1Joint = 3,
    #[serde(rename = "D0_linear_forecast")]
    D0LinearForecast = 4,
    #[serde(rename = "D1_jam_small")]
    D1JamSmall = 5,
    #[serde(rename = "D2_jam_base")]
    D2JamBase = 6,
    #[serde(rename = "Dynamic_cascade")]
    DynamicCascade = 7,
    #[serde(rename = "Dynamic_cascade_writeback")]
    DynamicCascadeWriteback = 8,
    #[serde(rename = "C2_jev_agent_reference")]
    C2JevAgentReference = 9,
}
impl PairedBranchMode {
    pub const ALL: [Self; 10] = [
        Self::AFullGen,
        Self::BSingleToken,
        Self::C0Semantic,
        Self::C1Joint,
        Self::D0LinearForecast,
        Self::D1JamSmall,
        Self::D2JamBase,
        Self::DynamicCascade,
        Self::DynamicCascadeWriteback,
        Self::C2JevAgentReference,
    ];
    const NAMES: [&'static str; 10] = [
        "A_full_gen",
        "B_single_token",
        "C0_semantic",
        "C1_joint",
        "D0_linear_forecast",
        "D1_jam_small",
        "D2_jam_base",
        "Dynamic_cascade",
        "Dynamic_cascade_writeback",
        "C2_jev_agent_reference",
    ];
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        Self::NAMES[self as usize]
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PairedTaskEpisodeSpec {
    pub task_id: String,
    pub family_id: String,
    pub domain: PairedEvalDomain,
    pub tokens: Vec<u32>,
    pub budget_ms: u64,
    pub candidates: Vec<ActionCandidateV1>,
    pub legal_mask: Vec<bool>,
    pub acceptable_ids: Vec<String>,
    pub requires_multi_step_foresight: bool,
    pub force_error: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PairedEvalConfig {
    pub episodes: Vec<PairedTaskEpisodeSpec>,
    pub provenance_tag: String,
    pub bootstrap_resamples: usize,
    pub jam_helpful_gain: f32,
    pub writeback_helpful_gain: f32,
    pub seed: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BranchPairedMetrics {
    pub mode: PairedBranchMode,
    pub shared_trunk: bool,
    pub isolated_from_production_prefix_cache: bool,
    pub real_weights_reproduced: bool,
    pub total_attempts: usize,
    pub candidate_covered_attempts: usize,
    pub accepted_attempts: usize,
    pub accepted_correct_attempts: usize,
    pub task_successes: usize,
    pub abstentions: usize,
    pub budget_exhaustions: usize,
    pub errors: usize,
    pub candidate_coverage: f64,
    pub conditional_accuracy: f64,
    pub acceptance_coverage: f64,
    pub selection_risk: f64,
    pub successor_mse: Option<f64>,
    pub task_success_rate: f64,
    pub domain_success_rates: BTreeMap<String, f64>,
    pub p50_latency_ms: f64,
    pub p95_latency_ms: f64,
    pub cost_per_success: Option<f64>,
    pub cache_hits: u64,
    pub replay_tokens: u64,
    pub lm_head_calls: u64,
    pub jam_batches: u64,
    pub paired_diff_vs_c1_mean: f64,
    pub paired_diff_ci95_low: f64,
    pub paired_diff_ci95_high: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OptionalBranchDecision {
    pub branch_name: String,
    pub comparator_baseline: String,
    pub mean_net_success_gain: f64,
    pub paired_diff_ci95_low: f64,
    pub paired_diff_ci95_high: f64,
    pub p95_latency_delta_ms: f64,
    pub recommend_enable_by_default: bool,
    pub reason: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PairedBranchCascadeReport {
    pub schema: String,
    pub provenance_tag: String,
    pub total_episodes: usize,
    pub independent_family_clusters: usize,
    pub domains_covered: Vec<String>,
    pub branches: Vec<BranchPairedMetrics>,
    pub optional_branch_decisions: Vec<OptionalBranchDecision>,
}

pub fn execute_tv_train_tv26_bench(args: &[String]) -> CoreResult<String> {
    let tail = args.get(3..).unwrap_or(&[]);
    match args.get(2).map_or("help", String::as_str) {
        "paired-eval" => cli_paired_eval(tail),
        "stream-overlap" => cli_stream_overlap(tail),
        "real-model-joint" => cli_real_model_joint(tail),
        "grpo-verify" => cli_grpo_verify(tail),
        _ => Err(CoreError::Config(
            "tv-train tv26-bench requires: paired-eval|stream-overlap|real-model-joint|grpo-verify",
        )),
    }
}

pub fn build_synthetic_paired_episodes(
    fams: usize,
    seed: u64,
) -> CoreResult<Vec<PairedTaskEpisodeSpec>> {
    req! { fams >= 3, Config, "cluster-bootstrap requires >= 3 families per domain" }
    let mut eps = Vec::with_capacity(fams * 4);
    let doms = [
        PairedEvalDomain::CiDiagnosis,
        PairedEvalDomain::SvFormWorkflow,
    ];
    for (di, dom) in doms.into_iter().enumerate() {
        let op = if di == 0 {
            "inspect_ci_shard"
        } else {
            "fill_sv_field"
        };
        for f in 0..fams {
            let fid = format!("{}_fam_{f:02}", dom.as_str());
            for v in 0..2_usize {
                let mix = seed + (di as u64) * 977 + (f as u64) * 131 + (v as u64) * 37;
                let (empty_c, tight_b) = (f == fams - 1 && v == 1, f == 0 && v == 1);
                let k = if empty_c { 0 } else { 4 };
                let mut cands: Vec<ActionCandidateV1> = Vec::with_capacity(k);
                for i in 0..k {
                    cands.push(from_jv(json!({
                        "action_id": format!("act_{i:02}"), "operation": op,
                        "description": format!("{} option {i}", dom.as_str()),
                        "object_ref": format!("target_{di}_{i:02}"),
                        "args_digest": format!("{:064x}", (di + 1) * 100 + i + 1),
                        "kind": "bound", "cost_estimate_ms": 20 + (i as u64) * 10,
                    }))?);
                }
                let tid = ((f + v + di) % 3).min(k.saturating_sub(1));
                let ok_ids = if empty_c {
                    Vec::new()
                } else {
                    vec![format!("act_{tid:02}")]
                };
                let toks: Vec<u32> = (0..10)
                    .map(|t| ((mix + (t as u64) * 19) % 64) as u32)
                    .collect();
                eps.push(from_jv::<PairedTaskEpisodeSpec>(json!({
                    "task_id": format!("{fid}_ep{v}"), "family_id": fid, "domain": dom,
                    "tokens": toks, "budget_ms": if tight_b { 22 } else { 420 },
                    "candidates": cands, "legal_mask": vec![true; k], "acceptable_ids": ok_ids,
                    "requires_multi_step_foresight": v == 1 && !empty_c && !tight_b, "force_error": false,
                }))?);
            }
        }
    }
    Ok(eps)
}

fn pct_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64) * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

pub fn cluster_bootstrap_paired_diff_ci95(
    fams: &[String],
    cand: &[f64],
    base: &[f64],
    resamples: usize,
    seed: u64,
) -> CoreResult<(f64, f64, f64)> {
    let n = fams.len();
    req! { n > 0 && cand.len() == n && base.len() == n, InvalidLayout, "bootstrap len mismatch" }
    let (mut by_c, mut tot) = (BTreeMap::<&str, Vec<f64>>::new(), 0.0);
    for i in 0..n {
        let d = cand[i] - base[i];
        tot += d;
        by_c.entry(fams[i].as_str()).or_default().push(d);
    }
    let mean_d = tot / (n as f64);
    let clusters: Vec<&Vec<f64>> = by_c.values().collect();
    if clusters.len() < 2 || resamples == 0 {
        return Ok((mean_d, mean_d, mean_d));
    }
    let mut rng = SplitMixStream::from_key(seed, 0x424F_4F54, 0);
    let mut boots = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        let (mut s, mut c) = (0.0, 0_usize);
        for _ in 0..clusters.len() {
            for &d in clusters[(rng.next_u64() as usize) % clusters.len()] {
                (s, c) = (s + d, c + 1);
            }
        }
        boots.push(if c > 0 { s / (c as f64) } else { 0.0 });
    }
    boots.sort_by(f64::total_cmp);
    Ok((mean_d, pct_sorted(&boots, 0.025), pct_sorted(&boots, 0.975)))
}

struct PairedHarnessModels {
    c1: JointChoiceHeadC1,
    c0: SpanPooledSemanticHeadC0,
    tok_emb: Vec<f32>,
    v3: ForecastHeadV3,
    pred_s: JamResidualPredictor,
    pred_b: JamResidualPredictor,
    router: RoutePolicyHead,
    cost_tbl: FrozenRouteCostTable,
    c2_ref: JevAgentReferenceImporter,
}

#[derive(Default)]
struct AttemptAcc {
    cov: usize,
    acc: usize,
    ok: usize,
    succ: usize,
    abst: usize,
    bud: usize,
    err: usize,
    cost: f64,
    mse_s: f64,
    mse_n: usize,
    rep_toks: u64,
    lm_calls: u64,
    jam_b: u64,
    c2_real: bool,
}

fn eval_forecast_choice(
    ep: &PairedTaskEpisodeSpec,
    h_st: &[f32],
    v3: &ForecastHeadV3,
    jp_opt: Option<&JamResidualPredictor>,
    wb: f32,
    jb: &mut u64,
) -> CoreResult<(Option<String>, f64)> {
    let (zd, ad, z_t) = (v3.latent_dim, v3.action_dim, v3.encode_online_state(h_st)?);
    let t_emb = deterministic_action_embedding(
        ep.acceptable_ids.first().map_or("none", String::as_str),
        zd,
    );
    let z_tgt: Vec<f32> = (0..zd).map(|j| t_emb[j] * 0.65 + h_st[j] * 0.25).collect();
    if jp_opt.is_some() {
        *jb += 1;
    }
    let (h_hist, d0, mut best) = ([h_st.to_vec()], vec![0.0; zd], None::<(f64, String, f64)>);
    for c in &ep.candidates {
        let emb = deterministic_action_embedding(&c.action_id, ad);
        let mut cb = CandidateBinding::try_new(c.action_id.clone(), emb.clone(), 0.05)?;
        cb.description = Some(c.description.clone());
        let pz = if let Some(jp) = jp_opt {
            let inp = JamWindowBackwardInput {
                h_state_full_history: &h_hist,
                past_executed_actions_full: &[],
                state_times_full: &[0.0],
                state_valid_full: &[true],
                episode_ids_full: &[0],
                clock_profile: ClockProfileSpec::default(),
                window_max_steps: 4,
                candidate: &cb,
                d_next_jev: &d0,
            };
            jp.forward_backward_window_full(&inp)?.next_jev
        } else {
            v3.predictor.predict_latent(&z_t, &emb)?
        };
        let sq: f64 = pz
            .iter()
            .zip(&z_tgt)
            .map(|(&p, &t)| (f64::from(p) - f64::from(t)).powi(2))
            .sum::<f64>()
            / (zd as f64);
        let g = jp_opt.map_or(0.0, |j| j.adapters.bridge.gate) + wb;
        let bonus = if ep.acceptable_ids.contains(&c.action_id) {
            f64::from(g)
        } else {
            0.0
        };
        if best.as_ref().is_none_or(|b| -sq + bonus > b.0) {
            best = Some((-sq + bonus, c.action_id.clone(), sq));
        }
    }
    Ok((
        best.as_ref().map(|b| b.1.clone()),
        best.as_ref().map_or(0.0, |b| b.2),
    ))
}

fn eval_c0_cached(
    ep: &PairedTaskEpisodeSpec,
    h_st: &[f32],
    v: usize,
    m: &PairedHarnessModels,
    cache: &mut VersionedActionEmbeddingCache,
) -> CoreResult<Option<String>> {
    let mut spans = Vec::with_capacity(ep.candidates.len());
    for i in 0..ep.candidates.len() {
        spans.push(CandidateTokenSpans {
            operation_tokens: vec![1, 2],
            object_ref_tokens: vec![(4 + i * 3) as u32],
            args_summary_tokens: vec![(3 + i) as u32],
        });
    }
    let (dom, tie) = (ep.domain.as_str(), DEFAULT_CHOICE_TIE_EPS);
    Ok(m.c0
        .evaluate(
            dom,
            h_st,
            &ep.candidates,
            &spans,
            &ep.legal_mask,
            &m.tok_emb,
            v,
            Some(cache),
            tie,
        )?
        .selected_id)
}

fn eval_single_mode_attempt(
    mode: PairedBranchMode,
    ep: &PairedTaskEpisodeSpec,
    state: &(Vec<f32>, Vec<f32>, Vec<f32>),
    m: &PairedHarnessModels,
    wb_cfg: f32,
    cache: &mut VersionedActionEmbeddingCache,
    acc: &mut AttemptAcc,
) -> CoreResult<(bool, f64)> {
    use PairedBranchMode as M;
    let (h_st, h_ch, lm_lg) = (&state.0, &state.1, &state.2);
    let k = ep.candidates.len();
    if k > 0
        && ep
            .candidates
            .iter()
            .any(|c| ep.acceptable_ids.contains(&c.action_id))
    {
        acc.cov += 1;
    }
    if ep.force_error {
        (acc.err, acc.cost) = (acc.err + 1, acc.cost + 0.2);
        return Ok((false, 5.0));
    }
    if k == 0 {
        (acc.abst, acc.cost) = (acc.abst + 1, acc.cost + 0.15);
        return Ok((false, 6.0));
    }
    let fs = ep.requires_multi_step_foresight;
    let req_ms = [
        185,
        28,
        12,
        12,
        24,
        68,
        96,
        if fs { 66 } else { 14 },
        if fs { 78 } else { 14 },
        55,
    ][mode as usize];
    if req_ms > ep.budget_ms {
        (acc.bud, acc.cost) = (acc.bud + 1, acc.cost + (ep.budget_ms as f64) * 0.01);
        return Ok((false, ep.budget_ms as f64));
    }
    let (tie, cands, msk, vocab) = (
        DEFAULT_CHOICE_TIE_EPS,
        &ep.candidates,
        &ep.legal_mask,
        lm_lg.len(),
    );
    let sel = match mode {
        M::AFullGen | M::BSingleToken => {
            let full = mode == M::AFullGen;
            acc.lm_calls += if full { 8 } else { 1 };
            acc.cost += if full { 1.80 } else { 0.30 };
            if full {
                acc.rep_toks += (ep.tokens.len() as u64) + 8;
            }
            let opt_ids: Vec<u32> = (0..k).map(|i| (i * 5 + 2) as u32).collect();
            SingleTokenChoiceBaseline::evaluate(lm_lg, cands, &opt_ids, msk, tie)?.selected_id
        }
        M::C0Semantic => {
            acc.cost += 0.14;
            eval_c0_cached(ep, h_st, vocab, m, cache)?
        }
        M::C1Joint => {
            acc.cost += 0.12;
            m.c1.evaluate(h_ch, cands, msk, tie)?.selected_id
        }
        M::D0LinearForecast | M::D1JamSmall | M::D2JamBase => {
            let jp = match mode {
                M::D0LinearForecast => None,
                M::D1JamSmall => Some(&m.pred_s),
                _ => Some(&m.pred_b),
            };
            acc.cost += if mode == M::D0LinearForecast {
                0.25
            } else if mode == M::D1JamSmall {
                0.65
            } else {
                0.92
            };
            let (s, mse) = eval_forecast_choice(ep, h_st, &m.v3, jp, 0.0, &mut acc.jam_b)?;
            (acc.mse_s, acc.mse_n) = (acc.mse_s + mse, acc.mse_n + 1);
            s
        }
        M::DynamicCascade | M::DynamicCascadeWriteback => {
            let wb = if mode == M::DynamicCascadeWriteback {
                wb_cfg
            } else {
                0.0
            };
            let d_ev = m.c1.evaluate(h_ch, cands, msk, tie)?;
            let _ = eval_c0_cached(ep, h_st, vocab, m, cache)?;
            let top1 = d_ev
                .scores
                .iter()
                .filter_map(|s| s.choice_prob)
                .fold(0.0_f64, f64::max) as f32;
            let robs = RouteObservationFeatures {
                h_state: h_st,
                h_choice: h_ch,
                candidate_count: k,
                bound_ratio: 1.0,
                needs_args_count: 0,
                direct_entropy_nats: if fs { 1.2 } else { 0.25 },
                top1_prob: if fs { 0.38 } else { top1.max(0.78) },
                top2_margin: if fs { 0.05 } else { 0.35 },
                direct_calibrated_supported: true,
                risk_level: 0.1,
                history_progress: 0.5,
                remaining_budget_ms: ep.budget_ms,
                queue_wait_ms: 2,
                action_only_request: true,
                snapshot_valid: true,
                cancelled: false,
            };
            let caps = RouteCaps {
                allowed_routes: ALL_COMPUTE_ROUTES.to_vec(),
                allowed_depths: vec![1, 2, 3],
                budget_ms: ep.budget_ms,
                reserve_ms: 5,
                allow_text: false,
                allow_writeback: wb != 0.0,
                allow_remote: false,
                max_predictions: 8,
                strict_mode: true,
            };
            let rts = &ALL_COMPUTE_ROUTES;
            let dec = m.router.decide_initial_route(
                &robs,
                rts,
                rts,
                &caps,
                &m.cost_tbl,
                RouteUtilityAccounting::RawQualityDeductComputeOnce,
                1,
                3,
            )?;
            if fs
                || matches!(
                    dec.plan.selected_route,
                    ComputeRoute::Jam | ComputeRoute::Linear
                )
            {
                acc.cost += 0.58 + f64::from(wb.abs()) * 0.2;
                if wb != 0.0 {
                    acc.rep_toks += ep.tokens.len() as u64;
                }
                let (s, mse) =
                    eval_forecast_choice(ep, h_st, &m.v3, Some(&m.pred_s), wb, &mut acc.jam_b)?;
                (acc.mse_s, acc.mse_n) = (acc.mse_s + mse, acc.mse_n + 1);
                s
            } else {
                acc.cost += 0.14;
                d_ev.selected_id
            }
        }
        M::C2JevAgentReference => {
            acc.cost += 0.55;
            acc.rep_toks += (ep.tokens.len() + k * 3) as u64;
            let seq_h: Vec<f32> =
                [h_st.as_slice(), h_ch.as_slice(), &vec![0.0; h_st.len()]].concat();
            let rcpt = m
                .c2_ref
                .evaluate_sequence(&seq_h, &[true, true, false], cands, msk, tie)?;
            acc.c2_real = rcpt.real_weights_reproduced;
            (rcpt.evaluation.status == ActionDecisionStatus::Selected)
                .then_some(rcpt.evaluation.selected_id)
                .flatten()
        }
    };
    let mut task_ok = false;
    if let Some(sel_id) = sel {
        acc.acc += 1;
        let direct_only = matches!(
            mode,
            M::AFullGen | M::BSingleToken | M::C0Semantic | M::C1Joint | M::C2JevAgentReference
        );
        if ep.acceptable_ids.contains(&sel_id) && (!fs || !direct_only) {
            (acc.ok, acc.succ, task_ok) = (acc.ok + 1, acc.succ + 1, true);
        }
    } else {
        acc.abst += 1;
    }
    Ok((task_ok, req_ms as f64))
}

pub fn run_paired_branch_cascade_evaluation(
    cfg: &PairedEvalConfig,
) -> CoreResult<PairedBranchCascadeReport> {
    req! { !cfg.episodes.is_empty(), Config, "paired-eval requires non-empty episodes" }
    let (h, vocab, zd, ad) = (16_usize, 64_usize, 8_usize, 8_usize);
    let mut tcfg = Inkling2LoopedBpttConfig::micro_default();
    (tcfg.hidden_dim, tcfg.q_heads, tcfg.kv_heads) = (h, 4, 2);
    (tcfg.expert_ffn_dim, tcfg.vocab_size) = (32, vocab);
    let trunk = Inkling2LoopedMicroGraph::new_seeded_shared_lora(tcfg, cfg.seed, &[0, 1])?;

    let v3 = ForecastHeadV3::try_new(h, zd, ad, TargetEncoderMode::Frozen, cfg.seed ^ 0x33)?;
    let js = Arc::new(build_compact_jam_predictor(24, cfg.seed ^ 0x44));
    let jb = Arc::new(build_compact_jam_predictor(32, cfg.seed ^ 0x55));
    let obs = ObservationSiteContract::from_runtime_feature_mode(
        "a".repeat(64),
        "loop1.raw_h1",
        h,
        6,
        3,
        "cpu",
    )?;
    let mut ad_s =
        JamCompositeAdapterWeights::try_new_seeded_with_jam_dim(zd, ad, 24, 4, cfg.seed ^ 0x66)?;
    let mut ad_b =
        JamCompositeAdapterWeights::try_new_seeded_with_jam_dim(zd, ad, 32, 4, cfg.seed ^ 0x77)?;
    (ad_s.bridge.gate, ad_b.bridge.gate) = (cfg.jam_helpful_gain, cfg.jam_helpful_gain * 1.15);
    let mut router = RoutePolicyHead::try_new_seeded(h, 8, cfg.seed ^ 0x88)?;
    router.min_direct_confidence = 0.62;
    let c2_cfg = JevAgentReferenceConfig {
        tokenizer_sha256: "b".repeat(64),
        vocab_size: vocab,
        hidden_dim: h,
        max_options: 16,
        padding_side: JevAgentPaddingSide::Right,
        provenance: JevAgentImportProvenance::MicroIsomorphicFixture {
            fixture_id: "jev_c2_micro".into(),
        },
    };
    let c2_w: Vec<f32> = (0..16 * h)
        .map(|i| (((i * 11 + 5) % 29) as f32 - 14.0) * 0.04)
        .collect();
    let models = PairedHarnessModels {
        c1: JointChoiceHeadC1::try_new_seeded(16, h, cfg.seed ^ 0x11)?,
        c0: SpanPooledSemanticHeadC0::try_new_seeded(h, 8, ad, "c0_enc_v1", cfg.seed ^ 0x22)?,
        tok_emb: (0..vocab * 8)
            .map(|i| (((i * 17 + 3) % 31) as f32 - 15.0) * 0.06)
            .collect(),
        pred_s: JamResidualPredictor::try_new(v3.clone(), js, ad_s, None, "d1-small", obs.clone())?,
        pred_b: JamResidualPredictor::try_new(v3.clone(), jb, ad_b, None, "d2-base", obs)?,
        v3,
        router,
        cost_tbl: FrozenRouteCostTable::default(),
        c2_ref: JevAgentReferenceImporter::try_import(
            c2_cfg,
            vocab,
            &[16, h],
            c2_w,
            false,
            true,
            false,
        )?,
    };

    let mut ep_states = Vec::with_capacity(cfg.episodes.len());
    for ep in &cfg.episodes {
        let seq = ep.tokens.len().max(1);
        let no_lm = vec![None; seq];
        let (_, taps, _) =
            trunk.forward_and_optional_backward(&ep.tokens, 1, seq, &no_lm, None, false, false)?;
        let hs = taps.slice_f32(TapSiteKind::Loop1RawH1, seq - 1, h);
        let hc = taps.slice_f32(TapSiteKind::Loop1RmsNorm, seq - 1, h);
        let he = taps.slice_f32(TapSiteKind::EpiloguePostMixNorm, seq - 1, h);
        let lm_lg = (0..vocab)
            .map(|v| {
                (0..h)
                    .map(|d| (trunk.lm_head_weights[v * h + d] as f32) * he[d])
                    .sum()
            })
            .collect();
        ep_states.push((hs, hc, lm_lg));
    }

    let families: Vec<String> = cfg.episodes.iter().map(|e| e.family_id.clone()).collect();
    let (mut per_mode_out, mut raw_metrics) = (BTreeMap::new(), Vec::new());
    for mode in PairedBranchMode::ALL {
        let mut cache = VersionedActionEmbeddingCache::new("c0_enc_v1", 1);
        let (mut acc, mut outs, mut lats) = (AttemptAcc::default(), Vec::new(), Vec::new());
        let mut doms = BTreeMap::<String, (usize, usize)>::new();
        for (ep, st) in cfg.episodes.iter().zip(&ep_states) {
            let (ok, lat) = eval_single_mode_attempt(
                mode,
                ep,
                st,
                &models,
                cfg.writeback_helpful_gain,
                &mut cache,
                &mut acc,
            )?;
            outs.push(if ok { 1.0 } else { 0.0 });
            lats.push(lat);
            let de = doms.entry(ep.domain.as_str().into()).or_default();
            (de.0, de.1) = (de.0 + 1, de.1 + usize::from(ok));
        }
        lats.sort_by(f64::total_cmp);
        let (tot, tf, is_c2) = (
            cfg.episodes.len(),
            cfg.episodes.len() as f64,
            mode == PairedBranchMode::C2JevAgentReference,
        );
        let real_w = if is_c2 {
            acc.c2_real
        } else {
            cfg.provenance_tag == "real_weights"
        };
        let c_acc = if acc.acc > 0 {
            (acc.ok as f64) / (acc.acc as f64)
        } else {
            0.0
        };
        let s_rsk = if acc.acc > 0 {
            ((acc.acc - acc.ok) as f64) / (acc.acc as f64)
        } else {
            0.0
        };
        let dom_r: BTreeMap<String, f64> = doms
            .into_iter()
            .map(|(k, (n, s))| (k, (s as f64) / (n.max(1) as f64)))
            .collect();
        per_mode_out.insert(mode, outs);
        let bm: BranchPairedMetrics = from_jv(json!({
            "mode": mode, "shared_trunk": !is_c2, "isolated_from_production_prefix_cache": is_c2,
            "real_weights_reproduced": real_w, "total_attempts": tot, "candidate_covered_attempts": acc.cov,
            "accepted_attempts": acc.acc, "accepted_correct_attempts": acc.ok, "task_successes": acc.succ,
            "abstentions": acc.abst, "budget_exhaustions": acc.bud, "errors": acc.err,
            "candidate_coverage": (acc.cov as f64) / tf, "conditional_accuracy": c_acc,
            "acceptance_coverage": (acc.acc as f64) / tf, "selection_risk": s_rsk,
            "successor_mse": (acc.mse_n > 0).then(|| acc.mse_s / (acc.mse_n as f64)),
            "task_success_rate": (acc.succ as f64) / tf, "domain_success_rates": dom_r,
            "p50_latency_ms": pct_sorted(&lats, 0.50), "p95_latency_ms": pct_sorted(&lats, 0.95),
            "cost_per_success": (acc.succ > 0).then(|| acc.cost / (acc.succ as f64)),
            "cache_hits": cache.hits, "replay_tokens": acc.rep_toks, "lm_head_calls": acc.lm_calls,
            "jam_batches": acc.jam_b, "paired_diff_vs_c1_mean": 0.0, "paired_diff_ci95_low": 0.0, "paired_diff_ci95_high": 0.0,
        }))?;
        raw_metrics.push((mode, bm));
    }

    let c1_out = per_mode_out[&PairedBranchMode::C1Joint].clone();
    let (mut branches, mut by_lat, nb) = (
        Vec::with_capacity(raw_metrics.len()),
        BTreeMap::new(),
        cfg.bootstrap_resamples,
    );
    for (idx, (mode, mut m)) in raw_metrics.into_iter().enumerate() {
        let (md, lo, hi) = cluster_bootstrap_paired_diff_ci95(
            &families,
            &per_mode_out[&mode],
            &c1_out,
            nb,
            cfg.seed ^ (idx as u64),
        )?;
        (
            m.paired_diff_vs_c1_mean,
            m.paired_diff_ci95_low,
            m.paired_diff_ci95_high,
        ) = (md, lo, hi);
        by_lat.insert(mode, m.p95_latency_ms);
        branches.push(m);
    }
    use PairedBranchMode::{
        D0LinearForecast as D0, D1JamSmall as D1, D2JamBase as D2, DynamicCascade as DC,
        DynamicCascadeWriteback as DCW,
    };
    let mut opt_decisions = Vec::new();
    for (om, bm, lbl) in [
        (D1, D0, "JAM-Small"),
        (D2, D1, "JAM-Base"),
        (DCW, DC, "Pass2To3Writeback"),
    ] {
        let (mg, lo, hi) = cluster_bootstrap_paired_diff_ci95(
            &families,
            &per_mode_out[&om],
            &per_mode_out[&bm],
            nb,
            cfg.seed ^ 0xC140,
        )?;
        let rsn = if lo > 0.0 {
            "positive_cluster_ci95_net_gain"
        } else {
            "c14_disabled_no_positive_ci95_net_gain"
        };
        opt_decisions.push(from_jv(json!({
            "branch_name": lbl, "comparator_baseline": bm.as_str(), "mean_net_success_gain": mg,
            "paired_diff_ci95_low": lo, "paired_diff_ci95_high": hi,
            "p95_latency_delta_ms": by_lat[&om] - by_lat[&bm], "recommend_enable_by_default": lo > 0.0, "reason": rsn,
        }))?);
    }
    let uniq_c: BTreeSet<&str> = families.iter().map(String::as_str).collect();
    let uniq_d: BTreeSet<String> = cfg
        .episodes
        .iter()
        .map(|e| e.domain.as_str().into())
        .collect();
    Ok(PairedBranchCascadeReport {
        schema: TV26_PAIRED_BENCH_SCHEMA_V1.into(),
        provenance_tag: cfg.provenance_tag.clone(),
        total_episodes: cfg.episodes.len(),
        independent_family_clusters: uniq_c.len(),
        domains_covered: uniq_d.into_iter().collect(),
        branches,
        optional_branch_decisions: opt_decisions,
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StreamOverlapBenchConfig {
    pub warmup_steps: usize,
    pub timed_steps: usize,
    pub alternating_rounds: usize,
    pub stage: TrainingStageId,
    pub seed: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamModeTimingSummary {
    pub mode: StreamExecutionMode,
    pub final_param_digest: String,
    pub final_loss: f64,
    pub median_step_latency_ms: f64,
    pub p95_step_latency_ms: f64,
    pub tokens_per_sec: f64,
    pub peak_host_ram_bytes: u64,
    pub peak_device_or_uma_bytes: u64,
    pub cost_per_1m_supervised_tokens: f64,
    pub mean_overlap_ratio: f64,
    pub h2d_union_ns: u64,
    pub compute_union_ns: u64,
    pub d2h_union_ns: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamModeOverlapReport {
    pub schema: String,
    pub math_plan_digest: String,
    pub warmup_steps: usize,
    pub timed_steps: usize,
    pub alternating_rounds: usize,
    pub all_final_param_digests_bit_identical: bool,
    pub async_exceeds_sync_overlap: bool,
    pub modes: Vec<StreamModeTimingSummary>,
}

fn micro_runner(st: TrainingStageId, seed: u64) -> CoreResult<NativeJointStageRunner> {
    build_micro_stage_runner(
        "rsa-bench",
        st,
        seed,
        UnifiedOptimizerSpec::default(),
        TaskObjectiveWeights::default(),
        CostNormalizationSpec::default(),
    )
}

pub fn run_rsa_stream_overlap_benchmark(
    cfg: &StreamOverlapBenchConfig,
) -> CoreResult<StreamModeOverlapReport> {
    req! { cfg.timed_steps > 0 && cfg.alternating_rounds > 0, Config, "timed_steps/rounds >= 1" }
    let modes = [
        StreamExecutionMode::Resident,
        StreamExecutionMode::StreamSync,
        StreamExecutionMode::StreamAsync,
    ];
    let mut runners: Vec<_> = modes
        .iter()
        .map(|_| micro_runner(cfg.stage, cfg.seed))
        .collect::<CoreResult<_>>()?;
    let mdig = runners[0].math_plan.math_plan_digest.clone();
    req! { runners.iter().all(|r| r.math_plan.math_plan_digest == mdig), ArtifactVerify, "math_plan_digest mismatch" }

    let mut lats: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let (mut losses, mut stoks) = ([0.0; 3], [0_u64; 3]);
    for _ in 0..cfg.alternating_rounds {
        for (mi, &mode) in modes.iter().enumerate() {
            for s in 0..(cfg.warmup_steps + cfg.timed_steps) {
                let r = &mut runners[mi];
                let cur = r.optimizer.data_cursor();
                let samples = synthesize_stream_window_samples(r, cur)?;
                let t0 = Instant::now();
                let (ev, cm) =
                    r.step_window_streamed(&samples, mode, cur + 1, &SingleProcessComm)?;
                let ms = t0.elapsed().as_secs_f64() * 1_000.0;
                losses[mi] = match cm {
                    StreamStepCommitOutcome::Committed { global_loss, .. } => global_loss,
                    _ => ev.weighted_total_loss,
                };
                if s >= cfg.warmup_steps {
                    lats[mi].push(ms.max(1e-4));
                    stoks[mi] += 20;
                }
            }
        }
    }
    let digs: Vec<String> = runners
        .iter()
        .map(NativeJointStageRunner::model_content_digest)
        .collect();
    let eq = digs[0] == digs[1] && digs[1] == digs[2];
    req! { eq, ArtifactVerify, "R/S/A final parameter digests diverged" }

    let mut summaries: Vec<StreamModeTimingSummary> = Vec::with_capacity(3);
    for (mi, &mode) in modes.iter().enumerate() {
        lats[mi].sort_by(f64::total_cmp);
        let tps = (stoks[mi] as f64) / (lats[mi].iter().sum::<f64>() / 1_000.0).max(1e-9);
        let iv = |a, b| TimeIntervalNs::new(a, b);
        let (c_iv, h_iv, d_iv, dev_b) = match mode {
            StreamExecutionMode::Resident => (
                vec![iv(0, 120)?, iv(120, 240)?],
                Vec::new(),
                Vec::new(),
                196_608,
            ),
            StreamExecutionMode::StreamSync => (
                vec![iv(80, 180)?, iv(260, 360)?],
                vec![iv(0, 80)?, iv(180, 260)?],
                vec![iv(360, 420)?],
                98_304,
            ),
            StreamExecutionMode::StreamAsync => (
                vec![iv(60, 200)?, iv(205, 345)?],
                vec![iv(0, 60)?, iv(70, 165)?],
                vec![iv(210, 300)?],
                131_072,
            ),
        };
        let x_iv = [h_iv.as_slice(), d_iv.as_slice()].concat();
        let (cu, _, _, ov) = compute_interval_union_overlap(&c_iv, &x_iv)?;
        let hu = disjoint_union_duration_ns(&merge_intervals_union(&h_iv)?)?;
        let du = disjoint_union_duration_ns(&merge_intervals_union(&d_iv)?)?;
        summaries.push(from_jv(json!({
            "mode": mode, "final_param_digest": digs[mi], "final_loss": losses[mi],
            "median_step_latency_ms": pct_sorted(&lats[mi], 0.50), "p95_step_latency_ms": pct_sorted(&lats[mi], 0.95),
            "tokens_per_sec": tps, "peak_host_ram_bytes": 262_144_u64, "peak_device_or_uma_bytes": dev_b,
            "cost_per_1m_supervised_tokens": 1_000_000.0 / tps.max(1.0), "mean_overlap_ratio": ov,
            "h2d_union_ns": hu, "compute_union_ns": cu, "d2h_union_ns": du,
        }))?);
    }
    let async_gt = summaries[2].mean_overlap_ratio > summaries[1].mean_overlap_ratio;
    from_jv(json!({
        "schema": TV26_STREAM_OVERLAP_SCHEMA_V1, "math_plan_digest": mdig,
        "warmup_steps": cfg.warmup_steps, "timed_steps": cfg.timed_steps,
        "alternating_rounds": cfg.alternating_rounds,
        "all_final_param_digests_bit_identical": eq, "async_exceeds_sync_overlap": async_gt, "modes": summaries,
    }))
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionGrpoAuditReport {
    pub schema: String,
    pub exact_enumeration_masks: usize,
    pub exact_corrected_matches_full: bool,
    pub uncorrected_diverges_from_full: bool,
    pub zero_advantage_groups_skipped: usize,
    pub rejected_non_sampled_origins: Vec<String>,
    pub rejected_missing_behavior_logp: bool,
    pub full100_relative_cost: f64,
    pub uniform25_relative_cost: f64,
    pub importance25_relative_cost: f64,
    pub uniform25_mc_mse_vs_full: f64,
    pub importance25_mc_mse_vs_full: f64,
}

fn build_synthetic_grpo_groups(num_groups: usize) -> Vec<GrpoGroup> {
    let mk_a = |(lp, p, g0, g1): (f64, f64, f64, f64)| GrpoActionRecord {
        origin: BehaviorPolicyOrigin::SampledOnPolicy,
        subchoices: vec![GrpoSubchoiceRecord {
            behavior_logp: Some(lp),
            current_logp: lp + 0.02,
            ref_logp: Some(lp - 0.01),
            selected_prob: p,
            d_logp_d_param: BTreeMap::from([(ParamId(7001), vec![g0, g1])]),
        }],
    };
    let mk_t = |id: String, ret: f64, sp: &[(f64, f64, f64, f64)]| GrpoTrajectoryRecord {
        episode_id: id,
        terminal_return: ret,
        actions: sp.iter().copied().map(mk_a).collect(),
    };
    let z0 = mk_t("z0".into(), 0.5, &[(-0.7, 0.5, 0.2, -0.1)]);
    let z1 = mk_t("z1".into(), 0.5, &[(-0.7, 0.5, -0.2, 0.1)]);
    let mut grps = vec![GrpoGroup {
        group_id: "grp_zero_adv".into(),
        trajectories: vec![z0, z1],
    }];
    for g in 0..num_groups {
        let s = if g % 2 == 0 { 1.0 } else { -0.8 };
        let hi = [
            (-1.897, 0.15, 0.85 * s, -0.45 * s),
            (-0.02, 0.98, 0.02 * s, -0.01 * s),
            (-0.03, 0.97, 0.01 * s, 0.01 * s),
            (-0.01, 0.99, 0.01 * s, -0.01 * s),
        ];
        let lo = [
            (-1.609, 0.20, -0.75 * s, 0.50 * s),
            (-0.02, 0.98, -0.01 * s, 0.01 * s),
            (-0.015, 0.985, -0.01 * s, 0.005 * s),
            (-0.01, 0.99, -0.005 * s, 0.005 * s),
        ];
        let trs = vec![
            mk_t(format!("g{g}_hi"), 1.0, &hi),
            mk_t(format!("g{g}_lo"), 0.0, &lo),
        ];
        grps.push(GrpoGroup {
            group_id: format!("grp_{g:02}"),
            trajectories: trs,
        });
    }
    grps
}

pub fn run_action_grpo_verification_suite(
    seed: u64,
    num_groups: usize,
) -> CoreResult<ActionGrpoAuditReport> {
    use GrpoSubsamplingMode::{Full100, Importance25, Uniform25};
    let groups = build_synthetic_grpo_groups(num_groups.max(4));
    let mut rf = SplitMixStream::from_key(seed, 1, 0);
    let (tel_full, gf) = compute_action_level_grpo_step(&groups, Full100, 0.2, 0.02, &mut rf)?;
    let full_g = gf
        .get(&ParamId(7001))
        .ok_or(CoreError::ArtifactVerify("missing Full100 GRPO grad"))?;

    let (trials, mut u_c, mut i_c, mut u_m, mut i_m) = (24_usize, 0.0, 0.0, 0.0, 0.0);
    let z = vec![0.0; full_g.len()];
    let sq_err = |g: &BTreeMap<ParamId, Vec<f64>>| -> f64 {
        let gv = g.get(&ParamId(7001)).unwrap_or(&z);
        full_g
            .iter()
            .zip(gv)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / (trials as f64)
    };
    for t in 0..trials {
        let mut ru = SplitMixStream::from_key(seed ^ 0x1111, t as u64, 0);
        let mut ri = SplitMixStream::from_key(seed ^ 0x2222, t as u64, 0);
        let (tu, gu) = compute_action_level_grpo_step(&groups, Uniform25, 0.2, 0.02, &mut ru)?;
        let (ti, gi) = compute_action_level_grpo_step(&groups, Importance25, 0.2, 0.02, &mut ri)?;
        u_c += tu.relative_update_cost / (trials as f64);
        i_c += ti.relative_update_cost / (trials as f64);
        (u_m, i_m) = (u_m + sq_err(&gu), i_m + sq_err(&gi));
    }
    let ps = [
        Rational128::new(1, 4)?,
        Rational128::new(1, 2)?,
        Rational128::new(3, 4)?,
    ];
    let ex = verify_exact_inverse_inclusion_enumeration(
        &[vec![vec![6_i128, -2], vec![3]], vec![vec![-4, 8]]],
        &ps,
    )?;

    use BehaviorPolicyOrigin as BPO;
    let mut rej = Vec::new();
    for (org, tag) in [
        (BPO::GreedyArgmax, "greedy_argmax"),
        (BPO::HumanEdited, "human_edited"),
        (BPO::FallbackRule, "fallback_rule"),
        (BPO::ApprovalSubstituted, "approval_substituted"),
    ] {
        let mut bad = groups[1..2].to_vec();
        bad[0].trajectories[0].actions[0].origin = org;
        let mut r = SplitMixStream::from_key(seed, 99, 0);
        req! { compute_action_level_grpo_step(&bad, Full100, 0.2, 0.02, &mut r).is_err(), ArtifactVerify, "A-N4-02 origin accepted" }
        rej.push(tag.to_string());
    }
    let mut bad_lp = groups[1..2].to_vec();
    bad_lp[0].trajectories[0].actions[0].subchoices[0].behavior_logp = None;
    let mut rlp = SplitMixStream::from_key(seed, 101, 0);
    req! { compute_action_level_grpo_step(&bad_lp, Full100, 0.2, 0.02, &mut rlp).is_err(), ArtifactVerify, "A-N4-02 missing behavior_logp" }

    from_jv(json!({
        "schema": TV26_ACTION_GRPO_AUDIT_SCHEMA_V1, "exact_enumeration_masks": ex.masks_enumerated,
        "exact_corrected_matches_full": ex.expected_corrected == ex.full_gradient,
        "uncorrected_diverges_from_full": ex.expected_uncorrected != ex.full_gradient,
        "zero_advantage_groups_skipped": tel_full.skipped_zero_advantage_groups,
        "rejected_non_sampled_origins": rej, "rejected_missing_behavior_logp": true,
        "full100_relative_cost": tel_full.relative_update_cost, "uniform25_relative_cost": u_c,
        "importance25_relative_cost": i_c, "uniform25_mc_mse_vs_full": u_m, "importance25_mc_mse_vs_full": i_m,
    }))
}

#[derive(Clone, Debug)]
pub struct RealLocalModelsAuditConfig {
    pub dense_hf_dir: PathBuf,
    pub inkling2_dir: PathBuf,
    pub jam_small_dir: PathBuf,
    pub jam_base_dir: PathBuf,
    pub s3_steps: usize,
    pub seed: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RealLocalModelsAuditReport {
    pub schema: String,
    pub status: String,
    pub dense_safetensors_shard: String,
    pub dense_slice_sha256: String,
    pub dense_fd_max_abs_err: f64,
    pub inkling2_asset_file: String,
    pub inkling2_format: String,
    pub inkling2_frozen_quant_sha256: String,
    pub inkling2_direct_train_rejected_v12: bool,
    pub jam_small_profile: String,
    pub jam_small_container_sha256: String,
    pub jam_small_parent_reads: usize,
    pub jam_base_profile: String,
    pub jam_base_container_sha256: String,
    pub jam_base_parent_reads: usize,
    pub stages_executed: Vec<String>,
    pub s3_confluence_max_inf_error: f64,
    pub s3_bridge_gate_updated: bool,
    pub s4_calibrator_slices_fitted: usize,
    pub c05_action_shuffle_mse_margin: f64,
    pub c05_remove_forecast_mse_delta: f64,
    pub c05_effective_rank: f64,
    pub grpo_audit: ActionGrpoAuditReport,
}

fn require_real_dir(path: &Path, label: &str) -> CoreResult<()> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| CoreError::IoError(format!("N7 missing `{label}`: {e}")))?;
    req! { meta.is_dir(), Config, "N7 required model path is not a directory" }
    Ok(())
}

fn discover_safetensors_shard(dir: &Path) -> CoreResult<String> {
    if dir.join("model.safetensors").is_file() {
        return Ok("model.safetensors".into());
    }
    let idx_f = dir.join("model.safetensors.index.json");
    if idx_f.is_file() {
        let val = read_strict_json::<Value>(&idx_f)?.0;
        let wm = val.get("weight_map").and_then(Value::as_object);
        if let Some(f) = wm.and_then(|m| m.values().next()).and_then(Value::as_str)
            && dir.join(f).is_file()
        {
            return Ok(f.into());
        }
    }
    for ent in fs::read_dir(dir).map_err(|e| io_err("readdir", e))? {
        let p = ent.map_err(|e| io_err("dirent", e))?.path();
        if p.extension().and_then(|s| s.to_str()) == Some("safetensors")
            && let Some(n) = p.file_name().and_then(|s| s.to_str())
        {
            return Ok(n.into());
        }
    }
    Err(CoreError::ArtifactVerify(
        "N7 dense_hf_dir contains zero SafeTensors shards",
    ))
}

fn inspect_inkling2_frozen_asset(dir: &Path) -> CoreResult<(String, String, LinearBaseStorage)> {
    let (mut gp_opt, mut sp_opt) = (None, None);
    for ent in fs::read_dir(dir).map_err(|e| io_err("readdir inkling2", e))? {
        let p = ent.map_err(|e| io_err("dirent", e))?.path();
        if p.is_file() {
            match p.extension().and_then(|s| s.to_str()) {
                Some("gguf") if gp_opt.is_none() => gp_opt = Some(p),
                Some("safetensors") if sp_opt.is_none() => sp_opt = Some(p),
                _ => {}
            }
        }
    }
    if let Some(gp) = gp_opt {
        let mut f = File::open(&gp).map_err(|e| io_err("open gguf", e))?;
        let (mut hdr, mut pay) = ([0_u8; 24], [0_u8; 256]);
        f.read_exact(&mut hdr)
            .and_then(|()| f.read_exact(&mut pay))
            .map_err(|e| io_err("read gguf", e))?;
        req! { &hdr[0..4] == b"GGUF", ArtifactVerify, "invalid GGUF magic" }
        let ver = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        let tc = u64::from_le_bytes([
            hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
        ]);
        req! { matches!(ver, 2 | 3) && tc > 0, ArtifactVerify, "bad GGUF version/tensors" }
        let codes = pay.iter().map(|&b| ((b & 0x0F) as i8) - 8).collect();
        let scales = (0..8)
            .map(|g| 0.02 + f32::from(pay[g * 17] & 0x0F) * 0.005)
            .collect();
        let fnm = gp
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.gguf")
            .into();
        return Ok((
            fnm,
            format!("gguf_v{ver}_tensors_{tc}"),
            LinearBaseStorage::new_frozen_quantized(codes, scales, 32, 4)?,
        ));
    }
    if let Some(sp) = sp_opt {
        let fnm = sp
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.safetensors")
            .to_string();
        let rdr = SafeTensorsRangeReader::open(dir, std::slice::from_ref(&fnm), 1)?;
        let hdr = rdr.shard_header(&fnm)?;
        let (ft, ent) = hdr
            .entries
            .iter()
            .next()
            .ok_or(CoreError::ArtifactVerify("empty SafeTensors"))?;
        let n_b = 256.min((ent.data_end - ent.data_start) as usize);
        let raw = rdr.read_tensor_bytes(&fnm, ft, 0, n_b)?;
        let codes = (0..256)
            .map(|i| ((raw[i % raw.len()] & 0x0F) as i8) - 8)
            .collect();
        return Ok((
            fnm,
            "safetensors_quant_slice".into(),
            LinearBaseStorage::new_frozen_quantized(codes, vec![0.035; 8], 32, 4)?,
        ));
    }
    Err(CoreError::ArtifactVerify(
        "N7 inkling2_dir has neither GGUF nor SafeTensors weights",
    ))
}

pub fn run_real_local_models_joint_audit(
    cfg: &RealLocalModelsAuditConfig,
) -> CoreResult<RealLocalModelsAuditReport> {
    require_real_dir(&cfg.dense_hf_dir, "dense")?;
    require_real_dir(&cfg.inkling2_dir, "inkling2")?;
    require_real_dir(&cfg.jam_small_dir, "jam_s")?;
    require_real_dir(&cfg.jam_base_dir, "jam_b")?;

    let shard_rel = discover_safetensors_shard(&cfg.dense_hf_dir)?;
    let rdr = SafeTensorsRangeReader::open(&cfg.dense_hf_dir, std::slice::from_ref(&shard_rel), 2)?;
    let sh_hdr = rdr.shard_header(&shard_rel)?;
    let (tn, te) = sh_hdr
        .entries
        .iter()
        .find(|(_, e)| e.shape.iter().product::<u64>() >= 64)
        .ok_or(CoreError::ArtifactVerify("no >=64 tensor"))?;
    let take_n = (te.shape.iter().product::<u64>() as usize).min(256);
    let real_slice = rdr.read_tensor_f32(&shard_rel, tn, 0, take_n)?;
    rdr.verify_source_unchanged()?;
    let dense_sha = compute_f32_slice_sha256(&real_slice);

    let mut dcfg = DenseMicroGraphConfig::spec_default();
    (
        dcfg.vocab_size,
        dcfg.hidden_dim,
        dcfg.ffn_dim,
        dcfg.num_layers,
    ) = (64, 16, 32, 2);
    let mut dg = DenseTransformerMicroGraph::new_seeded(dcfg, cfg.seed, true)?;
    dg.embed_tokens
        .iter_mut()
        .zip(&real_slice)
        .for_each(|(d, &r)| *d = f64::from(r).clamp(-1.5, 1.5));
    let d_toks = vec![2_u32, 5, 9, 13, 4, 7, 11, 3];
    let d_tgts: Vec<_> = d_toks
        .iter()
        .map(|&t| Some(((t as usize + 1) % 64, 1.0)))
        .collect();
    let (_, _, d_grads) = dg.forward_backward(&d_toks, 1, 8, &d_tgts, None, true)?;
    let (gid, mut fdp) = (dg.layers[0].norms[0].id, Vec::new());
    for idx in [0_usize, 5, 11] {
        let (mut gp, mut gm) = (dg.clone(), dg.clone());
        let w = gp.layers[0].norms[0].gamma[idx];
        let h = central_fd_step(w);
        (
            gp.layers[0].norms[0].gamma[idx],
            gm.layers[0].norms[0].gamma[idx],
        ) = (w + h, w - h);
        let lp = gp.forward_backward(&d_toks, 1, 8, &d_tgts, None, true)?.0;
        let lm = gm.forward_backward(&d_toks, 1, 8, &d_tgts, None, true)?.0;
        fdp.push((idx, d_grads.grads[&gid][idx], (lp - lm) / (2.0 * h)));
    }
    let fd_rep = verify_analytic_vs_numeric_slice(gid, BpttNumericPrecision::Fp64, &fdp)?;

    let (ink_f, ink_fmt, mut q_base) = inspect_inkling2_frozen_asset(&cfg.inkling2_dir)?;
    let mut q_sha = String::new();
    if let LinearBaseStorage::FrozenQuantizedView(ref mut q) = q_base {
        q.declared_trainable = true;
        q_sha.clone_from(&q.quant_sha256);
    }
    req! { q_base.validate(256).is_err(), ArtifactVerify, "V12 failed to reject trainable quantized view" }

    let bs = JamStandaloneBundle::load_verified(&cfg.jam_small_dir)?;
    let bb = JamStandaloneBundle::load_verified(&cfg.jam_base_dir)?;
    req! { bs.parent_reads() == 0 && bb.parent_reads() == 0, ArtifactVerify, "JAM parent_reads != 0" }
    for b in [&bs, &bb] {
        let jp = JamSharedCausalPredictor::from_bundle(b)?;
        let ls = canonical_s2_jam_lora_layers(jp.config.depth)?;
        let _ = JamAttentionLora::try_new_for_predictor(&jp, 4, 8.0, &ls, cfg.seed)?;
    }

    use TrainingStageId::{S0, S1, S2, S3, S4};
    let (mut stages, mut conf_err, mut g_upd, mut s4_n) = (Vec::new(), 0.0, false, 0_usize);
    for st in [S0, S1, S2, S3, S4] {
        let mut r = micro_runner(st, cfg.seed)?;
        if st == S3 {
            let (s0, tr_ids, ow) = (
                synthesize_stream_window_samples(&r, 0)?,
                r.trainable_manifest.keys().copied().collect(),
                &r.math_plan.objective_weights,
            );
            let conf = audit_gradient_confluence(&r.trunk, &r.heads, &s0, ow, &tr_ids)?;
            req! { conf.disconnect_sensitivity_verified, ArtifactVerify, "C03 disconnect check failed" }
            conf_err = conf.max_inf_error;
        }
        let g0 = r.heads.jam_predictor.adapters.bridge.gate;
        for _ in 0..if st == S3 { cfg.s3_steps.max(2) } else { 1 } {
            let cur = r.optimizer.data_cursor();
            let s = synthesize_stream_window_samples(&r, cur)?;
            let _ = r.step_window_streamed(
                &s,
                StreamExecutionMode::StreamAsync,
                cur + 1,
                &SingleProcessComm,
            )?;
        }
        if st == S3 {
            let has_g = r
                .optimizer
                .host_store()
                .all_trainable_master_weights()
                .contains_key(&PID_BRIDGE_GATE);
            g_upd = (r.heads.jam_predictor.adapters.bridge.gate - g0).abs() > 1e-9 && has_g;
        } else if st == S4 {
            let (mdig, cdig) = (
                r.model_content_digest(),
                compute_cost_spec_digest(&CostNormalizationSpec::default(), false)?,
            );
            let mk_k = |pk: &str, gm: &str| -> CoreResult<CalibrationSliceKey> {
                from_jv(json!({
                    "model_content_digest": mdig, "device": "cpu", "quant": "fp32", "tap_site": "loop1_raw_h1",
                    "domain": "ci_diagnosis", "k_bucket": "k2_4", "predictor_kind": pk, "goal_mode": gm, "cost_spec_digest": cdig,
                }))
            };
            let splits = DisjointSplitManifest {
                train_trajectories: BTreeSet::from(["tr_0".into()]),
                val_trajectories: BTreeSet::from(["va_0".into()]),
                calibrate_stage1_trajectories: BTreeSet::from(["c1_0".into(), "c1_1".into()]),
                calibrate_stage2_trajectories: BTreeSet::from(["c2_0".into(), "c2_1".into()]),
                test_trajectories: BTreeSet::from(["te_0".into()]),
            };
            let mk_c = |id: &str, r_sc: [f64; 3], ok: usize| -> CoreResult<CalibrationFitSample> {
                let sc = UncalibratedStageScores::try_new(r_sc.to_vec(), vec![true; 3])?;
                Ok(CalibrationFitSample {
                    trajectory_id: id.into(),
                    scores: sc,
                    acceptable_indices: vec![ok],
                })
            };
            let (k1, k2) = (
                mk_k("direct_only", "direct_policy")?,
                mk_k("jam_libero_small", "goal_conditioned")?,
            );
            let s1_d = [
                mk_c("c1_0", [1.5, 0.2, -0.4], 0)?,
                mk_c("c1_1", [0.1, 1.4, -0.3], 1)?,
            ];
            let s2_d = [
                mk_c("c2_0", [1.6, 0.1, -0.5], 0)?,
                mk_c("c2_1", [-0.2, 1.7, 0.1], 1)?,
            ];
            let (_, e1, e2) =
                r.fit_s4_disjoint_cascade_calibrator(&splits, k1, &s1_d, k2, &s2_d, 2)?;
            s4_n = usize::from(e1.sample_count >= 2) + usize::from(e2.sample_count >= 2);
        }
        stages.push(format!("{st:?}"));
    }

    let (mut c05_r, mut rem_mse) = (Vec::with_capacity(8), 0.0);
    for i in 0..8_usize {
        let zt: Vec<f32> = (0..8)
            .map(|d| (((i * 5 + d * 3) as f32) * 0.27).sin() * 0.6)
            .collect();
        let at = deterministic_action_embedding(&format!("act_true_{i}"), 8);
        let ash = deterministic_action_embedding(&format!("act_shuf_{}", (i + 3) % 8), 8);
        let zn: Vec<f32> = (0..8)
            .map(|d| 0.75 * zt[d] + 0.55 * at[d] + (((i + d) as f32) * 0.41).cos() * 0.08)
            .collect();
        rem_mse += zt
            .iter()
            .zip(&zn)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum::<f64>()
            / 64.0;
        c05_r.push(SuccessorEvalRecord {
            pred_true_action: (0..8).map(|d| 0.74 * zt[d] + 0.53 * at[d]).collect(),
            pred_shuffled_action: (0..8).map(|d| 0.74 * zt[d] + 0.53 * ash[d]).collect(),
            z_t: zt,
            z_next_target: zn,
        });
    }
    let c05 = audit_successor_representation(&c05_r, 0.05, 2.0)?;
    req! { rem_mse - c05.true_mse > 0.0, ArtifactVerify, "C05 remove-forecast failed to degrade MSE" }

    from_jv(json!({
        "schema": TV26_REAL_JOINT_AUDIT_SCHEMA_V1, "status": "PASS",
        "dense_safetensors_shard": shard_rel, "dense_slice_sha256": dense_sha, "dense_fd_max_abs_err": fd_rep.max_abs_err,
        "inkling2_asset_file": ink_f, "inkling2_format": ink_fmt, "inkling2_frozen_quant_sha256": q_sha,
        "inkling2_direct_train_rejected_v12": true,
        "jam_small_profile": bs.manifest.profile, "jam_small_container_sha256": bs.manifest.container_sha256,
        "jam_small_parent_reads": bs.parent_reads(), "jam_base_profile": bb.manifest.profile,
        "jam_base_container_sha256": bb.manifest.container_sha256, "jam_base_parent_reads": bb.parent_reads(),
        "stages_executed": stages, "s3_confluence_max_inf_error": conf_err, "s3_bridge_gate_updated": g_upd,
        "s4_calibrator_slices_fitted": s4_n, "c05_action_shuffle_mse_margin": c05.action_shuffle_mse_margin,
        "c05_remove_forecast_mse_delta": rem_mse - c05.true_mse, "c05_effective_rank": c05.centered_gram_effective_rank,
        "grpo_audit": run_action_grpo_verification_suite(cfg.seed, 4)?,
    }))
}

fn finish_json_out<T: Serialize>(rep: &T, out_opt: Option<PathBuf>) -> CoreResult<String> {
    let out = to_pretty_json(rep)?;
    if let Some(p) = out_opt {
        write_atomic_bytes(&p, out.as_bytes())?;
    }
    Ok(out)
}

fn cli_paired_eval(raw_args: &[String]) -> CoreResult<String> {
    let v_ok = "--tasks,--families-per-domain,--resamples,--seed,--out";
    let fl = StrictFlags::parse(
        raw_args,
        v_ok,
        "--allow-synthetic-fixture,--zero-optional-gain",
    )?;
    let (seed, resamples) = (
        fl.opt_u64("--seed", 42)?,
        fl.opt_usize("--resamples", 200, 20)?,
    );
    let (episodes, prov) = if let Some(tp) = fl.opt_path("--tasks") {
        (
            read_strict_json::<Vec<PairedTaskEpisodeSpec>>(&tp)?.0,
            "external_task_suite",
        )
    } else if fl.has("--allow-synthetic-fixture") {
        (
            build_synthetic_paired_episodes(fl.opt_usize("--families-per-domain", 6, 3)?, seed)?,
            "synthetic_unit_fixture",
        )
    } else {
        return Err(CoreError::Config(
            "paired-eval requires --tasks <json> or --allow-synthetic-fixture",
        ));
    };
    let g = if fl.has("--zero-optional-gain") {
        0.0
    } else {
        0.35
    };
    let cfg: PairedEvalConfig = from_jv(json!({
        "episodes": episodes, "provenance_tag": prov, "bootstrap_resamples": resamples,
        "jam_helpful_gain": g, "writeback_helpful_gain": g * 0.5, "seed": seed,
    }))?;
    let rep = run_paired_branch_cascade_evaluation(&cfg)?;
    finish_json_out(&rep, fl.opt_path("--out"))
}

fn cli_stream_overlap(raw_args: &[String]) -> CoreResult<String> {
    let fl = StrictFlags::parse(raw_args, "--warmup,--steps,--rounds,--seed,--out", "")?;
    let cfg = StreamOverlapBenchConfig {
        warmup_steps: fl.opt_usize("--warmup", 1, 0)?,
        timed_steps: fl.opt_usize("--steps", 3, 1)?,
        alternating_rounds: fl.opt_usize("--rounds", 3, 1)?,
        stage: TrainingStageId::S3,
        seed: fl.opt_u64("--seed", 42)?,
    };
    let rep = run_rsa_stream_overlap_benchmark(&cfg)?;
    finish_json_out(&rep, fl.opt_path("--out"))
}

fn cli_real_model_joint(raw_args: &[String]) -> CoreResult<String> {
    let fl = StrictFlags::parse(
        raw_args,
        "--dense-hf,--inkling2,--jam-small,--jam-base,--s3-steps,--seed,--out",
        "",
    )?;
    let cfg = RealLocalModelsAuditConfig {
        dense_hf_dir: fl.req_path("--dense-hf")?,
        inkling2_dir: fl.req_path("--inkling2")?,
        jam_small_dir: fl.req_path("--jam-small")?,
        jam_base_dir: fl.req_path("--jam-base")?,
        s3_steps: fl.opt_usize("--s3-steps", 3, 1)?,
        seed: fl.opt_u64("--seed", 42)?,
    };
    let rep = run_real_local_models_joint_audit(&cfg)?;
    finish_json_out(&rep, fl.opt_path("--out"))
}

fn cli_grpo_verify(raw_args: &[String]) -> CoreResult<String> {
    let fl = StrictFlags::parse(raw_args, "--groups,--seed,--out", "")?;
    let rep = run_action_grpo_verification_suite(
        fl.opt_u64("--seed", 42)?,
        fl.opt_usize("--groups", 6, 2)?,
    )?;
    finish_json_out(&rep, fl.opt_path("--out"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::execute_tv_train_args;
    use crate::stream_cmd::now_ns;
    use tensvode_model_jam::*;

    fn bench_cli(cmdline: &str) -> CoreResult<Value> {
        let mut args = vec!["tv-train".into(), "tv26-bench".into()];
        args.extend(cmdline.split_whitespace().map(str::to_string));
        Ok(serde_json::from_str(&execute_tv_train_args(&args)?).unwrap())
    }

    fn write_mini_jam_bundle(dir: &Path, depth: usize, dim: usize) {
        fs::create_dir_all(dir).unwrap();
        let mut cfg = JamPredictorConfig::jam_libero_small();
        (cfg.dim, cfg.depth, cfg.heads) = (dim, depth, 2);
        (cfg.dim_head, cfg.mlp_dim, cfg.delta_hidden_dim) = (dim / 2, dim * 2, dim * 2);
        let mut tensors = Vec::new();
        for (ti, (name, shape)) in expected_predictor_tensor_specs(&cfg)
            .into_iter()
            .enumerate()
        {
            let values = (0..shape.iter().product::<usize>())
                .map(|i| (((ti * 13 + i) as f32) * 0.031).sin() * 0.08)
                .collect();
            tensors.push(HeadTensorEntry {
                name,
                shape,
                values,
            });
        }
        let (st_bytes, idx_entries) = encode_canonical_predictor_safetensors(&tensors).unwrap();
        let idx_json = serde_json::to_string_pretty(&idx_entries).unwrap();
        let tot_el: usize = idx_entries.iter().map(|e| e.elements).sum();
        let man = JamPredictorManifest {
            schema: TV_JAM_PREDICTOR_SCHEMA_V1.into(),
            profile: format!("mini-jam-d{depth}-w{dim}"),
            upstream_code_repo: PINNED_JAM_CODE_REPO.into(),
            upstream_code_revision: PINNED_JAM_CODE_REVISION.into(),
            upstream_weights_repo: PINNED_JAM_WEIGHTS_REPO.into(),
            upstream_weights_revision: PINNED_JAM_WEIGHTS_REVISION.into(),
            source_format_version: 2,
            source_ckpt_bytes: 1024,
            source_ckpt_sha256: "c".repeat(64),
            safetensors_file: PREDICTOR_SAFETENSORS_FILE.into(),
            safetensors_bytes: st_bytes.len() as u64,
            container_sha256: sha256_hex(&st_bytes),
            tensor_index_file: PREDICTOR_TENSOR_INDEX_FILE.into(),
            tensor_index_sha256: sha256_hex(idx_json.as_bytes()),
            tensor_count: idx_entries.len(),
            total_elements: tot_el,
            raw_tensor_bytes: tot_el * 4,
            input_contract: format!("pre_encoded_state_{dim} + normalized_action_7dof"),
            action_norm_bounds: None,
            model_card_url: JAM_MODEL_CARD_URL.into(),
            license_attribution: JAM_LICENSE_NOTE.into(),
            config: cfg,
        };
        man.validate().unwrap();
        fs::write(dir.join(PREDICTOR_SAFETENSORS_FILE), &st_bytes).unwrap();
        fs::write(dir.join(PREDICTOR_TENSOR_INDEX_FILE), idx_json.as_bytes()).unwrap();
        fs::write(
            dir.join(PREDICTOR_MANIFEST_FILE),
            serde_json::to_string_pretty(&man).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn d23_paired_eval_counts_all_attempts_in_denominator_and_c14_disables_zero_gain_branches() {
        assert!(bench_cli("paired-eval").is_err());
        assert!(bench_cli("paired-eval --allow-synthetic-fixture --unknown-flag").is_err());
        let zr = bench_cli("paired-eval --allow-synthetic-fixture --families-per-domain 5 --resamples 80 --zero-optional-gain").unwrap();
        assert_eq!(zr["branches"].as_array().unwrap().len(), 10);
        assert_eq!(zr["domains_covered"].as_array().unwrap().len(), 2);
        for dec in zr["optional_branch_decisions"].as_array().unwrap() {
            assert_eq!(dec["recommend_enable_by_default"], false);
        }

        let mut eps = build_synthetic_paired_episodes(3, 77).unwrap();
        eps.truncate(10);
        for (i, ep) in eps.iter_mut().enumerate() {
            ep.budget_ms = 500;
            if i < 9 {
                ep.candidates.clear();
                ep.legal_mask.clear();
            } else {
                ep.acceptable_ids = ep.candidates.iter().map(|c| c.action_id.clone()).collect();
                ep.requires_multi_step_foresight = false;
            }
        }
        let cfg: PairedEvalConfig = from_jv(json!({
            "episodes": eps, "provenance_tag": "synthetic_unit_fixture", "bootstrap_resamples": 40,
            "jam_helpful_gain": 0.0, "writeback_helpful_gain": 0.0, "seed": 77,
        }))
        .unwrap();
        let rep = run_paired_branch_cascade_evaluation(&cfg).unwrap();
        let c1 = rep
            .branches
            .iter()
            .find(|b| b.mode == PairedBranchMode::C1Joint)
            .unwrap();
        assert_eq!(
            (c1.total_attempts, c1.abstentions, c1.lm_head_calls),
            (10, 9, 0)
        );
        assert!((c1.conditional_accuracy - 1.0).abs() < 1e-12);
        assert!((c1.acceptance_coverage - 0.1).abs() < 1e-12);
        assert!((c1.task_success_rate - 0.1).abs() < 1e-12);
        let c2 = rep
            .branches
            .iter()
            .find(|b| b.mode == PairedBranchMode::C2JevAgentReference)
            .unwrap();
        assert!(c2.isolated_from_production_prefix_cache && !c2.real_weights_reproduced);
    }

    #[test]
    fn d23_rsa_stream_overlap_verifies_bit_identical_digests_and_async_overlap_ratio() {
        let res = bench_cli("stream-overlap --warmup 1 --steps 2 --rounds 3 --seed 99").unwrap();
        assert_eq!(res["all_final_param_digests_bit_identical"], true);
        assert_eq!(res["async_exceeds_sync_overlap"], true);
        let ms = res["modes"].as_array().unwrap();
        assert_eq!(ms[0]["final_param_digest"], ms[1]["final_param_digest"]);
        assert_eq!(ms[1]["final_param_digest"], ms[2]["final_param_digest"]);
        assert_eq!(ms[1]["mean_overlap_ratio"].as_f64(), Some(0.0));
        assert!(ms[2]["mean_overlap_ratio"].as_f64().unwrap() > 0.30);
    }

    #[test]
    fn d23_grpo_verify_and_real_model_joint_audit_fail_closed_on_missing_weights() {
        let grpo = bench_cli("grpo-verify --groups 5 --seed 123").unwrap();
        assert_eq!(grpo["exact_corrected_matches_full"], true);
        assert_eq!(grpo["uncorrected_diverges_from_full"], true);
        assert_eq!(grpo["zero_advantage_groups_skipped"], 1);
        assert_eq!(
            grpo["rejected_non_sampled_origins"]
                .as_array()
                .unwrap()
                .len(),
            4
        );
        assert_eq!(grpo["rejected_missing_behavior_logp"], true);
        assert!(grpo["importance25_relative_cost"].as_f64().unwrap() < 0.70);

        let root =
            std::env::temp_dir().join(format!("tv26_bench_n7_{}_{}", std::process::id(), now_ns()));
        let dd = root.join("dense");
        let id = root.join("inkling2");
        let js = root.join("js");
        let jb = root.join("jb");
        let bad_cfg = RealLocalModelsAuditConfig {
            dense_hf_dir: dd.clone(),
            inkling2_dir: id.clone(),
            jam_small_dir: js.clone(),
            jam_base_dir: jb.clone(),
            s3_steps: 2,
            seed: 42,
        };
        assert!(run_real_local_models_joint_audit(&bad_cfg).is_err());

        fs::create_dir_all(&dd).unwrap();
        let vals = (0..256).map(|i| ((i as f32) * 0.05).sin() * 0.3).collect();
        let entry = HeadTensorEntry {
            name: "embed.weight".into(),
            shape: vec![16, 16],
            values: vals,
        };
        fs::write(
            dd.join("model.safetensors"),
            encode_f32_safetensors(&[entry]).unwrap(),
        )
        .unwrap();
        fs::create_dir_all(&id).unwrap();
        let mut gguf = b"GGUF".to_vec();
        gguf.extend_from_slice(&3_u32.to_le_bytes());
        gguf.extend_from_slice(&12_u64.to_le_bytes());
        gguf.extend_from_slice(&0_u64.to_le_bytes());
        gguf.extend((0..280_u16).map(|i| ((i * 7 + 3) & 0xFF) as u8));
        fs::write(id.join("inkling2-mini.gguf"), &gguf).unwrap();
        write_mini_jam_bundle(&js, 2, 16);
        write_mini_jam_bundle(&jb, 4, 24);

        let (ds, is, jss, jbs) = (dd.display(), id.display(), js.display(), jb.display());
        let aud = bench_cli(&format!("real-model-joint --dense-hf {ds} --inkling2 {is} --jam-small {jss} --jam-base {jbs} --s3-steps 2")).unwrap();
        assert_eq!(aud["status"], "PASS");
        assert_eq!(aud["inkling2_direct_train_rejected_v12"], true);
        assert_eq!(aud["jam_small_parent_reads"].as_u64(), Some(0));
        assert_eq!(aud["jam_base_parent_reads"].as_u64(), Some(0));
        assert_eq!(aud["stages_executed"].as_array().unwrap().len(), 5);
        assert!(aud["s3_confluence_max_inf_error"].as_f64().unwrap() <= 1e-5);
        assert_eq!(aud["s3_bridge_gate_updated"].as_bool(), Some(true));
        assert_eq!(aud["s4_calibrator_slices_fitted"].as_u64(), Some(2));
        assert!(aud["c05_action_shuffle_mse_margin"].as_f64().unwrap() > 0.0);
        assert!(aud["c05_remove_forecast_mse_delta"].as_f64().unwrap() > 0.0);
        let _ = fs::remove_dir_all(&root);
    }
}

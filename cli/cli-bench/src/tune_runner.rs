//! Resident A/B runner executing symmetric `ABBA`/`BAAB` quartets on a single loaded engine
//! without weight reloads, isolating restore cost, checking A/A stability and order-flip
//! anomalies (`U08`, §4.2, §7.3).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use tensvode_bench_report::tune_report::RawTimingRecord;
use tensvode_bench_runtime::paired::{
    ClusterQuartet, PairedEffectResult, PairedOrder, check_aa_stability, compute_paired_effect,
};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_sdk::tuning::{
    ExecutionPlan, FrozenCase, RunSpec, TrialSession, TrialSink, TrialStepObservation,
};

struct NoopSink {
    steps: usize,
}
impl TrialSink for NoopSink {
    fn on_step(&mut self, _obs: TrialStepObservation) {
        self.steps += 1;
    }
}

/// Summary emitted by [`run_resident_ab_screen`] (`U08`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResidentAbOutcome {
    pub experiment_id: String,
    pub stratum_id: String,
    pub plan_a_id: String,
    pub plan_b_id: String,
    pub grouping_digest: String,
    pub max_weight_load_count: u64,
    pub reload_detected: bool,
    pub total_restore_ms: f64,
    pub aa_bias_within_2pct: bool,
    pub order_flip_anomaly: bool,
    pub effect: PairedEffectResult,
    pub raw_timings: Vec<RawTimingRecord>,
}

/// Executes symmetric `ABBA`/`BAAB` quartets over `cases` on a resident [`TrialSession`] (`U08`).
///
/// Guarantees:
/// - Weights remain loaded once (`max_weight_load_count == 1`; flags `reload_detected = true` otherwise).
/// - Each slot restores the frozen [`PrefixHandle`] separately (`restore_ms` tracked outside decode time).
/// - Alternating clusters receive opposite `ABBA`/`BAAB` orderings to detect directional drift (`order_flip_anomaly`).
/// - Independent deterministic seeds per cluster/slot.
#[allow(clippy::too_many_arguments)]
pub fn run_resident_ab_screen<S: TrialSession>(
    session: &mut S,
    experiment_id: &str,
    stratum_id: &str,
    plan_a: &ExecutionPlan,
    plan_b: &ExecutionPlan,
    cases: &[FrozenCase],
    max_new_tokens: usize,
    base_seed: u64,
) -> CoreResult<ResidentAbOutcome> {
    if cases.len() < 8 {
        return Err(CoreError::Config(
            "run_resident_ab_screen requires at least 8 independent prompt clusters",
        ));
    }
    let caps = session.capabilities();
    let group_a = caps.grouping_digest(plan_a.output_mode);
    let group_b = caps.grouping_digest(plan_b.output_mode);
    if group_a != group_b {
        return Err(CoreError::Config(
            "cannot run paired A/B across incompatible output modes / grouping digests",
        ));
    }

    let mut quartets: BTreeMap<String, ClusterQuartet> = BTreeMap::new();
    let mut expected_clusters = Vec::with_capacity(cases.len());
    let mut raw_timings = Vec::with_capacity(cases.len());
    let mut max_weight_loads = 0_u64;
    let mut total_restore_ms = 0.0_f64;
    let mut abba_diffs = Vec::new();
    let mut baab_diffs = Vec::new();

    for (idx, case) in cases.iter().enumerate() {
        let prefix = session.prepare(case)?;
        let order = if idx % 2 == 0 {
            PairedOrder::ABBA
        } else {
            PairedOrder::BAAB
        };
        let labels = order.labels();
        let mut slot_times = [0.0_f64; 4];
        let mut cluster_restore_ms = 0.0_f64;

        for (slot_idx, &lbl) in labels.iter().enumerate() {
            let plan = if lbl == 'A' { plan_a } else { plan_b };
            let _ = session.drain()?;
            let _ = session.bind(plan)?;
            let r_rcpt = session.restore(&prefix)?;
            cluster_restore_ms += r_rcpt.restore_ms;
            total_restore_ms += r_rcpt.restore_ms;

            let mut sink = NoopSink { steps: 0 };
            let trial_seed = base_seed
                .wrapping_add((idx as u64) * 31)
                .wrapping_add(slot_idx as u64);
            let sum = session.run(
                &RunSpec {
                    trial_id: format!("{experiment_id}_{}_{slot_idx}", case.cluster_id),
                    max_new_tokens: max_new_tokens.max(1),
                    temperature: 0.0,
                    seed: trial_seed,
                    warmup: false,
                },
                &mut sink,
            )?;
            let _ = session.drain()?;
            max_weight_loads = max_weight_loads.max(sum.weight_load_count);
            let ms_per_tok = (sum.host_elapsed_ms.max(1e-6)) / (sum.committed_tokens.max(1) as f64);
            slot_times[slot_idx] = ms_per_tok;
        }

        let log_diff = labels
            .iter()
            .zip(slot_times.iter())
            .map(|(&c, &t)| (if c == 'A' { 1.0 } else { -1.0 }) * t.ln())
            .sum::<f64>()
            * 0.5;
        match order {
            PairedOrder::ABBA => abba_diffs.push(log_diff),
            PairedOrder::BAAB => baab_diffs.push(log_diff),
        }

        quartets.insert(
            case.cluster_id.clone(),
            ClusterQuartet {
                cluster_id: case.cluster_id.clone(),
                order,
                times_per_token_ms: slot_times,
            },
        );
        expected_clusters.push(case.cluster_id.clone());
        raw_timings.push(RawTimingRecord {
            experiment_id: experiment_id.to_string(),
            candidate_id: plan_b.plan_id.clone(),
            stratum_id: stratum_id.to_string(),
            cluster_id: case.cluster_id.clone(),
            order: format!("{order:?}"),
            times_per_token_ms: slot_times,
            restore_ms: cluster_restore_ms,
            weight_load_count: max_weight_loads,
            seed: base_seed.wrapping_add((idx as u64) * 31),
            raw_prompt_text: None,
        });
    }

    let effect = compute_paired_effect(&quartets, &expected_clusters, 8, base_seed)?;
    let aa_bias_within_2pct = check_aa_stability(&effect, 0.02);

    // Order-flip anomaly check: if ABBA and BAAB mean log-speedups strongly disagree in opposite
    // directions (> 15% divergence), flag directional drift / state contamination!
    let mean = |xs: &[f64]| -> f64 {
        if xs.is_empty() {
            0.0
        } else {
            xs.iter().sum::<f64>() / (xs.len() as f64)
        }
    };
    let order_flip_anomaly = (mean(&abba_diffs) - mean(&baab_diffs)).abs() > 0.15;

    Ok(ResidentAbOutcome {
        experiment_id: experiment_id.to_string(),
        stratum_id: stratum_id.to_string(),
        plan_a_id: plan_a.plan_id.clone(),
        plan_b_id: plan_b.plan_id.clone(),
        grouping_digest: group_a,
        max_weight_load_count: max_weight_loads,
        reload_detected: max_weight_loads > 1,
        total_restore_ms,
        aa_bias_within_2pct,
        order_flip_anomaly,
        effect,
        raw_timings,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use tensvode_engine_sdk::tuning::{
        BoundPlan, CompletionReceipt, PrefixHandle, RestoreReceipt, TrialCaps, TrialOutputMode,
        TrialSummary,
    };

    struct SyntheticSession {
        active: ExecutionPlan,
        loads: u64,
        step_counter: u64,
        drift_per_slot: f64,
    }

    impl TrialSession for SyntheticSession {
        fn capabilities(&self) -> TrialCaps {
            TrialCaps {
                model_family: "ds41".to_string(),
                model_format: "hf".to_string(),
                weight_layout: "fp8".to_string(),
                backend: "cpu".to_string(),
                supported_output_modes: BTreeSet::from(["full_logits".to_string()]),
                supported_knobs: BTreeSet::from(["mode".to_string()]),
                supports_repeatable_prefix_snapshot: true,
                supports_streaming_prefill: true,
                total_model_layers: 8,
            }
        }
        fn prepare(&mut self, _case: &FrozenCase) -> CoreResult<PrefixHandle> {
            Ok(PrefixHandle::from_id(1))
        }
        fn bind(&mut self, plan: &ExecutionPlan) -> CoreResult<BoundPlan> {
            self.active = plan.clone();
            Ok(BoundPlan {
                plan_id: plan.plan_id.clone(),
                plan_generation: 1,
                grouping_digest: self.capabilities().grouping_digest(plan.output_mode),
            })
        }
        fn restore(&mut self, prefix: &PrefixHandle) -> CoreResult<RestoreReceipt> {
            Ok(RestoreReceipt {
                prefix_id: prefix.id(),
                restore_ms: 0.25,
                restored_logical_len: 16,
                restored_address_epoch: 1,
                restore_count: 1,
            })
        }
        fn run(&mut self, spec: &RunSpec, _sink: &mut dyn TrialSink) -> CoreResult<TrialSummary> {
            self.step_counter += 1;
            let base_ms = match self.active.knobs.get("mode").map(String::as_str) {
                Some("fast") => 8.0,
                _ => 10.0,
            };
            let drift = (self.step_counter % 4) as f64 * self.drift_per_slot;
            Ok(TrialSummary {
                trial_id: spec.trial_id.clone(),
                plan_id: self.active.plan_id.clone(),
                plan_generation: 1,
                grouping_digest: self.capabilities().grouping_digest(self.active.output_mode),
                emitted_tokens: vec![1, 2],
                committed_tokens: 1,
                host_elapsed_ms: base_ms + drift,
                weight_load_count: self.loads,
                executed_layers: 8,
                total_model_layers: 8,
            })
        }
        fn drain(&mut self) -> CoreResult<CompletionReceipt> {
            Ok(CompletionReceipt {
                drained_generation: 1,
                pending_work_items: 0,
            })
        }
    }

    #[test]
    fn u08_resident_ab_tracks_single_load_restore_cost_aa_bias_and_reload_flag() {
        let cases: Vec<FrozenCase> = (0..8)
            .map(|i| FrozenCase {
                case_id: format!("case_{i}"),
                cluster_id: format!("c{i:02}"),
                prompt_tokens: vec![1, 2, 3],
                output_mode: TrialOutputMode::FullLogits,
            })
            .collect();
        let plan_a = ExecutionPlan {
            plan_id: "default".to_string(),
            output_mode: TrialOutputMode::FullLogits,
            knobs: BTreeMap::from([("mode".to_string(), "base".to_string())]),
        };
        let plan_b = ExecutionPlan {
            plan_id: "fast".to_string(),
            output_mode: TrialOutputMode::FullLogits,
            knobs: BTreeMap::from([("mode".to_string(), "fast".to_string())]),
        };

        // 1. A/A check -> factor == 1.0, aa_bias_within_2pct == true, reload_detected == false.
        let mut s_aa = SyntheticSession {
            active: plan_a.clone(),
            loads: 1,
            step_counter: 0,
            drift_per_slot: 0.0,
        };
        let aa = run_resident_ab_screen(&mut s_aa, "exp", "ctx8k", &plan_a, &plan_a, &cases, 2, 43)
            .unwrap();
        assert!(aa.aa_bias_within_2pct);
        assert!(!aa.reload_detected);
        assert!(!aa.order_flip_anomaly);
        assert!((aa.total_restore_ms - 8.0).abs() < 1e-6);

        // 2. A/B check -> factor == 1.25; reload_count == 2 triggers reload_detected == true!
        let mut s_ab = SyntheticSession {
            active: plan_a.clone(),
            loads: 2,
            step_counter: 0,
            drift_per_slot: 0.0,
        };
        let ab = run_resident_ab_screen(&mut s_ab, "exp", "ctx8k", &plan_a, &plan_b, &cases, 2, 43)
            .unwrap();
        assert!((ab.effect.factor - 1.25).abs() < 1e-12);
        assert!(ab.reload_detected);
    }
}

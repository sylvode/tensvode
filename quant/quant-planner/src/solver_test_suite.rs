//! Test suite implementation for `Q24` / `Q76` (`plan.select.v1` exact DP/BnB vs brute force,
//! large-scale MCKP + 2-opt determinism, exclusion re-solve, `SearchExhausted` vs `ProvenInfeasible`,
//! and 1M context / router top-k honesty).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use crate::*;

fn brute_force_optimal(
    items: &[DecisionItem],
    ceilings: &BTreeMap<String, u64>,
    bit_ceiling: Option<BitCeilingConstraint>,
) -> Option<(f64, u64, u128, u128, Vec<String>)> {
    struct BfCtx<'a> {
        items: &'a [DecisionItem],
        ceilings: &'a BTreeMap<String, u64>,
        bit_ceiling: Option<BitCeilingConstraint>,
        used_dom: BTreeMap<String, u64>,
        cur_ids: Vec<String>,
        best: Option<(f64, u64, u128, u128, Vec<String>)>,
    }

    fn recurse(
        ctx: &mut BfCtx<'_>,
        idx: usize,
        used_bits: u128,
        cur_loss: f64,
        cur_lat: u64,
        cur_total_bytes: u128,
    ) {
        if idx == ctx.items.len() {
            if let Some(bc) = ctx.bit_ceiling
                && !bc.is_satisfied(used_bits).unwrap()
            {
                return;
            }
            let cand = (
                cur_loss,
                cur_lat,
                used_bits,
                cur_total_bytes,
                ctx.cur_ids.clone(),
            );
            let better = match &ctx.best {
                None => true,
                Some(prev) => {
                    cand.0
                        .total_cmp(&prev.0)
                        .then_with(|| cand.1.cmp(&prev.1))
                        .then_with(|| cand.2.cmp(&prev.2))
                        .then_with(|| cand.3.cmp(&prev.3))
                        .then_with(|| cand.4.cmp(&prev.4))
                        == Ordering::Less
                }
            };
            if better {
                ctx.best = Some(cand);
            }
            return;
        }

        for opt in &ctx.items[idx].options {
            let mut fits = true;
            let mut opt_total = 0_u128;
            for (d, &b) in &opt.bytes_by_domain {
                let next = ctx.used_dom.get(d).copied().unwrap_or(0) + b;
                if next > *ctx.ceilings.get(d).unwrap() {
                    fits = false;
                    break;
                }
                opt_total += u128::from(b);
            }
            if !fits {
                continue;
            }
            for (d, &b) in &opt.bytes_by_domain {
                *ctx.used_dom.entry(d.clone()).or_insert(0) += b;
            }
            ctx.cur_ids.push(opt.option_id.clone());
            recurse(
                ctx,
                idx + 1,
                used_bits + opt.index_bits,
                cur_loss + opt.distortion_loss,
                cur_lat + opt.decode_latency_us,
                cur_total_bytes + opt_total,
            );
            ctx.cur_ids.pop();
            for (d, &b) in &opt.bytes_by_domain {
                *ctx.used_dom.entry(d.clone()).or_insert(0) -= b;
            }
        }
    }

    let mut sorted_items = items.to_vec();
    sorted_items.sort_by(|a, b| a.item_id.cmp(&b.item_id));
    let mut ctx = BfCtx {
        items: &sorted_items,
        ceilings,
        bit_ceiling,
        used_dom: BTreeMap::new(),
        cur_ids: Vec::with_capacity(sorted_items.len()),
        best: None,
    };
    recurse(&mut ctx, 0, 0, 0.0, 0, 0);
    ctx.best
}

fn make_small_items(multi_domain: bool) -> Vec<DecisionItem> {
    let rates: [(u32, f64, u64); 4] = [
        (100, 4.0, 10),
        (150, 2.2, 14),
        (200, 1.1, 18),
        (300, 0.3, 25),
    ];
    let count = if multi_domain { 6 } else { 8 };
    let mut items = Vec::with_capacity(count);
    for i in 0..count {
        let sens = 1.0 + ((i * 7 + 3) % 11) as f64 * 0.35;
        let scalars = 1_000_u64;
        let mut options = Vec::with_capacity(rates.len());
        for &(bits_x100, base_loss, lat) in &rates {
            let index_bits = u128::from(scalars) * u128::from(bits_x100) / 100;
            let bytes = ((index_bits / 8) as u64) + 32;
            let mut bytes_by_domain = BTreeMap::new();
            if multi_domain {
                let d0 = if i % 2 == 0 { bytes } else { bytes / 3 };
                let d1 = if i % 2 == 1 { bytes } else { bytes / 2 };
                bytes_by_domain.insert("cuda0".to_string(), d0);
                bytes_by_domain.insert("cuda1".to_string(), d1);
            } else {
                bytes_by_domain.insert("uma0".to_string(), bytes);
            }
            options.push(CandidateOption {
                option_id: format!("r{bits_x100}"),
                format_id: "tv.ds_ih4_swar_v1".to_string(),
                bits_x100,
                index_bits,
                bytes_by_domain,
                distortion_loss: base_loss * sens,
                decode_latency_us: lat,
            });
        }
        items.push(DecisionItem {
            item_id: format!("L{:02}_E{:02}_gate", i / 2, i),
            layer_idx: (i / 2) as u32,
            role: "routed.gate".to_string(),
            scalar_count: scalars,
            options,
        });
    }
    items
}

pub(crate) fn run_q24_pos() {
    let cancel = CancelToken::new();

    // 1A. Small single-domain exact DP matches brute-force optimal 100%.
    let small_single = make_small_items(false);
    let single_budget = 2_000_u64;
    let single_constraints = PlanConstraints {
        ceilings: vec![MemoryDomainCeiling {
            domain: MemoryDomainId::uma0(),
            ceiling_bytes: single_budget,
            reserve_bytes: 0,
        }],
        fixed_allocations: Vec::new(),
        bit_ceiling: None,
        required_context_tokens: BASELINE_CONTEXT_TOKENS_1M,
        required_concurrency: 4,
        required_router_top_k: 6,
        excluded_choices: BTreeSet::new(),
        max_iterations: 200,
    };
    let single_plan = select_mixed_precision(&small_single, &single_constraints, &cancel)
        .unwrap()
        .into_result()
        .unwrap();
    assert_eq!(
        single_plan.algorithm,
        SolverAlgorithm::ExactDpOrBranchAndBound
    );
    let mut bf_ceil = BTreeMap::new();
    bf_ceil.insert("uma0".to_string(), single_budget);
    let bf_single = brute_force_optimal(&small_single, &bf_ceil, None).unwrap();
    assert!((single_plan.total_distortion_loss - bf_single.0).abs() < 1e-12);
    assert_eq!(single_plan.total_decode_latency_us, bf_single.1);
    assert_eq!(single_plan.total_index_bits, bf_single.2);
    let chosen_ids: Vec<String> = single_plan
        .choices
        .iter()
        .map(|c| c.option_id.clone())
        .collect();
    assert_eq!(chosen_ids, bf_single.4);

    // 1B. Small multi-domain + exact integer bit ceiling BnB matches brute-force optimal 100%.
    let small_multi = make_small_items(true);
    let total_small_scalars = u128::from(small_multi.len() as u64) * 1_000;
    let small_bit_ceil = BitCeilingConstraint {
        numerator: 175,
        denominator: 100,
        total_scalars: total_small_scalars,
    };
    let multi_constraints = PlanConstraints {
        ceilings: vec![
            MemoryDomainCeiling {
                domain: MemoryDomainId::cuda(0),
                ceiling_bytes: 1_100,
                reserve_bytes: 0,
            },
            MemoryDomainCeiling {
                domain: MemoryDomainId::cuda(1),
                ceiling_bytes: 1_150,
                reserve_bytes: 0,
            },
        ],
        fixed_allocations: Vec::new(),
        bit_ceiling: Some(small_bit_ceil),
        required_context_tokens: BASELINE_CONTEXT_TOKENS_1M,
        required_concurrency: 2,
        required_router_top_k: 6,
        excluded_choices: BTreeSet::new(),
        max_iterations: 500,
    };
    let multi_plan = select_mixed_precision(&small_multi, &multi_constraints, &cancel)
        .unwrap()
        .into_result()
        .unwrap();
    assert_eq!(
        multi_plan.algorithm,
        SolverAlgorithm::ExactDpOrBranchAndBound
    );
    let mut bf_multi_ceil = BTreeMap::new();
    bf_multi_ceil.insert("cuda0".to_string(), 1_100);
    bf_multi_ceil.insert("cuda1".to_string(), 1_150);
    let bf_multi = brute_force_optimal(&small_multi, &bf_multi_ceil, Some(small_bit_ceil)).unwrap();
    assert!((multi_plan.total_distortion_loss - bf_multi.0).abs() < 1e-12);
    assert_eq!(multi_plan.total_decode_latency_us, bf_multi.1);
    assert_eq!(multi_plan.total_index_bits, bf_multi.2);
    let chosen_multi_ids: Vec<String> = multi_plan
        .choices
        .iter()
        .map(|c| c.option_id.clone())
        .collect();
    assert_eq!(chosen_multi_ids, bf_multi.4);

    // 2. Large MCKP solver (1,200 items across 40 layers, 9 rates 0.5..4.5 bpw, 115/100 exact bit ceiling).
    let rate_tiers: [u32; 9] = [50, 100, 150, 200, 250, 300, 350, 400, 450];
    let scalars_per_item = 11_796_480_u64;
    let mut large_items = Vec::with_capacity(1_200);
    for layer in 0_u32..40 {
        let layer_sens = if layer <= 1 || layer >= 38 { 4.5 } else { 1.0 };
        for proj in 0_u32..30 {
            let proj_sens = layer_sens * (1.0 + f64::from(proj % 5) * 0.15);
            let mut options = Vec::with_capacity(rate_tiers.len());
            for &bits_x100 in &rate_tiers {
                let index_bits = u128::from(scalars_per_item) * u128::from(bits_x100) / 100;
                let code_bytes = (index_bits / 8) as u64;
                let scale_overhead = (scalars_per_item / 128) * 2;
                let mut bytes_by_domain = BTreeMap::new();
                bytes_by_domain.insert("uma0".to_string(), code_bytes + scale_overhead);
                let bpw = f64::from(bits_x100) / 100.0;
                let distortion_loss = proj_sens * (2.0_f64).powf(-1.2 * bpw);
                options.push(CandidateOption {
                    option_id: format!("ih4_{bits_x100}"),
                    format_id: "tv.ds_ih4_swar_v1".to_string(),
                    bits_x100,
                    index_bits,
                    bytes_by_domain,
                    distortion_loss,
                    decode_latency_us: u64::from(bits_x100) / 10,
                });
            }
            large_items.push(DecisionItem {
                item_id: format!("L{layer:02}_P{proj:02}"),
                layer_idx: layer,
                role: "routed.proj".to_string(),
                scalar_count: scalars_per_item,
                options,
            });
        }
    }

    let large_total_scalars = u128::from(large_items.len() as u64) * u128::from(scalars_per_item);
    let bit_ceiling_r4 = BitCeilingConstraint {
        numerator: 115,
        denominator: 100,
        total_scalars: large_total_scalars,
    };
    let large_constraints = PlanConstraints {
        ceilings: vec![MemoryDomainCeiling {
            domain: MemoryDomainId::uma0(),
            ceiling_bytes: 16 * GIB,
            reserve_bytes: 2 * GIB,
        }],
        fixed_allocations: vec![MemoryAllocation {
            allocation_id: "fixed_backbone".to_string(),
            domain: MemoryDomainId::uma0(),
            bytes: 2 * GIB,
            phases: ExecutionPhase::ALL.to_vec(),
            shared_uma_physical_id: None,
            role: "fixed_non_routed".to_string(),
        }],
        bit_ceiling: Some(bit_ceiling_r4),
        required_context_tokens: BASELINE_CONTEXT_TOKENS_1M,
        required_concurrency: 4,
        required_router_top_k: 6,
        excluded_choices: BTreeSet::new(),
        max_iterations: 120,
    };

    let plan_run1 = select_mixed_precision(&large_items, &large_constraints, &cancel)
        .unwrap()
        .into_result()
        .unwrap();
    assert_eq!(plan_run1.algorithm, SolverAlgorithm::LagrangianMckp2Opt);
    assert_eq!(plan_run1.op_id, OpId::PlanSelectV1);
    assert_eq!(plan_run1.choices.len(), 1_200);
    assert_eq!(
        plan_run1.required_context_tokens,
        BASELINE_CONTEXT_TOKENS_1M
    );
    assert_eq!(plan_run1.required_concurrency, 4);
    assert_eq!(plan_run1.required_router_top_k, 6);
    assert!(100 * plan_run1.total_index_bits <= 115 * large_total_scalars);
    assert!(plan_run1.peak_required_bytes_by_domain["uma0"] <= 16 * GIB);

    // Determinism across repeated runs and reversed input order.
    let mut reversed_items = large_items.clone();
    reversed_items.reverse();
    let plan_run2 = select_mixed_precision(&reversed_items, &large_constraints, &cancel)
        .unwrap()
        .into_result()
        .unwrap();
    assert_eq!(
        plan_run1.plan_selection_digest,
        plan_run2.plan_selection_digest
    );
    assert_eq!(plan_run1.choices, plan_run2.choices);

    // Per-layer bpw histogram naturally protects high-sensitivity edge layers (L00/L01/L38/L39).
    assert_eq!(plan_run1.layer_bpw_histogram.len(), 40);
    let edge_avg: f64 = [0_u32, 1, 38, 39]
        .iter()
        .map(|l| plan_run1.layer_bpw_histogram[l].avg_index_bpw)
        .sum::<f64>()
        / 4.0;
    let mid_avg: f64 = (2_u32..38)
        .map(|l| plan_run1.layer_bpw_histogram[&l].avg_index_bpw)
        .sum::<f64>()
        / 36.0;
    assert!(
        edge_avg > mid_avg + 0.15,
        "edge layers ({edge_avg:.3} bpw) should exceed middle layers ({mid_avg:.3} bpw)"
    );

    // 3. Exclusion-constraint re-solve works cleanly.
    let excluded_pair = (
        plan_run1.choices[0].item_id.clone(),
        plan_run1.choices[0].option_id.clone(),
    );
    let mut re_constraints = large_constraints.clone();
    re_constraints
        .excluded_choices
        .insert(excluded_pair.clone());
    let plan_resolved = select_mixed_precision(&large_items, &re_constraints, &cancel)
        .unwrap()
        .into_result()
        .unwrap();
    assert_ne!(plan_resolved.choices[0].option_id, excluded_pair.1);
    assert_ne!(
        plan_resolved.plan_selection_digest,
        plan_run1.plan_selection_digest
    );
    assert!(100 * plan_resolved.total_index_bits <= 115 * large_total_scalars);
}

pub(crate) fn run_q24_neg() {
    let cancel = CancelToken::new();

    // 1. SearchExhausted (max_iterations=0 on hard instances) is NOT misreported as ProvenInfeasible.
    let hard_items = make_small_items(true);
    let hard_constraints = PlanConstraints {
        ceilings: vec![
            MemoryDomainCeiling {
                domain: MemoryDomainId::cuda(0),
                ceiling_bytes: 1_100,
                reserve_bytes: 0,
            },
            MemoryDomainCeiling {
                domain: MemoryDomainId::cuda(1),
                ceiling_bytes: 1_150,
                reserve_bytes: 0,
            },
        ],
        fixed_allocations: Vec::new(),
        bit_ceiling: None,
        required_context_tokens: BASELINE_CONTEXT_TOKENS_1M,
        required_concurrency: 4,
        required_router_top_k: 6,
        excluded_choices: BTreeSet::new(),
        max_iterations: 0,
    };
    let outcome_zero = select_mixed_precision(&hard_items, &hard_constraints, &cancel).unwrap();
    match outcome_zero {
        SolverOutcome::SearchExhausted {
            best_violation_bytes,
            iterations_run,
        } => {
            assert_eq!(iterations_run, 0);
            assert!(best_violation_bytes > 0);
        }
        other => panic!("expected SearchExhausted when max_iterations=0, got {other:?}"),
    }

    let mut large_hard = Vec::with_capacity(40);
    for i in 0..40_u32 {
        let mut o0 = BTreeMap::new();
        o0.insert("uma0".to_string(), 100);
        let mut o1 = BTreeMap::new();
        o1.insert("uma0".to_string(), 400);
        large_hard.push(DecisionItem {
            item_id: format!("item_{i:02}"),
            layer_idx: i,
            role: "routed.gate".to_string(),
            scalar_count: 1_000,
            options: vec![
                CandidateOption {
                    option_id: "low".to_string(),
                    format_id: "tv.ds_ih4_swar_v1".to_string(),
                    bits_x100: 100,
                    index_bits: 1_000,
                    bytes_by_domain: o0,
                    distortion_loss: 5.0,
                    decode_latency_us: 10,
                },
                CandidateOption {
                    option_id: "high".to_string(),
                    format_id: "tv.ds_ih4_swar_v1".to_string(),
                    bits_x100: 400,
                    index_bits: 4_000,
                    bytes_by_domain: o1,
                    distortion_loss: 0.5,
                    decode_latency_us: 20,
                },
            ],
        });
    }
    let large_zero_constraints = PlanConstraints {
        ceilings: vec![MemoryDomainCeiling {
            domain: MemoryDomainId::uma0(),
            ceiling_bytes: 8_000,
            reserve_bytes: 0,
        }],
        fixed_allocations: Vec::new(),
        bit_ceiling: None,
        required_context_tokens: BASELINE_CONTEXT_TOKENS_1M,
        required_concurrency: 2,
        required_router_top_k: 6,
        excluded_choices: BTreeSet::new(),
        max_iterations: 0,
    };
    let large_outcome =
        select_mixed_precision(&large_hard, &large_zero_constraints, &cancel).unwrap();
    assert!(matches!(
        large_outcome,
        SolverOutcome::SearchExhausted {
            iterations_run: 0,
            ..
        }
    ));

    // 2. Infeasible 96 GiB budget returns ProvenInfeasible (exit 61) with exact deficit 6,260,655 B,
    //    WITHOUT silently reducing required_context_tokens (1,048,576) or required_router_top_k (6).
    let (ce_ceilings, ce_ledger) = build_96gib_infeasible_counterexample();
    let fixed_only: Vec<MemoryAllocation> = ce_ledger
        .allocations()
        .iter()
        .filter(|a| a.role != "routed_base_q4")
        .cloned()
        .collect();
    let mut forced_bytes = BTreeMap::new();
    forced_bytes.insert("uma0".to_string(), COUNTEREXAMPLE_96GIB_BASE_BYTES);
    let forced_routed_item = vec![DecisionItem {
        item_id: "ds41_all_routed_base_q4".to_string(),
        layer_idx: 0,
        role: "routed.all".to_string(),
        scalar_count: DS41_ROUTED_SCALARS,
        options: vec![CandidateOption {
            option_id: "forced_g128_q4".to_string(),
            format_id: "tv.sym_int4_v1".to_string(),
            bits_x100: 400,
            index_bits: u128::from(DS41_ROUTED_SCALARS) * 4,
            bytes_by_domain: forced_bytes,
            distortion_loss: 0.01,
            decode_latency_us: 100,
        }],
    }];
    let ce_constraints = PlanConstraints {
        ceilings: ce_ceilings,
        fixed_allocations: fixed_only,
        bit_ceiling: None,
        required_context_tokens: BASELINE_CONTEXT_TOKENS_1M,
        required_concurrency: 4,
        required_router_top_k: 6,
        excluded_choices: BTreeSet::new(),
        max_iterations: 100,
    };
    let ce_outcome = select_mixed_precision(&forced_routed_item, &ce_constraints, &cancel).unwrap();
    match &ce_outcome {
        SolverOutcome::ProvenInfeasible {
            reason,
            min_possible_bytes,
            deficit_bytes,
        } => {
            assert_eq!(*deficit_bytes, COUNTEREXAMPLE_96GIB_DEFICIT_BYTES);
            assert_eq!(
                min_possible_bytes.get("uma0").copied(),
                Some(COUNTEREXAMPLE_96GIB_TOTAL_BYTES)
            );
            assert!(reason.contains("1048576"));
            assert!(reason.contains("router_top_k=6"));
        }
        other => panic!("expected ProvenInfeasible for 96 GiB counterexample, got {other:?}"),
    }
    let ce_err = ce_outcome.into_result().unwrap_err();
    assert_eq!(ce_err.quant_code(), Some(QuantErrorCode::BudgetInfeasible));
    assert_eq!(ce_err.cli_exit_code(), 61);

    // 3. Bit-ceiling infeasibility returns ProvenInfeasible (exit 61).
    let tight_bit_constraints = PlanConstraints {
        ceilings: vec![MemoryDomainCeiling {
            domain: MemoryDomainId::uma0(),
            ceiling_bytes: 100_000,
            reserve_bytes: 0,
        }],
        fixed_allocations: Vec::new(),
        bit_ceiling: Some(BitCeilingConstraint {
            numerator: 50,
            denominator: 100,
            total_scalars: 40_000,
        }),
        required_context_tokens: BASELINE_CONTEXT_TOKENS_1M,
        required_concurrency: 1,
        required_router_top_k: 6,
        excluded_choices: BTreeSet::new(),
        max_iterations: 64,
    };
    let bit_infeas = select_mixed_precision(&large_hard, &tight_bit_constraints, &cancel).unwrap();
    assert!(matches!(bit_infeas, SolverOutcome::ProvenInfeasible { .. }));
    assert_eq!(bit_infeas.into_result().unwrap_err().cli_exit_code(), 61);

    // 4. Cancellation and non-finite loss are properly rejected.
    let cancelled = CancelToken::new();
    cancelled.cancel();
    let cancel_err =
        select_mixed_precision(&large_hard, &large_zero_constraints, &cancelled).unwrap_err();
    assert!(matches!(cancel_err, CoreError::Cancelled(_)));

    let mut nan_items = large_hard;
    nan_items[0].options[0].distortion_loss = f64::NAN;
    let nan_err = select_mixed_precision(&nan_items, &large_zero_constraints, &cancel).unwrap_err();
    assert_eq!(
        nan_err.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
}

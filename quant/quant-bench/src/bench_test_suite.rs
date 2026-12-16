#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Unit test suite covering `Q40` (paired cluster bootstrap + Pareto archive),
//! `Q45` (1-bit + sparse residual + Hadamard + VQ + gather full-overhead stress),
//! and `Q58` (`expert.replay_trace.v1` six-mode deterministic replay).

use crate::ablation::{
    AblationId, BenchReplayRequest, ParetoPoint, StressLayerInput, UltraLowBitStressConfig,
    audit_bpw_claim_against_overhead, bench_replay_v1, compute_pareto_frontier,
    run_ultra_low_bit_stress_q45,
};
use crate::bootstrap::{
    ClusterPairSample, DEFAULT_BOOTSTRAP_RESAMPLES, check_memory_prediction_gate,
    paired_cluster_bootstrap_ci95, paired_cluster_bootstrap_ci95_registered,
    paired_cluster_bootstrap_ci95_with_registry, validate_lossless_claim,
};
use crate::trace_replay::{
    SanitizedRouteStep, SanitizedRouteTrace, TraceReplayMode, TraceReplayPolicy,
    replay_all_six_modes, replay_expert_trace, validate_online_measured_replay_receipt,
};
use std::collections::BTreeSet;
use tensvode_quant_core::{CancelToken, Digest, QuantErrorCode};

fn sample_clusters_passing() -> Vec<ClusterPairSample> {
    let domains = ["chat", "code", "math", "prose"];
    let deltas = [0.004, 0.008, 0.006, 0.011, 0.007, 0.005, 0.009, 0.010];
    deltas
        .iter()
        .enumerate()
        .map(|(i, &d)| ClusterPairSample {
            cluster_id: format!("cluster_{i:02}"),
            domain: domains[i % 4].to_string(),
            baseline_nll: 1.05 + (i as f64) * 0.02,
            candidate_nll: 1.05 + (i as f64) * 0.02 + d,
            baseline_correct: true,
            candidate_correct: true,
            token_count: 1024,
        })
        .collect()
}

fn sample_pareto_points() -> Vec<ParetoPoint> {
    vec![
        ParetoPoint {
            label: "r3_ih4_2p5".to_string(),
            codec_id: "tv.ds_ih4_swar_v1".to_string(),
            bpw_index: 2.50,
            bpw_weights: 2.68,
            bpw_package: 2.75,
            delta_nll_ci95_ub: 0.018,
            code_exec_pass_rate: 0.96,
            decode_tok_s: 42.0,
            peak_memory_bytes: 82_000_000_000,
            release_scope: "production".to_string(),
        },
        // Strictly dominated by r3_ih4_2p5 on every single objective (negative/dominated archive).
        ParetoPoint {
            label: "r2_pair_dominated".to_string(),
            codec_id: "tv.ds_pair_v1".to_string(),
            bpw_index: 3.00,
            bpw_weights: 3.18,
            bpw_package: 3.30,
            delta_nll_ci95_ub: 0.035,
            code_exec_pass_rate: 0.90,
            decode_tok_s: 31.0,
            peak_memory_bytes: 94_000_000_000,
            release_scope: "research".to_string(),
        },
        // Non-dominated ultra-low-bit research point (cheaper memory/bpw, faster tok/s, worse quality).
        ParetoPoint {
            label: "r4_ih4_1p15_research".to_string(),
            codec_id: "tv.ds_ih4_swar_v1".to_string(),
            bpw_index: 1.15,
            bpw_weights: 1.32,
            bpw_package: 1.41,
            delta_nll_ci95_ub: 0.178,
            code_exec_pass_rate: 0.15,
            decode_tok_s: 58.0,
            peak_memory_bytes: 64_000_000_000,
            release_scope: "research".to_string(),
        },
    ]
}

fn synthetic_stress_layers() -> Vec<StressLayerInput> {
    let make_layer = |name: &str, rows: usize, cols: usize, salt: f32| -> StressLayerInput {
        let mut weights = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                let base = ((r * 13 + c * 7) as f32 * 0.17 + salt).sin() * 0.85;
                // Inject deterministic sparse outliers so sparse residual meaningfully helps.
                let outlier = if (r + c) % 19 == 0 { 4.25 } else { 0.0 };
                weights.push(base + outlier);
            }
        }
        let activation_x: Vec<f32> = (0..cols)
            .map(|c| ((c as f32) * 0.23 + salt).cos() * 0.75)
            .collect();
        // Repeated row IDs prove deduplication in on-demand `table_gather`.
        let gather_row_ids = vec![0, 2, 0, 5, 2, 7, 0, 3];
        StressLayerInput {
            layer_name: name.to_string(),
            rows,
            cols,
            weights,
            activation_x,
            gather_row_ids,
        }
    };
    vec![
        make_layer("layers.0.mlp.experts.0.gate_proj", 8, 32, 0.1),
        make_layer("layers.1.mlp.experts.0.down_proj", 8, 32, 0.7),
    ]
}

fn sample_stress_config(claimed_bpw: Option<f64>) -> UltraLowBitStressConfig {
    UltraLowBitStressConfig {
        group_size: 16,
        hadamard_block_size: 16,
        sign_seed: 2026_1216,
        sparse_group_fraction: 0.25,
        sparse_residual_bits: 4,
        vq_bits_per_pair: 4,
        vq_max_iters: 10,
        alignment_bytes: 64,
        package_metadata_bytes: 256,
        cold_read_ns_per_byte: 12.0,
        warm_compute_ns_per_elem: 1.5,
        claimed_bpw,
    }
}

fn sample_route_steps() -> Vec<SanitizedRouteStep> {
    vec![
        SanitizedRouteStep {
            step_idx: 0,
            layer_idx: 0,
            origin_ids: vec![1, 2],
            bytes_per_expert: vec![4_500, 4_500],
        },
        SanitizedRouteStep {
            step_idx: 0,
            layer_idx: 1,
            origin_ids: vec![1, 3],
            bytes_per_expert: vec![4_500, 4_500],
        },
        SanitizedRouteStep {
            step_idx: 1,
            layer_idx: 0,
            origin_ids: vec![2, 4],
            bytes_per_expert: vec![4_500, 4_500],
        },
        SanitizedRouteStep {
            step_idx: 1,
            layer_idx: 1,
            origin_ids: vec![1, 2],
            bytes_per_expert: vec![4_500, 4_500],
        },
        SanitizedRouteStep {
            step_idx: 2,
            layer_idx: 0,
            origin_ids: vec![1, 5],
            bytes_per_expert: vec![4_500, 4_500],
        },
        SanitizedRouteStep {
            step_idx: 2,
            layer_idx: 1,
            origin_ids: vec![1, 3],
            bytes_per_expert: vec![4_500, 4_500],
        },
        SanitizedRouteStep {
            step_idx: 3,
            layer_idx: 0,
            origin_ids: vec![2, 1],
            bytes_per_expert: vec![4_500, 4_500],
        },
    ]
}

pub(crate) fn run_q40_pos() {
    let cancel = CancelToken::new();
    let samples = sample_clusters_passing();

    // 1. Deterministic ChaCha8Rng paired cluster bootstrap (2000 resamples).
    let s1 = paired_cluster_bootstrap_ci95(&samples, 0.5, DEFAULT_BOOTSTRAP_RESAMPLES, 42).unwrap();
    let s2 = paired_cluster_bootstrap_ci95(&samples, 0.5, DEFAULT_BOOTSTRAP_RESAMPLES, 42).unwrap();
    assert_eq!(s1, s2);
    assert_eq!(s1.resamples, 2_000);
    assert_eq!(s1.cluster_count, 8);
    assert!(s1.ci95_lower_delta_nll <= s1.mean_delta_nll);
    assert!(s1.mean_delta_nll <= s1.ci95_upper_delta_nll);
    assert!(s1.ci95_upper_delta_nll <= 0.03);
    assert!(s1.acc_drop_ci95_upper_pp <= 1.0);
    assert!(s1.passes_production_gate);

    // Registered full-set verification succeeds with identical digest.
    let reg_s = paired_cluster_bootstrap_ci95_registered(
        &samples,
        samples.len(),
        0.5,
        DEFAULT_BOOTSTRAP_RESAMPLES,
        42,
    )
    .unwrap();
    assert_eq!(reg_s.summary_digest, s1.summary_digest);

    let reg_ids: BTreeSet<String> = samples.iter().map(|s| s.cluster_id.clone()).collect();
    let reg_set_s = paired_cluster_bootstrap_ci95_with_registry(
        &samples,
        &reg_ids,
        0.5,
        DEFAULT_BOOTSTRAP_RESAMPLES,
        42,
        &cancel,
    )
    .unwrap();
    assert_eq!(reg_set_s.summary_digest, s1.summary_digest);

    // Code exec drop > 2.0 pp fails production gate cleanly without panicking.
    let code_fail =
        paired_cluster_bootstrap_ci95(&samples, 2.5, DEFAULT_BOOTSTRAP_RESAMPLES, 42).unwrap();
    assert!(!code_fail.passes_production_gate);

    // §12.2 item 4 memory prediction reconciliation gate.
    assert!(
        check_memory_prediction_gate(
            82_000_000_000,
            80_000_000_000,
            8_000_000_000,
            96_000_000_000
        )
        .unwrap()
    );
    assert!(
        !check_memory_prediction_gate(
            95_000_000_000,
            80_000_000_000,
            8_000_000_000,
            96_000_000_000
        )
        .unwrap()
    );

    // 2. Pareto frontier extraction + full negative/dominated archive preservation in bench.replay.v1.
    let pts = sample_pareto_points();
    let frontier = compute_pareto_frontier(&pts);
    assert_eq!(frontier.len(), 2);
    assert_eq!(frontier[0].label, "r4_ih4_1p15_research");
    assert_eq!(frontier[1].label, "r3_ih4_2p5");

    let cand_sha = Digest::hash_domain("test_cand", b"sha_q40");
    let plan_id = Digest::hash_domain("test_plan", b"plan_q40");
    let req1 = BenchReplayRequest {
        case_id: "E01_ds41_m5max".to_string(),
        ablation_id: AblationId::E01Ih4VsPair,
        candidate_sha256: cand_sha,
        plan_id,
        total_executed_runs: pts.len(),
        points: &pts,
        bootstrap: Some(s1),
    };
    let r1 = bench_replay_v1(&req1, &cancel).unwrap();
    let r2 = bench_replay_v1(&req1, &cancel).unwrap();
    assert_eq!(r1.replay_digest, r2.replay_digest);
    assert_eq!(r1.full_archive.len(), 3);
    assert_eq!(r1.pareto_frontier.len(), 2);
    assert_eq!(r1.negative_result_count, 2); // dominated r2 + research r4 (>0.03)
    assert!(
        r1.full_archive
            .iter()
            .any(|e| e.point.label == "r2_pair_dominated"
                && !e.is_pareto_frontier
                && e.is_negative_or_dominated)
    );
    assert_eq!(AblationId::ALL.len(), 7);
}

pub(crate) fn run_q40_neg() {
    let cancel = CancelToken::new();
    let samples = sample_clusters_passing();

    // 1. Insufficient clusters (< 4) claiming lossless -> BlockGeometry (exit 52).
    let tiny = &samples[..3];
    let err_small =
        paired_cluster_bootstrap_ci95(tiny, 0.0, DEFAULT_BOOTSTRAP_RESAMPLES, 7).unwrap_err();
    assert_eq!(err_small.quant_code(), Some(QuantErrorCode::BlockGeometry));
    assert_eq!(err_small.cli_exit_code(), 52);

    let err_lossless_small =
        validate_lossless_claim(tiny, 0.0, DEFAULT_BOOTSTRAP_RESAMPLES, 7).unwrap_err();
    assert_eq!(
        err_lossless_small.quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );
    assert_eq!(err_lossless_small.cli_exit_code(), 52);

    // 2. Subset cherry-picking (total_registered_clusters != samples.len()) -> ClosureIncomplete (exit 58).
    let subset = &samples[..6];
    let err_cherry = paired_cluster_bootstrap_ci95_registered(
        subset,
        samples.len(),
        0.0,
        DEFAULT_BOOTSTRAP_RESAMPLES,
        7,
    )
    .unwrap_err();
    assert_eq!(
        err_cherry.quant_code(),
        Some(QuantErrorCode::ClosureIncomplete)
    );
    assert_eq!(err_cherry.cli_exit_code(), 58);

    // Cherry-picking via explicit cluster registry also rejected (exit 58).
    let full_registry: BTreeSet<String> = samples.iter().map(|s| s.cluster_id.clone()).collect();
    let err_reg = paired_cluster_bootstrap_ci95_with_registry(
        subset,
        &full_registry,
        0.0,
        DEFAULT_BOOTSTRAP_RESAMPLES,
        7,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(
        err_reg.quant_code(),
        Some(QuantErrorCode::ClosureIncomplete)
    );
    assert_eq!(err_reg.cli_exit_code(), 58);

    // 3. Dropping negative/dominated points in bench.replay.v1 -> ClosureIncomplete (exit 58).
    let pts = sample_pareto_points();
    let only_winners = vec![pts[0].clone()];
    let drop_req = BenchReplayRequest {
        case_id: "E01_cherry".to_string(),
        ablation_id: AblationId::E01Ih4VsPair,
        candidate_sha256: Digest::hash_domain("c", b"1"),
        plan_id: Digest::hash_domain("p", b"1"),
        total_executed_runs: pts.len(),
        points: &only_winners,
        bootstrap: None,
    };
    let err_drop = bench_replay_v1(&drop_req, &cancel).unwrap_err();
    assert_eq!(
        err_drop.quant_code(),
        Some(QuantErrorCode::ClosureIncomplete)
    );
    assert_eq!(err_drop.cli_exit_code(), 58);

    // 4. Non-finite NLL -> ScaleUnderflowOrNan (exit 53).
    let mut bad_samples = samples;
    bad_samples[0].candidate_nll = f64::NAN;
    let err_nan = paired_cluster_bootstrap_ci95(&bad_samples, 0.0, DEFAULT_BOOTSTRAP_RESAMPLES, 1)
        .unwrap_err();
    assert_eq!(
        err_nan.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
    assert_eq!(err_nan.cli_exit_code(), 53);
}

pub(crate) fn run_q45_pos() {
    let cancel = CancelToken::new();
    let layers = synthetic_stress_layers();
    let cfg = sample_stress_config(None);

    let r1 = run_ultra_low_bit_stress_q45(&layers, &cfg, &cancel).unwrap();
    let r2 = run_ultra_low_bit_stress_q45(&layers, &cfg, &cancel).unwrap();
    assert_eq!(r1.report_digest, r2.report_digest);
    assert_eq!(r1.layers.len(), 2);

    for layer in &r1.layers {
        assert!(
            layer.hadamard_roundtrip_max_abs < 1e-4,
            "Hadamard forward+inverse must be orthogonal, got {}",
            layer.hadamard_roundtrip_max_abs
        );
        assert!(
            layer.bin1_plus_sparse_mse < layer.bin1_mse,
            "sparse residual must reduce distortion: {} vs {}",
            layer.bin1_plus_sparse_mse,
            layer.bin1_mse
        );
        assert!(layer.vq_out_pair_mse.is_finite());
        assert_eq!(layer.gather_requested_rows, 8);
        assert_eq!(layer.gather_unique_fetches, 5); // {0, 2, 5, 7, 3}
    }

    // Full auxiliary overhead bytes must all be accounted explicitly.
    assert!(r1.overhead.base_sign_bits_bytes > 0);
    assert!(r1.overhead.base_scales_bytes > 0);
    assert!(r1.overhead.sparse_residual_bytes > 0);
    assert!(r1.overhead.residual_bitmap_bytes > 0);
    assert!(r1.overhead.rank_512_index_bytes > 0);
    assert!(r1.overhead.vq_codebook_bytes > 0);
    assert!(r1.overhead.total_auxiliary_overhead_bytes > 0);

    // Honest bpw hierarchy: bpw_index == 1.0 < bpw_weights < bpw_package.
    assert!((r1.capacity.bpw_index - 1.0).abs() < 1e-12);
    assert!(r1.capacity.bpw_weights > 1.0);
    assert!(r1.capacity.bpw_package > r1.capacity.bpw_weights);
    assert!(r1.cold_tpot_us > r1.warm_tpot_us);

    // Honest claim matching true bpw_package passes audit.
    audit_bpw_claim_against_overhead(&r1, r1.capacity.bpw_package, true).unwrap();
}

pub(crate) fn run_q45_neg() {
    let cancel = CancelToken::new();
    let layers = synthetic_stress_layers();

    // 1. Claiming 1.0 bpw while auxiliary overhead pushes true bpw_package > 1.0 -> BlockGeometry (exit 52).
    let dishonest_cfg = sample_stress_config(Some(1.0));
    let err_claim = run_ultra_low_bit_stress_q45(&layers, &dishonest_cfg, &cancel).unwrap_err();
    assert_eq!(err_claim.quant_code(), Some(QuantErrorCode::BlockGeometry));
    assert_eq!(err_claim.cli_exit_code(), 52);

    // 2. Omitting auxiliary overhead explicitly in claim audit -> BlockGeometry (exit 52).
    let honest_report =
        run_ultra_low_bit_stress_q45(&layers, &sample_stress_config(None), &cancel).unwrap();
    let err_omit =
        audit_bpw_claim_against_overhead(&honest_report, honest_report.capacity.bpw_package, false)
            .unwrap_err();
    assert_eq!(err_omit.quant_code(), Some(QuantErrorCode::BlockGeometry));
    assert_eq!(err_omit.cli_exit_code(), 52);

    let err_under = audit_bpw_claim_against_overhead(&honest_report, 1.0, true).unwrap_err();
    assert_eq!(err_under.quant_code(), Some(QuantErrorCode::BlockGeometry));
    assert_eq!(err_under.cli_exit_code(), 52);
}

pub(crate) fn run_q58_pos() {
    let cancel = CancelToken::new();
    let steps = sample_route_steps();
    let trace = SanitizedRouteTrace::build("ds41_trace_01", "ds41-rev0", steps.clone()).unwrap();
    assert_eq!(trace.steps.len(), steps.len());

    let policy = TraceReplayPolicy::new(3, 1);
    let cmp1 = replay_all_six_modes(&trace.steps, policy, &cancel).unwrap();
    let cmp2 = replay_all_six_modes(&trace.steps, policy, &cancel).unwrap();
    assert_eq!(cmp1.ledgers.len(), 6);

    for mode in TraceReplayMode::ALL {
        let l1 = &cmp1.ledgers[&mode];
        let l2 = &cmp2.ledgers[&mode];
        assert_eq!(l1.ledger_digest, l2.ledger_digest);
        l1.verify_closed_accounting().unwrap();
        assert_eq!(l1.total_demands, l1.hits + l1.misses);
        assert_eq!(l1.prefetched, l1.consumed + l1.wasted + l1.outstanding);
        assert_eq!(l1.is_online_claim_allowed, mode.is_online_claim_allowed());
    }

    // All four causal online modes are valid as online measured receipts.
    for online_mode in [
        TraceReplayMode::AllResident,
        TraceReplayMode::SlotSwapIndex,
        TraceReplayMode::Materialized,
        TraceReplayMode::RealSsd,
    ] {
        validate_online_measured_replay_receipt(&cmp1.ledgers[&online_mode]).unwrap();
    }

    // RealSsd pays page alignment + Merkle overhead; Oracle has <= online misses.
    let ssd = &cmp1.ledgers[&TraceReplayMode::RealSsd];
    let swap = &cmp1.ledgers[&TraceReplayMode::SlotSwapIndex];
    let oracle = &cmp1.ledgers[&TraceReplayMode::FutureOracleUpperBound];
    let ideal = &cmp1.ledgers[&TraceReplayMode::IdealHit];
    assert!(ssd.physical_read_bytes >= swap.physical_read_bytes);
    assert!(oracle.misses <= ssd.misses);
    assert_eq!(ideal.misses, 0);
    assert_eq!(ideal.physical_read_bytes, 0);
}

pub(crate) fn run_q58_neg() {
    let cancel = CancelToken::new();
    let steps = sample_route_steps();
    let policy = TraceReplayPolicy::new(3, 1);

    // 1. Submitting FutureOracleUpperBound as online measured receipt -> DomainMismatch (exit 54).
    let oracle = replay_expert_trace(
        &steps,
        TraceReplayMode::FutureOracleUpperBound,
        policy,
        &cancel,
    )
    .unwrap();
    assert!(!oracle.is_online_claim_allowed);
    let err_oracle = validate_online_measured_replay_receipt(&oracle).unwrap_err();
    assert_eq!(
        err_oracle.quant_code(),
        Some(QuantErrorCode::DomainMismatch)
    );
    assert_eq!(err_oracle.cli_exit_code(), 54);

    // Even if someone tampers `is_online_claim_allowed = true`, mode check still rejects (exit 54).
    let mut spoofed = oracle;
    spoofed.is_online_claim_allowed = true;
    let err_spoof = validate_online_measured_replay_receipt(&spoofed).unwrap_err();
    assert_eq!(err_spoof.quant_code(), Some(QuantErrorCode::DomainMismatch));
    assert_eq!(err_spoof.cli_exit_code(), 54);

    // 2. Submitting IdealHit as online measured receipt -> DomainMismatch (exit 54).
    let ideal = replay_expert_trace(&steps, TraceReplayMode::IdealHit, policy, &cancel).unwrap();
    let err_ideal = validate_online_measured_replay_receipt(&ideal).unwrap_err();
    assert_eq!(err_ideal.quant_code(), Some(QuantErrorCode::DomainMismatch));
    assert_eq!(err_ideal.cli_exit_code(), 54);

    // 3. Open prefetch accounting rejected -> BlockGeometry (exit 52).
    let mut broken =
        replay_expert_trace(&steps, TraceReplayMode::RealSsd, policy, &cancel).unwrap();
    broken.prefetched += 5;
    let err_open = validate_online_measured_replay_receipt(&broken).unwrap_err();
    assert_eq!(err_open.quant_code(), Some(QuantErrorCode::BlockGeometry));
    assert_eq!(err_open.cli_exit_code(), 52);

    // 4. Host-path leak in SanitizedRouteTrace -> ClosureIncomplete (exit 58).
    let err_path = SanitizedRouteTrace::build("/Users/nn/private_prompt_trace", "ds41-rev0", steps)
        .unwrap_err();
    assert_eq!(
        err_path.quant_code(),
        Some(QuantErrorCode::ClosureIncomplete)
    );
    assert_eq!(err_path.cli_exit_code(), 58);
}

#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Unit test suite covering `Q79` (DeepSeek-V4.1 four-domain FP64 KL evaluator,
//! `first_diff_layer` attribution, code compilation/execution sandbox, and production/research gates).

use crate::ds41_eval::{
    CodeExecCheckKind, CodeExecTask, DomainSliceLogits, EvalDomain, FourDomainEvalInput,
    LayerLogitTrace, ReleaseScope, evaluate_code_exec_tasks, evaluate_four_domain_ds41,
};
use tensvode_quant_calibration::{
    BASELINE_CONTEXT_TOKENS_1M, SplitRole, holdout_exposed_exit_code,
};
use tensvode_quant_core::{CancelToken, Digest, QuantErrorCode};

fn make_domain_slices(cand_perturbation: f32, prose_extra_shift: f32) -> Vec<DomainSliceLogits> {
    let vocab_size = 8_usize;
    let base_logits: Vec<f32> = vec![
        3.2, 0.5, 0.2, -0.4, 0.1, -0.3, 0.0, -0.2, 0.1, 3.4, 0.4, -0.1, -0.2, 0.0, -0.5, 0.2, -0.2,
        0.3, 3.1, 0.5, 0.0, -0.1, 0.2, -0.4, 0.0, -0.3, 0.2, 3.3, 0.4, -0.2, 0.1, -0.1,
    ];
    let targets = vec![0, 1, 2, 3];
    let base_routes = vec![vec![1, 7], vec![2, 91], vec![7, 14], vec![0, 383]];

    EvalDomain::ALL
        .iter()
        .map(|&domain| {
            let shift = if domain == EvalDomain::Prose {
                cand_perturbation + prose_extra_shift
            } else {
                cand_perturbation
            };
            let mut cand_logits = base_logits.clone();
            for pos in 0..targets.len() {
                let t = targets[pos];
                cand_logits[pos * vocab_size + t] -= shift;
                cand_logits[pos * vocab_size + ((t + 1) % vocab_size)] += shift * 0.6;
            }
            let cand_routes = if shift > 0.5 {
                vec![vec![1, 9], vec![2, 91], vec![7, 15], vec![0, 383]]
            } else {
                base_routes.clone()
            };
            DomainSliceLogits {
                domain,
                baseline_logits: base_logits.clone(),
                candidate_logits: cand_logits,
                vocab_size,
                target_token_ids: targets.clone(),
                baseline_routes: base_routes.clone(),
                candidate_routes: cand_routes,
            }
        })
        .collect()
}

fn make_passing_code_tasks() -> Vec<CodeExecTask> {
    vec![
        CodeExecTask {
            task_id: "rust_binsearch_structural".to_string(),
            generated_code: "pub fn binary_search(a: &[i32], x: i32) -> Option<usize> { a.binary_search(&x).ok() }".to_string(),
            check: CodeExecCheckKind::StructuralRustCheck {
                required_signatures: vec!["pub fn binary_search".to_string()],
                forbidden_fragments: vec!["todo!()".to_string()],
            },
        },
        CodeExecTask {
            task_id: "expr_linear_eval".to_string(),
            generated_code: "(x * 3 + y) - 2".to_string(),
            check: CodeExecCheckKind::DeterministicExprEval {
                test_vectors: vec![
                    (vec![("x".to_string(), 4), ("y".to_string(), 5)], 15),
                    (vec![("x".to_string(), -2), ("y".to_string(), 10)], 2),
                ],
            },
        },
        CodeExecTask {
            task_id: "rustc_add_unit_test".to_string(),
            generated_code: "pub fn add_pair(a: i32, b: i32) -> i32 { a + b }".to_string(),
            check: CodeExecCheckKind::RustcUnitTest {
                test_harness: "#[test] fn t_add() { assert_eq!(add_pair(19, 23), 42); }"
                    .to_string(),
            },
        },
    ]
}

fn make_failing_code_tasks() -> Vec<CodeExecTask> {
    vec![
        CodeExecTask {
            task_id: "broken_braces".to_string(),
            generated_code: "pub fn broken(a: i32) -> i32 { a + 1".to_string(),
            check: CodeExecCheckKind::StructuralRustCheck {
                required_signatures: vec!["pub fn broken".to_string()],
                forbidden_fragments: vec![],
            },
        },
        CodeExecTask {
            task_id: "wrong_expr".to_string(),
            generated_code: "x * 2 + y".to_string(),
            check: CodeExecCheckKind::DeterministicExprEval {
                test_vectors: vec![(vec![("x".to_string(), 4), ("y".to_string(), 5)], 15)],
            },
        },
    ]
}

pub(crate) fn run_q79_pos() {
    let cancel = CancelToken::new();
    let base_dig = Digest::hash_domain("model", b"ds41_r0_official");
    let r3_dig = Digest::hash_domain("model", b"ds41_r3_ih4_2p5");
    let r4_dig = Digest::hash_domain("model", b"ds41_r4_ih4_1p15");

    let layer_traces = vec![
        LayerLogitTrace {
            layer_idx: 0,
            baseline_logits: vec![2.0, 0.2, -0.1, 0.0],
            candidate_logits: vec![2.0, 0.2, -0.1, 0.0],
            vocab_size: 4,
        },
        LayerLogitTrace {
            layer_idx: 1,
            baseline_logits: vec![2.0, 0.2, -0.1, 0.0],
            candidate_logits: vec![1.999, 0.201, -0.1, 0.0],
            vocab_size: 4,
        },
        LayerLogitTrace {
            layer_idx: 2,
            baseline_logits: vec![2.0, 0.2, -0.1, 0.0],
            candidate_logits: vec![1.2, 0.8, 0.1, 0.0],
            vocab_size: 4,
        },
    ];

    let r3_input = FourDomainEvalInput {
        eval_split_name: "ds41_dev_select_v1".to_string(),
        eval_split_role: SplitRole::DevSelect,
        baseline_digest: base_dig,
        candidate_digest: r3_dig,
        profile_label: "R3".to_string(),
        requested_release_scope: ReleaseScope::Production,
        slices: make_domain_slices(0.015, 0.0),
        layer_traces: layer_traces.clone(),
        first_diff_kl_threshold: 0.01,
        first_diff_mse_threshold: 0.05,
        code_exec_tasks: make_passing_code_tasks(),
        baseline_code_exec_pass_rate: 1.0,
        delta_nll_ci95_ub: 0.019,
        acc_drop_ci95_upper_pp: 0.4,
        tested_context_tokens: BASELINE_CONTEXT_TOKENS_1M,
    };

    let r3_report = evaluate_four_domain_ds41(&r3_input, &cancel).unwrap();
    assert_eq!(r3_report.per_domain.len(), 4);
    assert_eq!(r3_report.first_diff_layer, Some(2));
    assert!((r3_report.code_exec.pass_rate - 1.0).abs() < 1e-12);
    assert!((r3_report.code_exec_drop_pp - 0.0).abs() < 1e-12);
    assert!(r3_report.passes_production_gate);
    assert_eq!(r3_report.authorized_release_scope, ReleaseScope::Production);
    assert!(r3_report.context_1m_verified);
    assert!(r3_report.aggregate.kl_div >= 0.0);
    assert!(r3_report.aggregate.rev_kl >= 0.0);
    assert!(r3_report.aggregate.ppl >= 1.0);
    assert!((r3_report.aggregate.route_overlap - 1.0).abs() < 1e-12);

    // R4 (1.15 bpw) with prose PPL surge & failing code execution is honestly archived as Research.
    let r4_input = FourDomainEvalInput {
        eval_split_name: "ds41_dev_select_v1".to_string(),
        eval_split_role: SplitRole::DevSelect,
        baseline_digest: base_dig,
        candidate_digest: r4_dig,
        profile_label: "R4".to_string(),
        requested_release_scope: ReleaseScope::Research,
        slices: make_domain_slices(0.25, 0.75),
        layer_traces,
        first_diff_kl_threshold: 0.01,
        first_diff_mse_threshold: 0.05,
        code_exec_tasks: make_failing_code_tasks(),
        baseline_code_exec_pass_rate: 1.0,
        delta_nll_ci95_ub: 0.178,
        acc_drop_ci95_upper_pp: 4.5,
        tested_context_tokens: BASELINE_CONTEXT_TOKENS_1M,
    };
    let r4_report = evaluate_four_domain_ds41(&r4_input, &cancel).unwrap();
    assert!(!r4_report.passes_production_gate);
    assert_eq!(r4_report.authorized_release_scope, ReleaseScope::Research);
    assert_eq!(r4_report.code_exec.pass_rate, 0.0);
    assert!(r4_report.code_exec_drop_pp > 2.0);
    assert!(
        r4_report.per_domain[&EvalDomain::Prose].ppl_increase_pct
            > r4_report.per_domain[&EvalDomain::Math].ppl_increase_pct
    );

    let code_summary = evaluate_code_exec_tasks(&make_passing_code_tasks(), &cancel).unwrap();
    assert_eq!(code_summary.passed_tasks, 3);
    assert_eq!(code_summary.total_tasks, 3);
}

pub(crate) fn run_q79_neg() {
    let cancel = CancelToken::new();
    let base_dig = Digest::hash_domain("model", b"ds41_r0_official");
    let r4_dig = Digest::hash_domain("model", b"ds41_r4_1p15");
    let r5_dig = Digest::hash_domain("model", b"ds41_r5_1p00");

    // 1. Self-comparison (baseline_digest == candidate_digest) -> DomainMismatch (exit 54).
    let self_cmp = FourDomainEvalInput {
        eval_split_name: "ds41_dev_select_v1".to_string(),
        eval_split_role: SplitRole::DevSelect,
        baseline_digest: base_dig,
        candidate_digest: base_dig,
        profile_label: "R1".to_string(),
        requested_release_scope: ReleaseScope::Production,
        slices: make_domain_slices(0.0, 0.0),
        layer_traces: Vec::new(),
        first_diff_kl_threshold: 0.01,
        first_diff_mse_threshold: 0.05,
        code_exec_tasks: make_passing_code_tasks(),
        baseline_code_exec_pass_rate: 1.0,
        delta_nll_ci95_ub: 0.0,
        acc_drop_ci95_upper_pp: 0.0,
        tested_context_tokens: BASELINE_CONTEXT_TOKENS_1M,
    };
    let err_self = evaluate_four_domain_ds41(&self_cmp, &cancel).unwrap_err();
    assert_eq!(err_self.quant_code(), Some(QuantErrorCode::DomainMismatch));
    assert_eq!(err_self.cli_exit_code(), 54);

    // 2. sealed_holdout leakage via guard_calibration_split -> exit 32!
    let mut holdout_leak = self_cmp.clone();
    holdout_leak.candidate_digest = r4_dig;
    holdout_leak.eval_split_name = "ds41_sealed_holdout".to_string();
    holdout_leak.eval_split_role = SplitRole::SealedHoldout;
    let err_holdout = evaluate_four_domain_ds41(&holdout_leak, &cancel).unwrap_err();
    assert_eq!(holdout_exposed_exit_code(&err_holdout), Some(32));

    // 3. R4 (1.15 bpw) with delta_nll_ci95_ub > 0.03 requesting Production -> LossyNotAuthorized (exit 59).
    let r4_prod_attempt = FourDomainEvalInput {
        eval_split_name: "ds41_dev_select_v1".to_string(),
        eval_split_role: SplitRole::DevSelect,
        baseline_digest: base_dig,
        candidate_digest: r4_dig,
        profile_label: "R4".to_string(),
        requested_release_scope: ReleaseScope::Production,
        slices: make_domain_slices(0.01, 0.0),
        layer_traces: Vec::new(),
        first_diff_kl_threshold: 0.01,
        first_diff_mse_threshold: 0.05,
        code_exec_tasks: make_passing_code_tasks(),
        baseline_code_exec_pass_rate: 1.0,
        delta_nll_ci95_ub: 0.178,
        acc_drop_ci95_upper_pp: 0.5,
        tested_context_tokens: BASELINE_CONTEXT_TOKENS_1M,
    };
    let err_r4 = evaluate_four_domain_ds41(&r4_prod_attempt, &cancel).unwrap_err();
    assert_eq!(
        err_r4.quant_code(),
        Some(QuantErrorCode::LossyNotAuthorized)
    );
    assert_eq!(err_r4.cli_exit_code(), 59);

    // 4. R5 (1.00 bpw) with good Top-1/NLL but code_exec_drop_pp > 2.0 requesting Production -> exit 59!
    let r5_code_crash = FourDomainEvalInput {
        eval_split_name: "ds41_dev_select_v1".to_string(),
        eval_split_role: SplitRole::DevSelect,
        baseline_digest: base_dig,
        candidate_digest: r5_dig,
        profile_label: "R5".to_string(),
        requested_release_scope: ReleaseScope::Production,
        slices: make_domain_slices(0.005, 0.0),
        layer_traces: Vec::new(),
        first_diff_kl_threshold: 0.01,
        first_diff_mse_threshold: 0.05,
        code_exec_tasks: make_failing_code_tasks(),
        baseline_code_exec_pass_rate: 1.0,
        delta_nll_ci95_ub: 0.01,
        acc_drop_ci95_upper_pp: 0.2,
        tested_context_tokens: BASELINE_CONTEXT_TOKENS_1M,
    };
    let err_r5 = evaluate_four_domain_ds41(&r5_code_crash, &cancel).unwrap_err();
    assert_eq!(
        err_r5.quant_code(),
        Some(QuantErrorCode::LossyNotAuthorized)
    );
    assert_eq!(err_r5.cli_exit_code(), 59);

    // 5. Dropping prose slice to hide world-knowledge degradation -> ClosureIncomplete (exit 58).
    let mut missing_prose = r4_prod_attempt;
    missing_prose.requested_release_scope = ReleaseScope::Research;
    missing_prose
        .slices
        .retain(|s| s.domain != EvalDomain::Prose);
    let err_prose = evaluate_four_domain_ds41(&missing_prose, &cancel).unwrap_err();
    assert_eq!(
        err_prose.quant_code(),
        Some(QuantErrorCode::ClosureIncomplete)
    );
    assert_eq!(err_prose.cli_exit_code(), 58);
}

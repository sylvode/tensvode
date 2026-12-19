#![allow(clippy::unwrap_used)]

use tensvode_engine_builder::ds41_attend::{
    OnlineSoftmaxChunkSummary, online_softmax_sparse_attn_head,
};
use tensvode_engine_builder::ds41_real_forward::{
    ExpertSlotStatus, MoeExpertAvailabilityPolicy, select_routed_experts_checked,
};

#[test]
fn d09_online_softmax_single_sink_chunk_merge_and_negative_controls() {
    let q = [1.0_f32, -0.5, 0.25, 2.0];
    let k0 = [40.0_f32, -20.0, 10.0, 30.0];
    let v0 = [1.0_f32, 2.0, -3.0, 0.5];
    let k1 = [-5.0_f32, 12.0, -4.0, 8.0];
    let v1 = [0.25_f32, -1.5, 4.0, 2.0];
    let k2 = [39.5_f32, -19.5, 9.5, 30.5];
    let v2 = [-2.0_f32, 0.5, 1.0, -1.0];

    // 1. Empty visible set with finite sink -> exact zeros
    let empty_out = online_softmax_sparse_attn_head(&q, &[], 0.5).unwrap();
    assert_eq!(empty_out, vec![0.0_f32; 4]);

    // 2. Chunk split + empty chunk insertion matches single-pass output
    let all = [
        (k0.as_slice(), v0.as_slice()),
        (k1.as_slice(), v1.as_slice()),
        (k2.as_slice(), v2.as_slice()),
    ];
    let ref_out = online_softmax_sparse_attn_head(&q, &all, 1.25).unwrap();

    let c0 = OnlineSoftmaxChunkSummary::summarize_chunk(&q, &all[..1]).unwrap();
    let ce = OnlineSoftmaxChunkSummary::empty(q.len());
    let c1 = OnlineSoftmaxChunkSummary::summarize_chunk(&q, &all[1..]).unwrap();
    let merged = c0.merge(&ce).unwrap().merge(&c1).unwrap();
    let merged_out = merged.finalize_with_single_sink(1.25).unwrap();
    for (&a, &b) in ref_out.iter().zip(merged_out.iter()) {
        assert!((a - b).abs() < 1e-5, "chunk merge mismatch: {a} vs {b}");
    }

    // 3. Sensitivity control: perturbing a visible V changes output
    let mut v0_pert = v0;
    v0_pert[0] += 5.0;
    let pert_all = [
        (k0.as_slice(), v0_pert.as_slice()),
        (k1.as_slice(), v1.as_slice()),
        (k2.as_slice(), v2.as_slice()),
    ];
    let pert_out = online_softmax_sparse_attn_head(&q, &pert_all, 1.25).unwrap();
    assert!((pert_out[0] - ref_out[0]).abs() > 1e-2);

    // 4. Non-finite K/V row rejected fail-closed
    let k_nan = [f32::NAN, 0.0, 0.0, 0.0];
    assert!(
        online_softmax_sparse_attn_head(&q, &[(k_nan.as_slice(), v0.as_slice())], 0.0).is_err()
    );
}

#[test]
fn d12_moe_routing_strict_vs_shrink_unexpected_missing_and_tiebreak() {
    // 3 configured, 2 available (slot 1 planned-pruned)
    let raw = [1.0_f32, 5.0, 1.0];
    let bias = [0.0_f32, 0.0, 0.0];
    let statuses_planned = [
        ExpertSlotStatus::Available,
        ExpertSlotStatus::PlannedPruned,
        ExpertSlotStatus::Available,
    ];

    // Strict policy rejects when available (2) < configured_top_k (3)
    assert!(
        select_routed_experts_checked(
            &raw,
            &bias,
            &statuses_planned,
            "sigmoid",
            1.0,
            3,
            true,
            2.5,
            MoeExpertAvailabilityPolicy::StrictFixedWidth,
            "test_strict"
        )
        .is_err()
    );

    // Shrink policy succeeds with effective_top_k == 2, deterministic tie-break [0, 2]
    let shrunk = select_routed_experts_checked(
        &raw,
        &bias,
        &statuses_planned,
        "sigmoid",
        1.0,
        3,
        true,
        2.5,
        MoeExpertAvailabilityPolicy::AllowPlannedShrink,
        "test_shrink",
    )
    .unwrap();
    assert_eq!(shrunk.configured_top_k, 3);
    assert_eq!(shrunk.effective_top_k, 2);
    assert_eq!(shrunk.expert_ids, vec![0, 2]);
    let w_sum: f32 = shrunk.scaled_weights.iter().sum();
    assert!((w_sum - 2.5).abs() < 1e-5);

    // UnexpectedMissingTensor MUST be rejected even under AllowPlannedShrink!
    let statuses_unexpected = [
        ExpertSlotStatus::Available,
        ExpertSlotStatus::UnexpectedMissingTensor,
        ExpertSlotStatus::Available,
    ];
    assert!(
        select_routed_experts_checked(
            &raw,
            &bias,
            &statuses_unexpected,
            "sigmoid",
            1.0,
            2,
            true,
            1.0,
            MoeExpertAvailabilityPolicy::AllowPlannedShrink,
            "test_unexpected"
        )
        .is_err()
    );

    // Single available expert (k == 1): norm_topk_prob does NOT divide by w_sum
    let one_avail = [
        ExpertSlotStatus::PlannedPruned,
        ExpertSlotStatus::Available,
        ExpertSlotStatus::PlannedPruned,
    ];
    let single = select_routed_experts_checked(
        &[0.0, 0.0, 0.0],
        &bias,
        &one_avail,
        "sigmoid",
        1.0,
        2,
        true,
        2.0,
        MoeExpertAvailabilityPolicy::AllowPlannedShrink,
        "test_one",
    )
    .unwrap();
    assert_eq!(single.effective_top_k, 1);
    assert_eq!(single.expert_ids, vec![1]);
    // sigmoid(0.0) = 0.5, scaled by 2.0 -> 1.0 (not normalized to 2.0!)
    assert!((single.scaled_weights[0] - 1.0).abs() < 1e-6);

    // Empty available set and configured_top_k == 0 rejected
    let all_pruned = [ExpertSlotStatus::PlannedPruned; 3];
    assert!(
        select_routed_experts_checked(
            &raw,
            &bias,
            &all_pruned,
            "sigmoid",
            1.0,
            2,
            true,
            1.0,
            MoeExpertAvailabilityPolicy::AllowPlannedShrink,
            "test_empty"
        )
        .is_err()
    );
    assert!(
        select_routed_experts_checked(
            &raw,
            &bias,
            &statuses_planned,
            "sigmoid",
            1.0,
            0,
            true,
            1.0,
            MoeExpertAvailabilityPolicy::AllowPlannedShrink,
            "test_zero_k"
        )
        .is_err()
    );

    // Last-slot tie-break selects lowest ID; bias alters rank without corrupting raw_scores
    let tie_raw = [0.0_f32, 0.0, 0.0, 0.0];
    let tie_bias = [0.0_f32, 0.5, 0.5, 0.5];
    let all_avail = [ExpertSlotStatus::Available; 4];
    let tie_res = select_routed_experts_checked(
        &tie_raw,
        &tie_bias,
        &all_avail,
        "sigmoid",
        1.0,
        2,
        true,
        1.0,
        MoeExpertAvailabilityPolicy::StrictFixedWidth,
        "test_tie",
    )
    .unwrap();
    assert_eq!(tie_res.expert_ids, vec![1, 2]);
    assert!((tie_res.raw_scores[0] - 0.5).abs() < 1e-6);
}

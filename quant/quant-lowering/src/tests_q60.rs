//! Test suite implementation for `Q60` (heterogeneous MoE shared/routed partitioning,
//! ANE attribution enforcement, dual-event barrier completion-order invariance,
//! fail-closed zero partial commit on single-branch failure, and zero-copy transport honesty).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::tests::{activation_port, make_binding, make_kernel};
use crate::*;
use tensvode_quant_ir::{ExpertOrigin, ParamRole};

fn sample_ane_caps(
    attribution: Option<AneAttributionKind>,
    supports_device_event: bool,
) -> QuantCapabilitySnapshot {
    QuantCapabilitySnapshot {
        device_fingerprint: "apple-m5-max-ane-v4".to_string(),
        provider: ProviderKind::AppleNeuralRegion,
        arch_tag: "apple_ane_v4".to_string(),
        driver_version: "coreml-8.2".to_string(),
        kernels: vec![
            make_kernel(
                "ane_shared_expert_fp8_prefill",
                ProviderKind::AppleNeuralRegion,
                KernelPhase::Prefill,
                "apple_ane_v4",
                "tv.ds_fp8_32x32_v1",
                32,
                ExecutionTier::Fused,
                2 * 1024 * 1024,
                supports_device_event,
                attribution,
            ),
            make_kernel(
                "ane_shared_expert_fp8_decode",
                ProviderKind::AppleNeuralRegion,
                KernelPhase::Decode,
                "apple_ane_v4",
                "tv.ds_fp8_32x32_v1",
                32,
                ExecutionTier::Fused,
                1024 * 1024,
                supports_device_event,
                attribution,
            ),
        ],
        alignment_bytes: 16_384,
        is_simulated_adapter: false,
    }
}

fn sample_metal_moe_caps(supports_device_event: bool) -> QuantCapabilitySnapshot {
    QuantCapabilitySnapshot {
        device_fingerprint: "apple-m5-max-metal4".to_string(),
        provider: ProviderKind::Metal,
        arch_tag: "apple_m5_nax".to_string(),
        driver_version: "metal-4.0.1".to_string(),
        kernels: vec![
            make_kernel(
                "metal_routed_ih4_prefill",
                ProviderKind::Metal,
                KernelPhase::Prefill,
                "apple_m5_nax",
                "tv.ds_ih4_swar_v1",
                128,
                ExecutionTier::Fused,
                4 * 1024 * 1024,
                supports_device_event,
                None,
            ),
            make_kernel(
                "metal_routed_ih4_decode",
                ProviderKind::Metal,
                KernelPhase::Decode,
                "apple_m5_nax",
                "tv.ds_ih4_swar_v1",
                128,
                ExecutionTier::Fused,
                2 * 1024 * 1024,
                supports_device_event,
                None,
            ),
        ],
        alignment_bytes: 16_384,
        is_simulated_adapter: false,
    }
}

fn sample_moe_fixtures() -> (
    QuantBindingTable,
    RegionOpNode,
    Vec<RegionOpNode>,
    Vec<MemoryDomainCeiling>,
) {
    let graph_id = Digest::hash_domain("graph", b"ds41_l14_moe_pair");
    let mut table = QuantBindingTable::new(graph_id);
    table
        .insert_binding(
            "l14_shared".to_string(),
            make_binding(
                "layers.14.ffn.shared_experts",
                ParamRole::SharedDown,
                ExpertOrigin::Shared(0),
                "tv.ds_fp8_32x32_v1",
                32,
            ),
        )
        .unwrap();
    table
        .insert_binding(
            "l14_routed_e7".to_string(),
            make_binding(
                "layers.14.ffn.experts.7",
                ParamRole::MoeDown,
                ExpertOrigin::Routed(7),
                "tv.ds_ih4_swar_v1",
                128,
            ),
        )
        .unwrap();
    table
        .insert_binding(
            "l14_routed_e91".to_string(),
            make_binding(
                "layers.14.ffn.experts.91",
                ParamRole::MoeDown,
                ExpertOrigin::Routed(91),
                "tv.ds_ih4_swar_v1",
                128,
            ),
        )
        .unwrap();

    let shape = vec![1, 1, 5120];
    let shared_node = RegionOpNode {
        node_id: "l14_shared_expert".to_string(),
        param_key_id: "l14_shared".to_string(),
        format_id: "tv.ds_fp8_32x32_v1".to_string(),
        group_size: 32,
        input_port: activation_port("ane:0", "ane_nhwc", DType::BF16, shape.clone(), None),
        output_port: activation_port("ane:0", "ane_nhwc", DType::BF16, shape.clone(), None),
        prefer_provider: Some(ProviderKind::AppleNeuralRegion),
        require_attributed_ane: true,
    };
    let routed_nodes = vec![
        RegionOpNode {
            node_id: "l14_routed_e7".to_string(),
            param_key_id: "l14_routed_e7".to_string(),
            format_id: "tv.ds_ih4_swar_v1".to_string(),
            group_size: 128,
            input_port: activation_port("metal:0", "row_major", DType::BF16, shape.clone(), None),
            output_port: activation_port("metal:0", "row_major", DType::BF16, shape.clone(), None),
            prefer_provider: Some(ProviderKind::Metal),
            require_attributed_ane: false,
        },
        RegionOpNode {
            node_id: "l14_routed_e91".to_string(),
            param_key_id: "l14_routed_e91".to_string(),
            format_id: "tv.ds_ih4_swar_v1".to_string(),
            group_size: 128,
            input_port: activation_port("metal:0", "row_major", DType::BF16, shape.clone(), None),
            output_port: activation_port("metal:0", "row_major", DType::BF16, shape, None),
            prefer_provider: Some(ProviderKind::Metal),
            require_attributed_ane: false,
        },
    ];
    let ceilings = vec![MemoryDomainCeiling {
        domain: MemoryDomainId::uma0(),
        ceiling_bytes: 64 * 1024 * 1024,
        reserve_bytes: 4 * 1024 * 1024,
    }];
    (table, shared_node, routed_nodes, ceilings)
}

pub(crate) fn run_q60_pos() {
    let (table, shared_node, routed_nodes, ceilings) = sample_moe_fixtures();
    let ane_caps = sample_ane_caps(Some(AneAttributionKind::ConfirmedAne), true);
    let metal_caps = sample_metal_moe_caps(true);
    let cancel = CancelToken::new();

    // 1. Lower shared expert (ConfirmedAne) + routed experts (Metal) with dual-event barrier.
    let barrier = lower_heterogeneous_moe_pair(
        "l14_moe_hetero",
        &table,
        &shared_node,
        &routed_nodes,
        &ane_caps,
        &metal_caps,
        &ceilings,
        FallbackPolicy::Deny,
        &cancel,
    )
    .unwrap();
    barrier.validate().unwrap();
    assert_eq!(barrier.barrier_protocol, BARRIER_PROTOCOL_V1);
    assert!(barrier.fail_closed_no_partial_commit);
    assert!(barrier.branch_order_invariant);
    assert_eq!(
        barrier.shared_branch.provider,
        ProviderKind::AppleNeuralRegion
    );
    assert_eq!(barrier.routed_branch.provider, ProviderKind::Metal);
    assert_eq!(
        barrier.shared_branch.prefill_kernel.ane_attribution,
        Some(AneAttributionKind::ConfirmedAne)
    );
    assert_eq!(
        barrier.shared_branch.decode_kernel.ane_attribution,
        Some(AneAttributionKind::ConfirmedAne)
    );
    assert_eq!(
        barrier.routed_branch.nodes,
        vec!["l14_routed_e7", "l14_routed_e91"]
    );

    // 2. Prove identical reduced output regardless of branch completion order (Shared-first vs Routed-first).
    let shared_out = vec![0.125_f32, -2.75_f32, 1.3333334_f32, 0.000_976_562_5_f32];
    let routed_out = vec![0.875_f32, 3.125_f32, -0.33333334_f32, 4.5_f32];
    let serial_expected: Vec<f32> = shared_out
        .iter()
        .zip(routed_out.iter())
        .map(|(&s, &r)| s + r)
        .collect();

    let mut commit_shared_first = vec![0.0_f32; 4];
    let out_sr = execute_parallel_branch_barrier(
        &barrier,
        [
            BranchCompletion {
                role: BranchRole::Shared,
                event_ticket: 101,
                result: Ok(shared_out.clone()),
            },
            BranchCompletion {
                role: BranchRole::Routed,
                event_ticket: 202,
                result: Ok(routed_out.clone()),
            },
        ],
        &mut commit_shared_first,
        &cancel,
    )
    .unwrap();
    assert!(out_sr.committed);
    assert_eq!(
        out_sr.completion_order,
        [BranchRole::Shared, BranchRole::Routed]
    );

    let mut commit_routed_first = vec![0.0_f32; 4];
    let out_rs = execute_parallel_branch_barrier(
        &barrier,
        [
            BranchCompletion {
                role: BranchRole::Routed,
                event_ticket: 202,
                result: Ok(routed_out),
            },
            BranchCompletion {
                role: BranchRole::Shared,
                event_ticket: 101,
                result: Ok(shared_out),
            },
        ],
        &mut commit_routed_first,
        &cancel,
    )
    .unwrap();
    assert!(out_rs.committed);
    assert_eq!(
        out_rs.completion_order,
        [BranchRole::Routed, BranchRole::Shared]
    );

    // Bit-exact invariance across completion orders and serial execution.
    for i in 0..serial_expected.len() {
        assert_eq!(
            commit_shared_first[i].to_bits(),
            commit_routed_first[i].to_bits()
        );
        assert_eq!(
            commit_shared_first[i].to_bits(),
            serial_expected[i].to_bits()
        );
    }

    // 3. Attach barrier to QuantExecutionPlan and verify deterministic plan_id update.
    let mut plan = lower_quant_plan(
        &table,
        &routed_nodes,
        &[],
        &metal_caps,
        &ceilings,
        FallbackPolicy::Deny,
        &cancel,
    )
    .unwrap();
    let old_plan_id = plan.plan_id;
    plan.attach_parallel_barrier(barrier).unwrap();
    assert_ne!(plan.plan_id, old_plan_id);
    plan.validate().unwrap();

    // 4. Honest zero-copy claims: same-host UMA ok; cross-host dual-Mac TP2 requires claim_zero_copy=false.
    let local_uma = ZeroCopyTransferClaim {
        source_domain: MemoryDomainId::uma0(),
        target_domain: MemoryDomainId::uma0(),
        source_host: "mac-studio-0".to_string(),
        target_host: "mac-studio-0".to_string(),
        claim_zero_copy: true,
    };
    local_uma.validate().unwrap();

    let dual_mac_tp2 = ZeroCopyTransferClaim {
        source_domain: MemoryDomainId::uma0(),
        target_domain: MemoryDomainId::uma0(),
        source_host: "mac-studio-0".to_string(),
        target_host: "mac-studio-1".to_string(),
        claim_zero_copy: false,
    };
    dual_mac_tp2.validate().unwrap();
}

pub(crate) fn run_q60_neg() {
    let (table, shared_node, routed_nodes, ceilings) = sample_moe_fixtures();
    let ane_confirmed = sample_ane_caps(Some(AneAttributionKind::ConfirmedAne), true);
    let metal_caps = sample_metal_moe_caps(true);
    let cancel = CancelToken::new();

    let barrier = lower_heterogeneous_moe_pair(
        "l14_moe_hetero",
        &table,
        &shared_node,
        &routed_nodes,
        &ane_confirmed,
        &metal_caps,
        &ceilings,
        FallbackPolicy::Deny,
        &cancel,
    )
    .unwrap();

    // 1. Single branch failure (Shared fails OR Routed fails) aborts commit: zero partial commit to KV/state!
    let sentinel = vec![42.0_f32, -7.5_f32, 3.25_f32, 99.0_f32];
    let mut kv_state = sentinel.clone();
    let err_routed_fail = execute_parallel_branch_barrier(
        &barrier,
        [
            BranchCompletion {
                role: BranchRole::Shared,
                event_ticket: 11,
                result: Ok(vec![1.0, 2.0, 3.0, 4.0]),
            },
            BranchCompletion {
                role: BranchRole::Routed,
                event_ticket: 0,
                result: Err(CoreError::quant(
                    QuantErrorCode::IoAlignmentOrShortRead,
                    "routed_branch",
                    "expert SSD short read exhausted",
                )),
            },
        ],
        &mut kv_state,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(
        err_routed_fail.quant_code(),
        Some(QuantErrorCode::IoAlignmentOrShortRead)
    );
    assert_eq!(kv_state, sentinel);

    let err_shared_fail = execute_parallel_branch_barrier(
        &barrier,
        [
            BranchCompletion {
                role: BranchRole::Routed,
                event_ticket: 22,
                result: Ok(vec![1.0, 2.0, 3.0, 4.0]),
            },
            BranchCompletion {
                role: BranchRole::Shared,
                event_ticket: 0,
                result: Err(CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "shared_branch",
                    "ANE region fault",
                )),
            },
        ],
        &mut kv_state,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(
        err_shared_fail.quant_code(),
        Some(QuantErrorCode::KernelUnsupported)
    );
    assert_eq!(kv_state, sentinel);

    // 2. Missing hardware event ticket (ticket == 0) aborts commit without touching state.
    let err_no_event = execute_parallel_branch_barrier(
        &barrier,
        [
            BranchCompletion {
                role: BranchRole::Shared,
                event_ticket: 0,
                result: Ok(vec![1.0, 2.0, 3.0, 4.0]),
            },
            BranchCompletion {
                role: BranchRole::Routed,
                event_ticket: 33,
                result: Ok(vec![1.0, 2.0, 3.0, 4.0]),
            },
        ],
        &mut kv_state,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(
        err_no_event.quant_code(),
        Some(QuantErrorCode::KernelUnsupported)
    );
    assert_eq!(kv_state, sentinel);

    // 3. Non-finite output aborts commit without touching state (ScaleUnderflowOrNan, exit 53).
    let err_nan = execute_parallel_branch_barrier(
        &barrier,
        [
            BranchCompletion {
                role: BranchRole::Shared,
                event_ticket: 12,
                result: Ok(vec![1.0, f32::NAN, 3.0, 4.0]),
            },
            BranchCompletion {
                role: BranchRole::Routed,
                event_ticket: 34,
                result: Ok(vec![1.0, 2.0, 3.0, 4.0]),
            },
        ],
        &mut kv_state,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(
        err_nan.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
    assert_eq!(err_nan.cli_exit_code(), 53);
    assert_eq!(kv_state, sentinel);

    // 4. Cancelled token aborts commit without touching state.
    let cancelled = CancelToken::new();
    cancelled.cancel();
    let err_cancel = execute_parallel_branch_barrier(
        &barrier,
        [
            BranchCompletion {
                role: BranchRole::Shared,
                event_ticket: 12,
                result: Ok(vec![1.0, 2.0, 3.0, 4.0]),
            },
            BranchCompletion {
                role: BranchRole::Routed,
                event_ticket: 34,
                result: Ok(vec![1.0, 2.0, 3.0, 4.0]),
            },
        ],
        &mut kv_state,
        &cancelled,
    )
    .unwrap_err();
    assert_eq!(err_cancel, CoreError::Cancelled("barrier.wait_all"));
    assert_eq!(kv_state, sentinel);

    // 5. Unattributed ANE or missing device event support rejected at lowering time (exit 60).
    let ane_unattributed = sample_ane_caps(Some(AneAttributionKind::FrameworkUnattributed), true);
    let err_ane = lower_heterogeneous_moe_pair(
        "l14_unattributed",
        &table,
        &shared_node,
        &routed_nodes,
        &ane_unattributed,
        &metal_caps,
        &ceilings,
        FallbackPolicy::Deny,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(
        err_ane.quant_code(),
        Some(QuantErrorCode::KernelUnsupported)
    );
    assert_eq!(err_ane.cli_exit_code(), 60);

    let metal_no_event = sample_metal_moe_caps(false);
    let err_no_dev_ev = lower_heterogeneous_moe_pair(
        "l14_no_event",
        &table,
        &shared_node,
        &routed_nodes,
        &ane_confirmed,
        &metal_no_event,
        &ceilings,
        FallbackPolicy::Deny,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(
        err_no_dev_ev.quant_code(),
        Some(QuantErrorCode::KernelUnsupported)
    );
    assert_eq!(err_no_dev_ev.cli_exit_code(), 60);

    // 6. Mismatched reduce Hadamard domain between branches rejected with DomainMismatch (54).
    let mut bad_routed = routed_nodes.clone();
    bad_routed[0].output_port.hadamard_domain = Some(Digest::hash_domain("hadamard", b"stray_rot"));
    let err_domain = lower_heterogeneous_moe_pair(
        "l14_bad_domain",
        &table,
        &shared_node,
        &bad_routed,
        &ane_confirmed,
        &metal_caps,
        &ceilings,
        FallbackPolicy::Deny,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(
        err_domain.quant_code(),
        Some(QuantErrorCode::DomainMismatch)
    );
    assert_eq!(err_domain.cli_exit_code(), 54);

    // 7. Concurrent dual-branch workspaces exceeding memory ceiling -> BudgetInfeasible (61).
    let tight_ceilings = vec![MemoryDomainCeiling {
        domain: MemoryDomainId::uma0(),
        ceiling_bytes: 5 * 1024 * 1024, // shared 2 MiB + routed 4 MiB = 6 MiB > 5 MiB!
        reserve_bytes: 0,
    }];
    let err_budget = lower_heterogeneous_moe_pair(
        "l14_oom",
        &table,
        &shared_node,
        &routed_nodes,
        &ane_confirmed,
        &metal_caps,
        &tight_ceilings,
        FallbackPolicy::Deny,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(
        err_budget.quant_code(),
        Some(QuantErrorCode::BudgetInfeasible)
    );
    assert_eq!(err_budget.cli_exit_code(), 61);

    // 8. Fabricated zero-copy claims (dual-Mac TP2 or discrete GPUs) rejected with DomainMismatch (54).
    let fake_dual_mac_zc = ZeroCopyTransferClaim {
        source_domain: MemoryDomainId::uma0(),
        target_domain: MemoryDomainId::uma0(),
        source_host: "mac-studio-0".to_string(),
        target_host: "mac-studio-1".to_string(),
        claim_zero_copy: true,
    };
    let err_zc_host = fake_dual_mac_zc.validate().unwrap_err();
    assert_eq!(
        err_zc_host.quant_code(),
        Some(QuantErrorCode::DomainMismatch)
    );
    assert_eq!(err_zc_host.cli_exit_code(), 54);

    let fake_discrete_zc = ZeroCopyTransferClaim {
        source_domain: MemoryDomainId::cuda(0),
        target_domain: MemoryDomainId::cuda(1),
        source_host: "v100-node".to_string(),
        target_host: "v100-node".to_string(),
        claim_zero_copy: true,
    };
    let err_zc_gpu = fake_discrete_zc.validate().unwrap_err();
    assert_eq!(
        err_zc_gpu.quant_code(),
        Some(QuantErrorCode::DomainMismatch)
    );
    assert_eq!(err_zc_gpu.cli_exit_code(), 54);
}

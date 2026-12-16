//! Positive test suite for `Q25` (`plan.lower.v1`, kernel tier selection, distinct
//! prefill/decode binding, explicit rotation bridges, lossless repack cache keys,
//! and canonical `TVQ1:quant_exec_plan` determinism).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::tests::{activation_port, make_binding, make_kernel, sample_metal_caps};
use crate::*;
use tensvode_quant_ir::{ExpertOrigin, ParamRole};

pub(crate) fn run_q25_pos() {
    assert_eq!(PLAN_LOWER_OP, OpId::PlanLowerV1);
    assert_eq!(
        ProviderKind::from_backend_kind(BackendKind::Metal),
        ProviderKind::Metal
    );
    assert_eq!(
        ProviderKind::from_backend_kind(BackendKind::IntelXpu),
        ProviderKind::IntelLevelZero
    );
    assert_eq!(
        ProviderKind::from_backend_kind(BackendKind::Cann),
        ProviderKind::AscendCann
    );

    // 1. Kernel selection picks highest tier deterministically, independent of slice order.
    let caps = sample_metal_caps();
    assert!(caps.is_native_hardware_claim_allowed());
    let prefill_k = select_best_kernel(
        &caps,
        KernelPhase::Prefill,
        "tv.sym_int4_v1",
        32,
        FallbackPolicy::Deny,
        false,
    )
    .unwrap();
    let decode_k = select_best_kernel(
        &caps,
        KernelPhase::Decode,
        "tv.sym_int4_v1",
        32,
        FallbackPolicy::Deny,
        false,
    )
    .unwrap();
    assert_eq!(prefill_k.kernel_id, "metal_nax_fused_q4_prefill_gemm");
    assert_eq!(decode_k.kernel_id, "metal_nax_fused_q4_decode_gemv");
    assert_ne!(prefill_k.phase, decode_k.phase);

    // Permuting snapshot.kernels produces identical kernel choice.
    let mut reversed_caps = caps.clone();
    reversed_caps.kernels.reverse();
    let prefill_rev = select_best_kernel(
        &reversed_caps,
        KernelPhase::Prefill,
        "tv.sym_int4_v1",
        32,
        FallbackPolicy::Deny,
        false,
    )
    .unwrap();
    assert_eq!(prefill_rev.kernel_id, prefill_k.kernel_id);

    // DeviceTile permitted under AllowDeviceTile; HostReference permitted on Cpu under Deny.
    let ih4_tile = select_best_kernel(
        &caps,
        KernelPhase::Prefill,
        "tv.ds_ih4_swar_v1",
        128,
        FallbackPolicy::AllowDeviceTile,
        false,
    )
    .unwrap();
    assert_eq!(ih4_tile.tier, ExecutionTier::DeviceTile);

    let cpu_caps = QuantCapabilitySnapshot {
        device_fingerprint: "apple-m5-cpu-neon".to_string(),
        provider: ProviderKind::Cpu,
        arch_tag: "arm64_neon".to_string(),
        driver_version: "cpu-ref-1.0".to_string(),
        kernels: vec![make_kernel(
            "cpu_scalar_q4_prefill",
            ProviderKind::Cpu,
            KernelPhase::Prefill,
            "arm64_neon",
            "tv.sym_int4_v1",
            32,
            ExecutionTier::HostReference,
            0,
            false,
            None,
        )],
        alignment_bytes: 64,
        is_simulated_adapter: false,
    };
    let cpu_ref = select_best_kernel(
        &cpu_caps,
        KernelPhase::Prefill,
        "tv.sym_int4_v1",
        32,
        FallbackPolicy::Deny,
        false,
    )
    .unwrap();
    assert_eq!(cpu_ref.tier, ExecutionTier::HostReference);

    // 2. Full plan lowering with Reuse, explicit RotationForward & RotationInverse Bridges.
    let graph_id = Digest::hash_domain("graph", b"q25_pos_graph");
    let mut table = QuantBindingTable::new(graph_id);
    table
        .insert_binding(
            "p_q4_a".to_string(),
            make_binding(
                "l14.attn.q",
                ParamRole::AttnQ,
                ExpertOrigin::None,
                "tv.sym_int4_v1",
                32,
            ),
        )
        .unwrap();
    table
        .insert_binding(
            "p_q4_b".to_string(),
            make_binding(
                "l14.attn.k",
                ParamRole::AttnK,
                ExpertOrigin::None,
                "tv.sym_int4_v1",
                32,
            ),
        )
        .unwrap();
    table
        .insert_binding(
            "p_ih4".to_string(),
            make_binding(
                "l14.ffn.e7.w1",
                ParamRole::MoeGate,
                ExpertOrigin::Routed(7),
                "tv.ds_ih4_swar_v1",
                128,
            ),
        )
        .unwrap();
    table
        .insert_binding(
            "p_q4_out".to_string(),
            make_binding(
                "l14.attn.o",
                ParamRole::AttnO,
                ExpertOrigin::None,
                "tv.sym_int4_v1",
                32,
            ),
        )
        .unwrap();

    let rot_id = Digest::hash_domain("hadamard", b"l14_rot");
    let shape = vec![1, 64, 5120];
    let expected_bridge_ws = 64_u64 * 5120 * 2; // BF16 = 2 bytes

    let nodes = vec![
        RegionOpNode {
            node_id: "n0_q".to_string(),
            param_key_id: "p_q4_a".to_string(),
            format_id: "tv.sym_int4_v1".to_string(),
            group_size: 32,
            input_port: activation_port("metal:0", "row_major", DType::BF16, shape.clone(), None),
            output_port: activation_port("metal:0", "row_major", DType::BF16, shape.clone(), None),
            prefer_provider: Some(ProviderKind::Metal),
            require_attributed_ane: false,
        },
        RegionOpNode {
            node_id: "n1_k".to_string(),
            param_key_id: "p_q4_b".to_string(),
            format_id: "tv.sym_int4_v1".to_string(),
            group_size: 32,
            input_port: activation_port("metal:0", "row_major", DType::BF16, shape.clone(), None),
            output_port: activation_port("metal:0", "row_major", DType::BF16, shape.clone(), None),
            prefer_provider: Some(ProviderKind::Metal),
            require_attributed_ane: false,
        },
        RegionOpNode {
            node_id: "n2_rot_ih4".to_string(),
            param_key_id: "p_ih4".to_string(),
            format_id: "tv.ds_ih4_swar_v1".to_string(),
            group_size: 128,
            input_port: activation_port(
                "metal:0",
                "row_major",
                DType::BF16,
                shape.clone(),
                Some(rot_id),
            ),
            output_port: activation_port(
                "metal:0",
                "row_major",
                DType::BF16,
                shape.clone(),
                Some(rot_id),
            ),
            prefer_provider: Some(ProviderKind::Metal),
            require_attributed_ane: false,
        },
        RegionOpNode {
            node_id: "n3_unrot_o".to_string(),
            param_key_id: "p_q4_out".to_string(),
            format_id: "tv.sym_int4_v1".to_string(),
            group_size: 32,
            input_port: activation_port("metal:0", "row_major", DType::BF16, shape.clone(), None),
            output_port: activation_port("metal:0", "row_major", DType::BF16, shape, None),
            prefer_provider: Some(ProviderKind::Metal),
            require_attributed_ane: false,
        },
    ];
    let edges = vec![
        ("n0_q".to_string(), "n1_k".to_string()),
        ("n1_k".to_string(), "n2_rot_ih4".to_string()),
        ("n2_rot_ih4".to_string(), "n3_unrot_o".to_string()),
    ];
    let ceilings = vec![MemoryDomainCeiling {
        domain: MemoryDomainId::uma0(),
        ceiling_bytes: 256 * 1024 * 1024,
        reserve_bytes: 16 * 1024 * 1024,
    }];
    let cancel = CancelToken::new();

    let plan = lower_quant_plan(
        &table,
        &nodes,
        &edges,
        &caps,
        &ceilings,
        FallbackPolicy::AllowDeviceTile,
        &cancel,
    )
    .unwrap();
    plan.validate().unwrap();
    assert_eq!(plan.graph_id, graph_id);
    assert_eq!(plan.binding_id, table.binding_id());
    assert_eq!(plan.regions.len(), 3);
    assert_eq!(plan.regions[0].nodes, vec!["n0_q", "n1_k"]);
    assert!(plan.regions[0].bridges.is_empty());
    assert_eq!(
        plan.regions[0].prefill_kernel.kernel_id,
        "metal_nax_fused_q4_prefill_gemm"
    );
    assert_eq!(
        plan.regions[0].decode_kernel.kernel_id,
        "metal_nax_fused_q4_decode_gemv"
    );

    // Region 1 inserts RotationForwardV1 bridge; Region 2 inserts RotationInverseV1 bridge.
    assert_eq!(plan.regions[1].bridges.len(), 1);
    assert_eq!(plan.regions[1].bridges[0].op, OpId::RotationForwardV1);
    assert_eq!(
        plan.regions[1].bridges[0].workspace_bytes,
        expected_bridge_ws
    );
    assert_eq!(plan.regions[2].bridges.len(), 1);
    assert_eq!(plan.regions[2].bridges[0].op, OpId::RotationInverseV1);
    assert_eq!(plan.total_bridge_workspace_bytes, expected_bridge_ws * 2);

    // Determinism under permuted edges and permuted kernel lists + JSON roundtrip.
    let mut rev_edges = edges;
    rev_edges.reverse();
    let plan2 = lower_quant_plan(
        &table,
        &nodes,
        &rev_edges,
        &reversed_caps,
        &ceilings,
        FallbackPolicy::AllowDeviceTile,
        &cancel,
    )
    .unwrap();
    assert_eq!(plan.plan_id, plan2.plan_id);
    assert_eq!(plan, plan2);

    let json = serde_json::to_string(&plan).unwrap();
    let decoded: QuantExecutionPlan = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, plan);
    decoded.validate().unwrap();

    // 3. Conversion::Repack (`legacy.tv_q6k_linear_v0` -> `ggml.q6_k_v1`) updates repack_cache_key.
    let mut repack_table = QuantBindingTable::new(graph_id);
    repack_table
        .insert_binding(
            "p_q6_a".to_string(),
            make_binding(
                "l0.w_a",
                ParamRole::DenseLinear,
                ExpertOrigin::None,
                "ggml.q6_k_v1",
                256,
            ),
        )
        .unwrap();
    repack_table
        .insert_binding(
            "p_q6_b".to_string(),
            make_binding(
                "l0.w_b",
                ParamRole::DenseLinear,
                ExpertOrigin::None,
                "ggml.q6_k_v1",
                256,
            ),
        )
        .unwrap();
    let w_port = |layout: &str| QuantPortSpec {
        dtype: DType::FP16,
        shape: vec![256, 256],
        domain: QuantDomain::Weight,
        device: "metal:0".to_string(),
        layout_id: layout.to_string(),
        activation_protocol: ActivationQuantProtocol::None,
        unfolded_paired_scale: None,
        hadamard_domain: None,
    };
    let repack_nodes = vec![
        RegionOpNode {
            node_id: "r0".to_string(),
            param_key_id: "p_q6_a".to_string(),
            format_id: "ggml.q6_k_v1".to_string(),
            group_size: 256,
            input_port: w_port("legacy.tv_q6k_linear_v0"),
            output_port: w_port("legacy.tv_q6k_linear_v0"),
            prefer_provider: Some(ProviderKind::Metal),
            require_attributed_ane: false,
        },
        RegionOpNode {
            node_id: "r1".to_string(),
            param_key_id: "p_q6_b".to_string(),
            format_id: "ggml.q6_k_v1".to_string(),
            group_size: 256,
            input_port: w_port("ggml.q6_k_v1"),
            output_port: w_port("ggml.q6_k_v1"),
            prefer_provider: Some(ProviderKind::Metal),
            require_attributed_ane: false,
        },
    ];
    let repack_plan = lower_quant_plan(
        &repack_table,
        &repack_nodes,
        &[("r0".to_string(), "r1".to_string())],
        &caps,
        &ceilings,
        FallbackPolicy::Deny,
        &cancel,
    )
    .unwrap();
    assert_eq!(repack_plan.total_bridge_workspace_bytes, 0);
    let no_edge_plan = lower_quant_plan(
        &repack_table,
        &repack_nodes,
        &[],
        &caps,
        &ceilings,
        FallbackPolicy::Deny,
        &cancel,
    )
    .unwrap();
    assert_ne!(
        repack_plan.regions[0].repack_cache_key,
        no_edge_plan.regions[0].repack_cache_key
    );
}

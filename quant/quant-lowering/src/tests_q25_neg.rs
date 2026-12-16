//! Negative test suite for `Q25` (`FallbackPolicy::Deny` missing kernels, `HostReference`
//! masquerading, simulated adapters `SwiftShader`/`llvmpipe`, unattributed ANE, missing
//! inverse rotation bridges, memory ceiling overflow, cycles, and cooperative cancellation).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::tests::{activation_port, make_binding, make_kernel, sample_metal_caps};
use crate::*;
use tensvode_quant_ir::{ExpertOrigin, ParamRole};

pub(crate) fn run_q25_neg() {
    let caps = sample_metal_caps();
    let cancel = CancelToken::new();

    // 1. Missing kernel or DeviceTile-only under FallbackPolicy::Deny -> KernelUnsupported (60).
    let err_missing = select_best_kernel(
        &caps,
        KernelPhase::Prefill,
        "tv.sym_int2_v1",
        32,
        FallbackPolicy::Deny,
        false,
    )
    .unwrap_err();
    assert_eq!(
        err_missing.quant_code(),
        Some(QuantErrorCode::KernelUnsupported)
    );
    assert_eq!(err_missing.cli_exit_code(), 60);

    let err_tile_denied = select_best_kernel(
        &caps,
        KernelPhase::Prefill,
        "tv.ds_ih4_swar_v1",
        128,
        FallbackPolicy::Deny,
        false,
    )
    .unwrap_err();
    assert_eq!(
        err_tile_denied.quant_code(),
        Some(QuantErrorCode::KernelUnsupported)
    );
    assert_eq!(err_tile_denied.cli_exit_code(), 60);

    // 2. HostReference masquerading as hardware rejected under Deny & AllowDeviceTile; allowed under AllowHost.
    let host_masq_caps = QuantCapabilitySnapshot {
        device_fingerprint: "nvidia-v100-32gb".to_string(),
        provider: ProviderKind::Cuda,
        arch_tag: "sm_70".to_string(),
        driver_version: "cuda-12.4".to_string(),
        kernels: vec![
            make_kernel(
                "fake_cuda_host_ref",
                ProviderKind::Cuda,
                KernelPhase::Prefill,
                "sm_70",
                "tv.sym_int4_v1",
                32,
                ExecutionTier::HostReference,
                0,
                false,
                None,
            ),
            make_kernel(
                "sm100_tcgen05_nvfp4",
                ProviderKind::Cuda,
                KernelPhase::Prefill,
                "sm_100",
                "tv.nvfp4.g16_e4m3_global_v1",
                16,
                ExecutionTier::Fused,
                0,
                true,
                None,
            ),
        ],
        alignment_bytes: 4096,
        is_simulated_adapter: false,
    };
    for policy in [FallbackPolicy::Deny, FallbackPolicy::AllowDeviceTile] {
        let err = select_best_kernel(
            &host_masq_caps,
            KernelPhase::Prefill,
            "tv.sym_int4_v1",
            32,
            policy,
            false,
        )
        .unwrap_err();
        assert_eq!(err.quant_code(), Some(QuantErrorCode::KernelUnsupported));
        assert_eq!(err.cli_exit_code(), 60);
    }
    let ok_host = select_best_kernel(
        &host_masq_caps,
        KernelPhase::Prefill,
        "tv.sym_int4_v1",
        32,
        FallbackPolicy::AllowHost,
        false,
    )
    .unwrap();
    assert_eq!(ok_host.kernel_id, "fake_cuda_host_ref");

    // SM100 kernel cannot be selected on SM70 Volta device.
    let err_arch = select_best_kernel(
        &host_masq_caps,
        KernelPhase::Prefill,
        "tv.nvfp4.g16_e4m3_global_v1",
        16,
        FallbackPolicy::Deny,
        false,
    )
    .unwrap_err();
    assert_eq!(
        err_arch.quant_code(),
        Some(QuantErrorCode::KernelUnsupported)
    );
    assert_eq!(err_arch.cli_exit_code(), 60);

    // 3. Simulated adapters (SwiftShader / llvmpipe / is_simulated_adapter=true) cannot pass as native hardware.
    let swiftshader_caps = QuantCapabilitySnapshot {
        device_fingerprint: "Google SwiftShader Vulkan Device".to_string(),
        provider: ProviderKind::Vulkan,
        arch_tag: "spirv_1_5".to_string(),
        driver_version: "llvmpipe-24.1".to_string(),
        kernels: vec![make_kernel(
            "vk_spirv_q4_prefill",
            ProviderKind::Vulkan,
            KernelPhase::Prefill,
            "spirv_1_5",
            "tv.sym_int4_v1",
            32,
            ExecutionTier::Fused,
            0,
            true,
            None,
        )],
        alignment_bytes: 256,
        is_simulated_adapter: false,
    };
    assert!(swiftshader_caps.is_effectively_simulated());
    assert!(!swiftshader_caps.is_native_hardware_claim_allowed());
    let err_sim = select_best_kernel(
        &swiftshader_caps,
        KernelPhase::Prefill,
        "tv.sym_int4_v1",
        32,
        FallbackPolicy::Deny,
        false,
    )
    .unwrap_err();
    assert_eq!(
        err_sim.quant_code(),
        Some(QuantErrorCode::KernelUnsupported)
    );
    assert_eq!(err_sim.cli_exit_code(), 60);

    // 4. AppleNeuralRegion without ConfirmedAne rejected when require_attributed_ane=true (exit 60).
    let unattributed_ane_caps = QuantCapabilitySnapshot {
        device_fingerprint: "apple-m5-ane-unattributed".to_string(),
        provider: ProviderKind::AppleNeuralRegion,
        arch_tag: "apple_ane_v4".to_string(),
        driver_version: "coreml-8.0".to_string(),
        kernels: vec![make_kernel(
            "ane_framework_unattributed_prefill",
            ProviderKind::AppleNeuralRegion,
            KernelPhase::Prefill,
            "apple_ane_v4",
            "tv.sym_int4_v1",
            32,
            ExecutionTier::Fused,
            0,
            true,
            Some(AneAttributionKind::FrameworkUnattributed),
        )],
        alignment_bytes: 16_384,
        is_simulated_adapter: false,
    };
    let err_ane = select_best_kernel(
        &unattributed_ane_caps,
        KernelPhase::Prefill,
        "tv.sym_int4_v1",
        32,
        FallbackPolicy::Deny,
        true,
    )
    .unwrap_err();
    assert_eq!(
        err_ane.quant_code(),
        Some(QuantErrorCode::KernelUnsupported)
    );
    assert_eq!(err_ane.cli_exit_code(), 60);

    // 5. Missing inverse rotation between two distinct Hadamard domains -> DomainMismatch (54).
    let graph_id = Digest::hash_domain("graph", b"q25_neg_graph");
    let mut table = QuantBindingTable::new(graph_id);
    table
        .insert_binding(
            "p0".to_string(),
            make_binding(
                "l0.p0",
                ParamRole::DenseLinear,
                ExpertOrigin::None,
                "tv.sym_int4_v1",
                32,
            ),
        )
        .unwrap();
    table
        .insert_binding(
            "p1".to_string(),
            make_binding(
                "l0.p1",
                ParamRole::DenseLinear,
                ExpertOrigin::None,
                "tv.sym_int4_v1",
                32,
            ),
        )
        .unwrap();
    let rot_a = Digest::hash_domain("hadamard", b"rot_a");
    let rot_b = Digest::hash_domain("hadamard", b"rot_b");
    let shape = vec![1, 64, 5120];
    let ceilings = vec![MemoryDomainCeiling {
        domain: MemoryDomainId::uma0(),
        ceiling_bytes: 256 * 1024 * 1024,
        reserve_bytes: 1024 * 1024,
    }];

    let bad_rot_nodes = vec![
        RegionOpNode {
            node_id: "a".to_string(),
            param_key_id: "p0".to_string(),
            format_id: "tv.sym_int4_v1".to_string(),
            group_size: 32,
            input_port: activation_port("metal:0", "row_major", DType::BF16, shape.clone(), None),
            output_port: activation_port(
                "metal:0",
                "row_major",
                DType::BF16,
                shape.clone(),
                Some(rot_a),
            ),
            prefer_provider: Some(ProviderKind::Metal),
            require_attributed_ane: false,
        },
        RegionOpNode {
            node_id: "b".to_string(),
            param_key_id: "p1".to_string(),
            format_id: "tv.sym_int4_v1".to_string(),
            group_size: 32,
            input_port: activation_port(
                "metal:0",
                "row_major",
                DType::BF16,
                shape.clone(),
                Some(rot_b),
            ),
            output_port: activation_port("metal:0", "row_major", DType::BF16, shape.clone(), None),
            prefer_provider: Some(ProviderKind::Metal),
            require_attributed_ane: false,
        },
    ];
    let err_rot = lower_quant_plan(
        &table,
        &bad_rot_nodes,
        &[("a".to_string(), "b".to_string())],
        &caps,
        &ceilings,
        FallbackPolicy::Deny,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err_rot.quant_code(), Some(QuantErrorCode::DomainMismatch));
    assert_eq!(err_rot.cli_exit_code(), 54);

    // 6. Bridge + tile workspaces pushing peak memory over ceiling -> BudgetInfeasible (61).
    let bridged_nodes = vec![
        RegionOpNode {
            node_id: "a".to_string(),
            param_key_id: "p0".to_string(),
            format_id: "tv.sym_int4_v1".to_string(),
            group_size: 32,
            input_port: activation_port("metal:0", "row_major", DType::BF16, shape.clone(), None),
            output_port: activation_port(
                "metal:0",
                "row_major",
                DType::BF16,
                shape.clone(),
                Some(rot_a),
            ),
            prefer_provider: Some(ProviderKind::Metal),
            require_attributed_ane: false,
        },
        RegionOpNode {
            node_id: "b".to_string(),
            param_key_id: "p1".to_string(),
            format_id: "tv.sym_int4_v1".to_string(),
            group_size: 32,
            input_port: activation_port("metal:0", "row_major", DType::BF16, shape.clone(), None),
            output_port: activation_port("metal:0", "row_major", DType::BF16, shape, None),
            prefer_provider: Some(ProviderKind::Metal),
            require_attributed_ane: false,
        },
    ];
    // Prefill tile workspaces = 2 MiB + 2 MiB = 4 MiB, bridge = 655,360 B > 4 MiB ceiling!
    let tight_ceilings = vec![MemoryDomainCeiling {
        domain: MemoryDomainId::uma0(),
        ceiling_bytes: 4 * 1024 * 1024,
        reserve_bytes: 0,
    }];
    let err_oom = lower_quant_plan(
        &table,
        &bridged_nodes,
        &[("a".to_string(), "b".to_string())],
        &caps,
        &tight_ceilings,
        FallbackPolicy::Deny,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err_oom.quant_code(), Some(QuantErrorCode::BudgetInfeasible));
    assert_eq!(err_oom.cli_exit_code(), 61);

    // 7. Cooperative cancellation aborts lowering cleanly.
    let cancelled = CancelToken::new();
    cancelled.cancel();
    let err_cancel = lower_quant_plan(
        &table,
        &bridged_nodes,
        &[("a".to_string(), "b".to_string())],
        &caps,
        &ceilings,
        FallbackPolicy::Deny,
        &cancelled,
    )
    .unwrap_err();
    assert_eq!(err_cancel, CoreError::Cancelled(PLAN_LOWER_OP.as_str()));

    // 8. Graph cycle rejected with DomainMismatch (54).
    let err_cycle = lower_quant_plan(
        &table,
        &bridged_nodes,
        &[
            ("a".to_string(), "b".to_string()),
            ("b".to_string(), "a".to_string()),
        ],
        &caps,
        &ceilings,
        FallbackPolicy::Deny,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err_cycle.quant_code(), Some(QuantErrorCode::DomainMismatch));
    assert_eq!(err_cycle.cli_exit_code(), 54);
}

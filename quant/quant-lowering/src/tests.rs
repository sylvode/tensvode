//! Top-level unit test entry points (`tests::t_q25_pos`, `tests::t_q25_neg`,
//! `tests::t_q60_pos`, `tests::t_q60_neg`) and shared synthetic test fixtures.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::*;
use tensvode_quant_ir::{
    Binding, ExpertOrigin, ParamKey, ParamRole, QuantSpec, ResidencyKind, SliceRange,
};

pub(crate) fn make_binding(
    node_id: &str,
    role: ParamRole,
    origin: ExpertOrigin,
    format_id: &str,
    group_size: u32,
) -> Binding {
    let param_key = ParamKey {
        source_model_rev: "deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa".to_string(),
        source_content_sha256: Digest::hash_domain("test_src", node_id.as_bytes()),
        logical_node_id: node_id.to_string(),
        layer_idx: Some(14),
        role,
        expert_origin: origin,
        row_range: Some(SliceRange::new(0, 2304).unwrap()),
        col_range: Some(SliceRange::new(0, 5120).unwrap()),
        alias_group: None,
    };
    Binding {
        param_key,
        variant_id: Digest::hash_domain(
            "test_variant",
            format!("{node_id}:{format_id}").as_bytes(),
        ),
        spec: QuantSpec {
            format_id: format_id.to_string(),
            domain: QuantDomain::Weight,
            group_size,
            bits_x100: 400,
            transform: None,
            correction: None,
            residual_stages: 0,
            codebook_digest: None,
        },
        residency: ResidencyKind::Resident,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn make_kernel(
    kernel_id: &str,
    provider: ProviderKind,
    phase: KernelPhase,
    arch_tag: &str,
    format_id: &str,
    group_size: u32,
    tier: ExecutionTier,
    tile_workspace_bytes: u64,
    supports_device_event: bool,
    ane_attribution: Option<AneAttributionKind>,
) -> KernelKey {
    KernelKey {
        kernel_id: kernel_id.to_string(),
        provider,
        phase,
        arch_tag: arch_tag.to_string(),
        format_id: format_id.to_string(),
        group_size,
        accum_dtype: "FP32".to_string(),
        actual_math: format!("{format_id} -> fp16_mma -> fp32_accum"),
        tier,
        tile_workspace_bytes,
        supports_device_event,
        ane_attribution,
    }
}

pub(crate) fn activation_port(
    device: &str,
    layout_id: &str,
    dtype: DType,
    shape: Vec<u64>,
    hadamard_domain: Option<Digest>,
) -> QuantPortSpec {
    QuantPortSpec {
        dtype,
        shape,
        domain: QuantDomain::Activation,
        device: device.to_string(),
        layout_id: layout_id.to_string(),
        activation_protocol: ActivationQuantProtocol::None,
        unfolded_paired_scale: None,
        hadamard_domain,
    }
}

pub(crate) fn sample_metal_caps() -> QuantCapabilitySnapshot {
    QuantCapabilitySnapshot {
        device_fingerprint: "apple-m5-max-128gb-metal4".to_string(),
        provider: ProviderKind::Metal,
        arch_tag: "apple_m5_nax".to_string(),
        driver_version: "metal-4.0.1".to_string(),
        kernels: vec![
            make_kernel(
                "metal_host_ref_q4_prefill",
                ProviderKind::Metal,
                KernelPhase::Prefill,
                "apple_m5_nax",
                "tv.sym_int4_v1",
                32,
                ExecutionTier::HostReference,
                0,
                false,
                None,
            ),
            make_kernel(
                "metal_tile_q4_prefill",
                ProviderKind::Metal,
                KernelPhase::Prefill,
                "apple_m5_nax",
                "tv.sym_int4_v1",
                32,
                ExecutionTier::DeviceTile,
                4 * 1024 * 1024,
                true,
                None,
            ),
            make_kernel(
                "metal_nax_fused_q4_prefill_gemm",
                ProviderKind::Metal,
                KernelPhase::Prefill,
                "apple_m5_nax",
                "tv.sym_int4_v1",
                32,
                ExecutionTier::Fused,
                2 * 1024 * 1024,
                true,
                None,
            ),
            make_kernel(
                "metal_nax_fused_q4_decode_gemv",
                ProviderKind::Metal,
                KernelPhase::Decode,
                "apple_m5_nax",
                "tv.sym_int4_v1",
                32,
                ExecutionTier::Fused,
                1024 * 1024,
                true,
                None,
            ),
            make_kernel(
                "metal_tile_ih4_prefill",
                ProviderKind::Metal,
                KernelPhase::Prefill,
                "apple_m5_nax",
                "tv.ds_ih4_swar_v1",
                128,
                ExecutionTier::DeviceTile,
                8 * 1024 * 1024,
                true,
                None,
            ),
            make_kernel(
                "metal_fused_ih4_decode",
                ProviderKind::Metal,
                KernelPhase::Decode,
                "apple_m5_nax",
                "tv.ds_ih4_swar_v1",
                128,
                ExecutionTier::Fused,
                512 * 1024,
                true,
                None,
            ),
            make_kernel(
                "metal_fused_q6k_prefill",
                ProviderKind::Metal,
                KernelPhase::Prefill,
                "apple_m5_nax",
                "ggml.q6_k_v1",
                256,
                ExecutionTier::Fused,
                1024 * 1024,
                true,
                None,
            ),
            make_kernel(
                "metal_fused_q6k_decode",
                ProviderKind::Metal,
                KernelPhase::Decode,
                "apple_m5_nax",
                "ggml.q6_k_v1",
                256,
                ExecutionTier::Fused,
                512 * 1024,
                true,
                None,
            ),
        ],
        alignment_bytes: 16_384,
        is_simulated_adapter: false,
    }
}

#[test]
fn t_q25_pos() {
    crate::tests_q25_pos::run_q25_pos();
}

#[test]
fn t_q25_neg() {
    crate::tests_q25_neg::run_q25_neg();
}

#[test]
fn t_q60_pos() {
    crate::tests_q60::run_q60_pos();
}

#[test]
fn t_q60_neg() {
    crate::tests_q60::run_q60_neg();
}

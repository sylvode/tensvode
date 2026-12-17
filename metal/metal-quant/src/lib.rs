//! `tensvode-metal-quant` — Register-level fused dequantization GEMV (`Q4_0`, `Q4_K`, `Q8_0`)
//! and low-bit compressed KV page read/write kernels for Apple GPUs.

use tensvode_core_dtype::{QuantFormat, f16_to_f32, f32_to_f16};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_metal_kernels::builtin_msl_kernels;

pub use tensvode_metal_kernels::metal_apple_plan::{
    AppleHardwareCapabilities, AppleSiliconGpuTier,
};
pub use tensvode_metal_kernels::{
    DsQuantMslKernelSpec, Gemma4FfnProjectionBinding, Gemma4VarFfnLayerBinding,
    METAL_BYTES_NO_COPY_PAGE_ALIGN, MetalBufferKind, MetalBufferLeaseGuard,
    MetalLiveQuantDispatchReceipt, MetalMatrixDispatchMode, MetalMatrixDispatchPlan,
    MetalPairExecutionTier, MetalPairTierClassification, MetalPinnedBufferRecord,
    MetalQuantFormatKind, MetalSharedEventLease, Qwen35SlotLeaseBinding, classify_metal_pair_tier,
    compile_all_ds_quant_msl_pipelines, dispatch_metal_a8_hadamard_w4_gemv_live,
    dispatch_metal_ih4_swar_gemv_live, dispatch_metal_iq2_s_gemv_live,
    dispatch_metal_mxfp4_ue8m0_gemv_live, dispatch_metal_pair_gemv_live, ds_quant_msl_catalog,
    metal_ds_quant_entry_points, select_metal_matrix_dispatch,
    select_metal_matrix_dispatch_with_env, validate_bytes_no_copy_alignment,
    validate_gemma4_variable_ffn_bindings, validate_qwen35_multislot_leases,
    verify_ih4_msl_zero_lut, verify_pair_msl_u16_index,
};

/// Hardware execution attestation proving real Apple GPU `MTLCommandBuffer` + `MTLSharedEvent`
/// completion for a Metal quantized kernel dispatch (D06).
///
/// Fields are private so callers cannot forge hardware proofs via struct literals; construct
/// instances exclusively from live Apple GPU dispatch receipts via [`Self::from_live_dispatch`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetalQuantHardwareProof {
    command_buffer_id: u64,
    shared_event_value: u64,
    kernel_entry: String,
}

impl MetalQuantHardwareProof {
    /// Builds and verifies a [`MetalQuantHardwareProof`] from a live Apple Silicon GPU dispatch receipt.
    pub fn from_live_dispatch(receipt: &MetalLiveQuantDispatchReceipt) -> CoreResult<Self> {
        let proof = Self {
            command_buffer_id: receipt.command_buffer_id,
            shared_event_value: receipt.completed_event_value,
            kernel_entry: receipt.kernel_entry.to_string(),
        };
        verify_hardware_quant_execution(&proof)?;
        Ok(proof)
    }

    #[must_use]
    pub const fn command_buffer_id(&self) -> u64 {
        self.command_buffer_id
    }

    #[must_use]
    pub const fn shared_event_value(&self) -> u64 {
        self.shared_event_value
    }

    #[must_use]
    pub fn kernel_entry(&self) -> &str {
        &self.kernel_entry
    }
}

/// Validates that a Metal quantized execution claim is backed by a real Apple GPU command buffer
/// and non-zero `MTLSharedEvent` completion value rather than a host/CPU reference simulator (D06).
pub fn verify_hardware_quant_execution(proof: &MetalQuantHardwareProof) -> CoreResult<()> {
    if proof.command_buffer_id == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "metal-quant",
            "missing MTLCommandBuffer identifier (command_buffer_id == 0)",
        ));
    }
    if proof.shared_event_value == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "metal-quant",
            "zero MTLSharedEvent completion value cannot attest hardware GPU execution",
        ));
    }
    let entry = proof.kernel_entry.trim();
    if entry.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "metal-quant",
            "empty Metal kernel_entry in hardware proof",
        ));
    }
    let lower = entry.to_ascii_lowercase();
    let forbidden_substrings = [
        "simulator",
        "simulated",
        "software",
        "swiftshader",
        "llvmpipe",
        "host",
        "cpu",
        "mock",
        "stub",
        "fake",
        "emul",
        "reference",
        "metal_fused_quant_gemv_f32",
    ];
    let has_forbidden_token = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| tok == "sim");
    if has_forbidden_token || forbidden_substrings.iter().any(|tok| lower.contains(tok)) {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "metal-quant",
            format!("simulated or host kernel entry `{entry}` refused as Metal hardware execution"),
        ));
    }
    Ok(())
}

#[must_use]
pub const fn supports_metal_fused_quant(fmt: QuantFormat) -> bool {
    matches!(fmt, QuantFormat::Q40 | QuantFormat::Q4K | QuantFormat::Q80)
}

#[must_use]
pub const fn metal_quant_gemv_entry() -> &'static str {
    builtin_msl_kernels()[3].entry_point
}

/// **Host-only CPU reference simulator** for `Q8_0` (34B FP16-scale) / `Q4_0` (18B FP16-scale) / `Q4_K`
/// fused dequant-GEMV (`simd_sum` semantics across 32-lane simdgroup).
///
/// NOTE (D06): This function executes strictly on the host CPU for unit-test reference verification
/// and MUST NOT be counted as hardware Apple GPU execution. Production Metal quantized dispatches
/// must be verified via [`verify_hardware_quant_execution`] with a real `MTLCommandBuffer` and
/// non-zero `MTLSharedEvent` completion value.
pub fn metal_fused_quant_gemv_f32(
    format: QuantFormat,
    w_quant: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> CoreResult<Vec<f32>> {
    if !supports_metal_fused_quant(format) {
        return Err(CoreError::Unsupported(
            "QuantFormat not supported by Metal register-fused simdgroup kernel",
        ));
    }
    let blk = format.elements_per_block();
    let blk_bytes = format.bytes_per_block();
    if cols == 0 || !cols.is_multiple_of(blk) || x.len() != cols {
        return Err(CoreError::InvalidLayout(
            "metal_fused_quant_gemv_f32 column alignment mismatch",
        ));
    }
    let blocks_per_row = cols / blk;
    if w_quant.len() != rows.saturating_mul(blocks_per_row * blk_bytes) {
        return Err(CoreError::InvalidLayout(
            "metal_fused_quant_gemv_f32 quantized buffer size mismatch",
        ));
    }
    let mut out = vec![0.0_f32; rows];
    for (r, slot) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f32;
        for b in 0..blocks_per_row {
            let off = (r * blocks_per_row + b) * blk_bytes;
            match format {
                QuantFormat::Q80 => {
                    let scale = f16_to_f32(u16::from_le_bytes([w_quant[off], w_quant[off + 1]]));
                    if !scale.is_finite() {
                        return Err(CoreError::quant(
                            QuantErrorCode::ScaleUnderflowOrNan,
                            "metal-quant",
                            "non-finite FP16 scale in Q8_0 block",
                        ));
                    }
                    let mut lane_sum = 0.0_f32;
                    for lane in 0..32 {
                        let q = w_quant[off + 2 + lane] as i8;
                        lane_sum += f32::from(q) * x[b * 32 + lane];
                    }
                    acc += scale * lane_sum;
                }
                QuantFormat::Q40 => {
                    let scale = f16_to_f32(u16::from_le_bytes([w_quant[off], w_quant[off + 1]]));
                    if !scale.is_finite() {
                        return Err(CoreError::quant(
                            QuantErrorCode::ScaleUnderflowOrNan,
                            "metal-quant",
                            "non-finite FP16 scale in Q4_0 block",
                        ));
                    }
                    let mut lane_sum = 0.0_f32;
                    for i in 0..16 {
                        let byte = w_quant[off + 2 + i];
                        let q0 = (i32::from(byte & 0x0f) - 8) as f32;
                        let q1 = (i32::from((byte >> 4) & 0x0f) - 8) as f32;
                        lane_sum += q0 * x[b * 32 + i] + q1 * x[b * 32 + 16 + i];
                    }
                    acc += scale * lane_sum;
                }
                QuantFormat::Q4K => {
                    let d = f16_to_f32(u16::from_le_bytes([w_quant[off], w_quant[off + 1]]));
                    let dmin = f16_to_f32(u16::from_le_bytes([w_quant[off + 2], w_quant[off + 3]]));
                    let p = &w_quant[off + 4..off + 16];
                    let qs = &w_quant[off + 16..off + 144];
                    let mut sc = [0_u8; 8];
                    let mut mn = [0_u8; 8];
                    for i in 0..4 {
                        sc[i] = p[i] & 0x3f;
                        mn[i] = p[i + 4] & 0x3f;
                        sc[i + 4] = (p[i + 8] & 0x0f) | ((p[i] >> 2) & 0x30);
                        mn[i + 4] = ((p[i + 8] >> 4) & 0x0f) | ((p[i + 4] >> 2) & 0x30);
                    }
                    for sb_pair in 0..4 {
                        let sb0 = sb_pair * 2;
                        let sb1 = sb0 + 1;
                        let s0 = d * f32::from(sc[sb0]);
                        let m0 = dmin * f32::from(mn[sb0]);
                        let s1 = d * f32::from(sc[sb1]);
                        let m1 = dmin * f32::from(mn[sb1]);
                        for i in 0..32 {
                            let byte = qs[sb_pair * 32 + i];
                            let w0 = f32::from(byte & 0x0f) * s0 - m0;
                            let w1 = f32::from((byte >> 4) & 0x0f) * s1 - m1;
                            acc += w0 * x[b * 256 + sb0 * 32 + i] + w1 * x[b * 256 + sb1 * 32 + i];
                        }
                    }
                }
                _ => {}
            }
        }
        *slot = acc;
    }
    Ok(out)
}

/// Packs an FP32 KV page `[tokens, head_dim]` into Metal INT8 + FP16-scale compact storage (`2B scale + head_dim B`).
pub fn pack_metal_kv_page_q8_f16scale(
    src: &[f32],
    tokens: usize,
    head_dim: usize,
) -> CoreResult<Vec<u8>> {
    if head_dim == 0 || src.len() != tokens.saturating_mul(head_dim) {
        return Err(CoreError::InvalidLayout(
            "pack_metal_kv_page_q8_f16scale shape mismatch",
        ));
    }
    let mut out = Vec::with_capacity(tokens * (2 + head_dim));
    for row in src.chunks_exact(head_dim) {
        let max_abs = row.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let sc = if max_abs == 0.0 { 0.0 } else { max_abs / 127.0 };
        let sc_h = f32_to_f16(sc);
        let sc_eff = f16_to_f32(sc_h);
        out.extend_from_slice(&sc_h.to_le_bytes());
        for &v in row {
            let q = if sc_eff == 0.0 {
                0_i8
            } else {
                (v / sc_eff).round_ties_even().clamp(-127.0, 127.0) as i8
            };
            out.push(q as u8);
        }
    }
    Ok(out)
}

pub fn unpack_metal_kv_page_q8_f16scale(
    raw: &[u8],
    tokens: usize,
    head_dim: usize,
) -> CoreResult<Vec<f32>> {
    let stride = 2 + head_dim;
    if head_dim == 0 || raw.len() != tokens.saturating_mul(stride) {
        return Err(CoreError::InvalidLayout(
            "unpack_metal_kv_page_q8_f16scale length mismatch",
        ));
    }
    let mut out = Vec::with_capacity(tokens * head_dim);
    for t in 0..tokens {
        let base = t * stride;
        let sc = f16_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]]));
        for i in 0..head_dim {
            out.push(f32::from(raw[base + 2 + i] as i8) * sc);
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn metal_fused_q80_gemv_and_kv_page_pack_unpack_roundtrip() {
        let mut q8 = vec![0_u8; 34];
        q8[0..2].copy_from_slice(&f32_to_f16(0.5_f32).to_le_bytes());
        q8[2..34].fill(2); // dequant weight = 1.0 everywhere
        let x = vec![1.5_f32; 32];
        let y = metal_fused_quant_gemv_f32(QuantFormat::Q80, &q8, &x, 1, 32).unwrap();
        assert!((y[0] - 48.0).abs() < 1e-4);

        // Standard 18B Q4_0 FP16-scale reference simulation check.
        let mut q4 = vec![0_u8; 18];
        q4[0..2].copy_from_slice(&f32_to_f16(0.5_f32).to_le_bytes());
        q4[2..18].fill(0xAA); // (10-8)=+2 -> weight = 1.0 everywhere
        let y4 = metal_fused_quant_gemv_f32(QuantFormat::Q40, &q4, &x, 1, 32).unwrap();
        assert!((y4[0] - 48.0).abs() < 1e-4);

        let kv: Vec<f32> = (0..4 * 16).map(|i| ((i as f32) * 0.1).sin()).collect();
        let packed = pack_metal_kv_page_q8_f16scale(&kv, 4, 16).unwrap();
        let unpacked = unpack_metal_kv_page_q8_f16scale(&packed, 4, 16).unwrap();
        for (a, b) in kv.iter().zip(unpacked.iter()) {
            assert!((a - b).abs() < 0.015);
        }
    }

    #[test]
    fn d06_verify_hardware_quant_execution_rejects_zero_events_and_simulated_entries() {
        for good_entry in [
            metal_quant_gemv_entry(),
            "tv_msl_gemv_q4_0_simd",
            "tv_msl_gemv_f16_simd",
        ] {
            let valid = MetalQuantHardwareProof {
                command_buffer_id: 42,
                shared_event_value: 7,
                kernel_entry: good_entry.to_string(),
            };
            assert!(
                verify_hardware_quant_execution(&valid).is_ok(),
                "real Metal kernel `{good_entry}` must not be falsely rejected"
            );
        }

        for bad in [
            MetalQuantHardwareProof {
                command_buffer_id: 0,
                shared_event_value: 1,
                kernel_entry: metal_quant_gemv_entry().to_string(),
            },
            MetalQuantHardwareProof {
                command_buffer_id: 1,
                shared_event_value: 0,
                kernel_entry: metal_quant_gemv_entry().to_string(),
            },
            MetalQuantHardwareProof {
                command_buffer_id: 1,
                shared_event_value: 1,
                kernel_entry: String::new(),
            },
            MetalQuantHardwareProof {
                command_buffer_id: 1,
                shared_event_value: 1,
                kernel_entry: "host_sim_q8_gemv".to_string(),
            },
            MetalQuantHardwareProof {
                command_buffer_id: 1,
                shared_event_value: 1,
                kernel_entry: "metal_fused_quant_gemv_f32".to_string(),
            },
        ] {
            assert_eq!(
                verify_hardware_quant_execution(&bad)
                    .unwrap_err()
                    .quant_code(),
                Some(QuantErrorCode::KernelUnsupported)
            );
        }
    }

    #[test]
    fn metal_ds_quant_provider_proof_and_tier_contracts() {
        let m5 =
            AppleHardwareCapabilities::synthetic(AppleSiliconGpuTier::Apple10M5Plus, 128, true);
        let plan = select_metal_matrix_dispatch_with_env(&m5, Some("1")).unwrap();
        assert_eq!(plan.mode, MetalMatrixDispatchMode::Metal4Nax);

        let pair_b6 = classify_metal_pair_tier(6, 16).unwrap();
        assert_eq!(pair_b6.tier, MetalPairExecutionTier::Fused);
        let pair_b9 = classify_metal_pair_tier(9, 16).unwrap();
        assert_eq!(pair_b9.tier, MetalPairExecutionTier::DeviceTile);
        assert!(pair_b9.shared_mem_contention_tracked);

        let mut guard = MetalBufferLeaseGuard::new();
        guard
            .register_bytes_no_copy_buffer(
                77,
                0x0010_0000,
                32_768,
                METAL_BYTES_NO_COPY_PAGE_ALIGN,
                MetalBufferKind::BytesNoCopyWeights,
            )
            .unwrap();
        let _lease = guard.pin_until_shared_event(77, 3, None).unwrap();
        assert_eq!(
            guard.try_evict_buffer(77).unwrap_err().quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        guard.advance_shared_event(3).unwrap();
        assert_eq!(guard.try_evict_buffer(77).unwrap().buffer_id, 77);

        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            // Live Apple Silicon GPU dispatch of tv_mxfp4_ue8m0_gemv (DS.10 byte 0xD5, UE8M0=128 -> +6/-6).
            let mut packed = vec![0x00_u8; 16];
            packed[0] = 0xD5;
            let scales = vec![128_u8; 1];
            let mut x = vec![0.0_f32; 32];
            x[0] = 2.0;
            x[1] = -3.0;
            let receipt =
                dispatch_metal_mxfp4_ue8m0_gemv_live(&packed, &scales, &x, 1, 32).unwrap();
            let proof = MetalQuantHardwareProof::from_live_dispatch(&receipt).unwrap();
            assert_eq!(proof.kernel_entry(), "tv_mxfp4_ue8m0_gemv");
            assert!(proof.shared_event_value() > 0);
            // 6.0 * 2.0 + (-6.0) * (-3.0) = 12.0 + 18.0 = 30.0
            assert!((receipt.output[0] - 30.0).abs() <= 1e-4);
        }
    }

    #[test]
    fn t_q28_pos() {
        let m4 = AppleHardwareCapabilities::synthetic(AppleSiliconGpuTier::Apple9M3M4, 64, true);
        let m5 =
            AppleHardwareCapabilities::synthetic(AppleSiliconGpuTier::Apple10M5Plus, 128, true);
        assert_eq!(
            select_metal_matrix_dispatch_with_env(&m4, None)
                .unwrap()
                .mode,
            MetalMatrixDispatchMode::SimdgroupMatrix
        );
        assert_eq!(
            select_metal_matrix_dispatch_with_env(&m5, None)
                .unwrap()
                .mode,
            MetalMatrixDispatchMode::Metal4Nax
        );
        assert_eq!(ds_quant_msl_catalog().len(), 5);
    }

    #[test]
    fn t_q28_neg() {
        let m4 = AppleHardwareCapabilities::synthetic(AppleSiliconGpuTier::Apple9M3M4, 64, true);
        let err = select_metal_matrix_dispatch_with_env(&m4, Some("1")).unwrap_err();
        assert_eq!(err.quant_code(), Some(QuantErrorCode::KernelUnsupported));
        assert_eq!(err.cli_exit_code(), 60);
    }

    #[test]
    fn t_q50_pos() {
        let mut guard = MetalBufferLeaseGuard::new();
        guard
            .register_bytes_no_copy_buffer(
                1,
                0x0010_0000,
                16_384,
                METAL_BYTES_NO_COPY_PAGE_ALIGN,
                MetalBufferKind::StreamingExpert,
            )
            .unwrap();
        let lease = guard.pin_until_shared_event(1, 2, Some(0)).unwrap();
        guard.advance_shared_event(2).unwrap();
        guard.try_release_lease(&lease).unwrap();
        assert_eq!(guard.try_evict_buffer(1).unwrap().buffer_id, 1);
    }

    #[test]
    fn t_q50_neg() {
        let mut guard = MetalBufferLeaseGuard::new();
        assert_eq!(
            guard
                .register_bytes_no_copy_buffer(
                    1,
                    0x0010_0000,
                    16_384,
                    4096,
                    MetalBufferKind::BytesNoCopyWeights,
                )
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::IoAlignmentOrShortRead)
        );
        guard
            .register_bytes_no_copy_buffer(
                2,
                0x0010_0000,
                16_384,
                METAL_BYTES_NO_COPY_PAGE_ALIGN,
                MetalBufferKind::BytesNoCopyWeights,
            )
            .unwrap();
        let _ = guard.pin_until_shared_event(2, 4, None).unwrap();
        assert_eq!(
            guard.try_evict_buffer(2).unwrap_err().quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
    }

    #[test]
    fn t_q75_metal_pos() {
        let ih4_spec = ds_quant_msl_catalog()
            .iter()
            .find(|s| s.entry_point == "tv_ds_ih4_swar_gemv_f16_f32")
            .unwrap();
        verify_ih4_msl_zero_lut(ih4_spec.msl_source).unwrap();
        let pair_spec = ds_quant_msl_catalog()
            .iter()
            .find(|s| s.entry_point == "tv_ds_pair_gemv_f16_f32")
            .unwrap();
        verify_pair_msl_u16_index(pair_spec.msl_source).unwrap();
        assert_eq!(
            classify_metal_pair_tier(6, 16).unwrap().tier,
            MetalPairExecutionTier::Fused
        );
        assert_eq!(
            classify_metal_pair_tier(7, 16).unwrap().tier,
            MetalPairExecutionTier::DeviceTile
        );
    }

    #[test]
    fn t_q75_metal_neg() {
        assert_eq!(
            classify_metal_pair_tier(9, 8).unwrap_err().quant_code(),
            Some(QuantErrorCode::CodebookInvalid)
        );
    }
}

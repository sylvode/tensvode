//! `tensvode-cuda-quant` — Marlin / AWQ / GGUF `dp4a` INT8/4-bit and SM89+ `FP8E4M3` fused
//! dequantization GEMV/GEMM kernel selector & host verifier.

use tensvode_core_dtype::{QuantFormat, fp8_e4m3_to_f32};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_cuda_device::{CudaDeviceProfile, SmVersion};

pub use tensvode_cuda_kernels::{
    CUDA_DS_IH4_SWAR_GEMV_SOURCE, CUDA_DS_PAIR_GEMV_SOURCE, CUDA_GGML_NVFP4_G64_GEMV_SOURCE,
    CUDA_IQ2_S_GEMV_SOURCE, CUDA_MXFP4_UE8M0_GEMV_SOURCE, CUDA_SM70_W4A16_DP4A_SOURCE,
    CUDA_SM80_BF16_TC_SOURCE, CudaEventLeaseHandle, CudaEventLeaseTracker, CudaPairExecutionTier,
    CudaQuantDispatchDecision, CudaQuantDispatchRequest, DsQuantCudaKernelSpec,
    FORMAT_GGML_NVFP4_G64, FORMAT_TV_NVFP4_G16_BLACKWELL, HOPPER_TMA_MIN_ALIGN_BYTES,
    HOPPER_TMA_SWIZZLE_128B, Nvfp4ExecutionTarget, Nvfp4WireFormat, classify_cuda_pair_tier,
    compile_ds_quant_cuda_kernel_nvrtc, ds_quant_cuda_catalog, find_ds_quant_cuda_kernel,
    select_cuda_quant_dispatch, validate_hopper_tma_alignment, validate_nvfp4_dispatch_format,
    verify_cuda_ih4_zero_shared_lut, verify_cuda_nvrtc_header_free, verify_cuda_pair_u16_index,
    verify_cuda_sm70_source_purity,
};

#[must_use]
pub const fn supports_cuda_dp4a_quant(fmt: QuantFormat) -> bool {
    matches!(
        fmt,
        QuantFormat::Q40
            | QuantFormat::Q4K
            | QuantFormat::Q6K
            | QuantFormat::Q80
            | QuantFormat::Nf4
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaQuantKernelFamily {
    VoltaDp4aDequantGemv,
    AmpereMarlin4BitMma,
    AdaHopperFp8TensorCore,
}

/// Selects the optimal quantized matrix kernel family for `(profile, format)` while forbidding FP8 Tensor Cores prior to SM89.
pub fn select_cuda_quant_kernel(
    profile: &CudaDeviceProfile,
    format: Option<QuantFormat>,
    use_fp8_e4m3: bool,
) -> CoreResult<CudaQuantKernelFamily> {
    if use_fp8_e4m3 {
        if !profile.has_native_fp8 {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "select_cuda_quant_kernel",
                format!(
                    "native FP8 Tensor Core GEMM requires Ada (SM89) or Hopper (SM90+), got {}",
                    profile.sm.sm_arch_tag()
                ),
            ));
        }
        return Ok(CudaQuantKernelFamily::AdaHopperFp8TensorCore);
    }
    let Some(fmt) = format else {
        return Err(CoreError::Config(
            "quantized kernel selection requires QuantFormat or FP8 flag",
        ));
    };
    if !supports_cuda_dp4a_quant(fmt) {
        return Err(CoreError::Unsupported("QuantFormat unsupported on CUDA"));
    }
    if profile.has_cp_async && matches!(fmt, QuantFormat::Q40 | QuantFormat::Q4K | QuantFormat::Nf4)
    {
        Ok(CudaQuantKernelFamily::AmpereMarlin4BitMma)
    } else {
        Ok(CudaQuantKernelFamily::VoltaDp4aDequantGemv)
    }
}

/// CPU host-reference model for per-tensor-scaled `FP8 E4M3` GEMV `y = (scale_w * W_fp8) * x`
/// (explicitly marked as a host verification reference — NOT a GPU launch, `A4-C3`).
pub fn cuda_fp8_e4m3_scaled_gemv_f32_host_reference(
    profile: &CudaDeviceProfile,
    w_fp8: &[u8],
    scale_w: f32,
    x: &[f32],
    rows: usize,
    cols: usize,
) -> CoreResult<Vec<f32>> {
    let _ = select_cuda_quant_kernel(profile, None, true)?;
    if w_fp8.len() != rows.saturating_mul(cols) || x.len() != cols || !scale_w.is_finite() {
        return Err(CoreError::InvalidLayout(
            "cuda_fp8_e4m3_scaled_gemv_f32_host_reference shape or scale mismatch",
        ));
    }
    let mut out = vec![0.0_f32; rows];
    for (r, slot) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        let base = r * cols;
        for c in 0..cols {
            let w_val = fp8_e4m3_to_f32(w_fp8[base + c]) * scale_w;
            if !w_val.is_finite() || !x[c].is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "cuda_fp8_e4m3_scaled_gemv_f32_host_reference",
                    "non-finite FP8 weight or activation rejected",
                ));
            }
            acc += f64::from(w_val) * f64::from(x[c]);
        }
        *slot = acc as f32;
    }
    Ok(out)
}

/// Device-execution entry point for SM89+ `FP8 E4M3` scaled GEMV (`A4-C3`): validates SM89+
/// capability & shapes and fails closed with [`QuantErrorCode::KernelUnsupported`] when no live
/// CUDA GPU context is bound (never silently executes a CPU loop masquerading as a CUDA kernel!).
pub fn cuda_fp8_e4m3_scaled_gemv_f32(
    profile: &CudaDeviceProfile,
    w_fp8: &[u8],
    scale_w: f32,
    x: &[f32],
    rows: usize,
    cols: usize,
) -> CoreResult<Vec<f32>> {
    let _ = select_cuda_quant_kernel(profile, None, true)?;
    if w_fp8.len() != rows.saturating_mul(cols) || x.len() != cols || !scale_w.is_finite() {
        return Err(CoreError::InvalidLayout(
            "cuda_fp8_e4m3_scaled_gemv_f32 shape or scale mismatch",
        ));
    }
    Err(CoreError::quant(
        QuantErrorCode::KernelUnsupported,
        "cuda_fp8_e4m3_scaled_gemv_f32",
        "no live CUDA GPU stream/driver bound; use cuda_fp8_e4m3_scaled_gemv_f32_host_reference for explicit CPU reference verification",
    ))
}

/// Validates and routes an NVFP4 wire format string (`ggml.nvfp4.g64_ue4m3_v1` vs
/// `tv.nvfp4.g16_e4m3_global_v1`) against the target GPU SM capability (`Q51` / D05).
pub fn select_cuda_nvfp4_kernel_by_format_id(
    profile: &CudaDeviceProfile,
    format_id: &str,
    group_size: u32,
    use_tcgen05: bool,
) -> CoreResult<CudaQuantDispatchDecision> {
    let wire_format = Nvfp4WireFormat::parse_format_id(format_id)?;
    let target = if use_tcgen05 {
        Nvfp4ExecutionTarget::Tcgen05Native
    } else {
        Nvfp4ExecutionTarget::SoftwareUnpackFp16
    };
    select_cuda_quant_dispatch(
        profile,
        CudaQuantDispatchRequest::Nvfp4 {
            wire_format,
            group_size,
            target,
        },
    )
}

/// Validates Volta SM70 compatibility for `QuantFormat` or native precision flags (`Q29`).
pub fn assert_sm_supports_native_precision(
    profile: &CudaDeviceProfile,
    require_bf16: bool,
    require_fp8: bool,
    require_tcgen05_nvfp4: bool,
) -> CoreResult<()> {
    if require_bf16 && (profile.sm < SmVersion::AMPERE_SM80 || !profile.has_native_bf16) {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "assert_sm_supports_native_precision",
            format!("native BF16 refused on {}", profile.sm.sm_arch_tag()),
        ));
    }
    if require_fp8 && (profile.sm < SmVersion::ADA_SM89 || !profile.has_native_fp8) {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "assert_sm_supports_native_precision",
            format!("native FP8 refused on {}", profile.sm.sm_arch_tag()),
        ));
    }
    if require_tcgen05_nvfp4
        && (profile.sm < SmVersion::BLACKWELL_SM100 || !profile.has_native_nvfp4)
    {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "assert_sm_supports_native_precision",
            format!(
                "native tcgen05 NVFP4 refused on {}",
                profile.sm.sm_arch_tag()
            ),
        ));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_dtype::f32_to_fp8_e4m3;
    use tensvode_core_types::DeviceId;
    use tensvode_cuda_device::{CUDA_ERROR_NOT_READY, CUDA_SUCCESS, SmVersion};

    #[test]
    fn gates_fp8_on_sm89_plus_and_routes_marlin_vs_volta_dp4a() {
        let v100 = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::VOLTA_SM70, 32);
        let a100 = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::AMPERE_SM80, 80);
        let h100 = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::HOPPER_SM90, 80);

        assert_eq!(
            select_cuda_quant_kernel(&v100, Some(QuantFormat::Q4K), false).unwrap(),
            CudaQuantKernelFamily::VoltaDp4aDequantGemv
        );
        assert_eq!(
            select_cuda_quant_kernel(&a100, Some(QuantFormat::Q4K), false).unwrap(),
            CudaQuantKernelFamily::AmpereMarlin4BitMma
        );
        assert!(select_cuda_quant_kernel(&a100, None, true).is_err());

        let w_fp8 = vec![f32_to_fp8_e4m3(1.5); 8];
        let x = vec![2.0_f32; 4];
        // Live CUDA dispatch fails closed when no GPU context is bound (A4-C3).
        assert_eq!(
            cuda_fp8_e4m3_scaled_gemv_f32(&h100, &w_fp8, 0.5, &x, 2, 4)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::KernelUnsupported)
        );
        let y = cuda_fp8_e4m3_scaled_gemv_f32_host_reference(&h100, &w_fp8, 0.5, &x, 2, 4).unwrap();
        assert_eq!(y, vec![6.0, 6.0]);
    }

    #[test]
    fn t_q29_pos() {
        let v100 = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::VOLTA_SM70, 32);
        let a100 = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::AMPERE_SM80, 80);
        let l40s = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::ADA_SM89, 48);
        let h100 = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::HOPPER_SM90, 80);

        assert_sm_supports_native_precision(&v100, false, false, false).unwrap();
        assert_sm_supports_native_precision(&a100, true, false, false).unwrap();
        assert_sm_supports_native_precision(&l40s, true, true, false).unwrap();
        validate_hopper_tma_alignment(&h100, 0x2000_0080, 128).unwrap();

        let mut leases = CudaEventLeaseTracker::new();
        leases.register_buffer(11, 32_768).unwrap();
        let _h = leases.pin_buffer_until_event(11, 0xAA01, 2).unwrap();
        assert!(
            !leases
                .poll_event_query(0xAA01, CUDA_ERROR_NOT_READY)
                .unwrap()
        );
        assert!(leases.poll_event_query(0xAA01, CUDA_SUCCESS).unwrap());
        assert_eq!(leases.try_reclaim_buffer(11).unwrap(), 32_768);
    }

    #[test]
    fn t_q29_neg() {
        let v100 = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::VOLTA_SM70, 32);
        assert_eq!(
            assert_sm_supports_native_precision(&v100, true, false, false)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::KernelUnsupported)
        );
        assert_eq!(
            select_cuda_quant_kernel(&v100, None, true)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::KernelUnsupported)
        );

        let mut leases = CudaEventLeaseTracker::new();
        leases.register_buffer(12, 16_384).unwrap();
        let _h = leases.pin_buffer_until_event(12, 0xAA02, 2).unwrap();
        assert_eq!(
            leases.try_reclaim_buffer(12).unwrap_err().quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
    }

    #[test]
    fn t_q51_pos() {
        let b200 =
            CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::BLACKWELL_SM100, 192);
        let rtx5090 =
            CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::BLACKWELL_SM120, 32);
        for gpu in [&b200, &rtx5090] {
            let tc =
                select_cuda_nvfp4_kernel_by_format_id(gpu, FORMAT_TV_NVFP4_G16_BLACKWELL, 16, true)
                    .unwrap();
            assert_eq!(tc.kernel_symbol, "tv_cuda_sm100_gemm_nvfp4_tc");
            let ggml = select_cuda_nvfp4_kernel_by_format_id(gpu, FORMAT_GGML_NVFP4_G64, 64, false)
                .unwrap();
            assert_eq!(ggml.kernel_symbol, "tv_cuda_ggml_nvfp4_g64_gemv");
        }
    }

    #[test]
    fn t_q51_neg() {
        let h100 = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::HOPPER_SM90, 80);
        let b200 =
            CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::BLACKWELL_SM100, 192);

        // G=64 GGML NVFP4 into tcgen05 on SM100 -> DomainMismatch (54).
        let err_mix = select_cuda_nvfp4_kernel_by_format_id(&b200, FORMAT_GGML_NVFP4_G64, 64, true)
            .unwrap_err();
        assert_eq!(err_mix.quant_code(), Some(QuantErrorCode::DomainMismatch));
        assert_eq!(err_mix.cli_exit_code(), 54);

        // tcgen05 on SM90 (< SM100) -> KernelUnsupported (60).
        let err_sm =
            select_cuda_nvfp4_kernel_by_format_id(&h100, FORMAT_TV_NVFP4_G16_BLACKWELL, 16, true)
                .unwrap_err();
        assert_eq!(err_sm.quant_code(), Some(QuantErrorCode::KernelUnsupported));
        assert_eq!(err_sm.cli_exit_code(), 60);
    }

    #[test]
    fn t_q75_cuda_pos() {
        let v100 = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::VOLTA_SM70, 32);
        verify_cuda_ih4_zero_shared_lut(CUDA_DS_IH4_SWAR_GEMV_SOURCE).unwrap();
        verify_cuda_pair_u16_index(CUDA_DS_PAIR_GEMV_SOURCE).unwrap();
        for b4 in [2_u8, 4, 6, 8, 10, 12, 14, 16, 18] {
            let dec = select_cuda_quant_dispatch(
                &v100,
                CudaQuantDispatchRequest::Ih4Swar { bits_per_4: b4 },
            )
            .unwrap();
            assert_eq!(dec.kernel_symbol, "tv_cuda_ds_ih4_swar_gemv");
        }
        let pair_b9 = select_cuda_quant_dispatch(
            &v100,
            CudaQuantDispatchRequest::OutPair {
                bits_per_pair: 9,
                index_bit_width: 16,
            },
        )
        .unwrap();
        assert_eq!(pair_b9.pair_tier, Some(CudaPairExecutionTier::DeviceTile));
    }

    #[test]
    fn t_q75_cuda_neg() {
        let v100 = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::VOLTA_SM70, 32);
        assert_eq!(
            select_cuda_quant_dispatch(
                &v100,
                CudaQuantDispatchRequest::OutPair {
                    bits_per_pair: 9,
                    index_bit_width: 8,
                }
            )
            .unwrap_err()
            .quant_code(),
            Some(QuantErrorCode::CodebookInvalid)
        );
        assert_eq!(
            select_cuda_quant_dispatch(&v100, CudaQuantDispatchRequest::Ih4Swar { bits_per_4: 3 })
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::UnknownFormat)
        );
    }
}

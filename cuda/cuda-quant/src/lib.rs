//! `tensvode-cuda-quant` — Marlin / AWQ / GGUF `dp4a` INT8/4-bit and SM89+ `FP8E4M3` fused
//! dequantization GEMV/GEMM kernel selector & host verifier.

use tensvode_core_dtype::{QuantFormat, fp8_e4m3_to_f32};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_device::CudaDeviceProfile;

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
            return Err(CoreError::Unsupported(
                "native FP8 Tensor Core GEMM requires Ada (SM89) or Hopper (SM90+)",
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

/// Executes per-tensor-scaled `FP8 E4M3` fused GEMV `y[rows] = (scale_w * W_fp8[rows, cols]) * x[cols]` on SM89+ profiles.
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
    let mut out = vec![0.0_f32; rows];
    for (r, slot) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        let base = r * cols;
        for c in 0..cols {
            let w_val = fp8_e4m3_to_f32(w_fp8[base + c]) * scale_w;
            acc += f64::from(w_val) * f64::from(x[c]);
        }
        *slot = acc as f32;
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_dtype::f32_to_fp8_e4m3;
    use tensvode_core_types::DeviceId;
    use tensvode_cuda_device::SmVersion;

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
        let y = cuda_fp8_e4m3_scaled_gemv_f32(&h100, &w_fp8, 0.5, &x, 2, 4).unwrap();
        assert_eq!(y, vec![6.0, 6.0]);
    }
}

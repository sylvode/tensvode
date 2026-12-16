//! `tensvode-backend-rocm` — Zero-SDK AMD ROCm / HIP compute backend supporting AMD discrete GPUs
//! (RDNA 3, RDNA 4, CDNA 2, CDNA 3, CDNA 4) and unified-memory Ryzen AI Max+ (Strix Halo) APUs.
//! Dynamically binds `libamdhip64.so` (or `TV_ROCM_HIP_LIB`) at runtime via `DynamicHipDriver`,
//! returning `CoreError::Unsupported` cleanly on driverless hosts while supporting CI simulation
//! and live C11 `dlopen` ABI verification.

pub mod hip_ffi;
pub mod quant_subset;
pub mod rocm_kernels;

pub use hip_ffi::{
    DynamicHipDriver, HIP_HOST_MALLOC_COHERENT, HIP_HOST_MALLOC_DEFAULT, HIP_HOST_MALLOC_MAPPED,
    HIP_MEMCPY_DEVICE_TO_DEVICE, HIP_MEMCPY_DEVICE_TO_HOST, HIP_MEMCPY_HOST_TO_DEVICE,
    HIP_MEMCPY_HOST_TO_HOST, HIP_SUCCESS,
};
pub use quant_subset::{
    HipEventReceipt, RocmQuantGateReport, RocmQuantSubsetDispatcher, RocmQuantSubsetOutcome,
};
pub use rocm_kernels::{
    HIP_FUSED_RMSNORM_SWIGLU_KERNEL, HIP_GATED_DELTANET_KERNEL,
    HIP_PAGED_FLASH_ATTENTION_SWA1024_KERNEL, HIP_Q4_NVFP4_GEMV_KERNEL,
    HIP_STRIX_HALO_ZERO_COPY_UNIFIED_KERNEL, ROCM_DEFAULT_LDS_BYTES, ROCM_SWA_RING_WINDOW,
    RocmKernelDescriptor, RocmKernelKind, RocmLaunchPlan, RocmMatrixInstruction,
    StrixHaloDispatchDecision, all_rocm_kernels, plan_fused_rmsnorm_swiglu, plan_gated_deltanet,
    plan_paged_flash_attention_swa, plan_q4_nvfp4_gemv, plan_strix_halo_unified_dispatch,
    validate_hip_kernel_source,
};

use std::path::Path;
use std::sync::Arc;
use tensvode_backend_core::{ComputeBackend, ExecutionContext, LogicalOpKind};
use tensvode_backend_device::{
    BackendKind, CapabilityMaturityTier, DeviceDescriptor, OrthogonalCapabilityAxes,
};
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{ByteSize, DeviceId};

/// AMD GPU and unified-memory APU ISA classification for ROCm / HIP dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RocmArchProfile {
    /// AMD RDNA 4 discrete GPU (`Radeon RX 9070 XT / 9070`, Wave32, WMMA FP16/BF16/FP8/INT8, 16 GB GDDR6).
    Rdna4Gfx1201,
    /// AMD RDNA 3.5 Unified-Memory APU (`Ryzen AI Max+ 395 / Radeon 8060S`, 40 CU, up to 128 GB
    /// unified LPDDR5X / 96 GB GPU VRAM, Wave32 WMMA, zero-copy unified memory + Zen 5 AVX-512 synergy).
    StrixHaloGfx1151,
    /// AMD RDNA 3 discrete GPU (`Radeon RX 7900 XTX`, 24 GB GDDR6, Wave32 WMMA).
    Rdna3Gfx1100,
    /// AMD CDNA 2 datacenter GPU (`Instinct MI250X / MI210`, HBM2e, Wave64 MFMA).
    Cdna2Gfx90a,
    /// AMD CDNA 3 datacenter GPU (`Instinct MI300X / MI325X`, 192-256 GB HBM3/HBM3e, 5.3 TB/s, Wave64 FP8 MFMA).
    Cdna3Gfx942,
    /// AMD CDNA 4 datacenter GPU (`Instinct MI350X / MI355X`, 288 GB HBM3e, Native FP4/FP6/FP8 MFMA).
    Cdna4Gfx950,
    /// Unprobed driverless fallback profile.
    Unprobed,
}

impl RocmArchProfile {
    #[must_use]
    pub const fn wavefront_width(self) -> u32 {
        match self {
            Self::Cdna2Gfx90a | Self::Cdna3Gfx942 | Self::Cdna4Gfx950 => 64,
            Self::Rdna4Gfx1201 | Self::StrixHaloGfx1151 | Self::Rdna3Gfx1100 => 32,
            Self::Unprobed => 0,
        }
    }

    #[must_use]
    pub const fn supports_fp8_mfma(self) -> bool {
        matches!(self, Self::Cdna3Gfx942 | Self::Cdna4Gfx950)
    }

    #[must_use]
    pub const fn supports_fp8_wmma(self) -> bool {
        matches!(self, Self::Rdna4Gfx1201)
    }

    #[must_use]
    pub const fn supports_native_fp4_fp6_mfma(self) -> bool {
        matches!(self, Self::Cdna4Gfx950)
    }

    #[must_use]
    pub const fn supports_wmma(self) -> bool {
        matches!(
            self,
            Self::Rdna4Gfx1201 | Self::StrixHaloGfx1151 | Self::Rdna3Gfx1100
        )
    }

    #[must_use]
    pub const fn supports_mfma(self) -> bool {
        matches!(
            self,
            Self::Cdna2Gfx90a | Self::Cdna3Gfx942 | Self::Cdna4Gfx950
        )
    }

    #[must_use]
    pub const fn is_unified_memory_apu(self) -> bool {
        matches!(self, Self::StrixHaloGfx1151)
    }

    #[must_use]
    pub const fn supports_zen5_avx512_synergy(self) -> bool {
        matches!(self, Self::StrixHaloGfx1151)
    }

    #[must_use]
    pub const fn compute_unit_count(self) -> u32 {
        match self {
            Self::Rdna4Gfx1201 => 64,
            Self::StrixHaloGfx1151 => 40,
            Self::Rdna3Gfx1100 => 96,
            Self::Cdna2Gfx90a => 110,
            Self::Cdna3Gfx942 => 304,
            Self::Cdna4Gfx950 => 256,
            Self::Unprobed => 0,
        }
    }

    #[must_use]
    pub const fn default_vram_gib(self) -> usize {
        match self {
            Self::Rdna4Gfx1201 => 16,
            Self::StrixHaloGfx1151 => 96,
            Self::Rdna3Gfx1100 => 24,
            Self::Cdna2Gfx90a => 64,
            Self::Cdna3Gfx942 => 192,
            Self::Cdna4Gfx950 => 288,
            Self::Unprobed => 0,
        }
    }

    #[must_use]
    pub const fn max_unified_system_memory_gib(self) -> Option<usize> {
        match self {
            Self::StrixHaloGfx1151 => Some(128),
            _ => None,
        }
    }

    #[must_use]
    pub const fn peak_bandwidth_gb_s(self) -> u32 {
        match self {
            Self::Rdna4Gfx1201 => 640,
            Self::StrixHaloGfx1151 => 256,
            Self::Rdna3Gfx1100 => 960,
            Self::Cdna2Gfx90a => 3200,
            Self::Cdna3Gfx942 => 5300,
            Self::Cdna4Gfx950 => 8000,
            Self::Unprobed => 0,
        }
    }

    #[must_use]
    pub const fn arch_tag(self) -> &'static str {
        match self {
            Self::Rdna4Gfx1201 => "gfx1201",
            Self::StrixHaloGfx1151 => "gfx1151",
            Self::Rdna3Gfx1100 => "gfx1100",
            Self::Cdna2Gfx90a => "gfx90a",
            Self::Cdna3Gfx942 => "gfx942",
            Self::Cdna4Gfx950 => "gfx950",
            Self::Unprobed => "hip-reserved",
        }
    }

    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Rdna4Gfx1201 => "AMD Radeon RX 9070 XT (RDNA 4 gfx1201)",
            Self::StrixHaloGfx1151 => "AMD Ryzen AI Max+ 395 / Radeon 8060S (Strix Halo gfx1151)",
            Self::Rdna3Gfx1100 => "AMD Radeon RX 7900 XTX (RDNA 3 gfx1100)",
            Self::Cdna2Gfx90a => "AMD Instinct MI250X (CDNA 2 gfx90a)",
            Self::Cdna3Gfx942 => "AMD Instinct MI300X / MI325X (CDNA 3 gfx942)",
            Self::Cdna4Gfx950 => "AMD Instinct MI350X / MI355X (CDNA 4 gfx950)",
            Self::Unprobed => "AMD ROCm HIP Reserved Backend",
        }
    }

    #[must_use]
    pub fn supported_dtypes(self) -> Vec<DType> {
        match self {
            Self::Rdna4Gfx1201 | Self::Cdna3Gfx942 | Self::Cdna4Gfx950 => vec![
                DType::FP32,
                DType::FP16,
                DType::BF16,
                DType::FP8E4M3,
                DType::FP8E5M2,
                DType::INT8,
                DType::INT32,
            ],
            Self::StrixHaloGfx1151 | Self::Rdna3Gfx1100 | Self::Cdna2Gfx90a => vec![
                DType::FP32,
                DType::FP16,
                DType::BF16,
                DType::INT8,
                DType::INT32,
            ],
            Self::Unprobed => Vec::new(),
        }
    }

    /// Classifies a HIP device name string into a known `RocmArchProfile`.
    #[must_use]
    pub fn from_device_name(name: &str) -> Self {
        let lower = name.to_ascii_lowercase();
        if lower.contains("gfx1201") || lower.contains("9070") {
            Self::Rdna4Gfx1201
        } else if lower.contains("gfx1151")
            || lower.contains("8060s")
            || lower.contains("strix halo")
            || lower.contains("ai max")
        {
            Self::StrixHaloGfx1151
        } else if lower.contains("gfx1100") || lower.contains("7900") {
            Self::Rdna3Gfx1100
        } else if lower.contains("gfx950") || lower.contains("mi350") || lower.contains("mi355") {
            Self::Cdna4Gfx950
        } else if lower.contains("gfx942") || lower.contains("mi300") || lower.contains("mi325") {
            Self::Cdna3Gfx942
        } else if lower.contains("gfx90a") || lower.contains("mi250") || lower.contains("mi210") {
            Self::Cdna2Gfx90a
        } else {
            Self::Unprobed
        }
    }

    #[must_use]
    pub fn build_descriptor(
        self,
        id: DeviceId,
        name_override: Option<String>,
        vram_bytes_override: Option<usize>,
    ) -> DeviceDescriptor {
        let total_bytes = vram_bytes_override
            .unwrap_or_else(|| self.default_vram_gib().saturating_mul(1_usize << 30));
        DeviceDescriptor {
            id,
            generation: 1,
            kind: BackendKind::Rocm,
            name: name_override.unwrap_or_else(|| self.canonical_name().to_string()),
            arch_tag: self.arch_tag().to_string(),
            unified_memory: self.is_unified_memory_apu(),
            total_memory: ByteSize(total_bytes),
            warp_or_simd_width: self.wavefront_width(),
            supported_dtypes: self.supported_dtypes(),
        }
    }
}

/// Host-side ROCm / HIP runtime availability snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RocmRuntimeProbe {
    pub hip_lib_found: bool,
    pub kfd_device_present: bool,
    pub env_override_path: Option<String>,
}

impl RocmRuntimeProbe {
    #[must_use]
    pub const fn is_runtime_ready(&self) -> bool {
        self.hip_lib_found && (self.kfd_device_present || self.env_override_path.is_some())
    }
}

/// Probes host filesystem and environment for an AMD ROCm / HIP runtime without panicking.
#[must_use]
pub fn probe_host_rocm_runtime() -> RocmRuntimeProbe {
    let env_override_path = std::env::var("TV_ROCM_HIP_LIB")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let env_exists = env_override_path
        .as_deref()
        .is_some_and(|p| Path::new(p).exists());
    let std_lib_exists = Path::new("/opt/rocm/lib/libamdhip64.so").exists()
        || Path::new("/opt/rocm/hip/lib/libamdhip64.so").exists();
    let kfd_device_present = Path::new("/dev/kfd").exists();

    RocmRuntimeProbe {
        hip_lib_found: env_exists || std_lib_exists,
        kfd_device_present,
        env_override_path,
    }
}

/// Full AMD ROCm / HIP `ComputeBackend` handle supporting live `DynamicHipDriver` execution,
/// Strix Halo unified-memory zero-copy dispatch, CI simulation mode, and driverless fallback.
#[derive(Clone, Debug)]
pub struct RocmBackendHandle {
    desc: DeviceDescriptor,
    axes: OrthogonalCapabilityAxes,
    profile: RocmArchProfile,
    device_ordinal: u16,
    driver: Option<Arc<DynamicHipDriver>>,
    allow_host_simulation: bool,
}

impl Default for RocmBackendHandle {
    fn default() -> Self {
        Self::new_auto()
    }
}

impl RocmBackendHandle {
    /// Probes `DynamicHipDriver::open_system_or_env()` at runtime with zero compile-time ROCm SDK.
    #[must_use]
    pub fn new_auto() -> Self {
        #[cfg(unix)]
        if let Ok(drv) = DynamicHipDriver::open_system_or_env()
            && let Ok(handle) = Self::try_from_dynamic_driver(Arc::new(drv), 0)
        {
            return handle;
        }
        Self::new_driverless(DeviceId(0))
    }

    /// Creates a driverless non-executable ROCm handle reporting `Compilable` maturity.
    #[must_use]
    pub fn new_driverless(id: DeviceId) -> Self {
        let profile = RocmArchProfile::Unprobed;
        Self {
            desc: profile.build_descriptor(id, None, Some(0)),
            axes: OrthogonalCapabilityAxes {
                compile_feature_enabled: false,
                runtime_driver_ready: false,
                calibration_cache_valid: false,
                maturity_tier: CapabilityMaturityTier::Compilable,
            },
            profile,
            device_ordinal: id.0,
            driver: None,
            allow_host_simulation: false,
        }
    }

    /// Binds `RocmBackendHandle` directly to a live `DynamicHipDriver` and HIP device ordinal.
    #[cfg(unix)]
    pub fn try_from_dynamic_driver(
        driver: Arc<DynamicHipDriver>,
        ordinal: usize,
    ) -> CoreResult<Self> {
        let count = driver.device_count()? as usize;
        if ordinal >= count {
            return Err(CoreError::Unsupported(
                "requested AMD ROCm HIP device ordinal out of range",
            ));
        }
        let ord_u16 = u16::try_from(ordinal)
            .map_err(|_| CoreError::InvalidLayout("HIP device ordinal exceeds u16"))?;
        driver.set_device(ord_u16)?;
        let raw_name = driver.device_name(ord_u16)?;
        let profile = RocmArchProfile::from_device_name(&raw_name);
        let vram_override = driver.mem_info(ord_u16).ok().map(|(_, total)| total);
        let desc = profile.build_descriptor(DeviceId(ord_u16), Some(raw_name), vram_override);

        Ok(Self {
            desc,
            axes: OrthogonalCapabilityAxes {
                compile_feature_enabled: true,
                runtime_driver_ready: true,
                calibration_cache_valid: true,
                maturity_tier: CapabilityMaturityTier::HardwareMeasured,
            },
            profile,
            device_ordinal: ord_u16,
            driver: Some(driver),
            allow_host_simulation: false,
        })
    }

    /// Instantiates a specific `RocmArchProfile` in deterministic host-simulated CI mode.
    #[must_use]
    pub fn new_simulated_for_ci(
        id: DeviceId,
        profile: RocmArchProfile,
        vram_gib_override: Option<usize>,
    ) -> Self {
        let vram_bytes = vram_gib_override.map(|gib| gib.saturating_mul(1_usize << 30));
        Self {
            desc: profile.build_descriptor(id, None, vram_bytes),
            axes: OrthogonalCapabilityAxes {
                compile_feature_enabled: true,
                runtime_driver_ready: true,
                calibration_cache_valid: true,
                maturity_tier: CapabilityMaturityTier::CorrectnessVerified,
            },
            profile,
            device_ordinal: id.0,
            driver: None,
            allow_host_simulation: true,
        }
    }

    #[must_use]
    pub const fn capability_axes(&self) -> &OrthogonalCapabilityAxes {
        &self.axes
    }

    #[must_use]
    pub const fn capabilities(&self) -> &OrthogonalCapabilityAxes {
        &self.axes
    }

    #[must_use]
    pub const fn arch_profile(&self) -> RocmArchProfile {
        self.profile
    }

    #[must_use]
    pub const fn is_unified_zero_copy(&self) -> bool {
        self.profile.is_unified_memory_apu()
    }
}

fn validate_matmul_dims(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> CoreResult<()> {
    if m == 0 || k == 0 || n == 0 {
        return Err(CoreError::InvalidLayout(
            "matmul dimensions m, k, n must be non-zero",
        ));
    }
    let expected_a = m
        .checked_mul(k)
        .ok_or(CoreError::InvalidLayout("matmul m*k overflow"))?;
    let expected_b = k
        .checked_mul(n)
        .ok_or(CoreError::InvalidLayout("matmul k*n overflow"))?;
    if a.len() != expected_a || b.len() != expected_b {
        return Err(CoreError::InvalidLayout(
            "matmul input slice lengths do not match (m, k) and (k, n)",
        ));
    }
    Ok(())
}

fn validate_rmsnorm_dims(x: &[f32], weight: &[f32], hidden: usize) -> CoreResult<()> {
    if hidden == 0 || x.is_empty() || !x.len().is_multiple_of(hidden) || weight.len() != hidden {
        return Err(CoreError::InvalidLayout(
            "rmsnorm input/weight dimensions are invalid",
        ));
    }
    Ok(())
}

fn host_sim_matmul_f32(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0_f64;
            for p in 0..k {
                acc += f64::from(a[row * k + p]) * f64::from(b[p * n + col]);
            }
            out[row * n + col] = acc as f32;
        }
    }
    out
}

fn host_sim_rmsnorm_f32(x: &[f32], weight: &[f32], eps: f32, hidden: usize) -> Vec<f32> {
    let rows = x.len() / hidden;
    let mut out = vec![0.0_f32; x.len()];
    for r in 0..rows {
        let base = r * hidden;
        let row_in = &x[base..base + hidden];
        let mut sum_sq = 0.0_f64;
        for &v in row_in {
            sum_sq += f64::from(v) * f64::from(v);
        }
        let inv_rms = 1.0_f64 / (sum_sq / (hidden as f64) + f64::from(eps)).sqrt();
        for c in 0..hidden {
            out[base + c] = (f64::from(row_in[c]) * inv_rms * f64::from(weight[c])) as f32;
        }
    }
    out
}

impl ComputeBackend for RocmBackendHandle {
    fn descriptor(&self) -> &DeviceDescriptor {
        &self.desc
    }

    fn supports_op(&self, op: LogicalOpKind, dtype: DType, _backward: bool) -> bool {
        if !self.axes.is_executable() {
            return false;
        }
        let op_ok = matches!(
            op,
            LogicalOpKind::MatMul
                | LogicalOpKind::RmsNorm
                | LogicalOpKind::RoPE
                | LogicalOpKind::SwiGLU
                | LogicalOpKind::Attention
                | LogicalOpKind::LinearRecurrentScan
                | LogicalOpKind::ElementwiseAdd
        );
        op_ok && self.desc.supports_dtype(dtype)
    }

    fn matmul_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        if !self.axes.is_executable() {
            return Err(CoreError::Unsupported(
                "AMD ROCm backend is compiled in zero-SDK isolation mode without libamdhip64",
            ));
        }
        validate_matmul_dims(a, b, m, k, n)?;
        ctx.notify_op(LogicalOpKind::MatMul, &[1, 2], 3)?;

        #[cfg(unix)]
        if let Some(drv) = &self.driver {
            return drv.run_matmul_f32(
                self.device_ordinal,
                a,
                b,
                m,
                k,
                n,
                self.is_unified_zero_copy(),
            );
        }

        if self.allow_host_simulation {
            return Ok(host_sim_matmul_f32(a, b, m, k, n));
        }

        Err(CoreError::Unsupported(
            "AMD ROCm backend has no live libamdhip64 driver bound",
        ))
    }

    fn rmsnorm_f32(
        &self,
        x: &[f32],
        weight: &[f32],
        eps: f32,
        hidden: usize,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        if !self.axes.is_executable() {
            return Err(CoreError::Unsupported(
                "AMD ROCm backend is compiled in zero-SDK isolation mode without libamdhip64",
            ));
        }
        validate_rmsnorm_dims(x, weight, hidden)?;
        ctx.notify_op(LogicalOpKind::RmsNorm, &[1, 2], 3)?;

        #[cfg(unix)]
        if let Some(drv) = &self.driver {
            return drv.run_rmsnorm_f32(
                self.device_ordinal,
                x,
                weight,
                eps,
                hidden,
                self.is_unified_zero_copy(),
            );
        }

        if self.allow_host_simulation {
            return Ok(host_sim_rmsnorm_f32(x, weight, eps, hidden));
        }

        Err(CoreError::Unsupported(
            "AMD ROCm backend has no live libamdhip64 driver bound",
        ))
    }
}

/// Backwards-compatible wrapper preserving the `ReservedStubBackend` API for existing callers.
#[derive(Clone, Debug)]
pub struct ReservedStubBackend {
    inner: RocmBackendHandle,
}

impl ReservedStubBackend {
    #[must_use]
    pub fn new(id: DeviceId) -> Self {
        Self {
            inner: RocmBackendHandle::new_driverless(id),
        }
    }

    #[must_use]
    pub const fn capability_axes(&self) -> &OrthogonalCapabilityAxes {
        self.inner.capability_axes()
    }

    #[must_use]
    pub const fn arch_profile(&self) -> RocmArchProfile {
        self.inner.arch_profile()
    }

    #[must_use]
    pub const fn as_rocm_handle(&self) -> &RocmBackendHandle {
        &self.inner
    }
}

impl ComputeBackend for ReservedStubBackend {
    fn descriptor(&self) -> &DeviceDescriptor {
        self.inner.descriptor()
    }

    fn supports_op(&self, op: LogicalOpKind, dtype: DType, backward: bool) -> bool {
        self.inner.supports_op(op, dtype, backward)
    }

    fn matmul_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        self.inner.matmul_f32(a, b, m, k, n, ctx)
    }

    fn rmsnorm_f32(
        &self,
        x: &[f32],
        weight: &[f32],
        eps: f32,
        hidden: usize,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        self.inner.rmsnorm_f32(x, weight, eps, hidden, ctx)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::process::Command;

    #[test]
    fn rocm_arch_profiles_cover_rdna4_strix_halo_rdna3_cdna2_cdna3_cdna4() {
        // RDNA 4 (RX 9070 XT / 9070)
        assert_eq!(RocmArchProfile::Rdna4Gfx1201.wavefront_width(), 32);
        assert!(RocmArchProfile::Rdna4Gfx1201.supports_wmma());
        assert!(RocmArchProfile::Rdna4Gfx1201.supports_fp8_wmma());
        assert_eq!(RocmArchProfile::Rdna4Gfx1201.default_vram_gib(), 16);
        assert_eq!(RocmArchProfile::Rdna4Gfx1201.arch_tag(), "gfx1201");

        // RDNA 3.5 Unified Memory APU (Ryzen AI Max+ 395 / Radeon 8060S)
        let strix = RocmArchProfile::StrixHaloGfx1151;
        assert_eq!(strix.wavefront_width(), 32);
        assert_eq!(strix.compute_unit_count(), 40);
        assert_eq!(strix.default_vram_gib(), 96);
        assert_eq!(strix.max_unified_system_memory_gib(), Some(128));
        assert!(strix.is_unified_memory_apu());
        assert!(strix.supports_zen5_avx512_synergy());
        assert!(strix.supports_wmma());

        // RDNA 3 (RX 7900 XTX)
        assert_eq!(RocmArchProfile::Rdna3Gfx1100.wavefront_width(), 32);
        assert_eq!(RocmArchProfile::Rdna3Gfx1100.default_vram_gib(), 24);

        // CDNA 3 (MI300X / MI325X)
        assert_eq!(RocmArchProfile::Cdna3Gfx942.wavefront_width(), 64);
        assert!(RocmArchProfile::Cdna3Gfx942.supports_fp8_mfma());
        assert_eq!(RocmArchProfile::Cdna3Gfx942.default_vram_gib(), 192);
        assert_eq!(RocmArchProfile::Cdna3Gfx942.peak_bandwidth_gb_s(), 5300);

        // CDNA 4 (MI350X / MI355X)
        assert_eq!(RocmArchProfile::Cdna4Gfx950.wavefront_width(), 64);
        assert!(RocmArchProfile::Cdna4Gfx950.supports_fp8_mfma());
        assert!(RocmArchProfile::Cdna4Gfx950.supports_native_fp4_fp6_mfma());
        assert_eq!(RocmArchProfile::Cdna4Gfx950.default_vram_gib(), 288);
    }

    #[test]
    fn reserved_stub_backend_backwards_compatibility() {
        let rocm = ReservedStubBackend::new(DeviceId(4));
        assert_eq!(rocm.arch_profile(), RocmArchProfile::Unprobed);
        assert!(!rocm.supports_op(LogicalOpKind::MatMul, DType::FP32, false));
        let mut ctx = ExecutionContext::eager();
        assert!(matches!(
            rocm.rmsnorm_f32(&[1.0], &[1.0], 1e-5, 1, &mut ctx),
            Err(CoreError::Unsupported(_))
        ));
    }

    #[test]
    fn kernel_templates_and_launch_planners_validate_cleanly() {
        let kernels = all_rocm_kernels();
        assert_eq!(kernels.len(), 5);
        for desc in kernels {
            assert!(
                validate_hip_kernel_source(desc),
                "HIP kernel template failed validation: {}",
                desc.entry_name
            );
        }

        let gemv_cdna4 = plan_q4_nvfp4_gemv(RocmArchProfile::Cdna4Gfx950, 4096, 4096, 1).unwrap();
        assert_eq!(gemv_cdna4.wavefront_width, 64);
        assert_eq!(
            gemv_cdna4.matrix_isa,
            RocmMatrixInstruction::MfmaFp4Fp6Wave64
        );
        assert!(!gemv_cdna4.zero_copy_unified);

        let attn_strix =
            plan_paged_flash_attention_swa(RocmArchProfile::StrixHaloGfx1151, 32, 4096, 128, 16)
                .unwrap();
        assert_eq!(attn_strix.wavefront_width, 32);
        assert!(attn_strix.zero_copy_unified);
        assert_eq!(attn_strix.swa_ring_window, Some(1024));

        let rms_rdna4 = plan_fused_rmsnorm_swiglu(RocmArchProfile::Rdna4Gfx1201, 16, 4096).unwrap();
        assert_eq!(rms_rdna4.matrix_isa, RocmMatrixInstruction::WmmaFp8Wave32);

        let delta = plan_gated_deltanet(RocmArchProfile::Cdna3Gfx942, 2, 16, 64).unwrap();
        assert_eq!(delta.grid_dim, [32, 1, 1]);

        assert_eq!(
            plan_strix_halo_unified_dispatch(RocmArchProfile::StrixHaloGfx1151, 1, 512 * 1024),
            StrixHaloDispatchDecision::CpuZen5Avx512Synergy
        );
        assert_eq!(
            plan_strix_halo_unified_dispatch(
                RocmArchProfile::StrixHaloGfx1151,
                128,
                128 * 1024 * 1024
            ),
            StrixHaloDispatchDecision::HybridUnifiedSplit
        );
        assert_eq!(
            plan_strix_halo_unified_dispatch(
                RocmArchProfile::StrixHaloGfx1151,
                8,
                16 * 1024 * 1024
            ),
            StrixHaloDispatchDecision::GpuZeroCopyWmma
        );
    }

    #[test]
    fn ci_simulation_mode_executes_matmul_and_rmsnorm_across_amd_profiles() {
        let strix = RocmBackendHandle::new_simulated_for_ci(
            DeviceId(1),
            RocmArchProfile::StrixHaloGfx1151,
            Some(96),
        );
        assert!(strix.descriptor().unified_memory);
        assert!(strix.descriptor().has_tensor_or_simd_matrix());
        assert!(strix.supports_op(LogicalOpKind::MatMul, DType::BF16, false));

        let mut ctx = ExecutionContext::eager();
        let prod = strix
            .matmul_f32(
                &[1.0, 2.0, 3.0, 4.0],
                &[3.0, 1.0, 2.0, 5.0],
                2,
                2,
                2,
                &mut ctx,
            )
            .unwrap();
        assert_eq!(prod, vec![7.0, 11.0, 17.0, 23.0]);

        let normed = strix
            .rmsnorm_f32(&[3.0, 4.0], &[1.0, 1.0], 0.0, 2, &mut ctx)
            .unwrap();
        assert!((normed[0] - 0.848_528_15).abs() < 1e-4);
        assert!((normed[1] - 1.131_370_9).abs() < 1e-4);

        let mi355 = RocmBackendHandle::new_simulated_for_ci(
            DeviceId(2),
            RocmArchProfile::Cdna4Gfx950,
            None,
        );
        assert!(mi355.supports_op(LogicalOpKind::MatMul, DType::FP8E4M3, false));
        assert_eq!(mi355.descriptor().total_memory, ByteSize(288_usize << 30));
    }

    #[test]
    fn probe_host_rocm_runtime_never_panics() {
        let probe = probe_host_rocm_runtime();
        if !probe.is_runtime_ready() {
            let auto = RocmBackendHandle::new_auto();
            assert!(!auto.capabilities().is_executable());
        }
    }

    #[cfg(unix)]
    #[test]
    fn dynamic_dlopen_c11_mock_hip_driver_executes_full_abi_and_zeroize_lifecycle() {
        let c_src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("c_tests/mock_hip_driver.c");
        let ext = if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        let lib_path = std::env::temp_dir().join(format!(
            "libtv_mock_hip_driver_{}.{ext}",
            std::process::id()
        ));

        let mut cmd = Command::new("cc");
        cmd.args([
            "-shared", "-fPIC", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
        ])
        .arg(&c_src);
        if !cfg!(target_os = "macos") {
            cmd.arg("-lm");
        }
        let status = cmd.arg("-o").arg(&lib_path).status().unwrap();
        assert!(status.success(), "failed to compile mock_hip_driver.c");

        let drv = Arc::new(DynamicHipDriver::open_path(&lib_path).unwrap());
        assert_eq!(drv.device_count().unwrap(), 3);
        assert!(drv.has_matmul_kernel());
        assert!(drv.has_rmsnorm_kernel());

        // Device 0: Discrete RDNA 4 (RX 9070 XT)
        let rx9070 = RocmBackendHandle::try_from_dynamic_driver(Arc::clone(&drv), 0).unwrap();
        assert_eq!(rx9070.arch_profile(), RocmArchProfile::Rdna4Gfx1201);
        assert_eq!(rx9070.descriptor().arch_tag, "gfx1201");
        assert!(!rx9070.is_unified_zero_copy());
        assert_eq!(
            rx9070.capabilities().maturity_tier,
            CapabilityMaturityTier::HardwareMeasured
        );

        let mut ctx = ExecutionContext::eager();
        let prod = rx9070
            .matmul_f32(
                &[1.0, 2.0, 3.0, 4.0],
                &[3.0, 1.0, 2.0, 5.0],
                2,
                2,
                2,
                &mut ctx,
            )
            .unwrap();
        assert_eq!(prod, vec![7.0, 11.0, 17.0, 23.0]);

        let normed = rx9070
            .rmsnorm_f32(&[3.0, 4.0], &[1.0, 1.0], 0.0, 2, &mut ctx)
            .unwrap();
        assert!((normed[0] - 0.848_528_15).abs() < 1e-4);
        assert!((normed[1] - 1.131_370_9).abs() < 1e-4);

        // Device 1: Strix Halo RDNA 3.5 Unified-Memory APU (hipHostMalloc zero-copy path)
        let strix = RocmBackendHandle::try_from_dynamic_driver(Arc::clone(&drv), 1).unwrap();
        assert_eq!(strix.arch_profile(), RocmArchProfile::StrixHaloGfx1151);
        assert!(strix.is_unified_zero_copy());
        assert!(strix.descriptor().unified_memory);
        let strix_prod = strix
            .matmul_f32(
                &[2.0, 0.0, 0.0, 3.0],
                &[4.0, 5.0, 6.0, 7.0],
                2,
                2,
                2,
                &mut ctx,
            )
            .unwrap();
        assert_eq!(strix_prod, vec![8.0, 10.0, 18.0, 21.0]);

        // Device 2: CDNA 4 (MI355X, 288 GB HBM3e)
        let mi355 = RocmBackendHandle::try_from_dynamic_driver(Arc::clone(&drv), 2).unwrap();
        assert_eq!(mi355.arch_profile(), RocmArchProfile::Cdna4Gfx950);
        assert_eq!(mi355.descriptor().total_memory, ByteSize(288_usize << 30));

        // Explicit H2D -> hipMemset(0) zeroize -> D2H -> hipFree -> hipStreamDestroy verification
        drv.set_device(0).unwrap();
        let stream = drv.stream_create().unwrap();
        let dev_ptr = drv.malloc_device(128).unwrap();
        drv.memcpy_h2d(dev_ptr, &[0xAB_u8; 64]).unwrap();
        drv.stream_synchronize(stream).unwrap();
        drv.memset_zero(dev_ptr, 128).unwrap();
        let mut verify_zero = [0xFF_u8; 64];
        drv.memcpy_d2h(&mut verify_zero, dev_ptr).unwrap();
        assert_eq!(verify_zero, [0_u8; 64]);
        drv.free_device(dev_ptr).unwrap();
        drv.stream_destroy(stream).unwrap();

        let _ = std::fs::remove_file(&lib_path);
    }
}

//! `tensvode-backend-device` — Hardware topology, 4-state orthogonal capability matrix, and capability maturity tuples.

pub mod execution_contract;
pub mod quant_caps;
pub mod quant_subset_common;

pub use execution_contract::{
    BackendSelectionPolicy, DeviceExecutionMode, DeviceReadinessStage, ExecutionChannel,
    ExecutionContractAudit, RequestedExecutionConfig, StageDeviceProvenance, VerifiedHardwareToken,
};
pub use quant_caps::{
    FallbackPolicy, QuantKernelAuditEntry, QuantKernelQuery, QuantKernelRegistration,
    QuantKernelRegistry, QuantKernelTier, QuantMathKind, QuantPhase,
};
pub use quant_subset_common::{
    COMMON_SUBSET_FORMAT_ID, COMMON_SUBSET_GROUP_CODE_BYTES, COMMON_SUBSET_GROUP_SIZE,
    HardwareGateStatus, QuantSubsetOp, SymInt4G32SubsetMatrix, detect_software_adapter,
    require_native_hardware_pass,
};

use tensvode_core_dtype::DType;
use tensvode_core_types::{ByteSize, DeviceId};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BackendKind {
    Cpu,
    Metal,
    Cuda,
    Cann,
    Vulkan,
    Rocm,
    IntelXpu,
    Wgpu,
}

impl BackendKind {
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Metal => "metal",
            Self::Cuda => "cuda",
            Self::Cann => "cann",
            Self::Vulkan => "vulkan",
            Self::Rocm => "rocm",
            Self::IntelXpu => "intel-xpu",
            Self::Wgpu => "wgpu",
        }
    }
}

/// Four-tier capability maturity lifecycle (`Placeholder -> Compilable -> CorrectnessVerified -> HardwareMeasured`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CapabilityMaturityTier {
    Placeholder = 0,
    Compilable = 1,
    CorrectnessVerified = 2,
    HardwareMeasured = 3,
}

/// Four orthogonal runtime capability axes (never conflated into a single boolean).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrthogonalCapabilityAxes {
    pub compile_feature_enabled: bool,
    pub runtime_driver_ready: bool,
    pub calibration_cache_valid: bool,
    pub maturity_tier: CapabilityMaturityTier,
}

impl OrthogonalCapabilityAxes {
    #[must_use]
    pub const fn is_executable(&self) -> bool {
        self.compile_feature_enabled
            && self.runtime_driver_ready
            && matches!(
                self.maturity_tier,
                CapabilityMaturityTier::CorrectnessVerified
                    | CapabilityMaturityTier::HardwareMeasured
            )
    }
}

/// Minimum capability registration tuple describing backend readiness and scope.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapabilityRegistrationEntry {
    pub crate_name: &'static str,
    pub target_triple_and_hw: String,
    pub driver_os_toolchain: String,
    pub model_and_task: String,
    pub ops_and_dtypes: String,
    pub enabled_features: String,
    pub git_sha_and_artifact_sha256: String,
    pub repro_command: String,
    pub metrics_and_report_path: String,
    pub axes: OrthogonalCapabilityAxes,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceDescriptor {
    pub id: DeviceId,
    pub generation: u32,
    pub kind: BackendKind,
    pub name: String,
    pub arch_tag: String,
    pub unified_memory: bool,
    pub total_memory: ByteSize,
    pub warp_or_simd_width: u32,
    pub supported_dtypes: Vec<DType>,
}

impl DeviceDescriptor {
    #[must_use]
    pub fn supports_dtype(&self, dtype: DType) -> bool {
        self.supported_dtypes.contains(&dtype)
    }

    #[must_use]
    pub fn has_tensor_or_simd_matrix(&self) -> bool {
        match self.kind {
            BackendKind::Cuda => self.arch_tag.starts_with("sm_") && self.warp_or_simd_width == 32,
            BackendKind::Cann => {
                self.arch_tag.starts_with("ascend") && self.warp_or_simd_width >= 16
            }
            BackendKind::Metal => self.warp_or_simd_width == 32,
            BackendKind::Rocm => self.arch_tag.starts_with("gfx") && self.warp_or_simd_width >= 32,
            BackendKind::IntelXpu => {
                (self.arch_tag.starts_with("xe2")
                    || self.arch_tag.starts_with("xe3")
                    || self.arch_tag.starts_with("xe_hpc"))
                    && self.warp_or_simd_width >= 16
            }
            BackendKind::Cpu => self.warp_or_simd_width >= 4,
            BackendKind::Vulkan | BackendKind::Wgpu => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orthogonal_axes_distinguish_compile_probe_calibration_and_verification() {
        let reserved = OrthogonalCapabilityAxes {
            compile_feature_enabled: true,
            runtime_driver_ready: false,
            calibration_cache_valid: false,
            maturity_tier: CapabilityMaturityTier::Compilable,
        };
        assert!(!reserved.is_executable());

        let verified_cpu = OrthogonalCapabilityAxes {
            compile_feature_enabled: true,
            runtime_driver_ready: true,
            calibration_cache_valid: false,
            maturity_tier: CapabilityMaturityTier::CorrectnessVerified,
        };
        assert!(verified_cpu.is_executable());
    }
}

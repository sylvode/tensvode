//! `tensvode-backend-vulkan` — Vulkan 1.3 SPIR-V reserved backend adapter.
//! Compiles with zero Vulkan SDK dependency and reports explicit 4-state orthogonal capabilities.

use tensvode_backend_core::{ComputeBackend, ExecutionContext, LogicalOpKind};
use tensvode_backend_device::{
    BackendKind, CapabilityMaturityTier, DeviceDescriptor, OrthogonalCapabilityAxes,
};
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{ByteSize, DeviceId};

/// Required Vulkan 1.3 extensions for Tensvode SPIR-V subgroup/cooperative-matrix inference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VulkanExtensionContract {
    pub timeline_semaphore: bool,
    pub subgroup_size_control: bool,
    pub cooperative_matrix_khr: bool,
    pub storage_16bit_8bit: bool,
    pub buffer_device_address: bool,
}

impl VulkanExtensionContract {
    #[must_use]
    pub const fn required_baseline() -> Self {
        Self {
            timeline_semaphore: true,
            subgroup_size_control: true,
            cooperative_matrix_khr: true,
            storage_16bit_8bit: true,
            buffer_device_address: true,
        }
    }

    #[must_use]
    pub const fn satisfies_baseline(&self) -> bool {
        self.timeline_semaphore
            && self.subgroup_size_control
            && self.storage_16bit_8bit
            && self.buffer_device_address
    }
}

pub struct ReservedStubBackend {
    desc: DeviceDescriptor,
    axes: OrthogonalCapabilityAxes,
    required_extensions: VulkanExtensionContract,
}

impl ReservedStubBackend {
    #[must_use]
    pub fn new(id: DeviceId) -> Self {
        Self {
            desc: DeviceDescriptor {
                id,
                generation: 1,
                kind: BackendKind::Vulkan,
                name: "Vulkan 1.3 SPIR-V Reserved Backend".to_string(),
                arch_tag: "spirv-1.6-reserved".to_string(),
                unified_memory: false,
                total_memory: ByteSize(0),
                warp_or_simd_width: 0,
                supported_dtypes: Vec::new(),
            },
            axes: OrthogonalCapabilityAxes {
                compile_feature_enabled: false,
                runtime_driver_ready: false,
                calibration_cache_valid: false,
                maturity_tier: CapabilityMaturityTier::Compilable,
            },
            required_extensions: VulkanExtensionContract::required_baseline(),
        }
    }

    #[must_use]
    pub const fn capability_axes(&self) -> &OrthogonalCapabilityAxes {
        &self.axes
    }

    #[must_use]
    pub const fn extension_contract(&self) -> VulkanExtensionContract {
        self.required_extensions
    }
}

impl ComputeBackend for ReservedStubBackend {
    fn descriptor(&self) -> &DeviceDescriptor {
        &self.desc
    }

    fn supports_op(&self, _op: LogicalOpKind, _dtype: DType, _backward: bool) -> bool {
        self.axes.is_executable()
    }

    fn matmul_f32(
        &self,
        _a: &[f32],
        _b: &[f32],
        _m: usize,
        _k: usize,
        _n: usize,
        _ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        Err(CoreError::Unsupported(
            "Vulkan reserved backend is compiled in zero-SDK isolation mode without active ICD driver",
        ))
    }

    fn rmsnorm_f32(
        &self,
        _x: &[f32],
        _w: &[f32],
        _eps: f32,
        _h: usize,
        _ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        Err(CoreError::Unsupported(
            "Vulkan reserved backend is compiled in zero-SDK isolation mode without active ICD driver",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vulkan_reserved_reports_non_executable_4state_and_returns_unsupported() {
        let vk = ReservedStubBackend::new(DeviceId(3));
        assert_eq!(vk.descriptor().kind, BackendKind::Vulkan);
        assert!(!vk.capability_axes().is_executable());
        assert!(vk.extension_contract().satisfies_baseline());
        let mut ctx = ExecutionContext::eager();
        assert!(matches!(
            vk.matmul_f32(&[1.0], &[1.0], 1, 1, 1, &mut ctx),
            Err(CoreError::Unsupported(_))
        ));
    }
}

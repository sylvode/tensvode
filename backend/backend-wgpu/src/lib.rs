//! `tensvode-backend-wgpu` — WebGPU WGSL reserved backend adapter.
//! Compiles with zero external `wgpu` crate/SDK dependency and enforces WebGPU storage buffer limit checks.

pub mod quant_subset;

pub use quant_subset::{
    WgpuQuantGateReport, WgpuQuantSubsetDispatcher, WgpuQuantSubsetOutcome,
    WgpuQueueCallbackReceipt,
};

use tensvode_backend_core::{ComputeBackend, ExecutionContext, LogicalOpKind};
use tensvode_backend_device::{
    BackendKind, CapabilityMaturityTier, DeviceDescriptor, OrthogonalCapabilityAxes,
};
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{ByteSize, DeviceId};

/// WebGPU compute pipeline device limits checked prior to WGSL dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WgpuDeviceLimits {
    pub max_storage_buffer_binding_size: u64,
    pub max_compute_workgroup_storage_size: u32,
    pub max_compute_invocations_per_workgroup: u32,
    pub shader_f16_enabled: bool,
    pub subgroups_enabled: bool,
}

impl Default for WgpuDeviceLimits {
    fn default() -> Self {
        Self {
            max_storage_buffer_binding_size: 128 * 1024 * 1024,
            max_compute_workgroup_storage_size: 16_384,
            max_compute_invocations_per_workgroup: 256,
            shader_f16_enabled: false,
            subgroups_enabled: false,
        }
    }
}

pub struct ReservedStubBackend {
    desc: DeviceDescriptor,
    axes: OrthogonalCapabilityAxes,
    limits: WgpuDeviceLimits,
}

impl ReservedStubBackend {
    #[must_use]
    pub fn new(id: DeviceId) -> Self {
        Self {
            desc: DeviceDescriptor {
                id,
                generation: 1,
                kind: BackendKind::Wgpu,
                name: "WebGPU WGSL Reserved Backend".to_string(),
                arch_tag: "wgsl-reserved".to_string(),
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
            limits: WgpuDeviceLimits::default(),
        }
    }

    #[must_use]
    pub const fn capability_axes(&self) -> &OrthogonalCapabilityAxes {
        &self.axes
    }

    #[must_use]
    pub const fn device_limits(&self) -> WgpuDeviceLimits {
        self.limits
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
            "WebGPU reserved backend is compiled in zero-SDK isolation mode without browser/Dawn adapter",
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
            "WebGPU reserved backend is compiled in zero-SDK isolation mode without browser/Dawn adapter",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgpu_reserved_limits_and_unsupported_error() {
        let wgpu = ReservedStubBackend::new(DeviceId(5));
        assert_eq!(
            wgpu.device_limits().max_compute_invocations_per_workgroup,
            256
        );
        assert!(!wgpu.capability_axes().is_executable());
        let mut ctx = ExecutionContext::eager();
        assert!(matches!(
            wgpu.matmul_f32(&[1.0], &[1.0], 1, 1, 1, &mut ctx),
            Err(CoreError::Unsupported(_))
        ));
    }
}

//! `tensvode-backend-vulkan` — Vulkan 1.3 SPIR-V compute backend & zero-SDK ICD adapter.
//! Compiles with zero Vulkan SDK dependency, emits & validates SPIR-V 1.6 compute modules,
//! provides `VulkanComputeBackend` (F32/Q4_K/Q2_K GEMV, RMSNorm, GQA FlashAttention) and
//! `VulkanDeviceExpertMap`, and reports explicit 4-state orthogonal capabilities.

pub mod quant_subset;
pub mod spirv_kernels;
pub mod vulkan_runtime;

pub use quant_subset::{
    VkFenceReceipt, VulkanQuantGateReport, VulkanQuantSubsetDispatcher, VulkanQuantSubsetOutcome,
};

pub use spirv_kernels::{
    SPIRV_MAGIC, SPIRV_VERSION_1_6, SpirvValidationSummary, VK_GLSL_FLASH_ATTN_DECODE,
    VK_GLSL_GEMV_F32_SUBGROUP, VK_GLSL_GEMV_Q2_K_SUBGROUP, VK_GLSL_GEMV_Q4_K_SUBGROUP,
    VK_GLSL_MOE_TOPK_Q4_K_SUBGROUP, VK_GLSL_RMSNORM_F32_SUBGROUP, VulkanKernelSpec,
    build_minimal_compute_spirv, build_vulkan_kernel_catalog, validate_spirv_words,
};
pub use vulkan_runtime::{
    ExpertSlotKey, SlotLeaseToken, VulkanComputeBackend, VulkanDeviceExpertMap, VulkanDispatchGrid,
    VulkanExecutionMode, VulkanExpertKey, VulkanIcdProbe, VulkanReadinessStages, VulkanSlotBinding,
    probe_vulkan_icd,
};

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
#[allow(clippy::unwrap_used)]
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

    #[test]
    fn vulkan_compute_backend_validates_spirv_executes_quants_attention_and_expert_map() {
        let vk = VulkanComputeBackend::new(DeviceId(4)).unwrap();
        assert_eq!(vk.descriptor().kind, BackendKind::Vulkan);
        assert_eq!(vk.kernels().len(), 6);
        for k in vk.kernels() {
            let summary = validate_spirv_words(&k.spirv_words).unwrap();
            assert_eq!(summary.version, SPIRV_VERSION_1_6);
            assert!(summary.has_shader_capability && summary.has_gl_compute_entry);
        }

        // 1) MatMul + RMSNorm via ComputeBackend
        let mut ctx = ExecutionContext::eager();
        let mm = vk
            .matmul_f32(
                &[1.0, 2.0, 3.0, 4.0],
                &[5.0, 6.0, 7.0, 8.0],
                2,
                2,
                2,
                &mut ctx,
            )
            .unwrap();
        assert!((mm[0] - 19.0).abs() < 1e-5 && (mm[3] - 50.0).abs() < 1e-5);
        let rn = vk
            .rmsnorm_f32(&[3.0, 4.0], &[1.0, 2.0], 1e-6, 2, &mut ctx)
            .unwrap();
        let inv = 1.0_f32 / ((9.0_f32 + 16.0_f32) / 2.0 + 1e-6).sqrt();
        assert!((rn[0] - 3.0 * inv).abs() < 1e-4);
        assert!((rn[1] - 8.0 * inv).abs() < 1e-4);

        // 2) Quantized Q4_K + Q2_K GEMV
        let in_dim = 256;
        let out_dim = 4;
        let x: Vec<f32> = (0..in_dim).map(|i| ((i % 7) as f32) * 0.1).collect();
        let mut q4k = vec![0_u8; out_dim * 144];
        let d_bits = tensvode_core_dtype::f32_to_f16(0.25).to_le_bytes();
        for row in q4k.as_chunks_mut::<144>().0 {
            row[0..2].copy_from_slice(&d_bits);
            row[4..8].fill(1);
            row[16..144].fill(0x21);
        }
        let (y4, g4) = vk.gemv_q4_k(&q4k, in_dim, out_dim, &x).unwrap();
        assert_eq!(y4.len(), out_dim);
        assert_eq!(g4.workgroups_x, 1);
        assert!(y4.iter().all(|v| v.is_finite() && *v > 0.0));

        let mut q2k = vec![0_u8; out_dim * 84];
        for row in q2k.as_chunks_mut::<84>().0 {
            row[0..16].fill(0x01);
            row[16..80].fill(0x55);
            row[80..82].copy_from_slice(&d_bits);
        }
        let (y2, _) = vk.gemv_q2_k(&q2k, in_dim, out_dim, &x).unwrap();
        assert!(y2.iter().all(|v| v.is_finite() && *v > 0.0));

        // 3) Online-softmax GQA attention
        let (attn, _) = vk
            .gqa_decode_attention(
                &[1.0, 0.0, 0.0, 1.0],
                &[1.0, 0.0, 0.0, 1.0],
                &[2.0, 3.0, 5.0, 7.0],
                2,
                1,
                2,
                2,
            )
            .unwrap();
        assert_eq!(attn.len(), 4);
        assert!(attn.iter().all(|v| v.is_finite()));

        // 4) VulkanDeviceExpertMap: 2 physical slots, 3 logical Q2_K experts + deferred reclaim
        let mut map = VulkanDeviceExpertMap::new(2, 10, in_dim, out_dim).unwrap();
        let k0 = VulkanExpertKey {
            layer_idx: 0,
            expert_id: 10,
            proj_tag: 0,
        };
        let k1 = VulkanExpertKey {
            layer_idx: 0,
            expert_id: 42,
            proj_tag: 0,
        };
        let k2 = VulkanExpertKey {
            layer_idx: 0,
            expert_id: 99,
            proj_tag: 0,
        };
        let b0 = map.bind_and_pin(k0, &q2k).unwrap();
        let (reclaimed_now, deferred) = map.notify_memory_pressure();
        assert_eq!(reclaimed_now, 0);
        assert_eq!(deferred, 1);
        map.retire_bindings(&[b0]);
        assert_eq!(map.resident_slot_count(), 0);
        assert_eq!(map.completed_reclaims, 1);

        let grouped = map
            .execute_grouped_top_k(&[(k0, &q2k, 0.5), (k1, &q2k, 0.3), (k2, &q2k, 0.2)], &x)
            .unwrap();
        for (a, b) in grouped.iter().zip(y2.iter()) {
            assert!((a - b).abs() < 1e-4, "grouped mismatch: {a} vs {b}");
        }
        assert!(vk.host_reference_ops() >= 5);
        assert_eq!(
            vk.gpu_queue_submissions(),
            0,
            "host reference ops must never increment GPU queue submission counters"
        );
        assert!(
            !vk.gpu_compute_ready(),
            "Vulkan GPU compute readiness must stay false until device, pipeline, queue submit, and verify succeed"
        );
        assert!(!vk.capability_axes().runtime_driver_ready);
        let stages = vk.readiness_stages();
        assert!(!stages.device_available);
        assert!(!stages.pipeline_created);
        assert!(!stages.queue_submitted);
        assert!(!stages.result_verified);
    }
}

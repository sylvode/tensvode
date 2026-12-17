//! Minimum common quantized subset dispatcher & hardware gate for Vulkan 1.3 SPIR-V (`Q31`).
//!
//! Covers symmetric INT4 `G=32` (`tv.sym_int4_v1`) W4A16 GEMV/GEMM with tail-group handling
//! and `table.gather.v1`, requires real `VkFence` queue completion receipts, automatically
//! classifies software/CPU Vulkan adapters (`SwiftShader`, `llvmpipe`, `lavapipe`, `WARP`,
//! `CPU AVX-512`, `VK_PHYSICAL_DEVICE_TYPE_CPU`) as `SIMULATED` and rejects them from native
//! `PASS`, and reports honest `BLOCKED` status when live Vulkan GPU hardware is absent.

use tensvode_backend_device::{
    BackendKind, COMMON_SUBSET_FORMAT_ID, COMMON_SUBSET_GROUP_SIZE, CapabilityMaturityTier,
    HardwareGateStatus, QuantKernelRegistration, QuantKernelTier, QuantMathKind, QuantPhase,
    QuantSubsetOp, SymInt4G32SubsetMatrix, detect_software_adapter, require_native_hardware_pass,
};
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::{OpId, builtin_format_registry};

use crate::{VulkanExtensionContract, probe_vulkan_icd};

/// Hardware queue completion receipt backed by Vulkan `VkFence` signaling (`Q31`).
///
/// Fields are private so callers cannot forge hardware completion receipts via struct literals.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VkFenceReceipt {
    queue_handle: u64,
    command_buffer_handle: u64,
    vk_fence_handle: u64,
    fence_signaled: bool,
    vk_result: i32,
    adapter_name: String,
    is_cpu_device_type: bool,
}

impl VkFenceReceipt {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_verified_fence_for_test(
        queue_handle: u64,
        command_buffer_handle: u64,
        vk_fence_handle: u64,
        fence_signaled: bool,
        vk_result: i32,
        adapter_name: impl Into<String>,
        is_cpu_device_type: bool,
    ) -> Self {
        Self {
            queue_handle,
            command_buffer_handle,
            vk_fence_handle,
            fence_signaled,
            vk_result,
            adapter_name: adapter_name.into(),
            is_cpu_device_type,
        }
    }

    #[must_use]
    pub const fn vk_fence_handle(&self) -> u64 {
        self.vk_fence_handle
    }

    #[must_use]
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Returns `true` ONLY for a real non-CPU Vulkan GPU submission whose `VkFence` signaled `VK_SUCCESS`.
    #[must_use]
    pub fn is_verified_hardware_completion(&self) -> bool {
        self.vk_result == 0
            && self.fence_signaled
            && self.queue_handle != 0
            && self.command_buffer_handle != 0
            && self.vk_fence_handle != 0
            && !self.is_cpu_device_type
            && detect_software_adapter(&self.adapter_name).is_none()
    }
}

/// Honest gate evaluation report for Vulkan 1.3 SPIR-V quantized execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanQuantGateReport {
    pub status: HardwareGateStatus,
    pub adapter_name: String,
    pub is_cpu_device_type: bool,
    pub software_adapter_marker: Option<&'static str>,
    pub extensions_ok: bool,
    pub format_id: &'static str,
    pub group_size: usize,
    pub detail: String,
}

/// Output paired with honest gate classification and optional verified `VkFence` receipt.
#[derive(Clone, Debug, PartialEq)]
pub struct VulkanQuantSubsetOutcome {
    pub status: HardwareGateStatus,
    pub op: QuantSubsetOp,
    pub values: Vec<f32>,
    pub fence_receipt: Option<VkFenceReceipt>,
}

/// Minimum common quantized subset dispatcher for Vulkan 1.3 SPIR-V (`Q31`).
#[derive(Clone, Debug)]
pub struct VulkanQuantSubsetDispatcher {
    adapter_name: String,
    is_cpu_device_type: bool,
    extensions: VulkanExtensionContract,
    live_icd_bound: bool,
    status: HardwareGateStatus,
    software_marker: Option<&'static str>,
    reason: String,
}

impl VulkanQuantSubsetDispatcher {
    /// Probes the current host for a live Vulkan ICD without synthesizing fake hardware pass.
    #[must_use]
    pub fn probe_host() -> Self {
        let probe = probe_vulkan_icd();
        if probe.loader_found && probe.detected_path.is_some() {
            // Host ICD manifests alone without physical GPU enumeration remain BLOCKED until bound.
            Self::from_adapter(
                "vulkan-unenumerated-icd",
                false,
                VulkanExtensionContract::required_baseline(),
                false,
            )
        } else {
            Self::from_adapter(
                "vulkan-no-icd",
                false,
                VulkanExtensionContract::required_baseline(),
                false,
            )
        }
    }

    /// Constructs a dispatcher from an explicitly probed Vulkan physical device description.
    #[must_use]
    pub fn from_adapter(
        adapter_name: impl Into<String>,
        is_cpu_device_type: bool,
        extensions: VulkanExtensionContract,
        live_icd_bound: bool,
    ) -> Self {
        let adapter_name = adapter_name.into();
        let software_marker = detect_software_adapter(&adapter_name).or(if is_cpu_device_type {
            Some("VK_PHYSICAL_DEVICE_TYPE_CPU")
        } else {
            None
        });
        let (status, reason) = if let Some(marker) = software_marker {
            (
                HardwareGateStatus::Simulated,
                format!("software/CPU Vulkan adapter `{marker}` detected"),
            )
        } else if !live_icd_bound || !extensions.satisfies_baseline() {
            (
                HardwareGateStatus::Blocked,
                if !live_icd_bound {
                    "live Vulkan 1.3 GPU ICD absent".to_string()
                } else {
                    "Vulkan baseline extensions (16bit/8bit storage, subgroup, BDA, timeline semaphore) missing".to_string()
                },
            )
        } else {
            (
                HardwareGateStatus::Pass,
                format!("live Vulkan 1.3 GPU `{adapter_name}` ready"),
            )
        };

        Self {
            adapter_name,
            is_cpu_device_type,
            extensions,
            live_icd_bound,
            status,
            software_marker,
            reason,
        }
    }

    #[must_use]
    pub fn gate_report(&self) -> VulkanQuantGateReport {
        VulkanQuantGateReport {
            status: self.status,
            adapter_name: self.adapter_name.clone(),
            is_cpu_device_type: self.is_cpu_device_type,
            software_adapter_marker: self.software_marker,
            extensions_ok: self.extensions.satisfies_baseline(),
            format_id: COMMON_SUBSET_FORMAT_ID,
            group_size: COMMON_SUBSET_GROUP_SIZE,
            detail: self.reason.clone(),
        }
    }

    /// Emits 4-axis `QuantKernelRegistration` entries for the Vulkan SPIR-V quantized subset.
    pub fn kernel_registrations(&self) -> CoreResult<Vec<QuantKernelRegistration>> {
        let reg = builtin_format_registry();
        let _ = reg.resolve(COMMON_SUBSET_FORMAT_ID)?;
        let is_sim = self.status == HardwareGateStatus::Simulated;
        let is_live = self.status == HardwareGateStatus::Pass && self.live_icd_bound;
        let actual_math = if is_sim {
            QuantMathKind::HostSimulation
        } else if self.extensions.cooperative_matrix_khr {
            QuantMathKind::NativeTensorCore
        } else {
            QuantMathKind::NativeSubgroupAlu
        };
        let maturity = if is_live {
            CapabilityMaturityTier::HardwareMeasured
        } else {
            CapabilityMaturityTier::Compilable
        };

        Ok([
            (
                OpId::LinearGemvV1,
                QuantPhase::Decode,
                "vulkan.sym_int4_g32.gemv",
            ),
            (
                OpId::LinearGemmV1,
                QuantPhase::Prefill,
                "vulkan.sym_int4_g32.gemm",
            ),
            (
                OpId::TableGatherV1,
                QuantPhase::Prefill,
                "vulkan.sym_int4_g32.table_gather",
            ),
        ]
        .into_iter()
        .map(|(op, phase, id)| QuantKernelRegistration {
            kernel_id: id.to_string(),
            backend: BackendKind::Vulkan,
            op,
            phase,
            arch_tag: "spirv-1.6".to_string(),
            format_id: COMMON_SUBSET_FORMAT_ID.to_string(),
            group_size: COMMON_SUBSET_GROUP_SIZE as u32,
            accum_dtype: DType::FP32,
            actual_math,
            tier: QuantKernelTier::Tier2GenericShader,
            supports_device_event: is_live,
            is_host_simulation: is_sim,
            maturity,
        })
        .collect())
    }

    /// Verifies native hardware gate and real `VkFence` completion receipt.
    pub fn verify_native_submission(
        &self,
        op: QuantSubsetOp,
        receipt: &VkFenceReceipt,
    ) -> CoreResult<VulkanQuantGateReport> {
        require_native_hardware_pass(
            "backend-vulkan",
            &self.adapter_name,
            self.status,
            &self.reason,
        )?;
        if !receipt.is_verified_hardware_completion() {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "backend-vulkan::verify_native_submission",
                format!(
                    "op {} rejected: VkFence receipt unverified (vk_result={}, signaled={}, fence={:#x}, cpu={})",
                    op.op_id().as_str(),
                    receipt.vk_result,
                    receipt.fence_signaled,
                    receipt.vk_fence_handle,
                    receipt.is_cpu_device_type
                ),
            ));
        }
        Ok(self.gate_report())
    }

    /// Executes native Vulkan symmetric INT4 `G=32` W4A16 GEMV on live Vulkan GPU hardware.
    ///
    /// Strictly refuses host CPU fallback masquerading as `HardwareGateStatus::Pass`: after
    /// checking the hardware gate and `VkFence` receipt, fails closed with
    /// [`QuantErrorCode::KernelUnsupported`] (exit 60) until a compiled SPIR-V compute pipeline
    /// is dispatched on a live Vulkan queue.
    pub fn execute_native_gemv(
        &self,
        _weights: &SymInt4G32SubsetMatrix,
        _x_f16: &[u16],
        _bias: Option<&[f32]>,
        receipt: VkFenceReceipt,
    ) -> CoreResult<VulkanQuantSubsetOutcome> {
        let _ = self.verify_native_submission(QuantSubsetOp::SymInt4G32Gemv, &receipt)?;
        Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "backend-vulkan::execute_native_gemv",
            format!(
                "native Vulkan SPIR-V compute pipeline for {} is not compiled/bound on this host; refusing host CPU reference fallback as HardwareGateStatus::Pass",
                COMMON_SUBSET_FORMAT_ID
            ),
        ))
    }

    /// Explicitly labeled `SIMULATED` functional verification for GEMV, GEMM, and `table.gather`.
    pub fn execute_simulated_gemv(
        &self,
        weights: &SymInt4G32SubsetMatrix,
        x_f16: &[u16],
        bias: Option<&[f32]>,
    ) -> CoreResult<VulkanQuantSubsetOutcome> {
        let values = weights.gemv_w4a16_reference(x_f16, bias)?;
        Ok(VulkanQuantSubsetOutcome {
            status: HardwareGateStatus::Simulated,
            op: QuantSubsetOp::SymInt4G32Gemv,
            values,
            fence_receipt: None,
        })
    }

    pub fn execute_simulated_gemm(
        &self,
        weights: &SymInt4G32SubsetMatrix,
        x_f16: &[u16],
        batch_m: usize,
        bias: Option<&[f32]>,
    ) -> CoreResult<VulkanQuantSubsetOutcome> {
        let values = weights.gemm_w4a16_reference(x_f16, batch_m, bias)?;
        Ok(VulkanQuantSubsetOutcome {
            status: HardwareGateStatus::Simulated,
            op: QuantSubsetOp::SymInt4G32Gemm,
            values,
            fence_receipt: None,
        })
    }

    pub fn execute_simulated_table_gather(
        &self,
        table: &SymInt4G32SubsetMatrix,
        indices: &[u32],
    ) -> CoreResult<VulkanQuantSubsetOutcome> {
        let values = table.table_gather_reference(indices)?;
        Ok(VulkanQuantSubsetOutcome {
            status: HardwareGateStatus::Simulated,
            op: QuantSubsetOp::SymInt4G32TableGather,
            values,
            fence_receipt: None,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_dtype::f32_to_f16;

    #[test]
    fn t_q31_pos_vulkan_subset_gemv_gemm_tail_group_table_gather_and_vk_fence() {
        let out_rows = 4;
        let in_cols = 41; // 32 + 9 tail
        let weights: Vec<f32> = (0..out_rows * in_cols)
            .map(|i| ((i as f32) * 0.17).sin() * 0.6)
            .collect();
        let mat = SymInt4G32SubsetMatrix::encode(&weights, out_rows, in_cols).unwrap();
        let x_f16: Vec<u16> = (0..in_cols)
            .map(|i| f32_to_f16(((i as f32) * 0.09).cos()))
            .collect();

        let live = VulkanQuantSubsetDispatcher::from_adapter(
            "AMD Radeon RX 7900 XTX (RADV NAVI31)",
            false,
            VulkanExtensionContract::required_baseline(),
            true,
        );
        assert_eq!(live.gate_report().status, HardwareGateStatus::Pass);
        assert_eq!(live.kernel_registrations().unwrap().len(), 3);

        let fence = VkFenceReceipt::from_verified_fence_for_test(
            0xAA01,
            0xBB02,
            0xCC03,
            true,
            0,
            "AMD Radeon RX 7900 XTX (RADV NAVI31)",
            false,
        );
        let gate_ok = live
            .verify_native_submission(QuantSubsetOp::SymInt4G32Gemv, &fence)
            .unwrap();
        assert_eq!(gate_ok.status, HardwareGateStatus::Pass);

        let native_err = live
            .execute_native_gemv(&mat, &x_f16, None, fence)
            .unwrap_err();
        assert_eq!(
            native_err.quant_code(),
            Some(QuantErrorCode::KernelUnsupported)
        );
        assert_eq!(native_err.cli_exit_code(), 60);

        let gemv = live.execute_simulated_gemv(&mat, &x_f16, None).unwrap();
        assert_eq!(gemv.status, HardwareGateStatus::Simulated);
        assert_eq!(gemv.values.len(), out_rows);

        let mut x2 = x_f16.clone();
        x2.extend_from_slice(&x_f16);
        let gemm = live.execute_simulated_gemm(&mat, &x2, 2, None).unwrap();
        assert_eq!(gemm.status, HardwareGateStatus::Simulated);
        assert_eq!(&gemm.values[..out_rows], gemv.values.as_slice());

        let gathered = live.execute_simulated_table_gather(&mat, &[3, 1]).unwrap();
        assert_eq!(gathered.values.len(), 2 * in_cols);
    }

    #[test]
    fn t_q31_neg_vulkan_rejects_lavapipe_swiftshader_llvmpipe_warp_and_blocked_host() {
        for sw in [
            "llvmpipe (LLVM 18.1.0, 256 bits)",
            "SwiftShader Device (Subzero)",
            "lavapipe",
            "WARP",
            "CPU AVX-512",
        ] {
            let disp = VulkanQuantSubsetDispatcher::from_adapter(
                sw,
                false,
                VulkanExtensionContract::required_baseline(),
                true,
            );
            assert_eq!(disp.gate_report().status, HardwareGateStatus::Simulated);
            let fence = VkFenceReceipt::from_verified_fence_for_test(1, 2, 3, true, 0, sw, false);
            let err = disp
                .verify_native_submission(QuantSubsetOp::SymInt4G32Gemv, &fence)
                .unwrap_err();
            assert_eq!(err.quant_code(), Some(QuantErrorCode::KernelUnsupported));
            assert_eq!(err.cli_exit_code(), 60);
        }

        // Absent live Vulkan GPU reports BLOCKED and rejects native PASS.
        let blocked = VulkanQuantSubsetDispatcher::probe_host();
        assert_eq!(blocked.gate_report().status, HardwareGateStatus::Blocked);

        // Unsignaled VkFence rejected even on live GPU adapter.
        let live = VulkanQuantSubsetDispatcher::from_adapter(
            "NVIDIA RTX 4090",
            false,
            VulkanExtensionContract::required_baseline(),
            true,
        );
        let bad_fence = VkFenceReceipt::from_verified_fence_for_test(
            1,
            2,
            3,
            false,
            0,
            "NVIDIA RTX 4090",
            false,
        );
        let err = live
            .verify_native_submission(QuantSubsetOp::SymInt4G32Gemv, &bad_fence)
            .unwrap_err();
        assert_eq!(err.quant_code(), Some(QuantErrorCode::KernelUnsupported));
    }
}

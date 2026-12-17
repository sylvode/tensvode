//! Minimum common quantized subset dispatcher & hardware gate for Intel oneAPI Level Zero / XMX (`Q32`).
//!
//! Covers symmetric INT4 `G=32` (`tv.sym_int4_v1`) W4A16 GEMV/GEMM with tail-group handling
//! and `table.gather.v1`, enforces real Level Zero `ze_event_handle_t` completion receipts,
//! rejects software adapters (`SwiftShader`, `llvmpipe`, `lavapipe`, `WARP`, `CPU AVX-512`) as
//! `SIMULATED`, and reports honest `BLOCKED` status when live Intel XPU hardware is absent.

use tensvode_backend_device::{
    BackendKind, COMMON_SUBSET_FORMAT_ID, COMMON_SUBSET_GROUP_SIZE, CapabilityMaturityTier,
    HardwareGateStatus, QuantKernelRegistration, QuantKernelTier, QuantMathKind, QuantPhase,
    QuantSubsetOp, SymInt4G32SubsetMatrix, detect_software_adapter, require_native_hardware_pass,
};
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::{OpId, builtin_format_registry};

use crate::{IntelXeArchProfile, probe_host_intel_xpu_runtime};

/// Hardware queue completion receipt backed by Level Zero `ze_event_handle_t` host sync (`Q32`).
///
/// Fields are private so callers cannot forge hardware completion receipts via struct literals.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZeEventReceipt {
    command_queue_handle: u64,
    command_list_handle: u64,
    ze_event_handle: u64,
    host_synchronized: bool,
    ze_result: u32,
    profile: IntelXeArchProfile,
    adapter_name: String,
}

impl ZeEventReceipt {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_verified_event_for_test(
        command_queue_handle: u64,
        command_list_handle: u64,
        ze_event_handle: u64,
        host_synchronized: bool,
        ze_result: u32,
        profile: IntelXeArchProfile,
        adapter_name: impl Into<String>,
    ) -> Self {
        Self {
            command_queue_handle,
            command_list_handle,
            ze_event_handle,
            host_synchronized,
            ze_result,
            profile,
            adapter_name: adapter_name.into(),
        }
    }

    #[must_use]
    pub const fn ze_event_handle(&self) -> u64 {
        self.ze_event_handle
    }

    #[must_use]
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Returns `true` ONLY when a live non-software Intel XPU synchronized a real Level Zero event.
    #[must_use]
    pub fn is_verified_hardware_completion(&self) -> bool {
        self.ze_result == 0
            && self.host_synchronized
            && self.command_queue_handle != 0
            && self.command_list_handle != 0
            && self.ze_event_handle != 0
            && self.profile != IntelXeArchProfile::Unprobed
            && detect_software_adapter(&self.adapter_name).is_none()
    }
}

/// Honest gate evaluation report for Intel Level Zero / XMX quantized execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntelQuantGateReport {
    pub status: HardwareGateStatus,
    pub adapter_name: String,
    pub profile: IntelXeArchProfile,
    pub software_adapter_marker: Option<&'static str>,
    pub format_id: &'static str,
    pub group_size: usize,
    pub detail: String,
}

/// Output paired with honest status classification and optional verified Level Zero event receipt.
#[derive(Clone, Debug, PartialEq)]
pub struct IntelQuantSubsetOutcome {
    pub status: HardwareGateStatus,
    pub op: QuantSubsetOp,
    pub values: Vec<f32>,
    pub event_receipt: Option<ZeEventReceipt>,
}

/// Minimum common quantized subset dispatcher for Intel Level Zero / XMX (`Q32`).
#[derive(Clone, Debug)]
pub struct IntelQuantSubsetDispatcher {
    adapter_name: String,
    profile: IntelXeArchProfile,
    live_driver_bound: bool,
    status: HardwareGateStatus,
    software_marker: Option<&'static str>,
    reason: String,
}

impl IntelQuantSubsetDispatcher {
    /// Probes the current host for a live `libze_loader.so.1` runtime and Intel GPU devices.
    ///
    /// Honestly reports [`HardwareGateStatus::Blocked`] when Intel Level Zero hardware is absent.
    #[must_use]
    pub fn probe_host() -> Self {
        let rep = probe_host_intel_xpu_runtime();
        if rep.driver_available && rep.primary_profile != IntelXeArchProfile::Unprobed {
            let name = rep.detected_devices.first().map_or_else(
                || rep.primary_profile.display_name().to_string(),
                |d| d.name.clone(),
            );
            Self::from_adapter(name, rep.primary_profile, true)
        } else {
            Self::from_adapter("intel-xpu-unprobed", IntelXeArchProfile::Unprobed, false)
        }
    }

    /// Constructs a dispatcher from an explicitly probed Intel XPU adapter snapshot.
    #[must_use]
    pub fn from_adapter(
        adapter_name: impl Into<String>,
        profile: IntelXeArchProfile,
        live_driver_bound: bool,
    ) -> Self {
        let adapter_name = adapter_name.into();
        let software_marker = detect_software_adapter(&adapter_name);
        let (status, reason) = if let Some(marker) = software_marker {
            (
                HardwareGateStatus::Simulated,
                format!("software adapter `{marker}` detected on Intel XPU path"),
            )
        } else if !live_driver_bound || profile == IntelXeArchProfile::Unprobed {
            (
                HardwareGateStatus::Blocked,
                "live Intel Level Zero driver or physical Intel XPU hardware absent".to_string(),
            )
        } else {
            (
                HardwareGateStatus::Pass,
                format!("live Intel XPU `{adapter_name}` ({profile:?}) ready"),
            )
        };

        Self {
            adapter_name,
            profile,
            live_driver_bound,
            status,
            software_marker,
            reason,
        }
    }

    #[must_use]
    pub fn gate_report(&self) -> IntelQuantGateReport {
        IntelQuantGateReport {
            status: self.status,
            adapter_name: self.adapter_name.clone(),
            profile: self.profile,
            software_adapter_marker: self.software_marker,
            format_id: COMMON_SUBSET_FORMAT_ID,
            group_size: COMMON_SUBSET_GROUP_SIZE,
            detail: self.reason.clone(),
        }
    }

    /// Emits 4-axis `QuantKernelRegistration` entries for the Intel XMX quantized subset.
    pub fn kernel_registrations(&self) -> CoreResult<Vec<QuantKernelRegistration>> {
        let reg = builtin_format_registry();
        let _ = reg.resolve(COMMON_SUBSET_FORMAT_ID)?;
        let is_sim = self.status == HardwareGateStatus::Simulated;
        let is_live = self.status == HardwareGateStatus::Pass && self.live_driver_bound;
        let actual_math = if is_sim {
            QuantMathKind::HostSimulation
        } else {
            QuantMathKind::NativeTensorCore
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
                "intel.sym_int4_g32.xmx_gemv",
            ),
            (
                OpId::LinearGemmV1,
                QuantPhase::Prefill,
                "intel.sym_int4_g32.xmx_gemm",
            ),
            (
                OpId::TableGatherV1,
                QuantPhase::Prefill,
                "intel.sym_int4_g32.table_gather",
            ),
        ]
        .into_iter()
        .map(|(op, phase, id)| QuantKernelRegistration {
            kernel_id: id.to_string(),
            backend: BackendKind::IntelXpu,
            op,
            phase,
            arch_tag: self.profile.arch_tag().to_string(),
            format_id: COMMON_SUBSET_FORMAT_ID.to_string(),
            group_size: COMMON_SUBSET_GROUP_SIZE as u32,
            accum_dtype: DType::FP32,
            actual_math,
            tier: QuantKernelTier::Tier0HardwareNative,
            supports_device_event: is_live,
            is_host_simulation: is_sim,
            maturity,
        })
        .collect())
    }

    /// Validates native hardware gate and real Level Zero event receipt.
    pub fn verify_native_submission(
        &self,
        op: QuantSubsetOp,
        receipt: &ZeEventReceipt,
    ) -> CoreResult<IntelQuantGateReport> {
        require_native_hardware_pass(
            "backend-intel",
            &self.adapter_name,
            self.status,
            &self.reason,
        )?;
        if !receipt.is_verified_hardware_completion() {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "backend-intel::verify_native_submission",
                format!(
                    "op {} rejected: Level Zero event receipt unverified (ze_result={}, sync={}, event={:#x})",
                    op.op_id().as_str(),
                    receipt.ze_result,
                    receipt.host_synchronized,
                    receipt.ze_event_handle
                ),
            ));
        }
        Ok(self.gate_report())
    }

    /// Executes native Intel XPU symmetric INT4 `G=32` W4A16 GEMV on live Level Zero hardware.
    ///
    /// Strictly refuses host CPU fallback masquerading as `HardwareGateStatus::Pass`: after
    /// checking hardware gate and Level Zero event receipt, fails closed with
    /// [`QuantErrorCode::KernelUnsupported`] (exit 60) until a compiled SPIR-V / XMX kernel is
    /// dispatched on a live Level Zero command queue.
    pub fn execute_native_gemv(
        &self,
        _weights: &SymInt4G32SubsetMatrix,
        _x_f16: &[u16],
        _bias: Option<&[f32]>,
        receipt: ZeEventReceipt,
    ) -> CoreResult<IntelQuantSubsetOutcome> {
        let _ = self.verify_native_submission(QuantSubsetOp::SymInt4G32Gemv, &receipt)?;
        Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "backend-intel::execute_native_gemv",
            format!(
                "native Intel Level Zero XMX kernel for {} ({}) is not compiled/bound on this host; refusing host CPU reference fallback as HardwareGateStatus::Pass",
                COMMON_SUBSET_FORMAT_ID,
                self.profile.arch_tag()
            ),
        ))
    }

    /// Explicitly labeled `SIMULATED` functional verification for GEMV, GEMM, and `table.gather`.
    pub fn execute_simulated_gemv(
        &self,
        weights: &SymInt4G32SubsetMatrix,
        x_f16: &[u16],
        bias: Option<&[f32]>,
    ) -> CoreResult<IntelQuantSubsetOutcome> {
        let values = weights.gemv_w4a16_reference(x_f16, bias)?;
        Ok(IntelQuantSubsetOutcome {
            status: HardwareGateStatus::Simulated,
            op: QuantSubsetOp::SymInt4G32Gemv,
            values,
            event_receipt: None,
        })
    }

    pub fn execute_simulated_gemm(
        &self,
        weights: &SymInt4G32SubsetMatrix,
        x_f16: &[u16],
        batch_m: usize,
        bias: Option<&[f32]>,
    ) -> CoreResult<IntelQuantSubsetOutcome> {
        let values = weights.gemm_w4a16_reference(x_f16, batch_m, bias)?;
        Ok(IntelQuantSubsetOutcome {
            status: HardwareGateStatus::Simulated,
            op: QuantSubsetOp::SymInt4G32Gemm,
            values,
            event_receipt: None,
        })
    }

    pub fn execute_simulated_table_gather(
        &self,
        table: &SymInt4G32SubsetMatrix,
        indices: &[u32],
    ) -> CoreResult<IntelQuantSubsetOutcome> {
        let values = table.table_gather_reference(indices)?;
        Ok(IntelQuantSubsetOutcome {
            status: HardwareGateStatus::Simulated,
            op: QuantSubsetOp::SymInt4G32TableGather,
            values,
            event_receipt: None,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_dtype::f32_to_f16;

    #[test]
    fn t_q32_pos_intel_subset_gemv_gemm_tail_group_table_gather_and_ze_event() {
        let out_rows = 4;
        let in_cols = 47; // 32 + 15 tail
        let weights: Vec<f32> = (0..out_rows * in_cols)
            .map(|i| ((i as f32) * 0.25).sin() * 0.65)
            .collect();
        let mat = SymInt4G32SubsetMatrix::encode(&weights, out_rows, in_cols).unwrap();
        let x_f16: Vec<u16> = (0..in_cols)
            .map(|i| f32_to_f16(((i as f32) * 0.07).cos()))
            .collect();

        let live = IntelQuantSubsetDispatcher::from_adapter(
            "Intel Arc B580 Battlemage",
            IntelXeArchProfile::Xe2HpgBattlemage,
            true,
        );
        assert_eq!(live.gate_report().status, HardwareGateStatus::Pass);
        assert_eq!(live.kernel_registrations().unwrap().len(), 3);

        let evt = ZeEventReceipt::from_verified_event_for_test(
            0x3001,
            0x3002,
            0x3003,
            true,
            0,
            IntelXeArchProfile::Xe2HpgBattlemage,
            "Intel Arc B580 Battlemage",
        );
        let gate_ok = live
            .verify_native_submission(QuantSubsetOp::SymInt4G32Gemv, &evt)
            .unwrap();
        assert_eq!(gate_ok.status, HardwareGateStatus::Pass);

        let native_err = live
            .execute_native_gemv(&mat, &x_f16, None, evt)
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

        let gathered = live.execute_simulated_table_gather(&mat, &[1, 3]).unwrap();
        assert_eq!(gathered.values.len(), 2 * in_cols);
    }

    #[test]
    fn t_q32_neg_intel_rejects_cpu_avx512_software_adapters_and_blocked_host() {
        for sw in ["CPU AVX-512", "SwiftShader", "llvmpipe", "lavapipe", "WARP"] {
            let disp = IntelQuantSubsetDispatcher::from_adapter(
                sw,
                IntelXeArchProfile::Xe2LpgLunarLake,
                true,
            );
            assert_eq!(disp.gate_report().status, HardwareGateStatus::Simulated);
            let evt = ZeEventReceipt::from_verified_event_for_test(
                1,
                2,
                3,
                true,
                0,
                IntelXeArchProfile::Xe2LpgLunarLake,
                sw,
            );
            let err = disp
                .verify_native_submission(QuantSubsetOp::SymInt4G32Gemv, &evt)
                .unwrap_err();
            assert_eq!(err.quant_code(), Some(QuantErrorCode::KernelUnsupported));
            assert_eq!(err.cli_exit_code(), 60);
        }

        let blocked = IntelQuantSubsetDispatcher::from_adapter(
            "intel-no-driver",
            IntelXeArchProfile::Unprobed,
            false,
        );
        assert_eq!(blocked.gate_report().status, HardwareGateStatus::Blocked);
        let unsynced = ZeEventReceipt::from_verified_event_for_test(
            1,
            2,
            0,
            false,
            0,
            IntelXeArchProfile::Xe2HpgBattlemage,
            "Intel Arc B580",
        );
        let live = IntelQuantSubsetDispatcher::from_adapter(
            "Intel Arc B580",
            IntelXeArchProfile::Xe2HpgBattlemage,
            true,
        );
        let err = live
            .verify_native_submission(QuantSubsetOp::SymInt4G32Gemv, &unsynced)
            .unwrap_err();
        assert_eq!(err.quant_code(), Some(QuantErrorCode::KernelUnsupported));
    }
}
